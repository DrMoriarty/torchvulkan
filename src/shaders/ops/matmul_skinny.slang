module matmul_skinny;

// Two kernels for the matmul shapes the tile kernel cannot fill (matmulTile
// lives in ops/matmul_simd.slang):
//
//   matmul_skinny_main - a streaming GEMM for a row-major B ([K, N], the
//     torch.mm layout and the cached transpose of an nn.Linear weight) with
//     M <= SKINNY_M rows. One wave covers lanes*VEC consecutive columns and
//     walks k one element at a time with one wide load per lane; all M rows of
//     A are staged in a small shared tile that every lane broadcasts from. The
//     weight stream is the same for M = 2 as for M = SKINNY_M, which is what
//     removes the "M = 4 is slower than M = 1" inversion: the tile kernel's
//     grid there is a handful of workgroups (8 column tiles at M = 16, N = 1024)
//     and cannot keep the memory pipe busy, while this kernel multiplies the
//     wave count through the grid's z dimension — the host splits K into chunked
//     views and folds the partials afterwards, exactly like the tile kernel's
//     split-K.
//
//   transpose_weight_main - the [N, K] -> [K, N] transpose that feeds the above
//     (and the tile kernels' row-major loader) from a cached copy: a 64 x 64
//     tile is read coalesced along the k axis, staged in shared memory with one
//     extra element of row padding against bank conflicts, and written back
//     coalesced along the n axis. The strided t().contiguous() path measured
//     3.4 GB/s on this device; this kernel runs at copy bandwidth, so the
//     one-time transpose of a model's weights is tens of milliseconds, not
//     seconds (see api/ops/transposed_weight.h for the cache that calls it).
//
// Both kernels follow the tile kernel's typing: the entry point is specialised
// on the storage type TS (ITorchVulkan), and every piece of arithmetic runs in
// TS.Accum — which also keeps the raw vector loads free of generic-type
// constructors that slangc refuses on some specialisations.

__exported import core.dtype;
__exported import ops.unary_ops;

[[vk::constant_id(0)]] public const uint HAS_BIAS = 0;
[[vk::constant_id(1)]] public const uint ACTIVATION = 0;

// same layout as the matmul kernels' push constants (the host builds the same
// byte sequence minus the dual-output pre pointer)
public struct TensorStrides
{
    public uint batch;
    public uint row;
    public uint col;
    public uint padding;
}

public struct SkinnyPushConstants<T>
{
    public uint64_t tensor_a;
    public uint64_t tensor_b;
    public uint64_t tensor_out;
    public uint64_t tensor_bias;
    public TensorStrides strides_A;
    public TensorStrides strides_B;
    public TensorStrides strides_C;
    public TensorStrides strides_bias;
    public uint M;
    public uint N;
    public uint K;
    public uint padding;
    public T alpha;
    public T beta;
}

// A tile of A: SKINNY_M rows x SKINNY_TILE_K k-elements, staged from global
// memory once per k block and read back by every lane. Every lane needs the
// same element at the same k (the lanes differ only in their columns), so the
// reads are conflict-free broadcasts; the row stride needs no padding.
// Staged in the accumulate type, so half inputs convert once per element.
public static const int SKINNY_TILE_K = 128;
// One wave per workgroup on a 64-lane device (two on a 32-lane one): the wave
// covering lanes*VEC columns is the unit of parallelism, and the host derives
// the column grid from the workgroup size, not from the lane count.
public static const int SKINNY_WG = 64;

// same epilogue as the GEMV kernel: alpha, optional beta*bias, relu/gelu —
// applied per component (the activation ops are scalar)
vector<T.Accum, VEC> skinny_epilogue<T : ITorchVulkan, let VEC : int>(
    vector<T.Accum, VEC> acc,
    T.Accum alpha,
    T.Accum beta,
    T* bias,
    uint64_t bias_row_stride,
    uint64_t bias_col_stride,
    uint64_t col,
    uint m)
{
    typealias Acc = T.Accum;
    vector<Acc, VEC> value = acc * alpha;
    if (HAS_BIAS == 1)
    {
        [unroll] for (int j = 0; j < VEC; ++j)
            value[j] += bias[m * bias_row_stride + (col + j) * bias_col_stride].toAccum() * beta;
    }
    switch (ACTIVATION)
    {
    case 1:
        [unroll] for (int j = 0; j < VEC; ++j) value[j] = ReluOp<Acc>.eval(value[j]);
        break;
    case 2:
        [unroll] for (int j = 0; j < VEC; ++j) value[j] = GeluOp<Acc>.eval(value[j]);
        break;
    default: break;
    }
    return value;
}

[shader("compute")]
[numthreads(SKINNY_WG, 1, 1)]
void matmul_skinny_main<TS : ITorchVulkan, let VEC : int, let SKINNY_M : int>(
    uint ti : SV_GroupIndex,
    uint3 wg : SV_GroupID,
    uniform SkinnyPushConstants<TS.Accum> pcs)
{
    typealias Acc = TS.Accum;
    const uint LANES = WaveGetLaneCount();
    // the workgroup holds SKINNY_WG / LANES independent waves; each covers its
    // own column block and walks the same k range
    const uint wave = ti / LANES;
    const uint lane = ti % LANES;

    // the split-K chunk rides the grid's z dimension; A, B and C all carry it
    // in their batch stride (the host hands in chunked views)
    uint b = wg.z;
    TS* a = (TS*)pcs.tensor_a + (uint64_t)b * pcs.strides_A.batch;
    TS* bmat = (TS*)pcs.tensor_b + (uint64_t)b * pcs.strides_B.batch;
    TS* out = (TS*)pcs.tensor_out + (uint64_t)b * pcs.strides_C.batch;
    TS* bias = (TS*)pcs.tensor_bias + (uint64_t)b * pcs.strides_bias.batch;

    // this wave's column block: lane*VEC consecutive columns of B's row
    uint col0 = wg.x * (SKINNY_WG * VEC) + wave * (LANES * VEC) + lane * VEC;
    // the host routes only N % VEC == 0 shapes, so a VEC group is either fully
    // in range or fully out of it
    bool active = col0 + VEC <= pcs.N;

    static groupshared Acc smemA[SKINNY_M * SKINNY_TILE_K];

    vector<Acc, VEC> acc[SKINNY_M];
    [ForceUnroll] for (int m = 0; m < SKINNY_M; ++m) acc[m] = vector<Acc, VEC>(Acc(0));

    const uint K = pcs.K;
    // A staging: SKINNY_M * SKINNY_TILE_K / VEC vectors over SKINNY_WG threads
    const int A_VECS = SKINNY_M * (SKINNY_TILE_K / VEC);
    const int A_PER_THREAD = (A_VECS + SKINNY_WG - 1) / SKINNY_WG;

    for (uint kb = 0; kb < K; kb += SKINNY_TILE_K)
    {
        // stage this k block of A: the loads land in registers first and are
        // published to shared afterwards — storing each vector as it arrives
        // would serialize the block on eight DRAM round trips (zeros past M
        // and K, so the accumulator loop below can run unconditionally over
        // SKINNY_M rows)
        vector<Acc, VEC> stage[A_PER_THREAD];
        [unroll] for (int i = 0; i < A_PER_THREAD; ++i)
        {
            uint v = ti + (uint)(i * SKINNY_WG);
            vector<Acc, VEC> vals = vector<Acc, VEC>(Acc(0));
            if (v < A_VECS)
            {
                uint m = v / (SKINNY_TILE_K / VEC);
                uint cv = (v % (SKINNY_TILE_K / VEC)) * VEC;
                uint gk = kb + cv;
                if (m < pcs.M && gk < K)
                {
                    uint64_t row_offset = (uint64_t)m * pcs.strides_A.row;
                    if (gk + VEC <= K)
                    {
                        // A's column stride is 1 and the row base is 16-byte
                        // aligned with a VEC-multiple row stride (host-checked),
                        // so a VEC group is one wide load
                        vals = wideLoad<TS, Acc, VEC>(a + row_offset + gk, 0);
                    }
                    else
                    {
                        [unroll] for (int j = 0; j < VEC; ++j)
                            if (gk + j < K) vals[j] = a[row_offset + gk + j].toAccum();
                    }
                }
                stage[i] = vals;
            }
        }
        [unroll] for (int i = 0; i < A_PER_THREAD; ++i)
        {
            uint v = ti + (uint)(i * SKINNY_WG);
            if (v < A_VECS)
            {
                uint m = v / (SKINNY_TILE_K / VEC);
                uint cv = (v % (SKINNY_TILE_K / VEC)) * VEC;
                [unroll] for (int j = 0; j < VEC; ++j)
                    smemA[m * SKINNY_TILE_K + cv + j] = stage[i][j];
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // stream B: the raw load stays unconverted and unconsumed for one k
        // step, so its DRAM latency overlaps this step's multiply-accumulate;
        // converting the loaded vector on arrival would stall the wave on the
        // memory round trip, and a deeper ring (measured: 4) costs registers
        // without buying bandwidth — 204 GB/s at N = 65536 against 180
        uint klimit = min(SKINNY_TILE_K, K - kb);
        // row 0 is always in-bounds (the host routes N >= VEC), so the pipeline
        // seed needs no construction of the generic storage type; the ring
        // carries the raw Vec elements (the dtype for builtins, uint16 bits for
        // the storage dtypes) unconverted for one k step
        vector<TS.Vec, VEC> raw_next = *((vector<TS.Vec, VEC>*)bmat);
        if (active) raw_next = *((vector<TS.Vec, VEC>*)(bmat + (uint64_t)kb * pcs.strides_B.row + col0));
        for (uint k = 0; k < klimit; ++k)
        {
            vector<TS.Vec, VEC> cur = raw_next;
            if (active && k + 1 < klimit)
                raw_next = *((vector<TS.Vec, VEC>*)(bmat + (uint64_t)(kb + k + 1) * pcs.strides_B.row + col0));
            vector<Acc, VEC> w = vector<Acc, VEC>(Acc(0));
            [unroll] for (int j = 0; j < VEC; ++j) w[j] = TS.accumFromRaw(cur[j]);
            [ForceUnroll] for (int m = 0; m < SKINNY_M; ++m)
            {
                Acc a_val = smemA[m * SKINNY_TILE_K + k];
                [unroll] for (int j = 0; j < VEC; ++j)
                    acc[m][j] += a_val * w[j];
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (active)
    {
        uint64_t col = col0;
        [ForceUnroll] for (int m = 0; m < SKINNY_M; ++m)
        {
            if (m < (int)pcs.M)
            {
                vector<Acc, VEC> value = skinny_epilogue<TS, VEC>(
                    acc[m], pcs.alpha, pcs.beta, bias,
                    pcs.strides_bias.row, pcs.strides_bias.col, col, m);
                uint64_t row_offset = (uint64_t)m * pcs.strides_C.row;
                [unroll] for (int j = 0; j < VEC; ++j)
                    out[row_offset + (col + j) * pcs.strides_C.col] = TS.fromAccum(value[j]);
            }
        }
    }
}

// --- weight transpose --------------------------------------------------------
// Reads the source coalesced along its column axis (the nn.Linear weight's k
// axis), stages a 64 x 64 tile transposed in shared memory — the [k][n] layout
// with one element of row padding, so both phases walk consecutive addresses —
// and writes it back coalesced along the destination's column axis. A pure
// element copy: no conversion, exact for every dtype.

public struct TransposePushConstants
{
    public uint64_t src;
    public uint64_t dst;
    public uint rows;      // source rows (N for an [N, K] weight)
    public uint cols;      // source cols (K)
    public uint src_row;   // source row stride, in elements
    public uint src_col;
    public uint dst_row;
    public uint dst_col;
}

public static const int TRANS_TILE = 64;
public static const int TRANS_WG = 256;

[shader("compute")]
[numthreads(TRANS_WG, 1, 1)]
void transpose_weight_main<TS : ITorchVulkan, let VEC : int>(
    uint ti : SV_GroupIndex,
    uint3 wg : SV_GroupID,
    uniform TransposePushConstants pcs)
{
    uint n0 = wg.x * TRANS_TILE;
    uint k0 = wg.y * TRANS_TILE;

    // [k][n] with a padded row: both phases read/write consecutive lanes, and
    // the pad keeps the transposing phase's per-component stores off one bank
    static groupshared TS tile[TRANS_TILE][TRANS_TILE + 1];

    const int VECS_PER_ROW = TRANS_TILE / VEC;
    const int VECS_PER_TILE = TRANS_TILE * VECS_PER_ROW;
    const int LOADS_PER_THREAD = (VECS_PER_TILE + TRANS_WG - 1) / TRANS_WG;

    // the wide loads land in registers first and are published to shared
    // afterwards — storing each vector as it arrives would serialize the phase
    // on LOADS_PER_THREAD memory round trips. The registers are only read back
    // under the same guards that filled them, so an unfilled lane's slot is
    // never stored.
    // pure bit copy: the stage holds the raw Vec patterns so the source
    // needs no vector<TS> even for the storage dtypes
    vector<TS.Vec, VEC> stage[LOADS_PER_THREAD];
    [unroll] for (int i = 0; i < LOADS_PER_THREAD; ++i)
    {
        uint v = ti + (uint)(i * TRANS_WG);
        if (v < VECS_PER_TILE)
        {
            uint n = n0 + v / VECS_PER_ROW;
            uint k = k0 + (v % VECS_PER_ROW) * VEC;
            if (n < pcs.rows && k < pcs.cols)
            {
                uint64_t src_offset = (uint64_t)n * pcs.src_row + (uint64_t)k * pcs.src_col;
                // wide loads need a 16-byte-aligned address: the base, a
                // VEC-multiple stride on both axes and an in-range VEC group
                bool wide = (pcs.src & 15) == 0 && pcs.src_row % VEC == 0 &&
                    pcs.src_col % VEC == 0 && k + VEC <= pcs.cols;
                if (wide)
                {
                    stage[i] = *((vector<TS.Vec, VEC>*)((TS*)pcs.src + src_offset));
                }
                else
                {
                    [unroll] for (int j = 0; j < VEC; ++j)
                        if (k + j < pcs.cols) stage[i][j] = ((TS*)pcs.src)[src_offset + (uint64_t)j * pcs.src_col].toVec();
                }
            }
        }
    }
    [unroll] for (int i = 0; i < LOADS_PER_THREAD; ++i)
    {
        uint v = ti + (uint)(i * TRANS_WG);
        if (v < VECS_PER_TILE)
        {
            uint n = n0 + v / VECS_PER_ROW;
            uint k = k0 + (v % VECS_PER_ROW) * VEC;
            [unroll] for (int j = 0; j < VEC; ++j)
                if (k + j < pcs.cols) tile[k - k0 + j][n - n0] = TS.fromVec(stage[i][j]);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // each thread writes TRANS_TILE * TRANS_TILE / TRANS_WG = 16 elements;
    // consecutive threads land on consecutive destination columns
    const int STORES_PER_THREAD = (TRANS_TILE * TRANS_TILE) / TRANS_WG;
    [unroll] for (int i = 0; i < STORES_PER_THREAD; ++i)
    {
        uint idx = ti + (uint)(i * TRANS_WG);
        uint kk = idx / TRANS_TILE;
        uint nn = idx % TRANS_TILE;
        uint k = k0 + kk;
        uint n = n0 + nn;
        if (k < pcs.cols && n < pcs.rows)
            ((TS*)pcs.dst)[(uint64_t)k * pcs.dst_row + (uint64_t)n * pcs.dst_col] = tile[kk][nn];
    }
}
