module matmul_simd;

__exported import core.dtype;
__exported import ops.unary_ops;

[[vk::constant_id(0)]] public const uint WG_x = 0;
[[vk::constant_id(1)]] public const uint WG_y = 0;
[[vk::constant_id(2)]] public const uint IS_ALIGNED = 1;
[[vk::constant_id(3)]] public const uint HAS_BIAS = 0;
[[vk::constant_id(4)]] public const uint ACTIVATION = 0;
// B's k axis is the unit-stride one: the nn.Linear weight arrives as a row-major
// [N, K] tensor viewed as [K, N], so B's row stride is 1 and its column stride is
// K. The tile loader then walks k (consecutive addresses) and transposes into the
// shared tile, instead of gathering a row of n across K-strided addresses.
[[vk::constant_id(5)]] public const uint B_K_CONTIG = 0;
// The wide tile loaders (A and a row-major B) read VEC contiguous elements from
// the tensor address in one transaction, which needs the row base to be 16-byte
// aligned — the base address plus a row stride that is a VEC multiple. The conv
// kernels share this shader and read gathered pixels whose rows are not aligned,
// so they push 0 and keep the element loader; IS_ALIGNED stays "the column stride
// is 1", which is all the element loader needs.
[[vk::constant_id(6)]] public const uint WIDE_LOAD = 1;

public struct TensorStrides
{
    public uint batch;
    public uint row;
    public uint col;
    public uint padding;
}

public struct MatmulPushConstants<T>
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
    // dual-output gelu epilogue (ACTIVATION == 3, training hotpath Б1): the raw
    // GEMM (+bias) result lands here — the pre-activation the backward's
    // gelu_backward reads — while tensor_out gets gelu of it. Shares strides_C
    // (both buffers are contiguous [B, M, N], host-checked).
    public uint64_t tensor_pre;
}

public static const int TILE_N = 128;
public static const int TILE_K = 16;
// The workgroup is WG_X_LIT x WG_Y_LIT threads. [numthreads] takes the WG_x/WG_y
// specialization constants (they must stay specialization arguments), so the
// register-tile arithmetic cannot read them — the accumulator loops have to be
// unrolled and the unroller cannot bound a specialization constant. These two
// literals are therefore the shader's copy of the workgroup shape and the host
// pushes exactly these values (WG_X / WG_Y in matmul.cpp); keep them in step.
// 32 x 8 rather than 16 x 16 makes the per-thread register tile taller than it is
// wide (THREAD_SIZE_M x THREAD_SIZE_N = TILE_M/8 x TILE_N/32), so one shared B
// element feeds THREAD_SIZE_M rows instead of one — the shared-memory traffic per
// multiply drops from 1 element to ~0.28, which is what the kernel was bound by.
public static const int WG_X_LIT = 32;
public static const int WG_Y_LIT = 8;

public interface IMatmulLoader<T>
{
    T load(uint batch, uint row, uint col);
    // byte address of one element: the k-contiguous B path issues a wide vector
    // load along the unit-stride axis, which the element-wise loader can't express.
    // Defaults to 0 — loaders whose elements have no linear address (the conv
    // kernels' gathered reads) never take that path.
    uint64_t addressOf(uint batch, uint row, uint col) { return 0; }
}

public interface IMatmulStore<T>
{
    void store(uint batch, uint row, uint col, T value);
}

public interface IMatmulEpilogue<T>
{
    T apply(uint batch, uint row, uint col, T acc);
}

// dual-output epilogue support (ACTIVATION == 3): store the raw result as the
// pre-activation and hand back the gelu of its T-rounded value, computed in the
// original dtype's arithmetic — bit-exact with the standalone activation kernel
// the unfused pipeline would run
public interface IPreStore<T>
{
    void storePre(uint batch, uint row, uint col, T value);
    T geluPre(T value);
}

public struct StridedMatrix<T> : IMatmulLoader<T>, IMatmulStore<T>
{
    public uint64_t address;
    public TensorStrides strides;

    public __init(uint64_t address, TensorStrides strides)
    {
        this.address = address;
        this.strides = strides;
    }

    uint offset(uint batch, uint row, uint col)
    {
        uint col_offset = (IS_ALIGNED == 1) ? col : col * strides.col;
        return batch * strides.batch + row * strides.row + col_offset;
    }

    public T load(uint batch, uint row, uint col)
    {
        T* tensor = (T*)address;
        return tensor[offset(batch, row, col)];
    }

    public override uint64_t addressOf(uint batch, uint row, uint col)
    {
        // full strides, unlike offset(): the k-contiguous B path needs B's real
        // column stride even when IS_ALIGNED lets the element loader skip it
        return (uint64_t)(((T*)address) + batch * strides.batch + row * strides.row + col * strides.col);
    }

    public void store(uint batch, uint row, uint col, T value)
    {
        T* tensor = (T*)address;
        tensor[offset(batch, row, col)] = value;
    }
}

public struct AccumMatrix<T : ITorchVulkan> : IMatmulLoader<T.Accum>, IMatmulStore<T.Accum>, IPreStore<T.Accum>
{
    public StridedMatrix<T> matrix;

    public __init(uint64_t address, TensorStrides strides)
    {
        this.matrix = StridedMatrix<T>(address, strides);
    }

    public T.Accum load(uint batch, uint row, uint col)
    {
        return matrix.load(batch, row, col).toAccum();
    }

    public override uint64_t addressOf(uint batch, uint row, uint col)
    {
        return matrix.addressOf(batch, row, col);
    }

    public void store(uint batch, uint row, uint col, T.Accum value)
    {
        matrix.store(batch, row, col, T.fromAccum(value));
    }

    // the dual-output gelu epilogue (ACTIVATION == 3): the pre-activation rounds
    // to T exactly like a standalone store, and gelu runs on the rounded value
    // in T's own arithmetic — bit-exact with the unfused pipeline's standalone
    // activation kernel (GeluOp<T>: for half the outer arithmetic is half, erf
    // is fp32 internally)
    public void storePre(uint batch, uint row, uint col, T.Accum value)
    {
        store(batch, row, col, value);
    }

    public T.Accum geluPre(T.Accum value)
    {
        return T.ext_gelu(T.fromAccum(value)).toAccum();
    }
}

// a matmul B operand in the buffer dtype W, read as the accumulator type of the
// matmul's own dtype T: a 16-bit-storage weight (W.Accum = float32, the raw
// patterns dequantize in registers) beside fp32 activations — the mixed GEMM —
// and the plain variants where W == T (accumFromRaw of the element is then
// exactly toAccum())
public struct WeightMatrix<T : ITorchVulkan, W : ITorchVulkan> : IMatmulLoader<T.Accum>
{
    public uint64_t address;
    public TensorStrides strides;

    public __init(uint64_t address, TensorStrides strides)
    {
        this.address = address;
        this.strides = strides;
    }

    public T.Accum load(uint batch, uint row, uint col)
    {
        uint col_offset = (IS_ALIGNED == 1) ? col : col * strides.col;
        W.Vec* tensor = (W.Vec*)address;
        return castValue<W.Accum, T.Accum>(W.accumFromRaw(tensor[batch * strides.batch + row * strides.row + col_offset]));
    }

    public override uint64_t addressOf(uint batch, uint row, uint col)
    {
        // full strides, like StridedMatrix: the k-contiguous B path needs B's
        // real column stride even when IS_ALIGNED lets the element loader skip it
        return (uint64_t)(((W.Vec*)address) + batch * strides.batch + row * strides.row + col * strides.col);
    }
}

public struct LinearEpilogue<T : ITorchVulkan, Act : IUnaryOp<T>, Bias : IMatmulLoader<T>, Pre : IPreStore<T>> : IMatmulEpilogue<T>
{
    public T alpha;
    public T beta;
    public Bias bias;
    public Pre pre;

    public __init(T alpha, T beta, Bias bias, Pre pre)
    {
        this.alpha = alpha;
        this.beta = beta;
        this.bias = bias;
        this.pre = pre;
    }

    public T apply(uint batch, uint row, uint col, T acc)
    {
        T value = T.ext_mul(acc, alpha);
        if (HAS_BIAS == 1) value = T.ext_add(value, T.ext_mul(bias.load(batch, row, col), beta));
        if (ACTIVATION == 3)
        {
            // dual-output training epilogue: materialize the pre-activation
            // (rounded to the output dtype exactly like a standalone store) and
            // run the activation on the rounded value — gelu_backward then sees
            // precisely the unfused pipeline's input
            pre.storePre(batch, row, col, value);
            return pre.geluPre(value);
        }
        return Act.eval(value);
    }
}

public struct Activation<T : ITorchVulkan> : IUnaryOp<T>
{
    public static T eval(T a)
    {
        switch (ACTIVATION)
        {
        case 1: return ReluOp<T>.eval(a);
        case 2: return GeluOp<T>.eval(a);
        case 3: return GeluOp<T>.eval(a); // with the dual-output pre store above
        default: return a;
        }
    }
}

// --- staged tile loads -------------------------------------------------------
// Loading a global vector and storing it into shared memory in one statement
// makes every load's DRAM latency sequential: the next load cannot issue until
// the previous one returned, so a workgroup keeps only one vector per thread in
// flight and the barrier after the store waits for the whole round trip. On the
// prefill projections at M = 16 that ran the weight read at 56 GB/s against
// 155 GB/s for the GEMV kernel on the same weight. The helpers below split the
// load from the store: the next k block's vectors are loaded into registers
// while the current block's arithmetic runs, so several loads are in flight and
// their latency overlaps the multiply-accumulate.
//
// The workgroup is WG_X_LIT x WG_Y_LIT threads and both call sites (the matmul
// and conv mains) push exactly those literals (WG_X / WG_Y in matmul.cpp and
// conv.cpp), so the staging arrays size themselves from the literals: a thread
// stages ceil(tile vectors / threads) vectors. The thread count travelling
// through the runtime WG_x * WG_y must stay equal to this — the arrays are
// sized here but indexed with the runtime count.
public static const int STAGE_THREADS = WG_X_LIT * WG_Y_LIT;

// Loads one k block's A and B vectors into staging registers. No shared-memory
// writes happen here: the caller publishes them with publishMatmulTile once the
// previous block's arithmetic is done. Out-of-range elements are zero, exactly
// like the element-wise loader's guard.
public void stageMatmulTile<
    TSA : ITorchVulkan,
    TSB : ITorchVulkan,
    T : __BuiltinArithmeticType & ITorchVulkan,
    let VEC : int,
    let TILE_M : int,
    A : IMatmulLoader<T>,
    B : IMatmulLoader<T>>(
    uint thread_idx,
    uint threads,
    uint wg_y,
    uint wg_x,
    uint k_block,
    uint batch,
    A a,
    B b,
    uint M,
    uint N,
    uint K,
    __ref vector<T, VEC> stageA[(TILE_M * TILE_K + VEC * STAGE_THREADS - 1) / (VEC * STAGE_THREADS)],
    __ref vector<T, VEC> stageB[(TILE_K * TILE_N + VEC * STAGE_THREADS - 1) / (VEC * STAGE_THREADS)])
{
    const int VECTORS_PER_TILE_ROW_N = TILE_N / VEC;
    const int VECTORS_PER_TILE_ROW_K = TILE_K / VEC;
    const int STAGE_A = (TILE_M * TILE_K + VEC * STAGE_THREADS - 1) / (VEC * STAGE_THREADS);
    const int STAGE_B = (TILE_K * TILE_N + VEC * STAGE_THREADS - 1) / (VEC * STAGE_THREADS);
    const uint vectors_A = (TILE_M * TILE_K) / VEC;
    const uint vectors_B = (TILE_K * TILE_N) / VEC;

    [unroll] for (int i = 0; i < STAGE_A; ++i)
    {
        uint load_idx = thread_idx + (uint)(i * (int)threads);
        vector<T, VEC> loaded = vector<T, VEC>(T(0));
        if (load_idx < vectors_A)
        {
            uint row_A = load_idx / VECTORS_PER_TILE_ROW_K;
            uint col_A = (load_idx % VECTORS_PER_TILE_ROW_K) * VEC;
            uint global_row = wg_y * TILE_M + row_A;
            uint global_col = k_block + col_A;
            if (global_row < M)
            {
                if (IS_ALIGNED == 1 && WIDE_LOAD == 1)
                {
                    // one wide load: the aligned path guarantees A's column stride is 1
                    // and the host verified the row base is 16-byte aligned with a
                    // VEC-multiple row stride, so a VEC group is a single 16-byte
                    // transaction instead of VEC scalar gathers
                    if (global_col < K)
                    {
                        // the raw Vec patterns of the buffer dtype (uint16 bits
                        // for the storage dtypes, the element itself otherwise):
                        // a 16-bit buffer must not be read as vector<Acc> or the
                        // wide load would reinterpret pairs of elements as one
                        // float
                        vector<TSA.Vec, VEC> raw = *((vector<TSA.Vec, VEC>*)a.addressOf(batch, global_row, global_col));
                        [unroll] for (int v = 0; v < VEC; ++v) loaded[v] = castValue<TSA.Accum, T>(TSA.accumFromRaw(raw[v]));
                    }
                }
                else
                {
                    // element-wise: the general path (any row stride, no alignment
                    // promise), and the only one the conv kernels' gathered readers use
                    [unroll] for (int v = 0; v < VEC; ++v)
                    {
                        if ((global_col + v) < K) loaded[v] = a.load(batch, global_row, global_col + v);
                    }
                }
            }
        }
        stageA[i] = loaded;
    }

    [unroll] for (int i = 0; i < STAGE_B; ++i)
    {
        uint load_idx = thread_idx + (uint)(i * (int)threads);
        vector<T, VEC> loaded = vector<T, VEC>(T(0));
        if (load_idx < vectors_B)
        {
            if (B_K_CONTIG == 1)
            {
                // k-contiguous B (the nn.Linear weight.t() layout: a row-major [N, K]
                // weight viewed as [K, N], so B's row stride is 1 and its column
                // stride is K): threads walk the unit-stride axis and the shared tile
                // is filled transposed. A wave instruction then reads one contiguous
                // run of the weight instead of gathering 32 elements K apart — the
                // gather cost 32x the memory traffic on the prefill projections.
                // The host only selects this mode when K and N are VEC multiples and
                // the tile base is 16-byte aligned, so a whole VEC group is either in
                // range or out of it.
                uint row_B = (load_idx % VECTORS_PER_TILE_ROW_K) * VEC;
                uint col_B = load_idx / VECTORS_PER_TILE_ROW_K;
                uint global_row = k_block + row_B;
                uint global_col = wg_x * TILE_N + col_B;
                if (global_row < K && global_col < N)
                {
                    vector<TSB.Vec, VEC> raw = *((vector<TSB.Vec, VEC>*)b.addressOf(batch, global_row, global_col));
                    [unroll] for (int v = 0; v < VEC; ++v)
                    {
                        loaded[v] = castValue<TSB.Accum, T>(TSB.accumFromRaw(raw[v]));
                    }
                }
            }
            else
            {
                uint row_B = load_idx / VECTORS_PER_TILE_ROW_N;
                uint col_B = (load_idx % VECTORS_PER_TILE_ROW_N) * VEC;
                uint global_row = k_block + row_B;
                uint global_col = wg_x * TILE_N + col_B;
                if (IS_ALIGNED == 1 && WIDE_LOAD == 1)
                {
                    // row-major B: one wide load per thread instead of VEC gathers
                    if (global_row < K && global_col < N)
                    {
                        vector<TSB.Vec, VEC> raw = *((vector<TSB.Vec, VEC>*)b.addressOf(batch, global_row, global_col));
                        [unroll] for (int v = 0; v < VEC; ++v) loaded[v] = castValue<TSB.Accum, T>(TSB.accumFromRaw(raw[v]));
                    }
                }
                else
                {
                    if (global_row < K)
                    {
                        [unroll] for (int v = 0; v < VEC; ++v)
                        {
                            if ((global_col + v) < N) loaded[v] = b.load(batch, global_row, global_col + v);
                        }
                    }
                }
            }
        }
        stageB[i] = loaded;
    }
}

// Publishes the staged registers into the shared tile — the counterpart of
// stageMatmulTile. The shared-memory index arithmetic is identical to the
// original in-loop loader, so the tile layout is unchanged.
public void publishMatmulTile<
    T : __BuiltinArithmeticType & ITorchVulkan,
    let VEC : int,
    let TILE_M : int>(
    uint thread_idx,
    uint threads,
    __ref T smemA[TILE_M * (TILE_K + 1)],
    __ref vector<T, VEC> smemB[TILE_K * (TILE_N / VEC + 1)],
    __ref vector<T, VEC> stageA[(TILE_M * TILE_K + VEC * STAGE_THREADS - 1) / (VEC * STAGE_THREADS)],
    __ref vector<T, VEC> stageB[(TILE_K * TILE_N + VEC * STAGE_THREADS - 1) / (VEC * STAGE_THREADS)])
{
    const int VECTORS_PER_TILE_ROW_N = TILE_N / VEC;
    const int VECTORS_PER_TILE_ROW_K = TILE_K / VEC;
    const int B_STRIDE = TILE_N / VEC + 1;
    const int STAGE_A = (TILE_M * TILE_K + VEC * STAGE_THREADS - 1) / (VEC * STAGE_THREADS);
    const int STAGE_B = (TILE_K * TILE_N + VEC * STAGE_THREADS - 1) / (VEC * STAGE_THREADS);
    const uint vectors_A = (TILE_M * TILE_K) / VEC;
    const uint vectors_B = (TILE_K * TILE_N) / VEC;

    [unroll] for (int i = 0; i < STAGE_A; ++i)
    {
        uint load_idx = thread_idx + (uint)(i * (int)threads);
        if (load_idx >= vectors_A) continue;
        uint row_A = load_idx / VECTORS_PER_TILE_ROW_K;
        uint col_A = (load_idx % VECTORS_PER_TILE_ROW_K) * VEC;
        [unroll] for (int v = 0; v < VEC; ++v)
        {
            smemA[row_A * (TILE_K + 1) + col_A + v] = stageA[i][v];
        }
    }

    [unroll] for (int i = 0; i < STAGE_B; ++i)
    {
        uint load_idx = thread_idx + (uint)(i * (int)threads);
        if (load_idx >= vectors_B) continue;
        if (B_K_CONTIG == 1)
        {
            uint row_B = (load_idx % VECTORS_PER_TILE_ROW_K) * VEC;
            uint col_B = load_idx / VECTORS_PER_TILE_ROW_K;
            [unroll] for (int v = 0; v < VEC; ++v)
            {
                smemB[(row_B + v) * B_STRIDE + col_B / VEC][col_B % VEC] = stageB[i][v];
            }
        }
        else
        {
            uint row_B = load_idx / VECTORS_PER_TILE_ROW_N;
            uint col_B = (load_idx % VECTORS_PER_TILE_ROW_N) * VEC;
            smemB[row_B * B_STRIDE + col_B / VEC] = stageB[i];
        }
    }
}

public void matmulTile<
    TSA : ITorchVulkan,
    TSB : ITorchVulkan,
    T : __BuiltinArithmeticType & ITorchVulkan,
    let VEC : int,
    let TILE_M : int,
    A : IMatmulLoader<T>,
    B : IMatmulLoader<T>,
    E : IMatmulEpilogue<T>,
    S : IMatmulStore<T>>(
    uint3 li,
    uint3 wg,
    uint batch,
    __ref T smemA[TILE_M * (TILE_K + 1)],
    __ref vector<T, VEC> smemB[TILE_K * (TILE_N / VEC + 1)],
    A a,
    B b,
    E epilogue,
    S out,
    uint M,
    uint N,
    uint K)
{
    // The per-thread register tile is the tile divided by the workgroup shape,
    // not by TILE_K: TILE_K is the shared-memory depth and the two are free to
    // differ (TILE_K no longer has to equal the thread-tile edge). The divisor is
    // the literal WG_Y_LIT rather than the specialization constant WG_y
    // because the accumulator loops below are [ForceUnroll] and slangc cannot
    // bound a loop on a specialization constant.
    const int THREAD_SIZE_M = TILE_M / WG_Y_LIT;
    const int THREAD_SIZE_N = TILE_N / WG_X_LIT;
    const int VECTORS_PER_TILE_ROW_N = TILE_N / VEC;
    const int B_STRIDE = TILE_N / VEC + 1;
    const int VECTORS_PER_THREAD_ROW_M = THREAD_SIZE_N / VEC;

    vector<T, VEC> accum[THREAD_SIZE_M * (THREAD_SIZE_N / VEC)];
    [ForceUnroll] for (int acc = 0; acc < THREAD_SIZE_M * (THREAD_SIZE_N / VEC); ++acc) accum[acc] = vector<T, VEC>(T(0));

    uint thread_idx = li.y * WG_x + li.x;
    uint threads = WG_x * WG_y;
    uint thread_row_start = li.y * THREAD_SIZE_M;
    uint thread_col_start = li.x * THREAD_SIZE_N;

    // staging registers for one k block of A and B
    vector<T, VEC> stageA[(TILE_M * TILE_K + VEC * STAGE_THREADS - 1) / (VEC * STAGE_THREADS)];
    vector<T, VEC> stageB[(TILE_K * TILE_N + VEC * STAGE_THREADS - 1) / (VEC * STAGE_THREADS)];

    // prologue: the first k block's loads are in flight while the loop publishes
    // them, so the loop body can stage the next block before computing this one
    stageMatmulTile<TSA, TSB, T, VEC, TILE_M, A, B>(
        thread_idx, threads, wg.y, wg.x, 0, batch, a, b, M, N, K, stageA, stageB);

    for (uint k_block = 0; k_block < K; k_block += TILE_K)
    {
        // publish the block staged by the previous iteration (or the prologue)
        publishMatmulTile<T, VEC, TILE_M>(thread_idx, threads, smemA, smemB, stageA, stageB);
        GroupMemoryBarrierWithGroupSync();

        // issue the next block's global loads before the arithmetic: their DRAM
        // latency overlaps this tile's multiply-accumulate instead of stalling it
        stageMatmulTile<TSA, TSB, T, VEC, TILE_M, A, B>(
            thread_idx, threads, wg.y, wg.x, k_block + TILE_K, batch, a, b, M, N, K, stageA, stageB);

        // compute the matmul for this tile
        for (int k = 0; k < TILE_K; k++)
        {
            vector<T, VEC> b_frag[THREAD_SIZE_N / VEC];

            [unroll] for (int j = 0; j < THREAD_SIZE_N / VEC; ++j)
            {
                uint base_vec_col = (thread_col_start / VEC) + j;
                b_frag[j] = smemB[k * B_STRIDE + base_vec_col];
            }

            [unroll] for (int i = 0; i < THREAD_SIZE_M; ++i)
            {
                T a_val = smemA[(thread_row_start + i) * (TILE_K + 1) + k];

                [unroll] for (int j = 0; j < THREAD_SIZE_N / VEC; ++j)
                {
                    accum[i * VECTORS_PER_THREAD_ROW_M + j] += b_frag[j] * a_val;
                }
            }
        }

        GroupMemoryBarrierWithGroupSync();
    }

    uint global_row_start = wg.y * TILE_M + thread_row_start;
    uint global_col_start = wg.x * TILE_N + thread_col_start;

    // write the results back to global memory
    [unroll] for (int i = 0; i < THREAD_SIZE_M; ++i)
    {
        uint g_row = global_row_start + i;

        [unroll] for (int j_vec = 0; j_vec < VECTORS_PER_THREAD_ROW_M; ++j_vec)
        {
            uint g_col_base = global_col_start + (j_vec * VEC);
            vector<T, VEC> result_vec = accum[i * VECTORS_PER_THREAD_ROW_M + j_vec];

            if (IS_ALIGNED == 1)
            {
                if (g_row < M && g_col_base < N)
                {
                    [unroll] for (int v = 0; v < VEC; ++v)
                    {
                        uint g_col = g_col_base + v;
                        out.store(batch, g_row, g_col, epilogue.apply(batch, g_row, g_col, result_vec[v]));
                    }
                }
            }
            else
            {
                [unroll] for (int v = 0; v < VEC; ++v)
                {
                    uint g_col = g_col_base + v;
                    if (g_row < M && g_col < N)
                    {
                        out.store(batch, g_row, g_col, epilogue.apply(batch, g_row, g_col, result_vec[v]));
                    }
                }
            }
        }
    }
}


[shader("compute")]
[numthreads(WG_x, WG_y, 1)]
void matmul_simd_main<T : ITorchVulkan, W : ITorchVulkan, let VEC : int, let TILE_M : int>(
    uint3 li : SV_GroupThreadID,
    uint3 wg : SV_GroupID,
    uniform MatmulPushConstants<T.Accum> pcs)
{
    typealias Acc = T.Accum;
    typealias Epilogue = LinearEpilogue<Acc, Activation<Acc>, AccumMatrix<T>, AccumMatrix<T>>;

    static groupshared Acc smemA[TILE_M * (TILE_K + 1)];
    static groupshared vector<Acc, VEC> smemB[TILE_K * (TILE_N / VEC + 1)];

    AccumMatrix<T> a = AccumMatrix<T>(pcs.tensor_a, pcs.strides_A);
    // the B operand keeps its own buffer dtype: the plain variants pass W == T,
    // the mixed GEMM a 16-bit-storage weight beside fp32 activations
    WeightMatrix<T, W> b = WeightMatrix<T, W>(pcs.tensor_b, pcs.strides_B);
    AccumMatrix<T> bias = AccumMatrix<T>(pcs.tensor_bias, pcs.strides_bias);
    AccumMatrix<T> out = AccumMatrix<T>(pcs.tensor_out, pcs.strides_C);
    AccumMatrix<T> pre = AccumMatrix<T>(pcs.tensor_pre, pcs.strides_C);
    Epilogue epilogue = Epilogue(pcs.alpha, pcs.beta, bias, pre);

    matmulTile<T, W, Acc, VEC, TILE_M, AccumMatrix<T>, WeightMatrix<T, W>, Epilogue, AccumMatrix<T>>(
        li, wg, wg.z, smemA, smemB, a, b, epilogue, out, pcs.M, pcs.N, pcs.K);
}
