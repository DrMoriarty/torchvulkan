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

public void matmulTile<
    TS : ITorchVulkan,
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
    __ref vector<T, VEC> smemB[TILE_K * (TILE_N / VEC)],
    A a,
    B b,
    E epilogue,
    S out,
    uint M,
    uint N,
    uint K)
{
    const int THREAD_SIZE_M = TILE_M / TILE_K;
    const int THREAD_SIZE_N = TILE_N / TILE_K;
    const int VECTORS_PER_TILE_ROW_N = TILE_N / VEC;
    const int VECTORS_PER_TILE_ROW_K = TILE_K / VEC;
    const int VECTORS_PER_THREAD_ROW_M = THREAD_SIZE_N / VEC;

    vector<T, VEC> accum[THREAD_SIZE_M * (THREAD_SIZE_N / VEC)];
    [ForceUnroll] for (int acc = 0; acc < THREAD_SIZE_M * (THREAD_SIZE_N / VEC); ++acc) accum[acc] = vector<T, VEC>(T(0));

    uint thread_idx = li.y * WG_x + li.x;
    uint threads = WG_x * WG_y;
    uint thread_row_start = li.y * THREAD_SIZE_M;
    uint thread_col_start = li.x * THREAD_SIZE_N;

    uint vectors_A = (TILE_M * TILE_K) / VEC;
    uint vectors_B = (TILE_K * TILE_N) / VEC;
    // rounded up: a 32-row tile leaves fewer A vectors than the workgroup has
    // threads, so the tail threads skip the load (guarded below)
    uint loads_per_thread_A = (vectors_A + threads - 1) / threads;
    uint loads_per_thread_B = vectors_B / threads;

    for (uint k_block = 0; k_block < K; k_block += TILE_K)
    {
        // loads a TILE_M x TILE_K block of A into shared memory
        [unroll] for (int i = 0; i < loads_per_thread_A; ++i)
        {
            uint load_idx = thread_idx + (i * threads);
            if (load_idx >= vectors_A) continue;
            uint row_A = load_idx / VECTORS_PER_TILE_ROW_K;
            uint col_A = (load_idx % VECTORS_PER_TILE_ROW_K) * VEC;

            uint global_row = wg.y * TILE_M + row_A;
            uint global_col = k_block + col_A;

            if (IS_ALIGNED == 1 && WIDE_LOAD == 1)
            {
                // one wide load: the aligned path guarantees A's column stride is 1
                // and the host verified the row base is 16-byte aligned with a
                // VEC-multiple row stride, so a VEC group is a single 16-byte
                // transaction instead of VEC scalar gathers
                vector<T, VEC> loaded_vec = vector<T, VEC>(T(0));
                if (global_row < M && global_col < K)
                {
                    loaded_vec = *((vector<T, VEC>*)a.addressOf(batch, global_row, global_col));
                }

                [unroll] for (int v = 0; v < VEC; ++v) smemA[row_A * (TILE_K + 1) + col_A + v] = loaded_vec[v];
            }
            else
            {
                // element-wise: the general path (any row stride, no alignment
                // promise), and the only one the conv kernels' gathered readers use
                [unroll] for (int v = 0; v < VEC; ++v)
                {
                    if (global_row < M && (global_col + v) < K)
                    {
                        smemA[row_A * (TILE_K + 1) + col_A + v] = a.load(batch, global_row, global_col + v);
                    }
                    else
                    {
                        smemA[row_A * (TILE_K + 1) + col_A + v] = T(0);
                    }
                }
            }
        }

        // loads a TILE_K x TILE_N block of B into shared memory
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
            [unroll] for (int i = 0; i < loads_per_thread_B; ++i)
            {
                uint load_idx = thread_idx + (i * threads);
                uint row_B = (load_idx % VECTORS_PER_TILE_ROW_K) * VEC;
                uint col_B = load_idx / VECTORS_PER_TILE_ROW_K;

                uint global_row = k_block + row_B;
                uint global_col = wg.x * TILE_N + col_B;

                if (global_row < K && global_col < N)
                {
                    vector<TS, VEC> loaded_vec = *((vector<TS, VEC>*)b.addressOf(batch, global_row, global_col));
                    [unroll] for (int v = 0; v < VEC; ++v)
                    {
                        smemB[(row_B + v) * VECTORS_PER_TILE_ROW_N + col_B / VEC][col_B % VEC] =
                            castValue<TS.Accum, T>(loaded_vec[v].toAccum());
                    }
                }
                else
                {
                    [unroll] for (int v = 0; v < VEC; ++v)
                    {
                        smemB[(row_B + v) * VECTORS_PER_TILE_ROW_N + col_B / VEC][col_B % VEC] = T.ext_zero();
                    }
                }
            }
        }
        else
        {
        [unroll] for (int i = 0; i < loads_per_thread_B; ++i)
        {
            uint load_idx = thread_idx + (i * threads);
            uint row_B = load_idx / VECTORS_PER_TILE_ROW_N;
            uint col_B = (load_idx % VECTORS_PER_TILE_ROW_N) * VEC;

            uint global_row = k_block + row_B;
            uint global_col = wg.x * TILE_N + col_B;

            vector<T, VEC> loaded_vec = vector<T, VEC>(T(0));

            if (IS_ALIGNED == 1 && WIDE_LOAD == 1)
            {
                if (global_row < K && global_col < N)
                {
                    // row-major B: one wide load per thread instead of VEC gathers
                    loaded_vec = *((vector<T, VEC>*)b.addressOf(batch, global_row, global_col));
                }
            }
            else
            {
                [unroll] for (int v = 0; v < VEC; ++v)
                {
                    if (global_row < K && (global_col + v) < N)
                    {
                        loaded_vec[v] = b.load(batch, global_row, global_col + v);
                    }
                }
            }

            uint vec_col = col_B / VEC;
            smemB[row_B * VECTORS_PER_TILE_ROW_N + vec_col] = loaded_vec;
        }
        }

        GroupMemoryBarrierWithGroupSync();

        // compute the matmul for this tile
        for (int k = 0; k < TILE_K; k++)
        {
            vector<T, VEC> b_frag[THREAD_SIZE_N / VEC];

            [unroll] for (int j = 0; j < THREAD_SIZE_N / VEC; ++j)
            {
                uint base_vec_col = (thread_col_start / VEC) + j;
                b_frag[j] = smemB[k * VECTORS_PER_TILE_ROW_N + base_vec_col];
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
void matmul_simd_main<T : ITorchVulkan, let VEC : int, let TILE_M : int>(
    uint3 li : SV_GroupThreadID,
    uint3 wg : SV_GroupID,
    uniform MatmulPushConstants<T.Accum> pcs)
{
    typealias Acc = T.Accum;
    typealias Epilogue = LinearEpilogue<Acc, Activation<Acc>, AccumMatrix<T>, AccumMatrix<T>>;

    static groupshared Acc smemA[TILE_M * (TILE_K + 1)];
    static groupshared vector<Acc, VEC> smemB[TILE_K * (TILE_N / VEC)];

    AccumMatrix<T> a = AccumMatrix<T>(pcs.tensor_a, pcs.strides_A);
    AccumMatrix<T> b = AccumMatrix<T>(pcs.tensor_b, pcs.strides_B);
    AccumMatrix<T> bias = AccumMatrix<T>(pcs.tensor_bias, pcs.strides_bias);
    AccumMatrix<T> out = AccumMatrix<T>(pcs.tensor_out, pcs.strides_C);
    AccumMatrix<T> pre = AccumMatrix<T>(pcs.tensor_pre, pcs.strides_C);
    Epilogue epilogue = Epilogue(pcs.alpha, pcs.beta, bias, pre);

    matmulTile<T, Acc, VEC, TILE_M, AccumMatrix<T>, AccumMatrix<T>, Epilogue, AccumMatrix<T>>(
        li, wg, wg.z, smemA, smemB, a, b, epilogue, out, pcs.M, pcs.N, pcs.K);
}
