module matmul_gemv;

// Dedicated GEMV kernel (matmul with M == 1). The general GEMM kernels stage
// tiles through shared memory, which costs two barriers per tile and
// per-element loads - for a single output row the weights dominate, so the
// fastest pattern is a straight streaming dot product.
//
// Three weight layouts, selected by the LAYOUT specialization constant:
//
//   0  arbitrary strides: one thread per output column, scalar loads. Reads a
//      column with the row stride, so it is only used when neither contiguous
//      layout applies.
//   1  k-contiguous weight (stride(row) == 1, the nn.Linear weight.t() case):
//      one subgroup per output column. Lane i reads VW consecutive k-elements
//      from one wide load, so a subgroup instruction streams lanes*VW
//      contiguous elements and the reduction goes through WaveActiveSum.
//   2  n-contiguous weight (stride(col) == 1, the torch.mm M == 1 case):
//      one thread per output column, so a wave instruction reads `lanes`
//      consecutive floats of a row. The workgroup's waves split K and the
//      partials are combined through shared memory.

__exported import core.dtype;
__exported import ops.unary_ops;

[[vk::constant_id(0)]] public const uint WG = 0;
[[vk::constant_id(1)]] public const uint LAYOUT = 1;
[[vk::constant_id(2)]] public const uint HAS_BIAS = 0;
[[vk::constant_id(3)]] public const uint ACTIVATION = 0;

// upper bound on the workgroup's wave count and wave width: the host picks WG
// so that WG / WaveGetLaneCount() <= MAX_WAVES and only routes to LAYOUT 2 when
// the device's subgroup size is <= MAX_LANES. Sizes the LAYOUT 2 reduce buffer.
public static const uint MAX_WAVES = 16;
public static const uint MAX_LANES = 64;

// same layout as MatmulPushConstants in ops/matmul_simd.slang (the host builds
// one push-constant block for both kernels)
public struct TensorStrides
{
    public uint batch;
    public uint row;
    public uint col;
    public uint padding;
}

public struct GemvPushConstants<T>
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

// epilogue shared by every layout
T.Accum gemv_epilogue<T : ITorchVulkan>(T.Accum acc, T.Accum alpha, T.Accum beta, T* bias, uint n, uint bias_stride)
{
    typealias Acc = T.Accum;
    Acc value = acc * alpha;
    if (HAS_BIAS == 1) value = value + bias[n * bias_stride].toAccum() * beta;
    switch (ACTIVATION)
    {
    case 1: value = ReluOp<Acc>.eval(value); break;
    case 2: value = GeluOp<Acc>.eval(value); break;
    default: break;
    }
    return value;
}

[shader("compute")]
[numthreads(WG, 1, 1)]
void matmul_gemv_main<T : ITorchVulkan, let WV : int>(
    uint ti : SV_GroupIndex,
    uint3 wg : SV_GroupID,
    uniform GemvPushConstants<T.Accum> pcs)
{
    typealias Acc = T.Accum;
    // elements per wide load: the host declares WV = 16 / sizeof(T) capped at 8,
    // but Slang caps generic vectors at 4 elements, so the widest load that stays
    // within 16 bytes is 4 elements (fp32: 4x4, fp64: 2x8, fp16/bf16: 4x2)
    const uint VW = WV > 4 ? 4 : WV;

    // the batch rides the grid's z dimension
    uint b = wg.z;
    T* a = (T*)pcs.tensor_a + uint64_t(b) * pcs.strides_A.batch;
    T* b_ = (T*)pcs.tensor_b + uint64_t(b) * pcs.strides_B.batch;
    T* out = (T*)pcs.tensor_out + uint64_t(b) * pcs.strides_C.batch;
    T* bias = (T*)pcs.tensor_bias + uint64_t(b) * pcs.strides_bias.batch;

    if (LAYOUT == 1)
    {
        uint lanes = WaveGetLaneCount();
        uint wave = ti / lanes;
        uint lane = ti % lanes;
        uint waves = WG / lanes; // output columns per workgroup

        uint n = wg.x * waves + wave;
        if (n >= pcs.N) return;

        uint64_t row = uint64_t(n) * pcs.strides_B.col;
        uint step = lanes * VW; // k-elements per subgroup iteration
        uint full = (pcs.K / step) * step;
        Acc acc = Acc(0);
        for (uint k0 = 0; k0 < full; k0 += step)
        {
            uint k = k0 + lane * VW;
            vector<T, VW> w = *((vector<T, VW>*)(b_ + row + k));
            vector<T, VW> x = *((vector<T, VW>*)(a + k));
            [unroll]
            for (int j = 0; j < VW; ++j) acc += w[j].toAccum() * x[j].toAccum();
        }
        // K not a multiple of the subgroup step: scalar tail
        for (uint k = full + lane; k < pcs.K; k += lanes)
            acc += b_[row + k].toAccum() * a[k].toAccum();
        acc = WaveActiveSum(acc);

        if (lane == 0)
        {
            Acc value = gemv_epilogue<T>(acc, pcs.alpha, pcs.beta, bias, n, pcs.strides_bias.col);
            out[n * pcs.strides_C.col] = T.fromAccum(value);
        }
    }
    else if (LAYOUT == 2)
    {
        uint lanes = WaveGetLaneCount();
        uint wave = ti / lanes;
        uint lane = ti % lanes;
        uint waves = WG / lanes; // k-slices, all covering the same `lanes` columns

        uint n = wg.x * lanes + lane;
        bool active = n < pcs.N;

        Acc acc = Acc(0);
        if (active)
        {
            uint64_t col = uint64_t(n) * pcs.strides_B.col;
            uint64_t row = pcs.strides_B.row;
            // lanes read consecutive columns of one row, so the wave instruction
            // is coalesced; each wave walks a different set of rows
            for (uint k = wave; k < pcs.K; k += waves)
                acc += b_[uint64_t(k) * row + col].toAccum() * a[k * pcs.strides_A.col].toAccum();
        }

        static groupshared Acc partial[MAX_WAVES * MAX_LANES];
        partial[wave * lanes + lane] = acc;
        GroupMemoryBarrierWithGroupSync();

        if (wave == 0 && active)
        {
            Acc total = partial[lane];
            for (uint w = 1; w < waves; ++w) total += partial[w * lanes + lane];
            Acc value = gemv_epilogue<T>(total, pcs.alpha, pcs.beta, bias, n, pcs.strides_bias.col);
            out[n * pcs.strides_C.col] = T.fromAccum(value);
        }
    }
    else
    {
        // arbitrary strides: one thread per output column, scalar loads
        uint n = wg.x * WG + ti;
        if (n >= pcs.N) return;

        Acc acc = Acc(0);
        for (uint k = 0; k < pcs.K; ++k)
        {
            Acc w = b_[k * pcs.strides_B.row + n * pcs.strides_B.col].toAccum();
            Acc x = a[k * pcs.strides_A.col].toAccum();
            acc += w * x;
        }

        Acc value = gemv_epilogue<T>(acc, pcs.alpha, pcs.beta, bias, n, pcs.strides_bias.col);
        out[n * pcs.strides_C.col] = T.fromAccum(value);
    }
}
