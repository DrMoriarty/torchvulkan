module matmul_gemv;

// Dedicated GEMV kernel (matmul with M == 1). The general GEMM kernels stage
// tiles through shared memory, which costs two barriers per tile and
// per-element loads - for a single output row the weights dominate, so the
// fastest pattern is a straight streaming dot product.
//
// Four weight layouts, selected by the LAYOUT specialization constant:
//
//   0  arbitrary strides: one thread per output column, scalar loads. Reads a
//      column with the row stride, so it is only used when neither contiguous
//      layout applies.
//   1  k-contiguous weight (stride(row) == 1, the nn.Linear weight.t() case):
//      one subgroup per output column. Lane i reads VW consecutive k-elements
//      through a 16-byte vector load (the column is indexed as a vector, so a
//      subgroup instruction streams lanes*VW contiguous elements and stays one
//      wide load) and the reduction goes through WaveActiveSum. The k loop is
//      unrolled by two with independent accumulators, which keeps both
//      iterations' loads in flight: two wide loads outstanding per lane is
//      what fills the memory pipe when only a handful of waves cover the
//      columns.
//   2  n-contiguous weight (stride(col) == 1, the torch.mm M == 1 case):
//      one thread per output column, so a wave instruction reads `lanes`
//      consecutive floats of a row. The workgroup's waves split K and the
//      partials are combined through shared memory.
//   4  k-contiguous weight with K split across the workgroup's waves (the
//      one-subgroup-per-column grid starves the machine on small-N shapes:
//      at N = 1024 every SIMD holds only ~7 waves and the column dot runs at
//      half the streaming rate the same bytes reach at N = 4096; the split
//      multiplies the wave count by WG/lanes)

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
    // 1 = the 2-byte operands go through the packed 16-byte loads (the host
    // guarantees 16-byte row alignment); 0 = the vector<T, 4> wide loads
    public uint packed;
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

// one element of the OTHER dtype's buffer, in this kernel's accumulate type:
// the mixed GEMV reads a weight whose Accum resolves to the same concrete
// type as the activation's, but the generic body must convert explicitly
public A wideScalar<T : ITorchVulkan, A : ITorchVulkan>(T* p, uint64_t index)
{
    return castValue<T.Accum, A>(p[index].toAccum());
}

[shader("compute")]
[numthreads(WG, 1, 1)]
void matmul_gemv_main<T : ITorchVulkan, W : ITorchVulkan, let WV : int>(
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
    W* b_ = (W*)pcs.tensor_b + uint64_t(b) * pcs.strides_B.batch;
    T* out = (T*)pcs.tensor_out + uint64_t(b) * pcs.strides_C.batch;
    T* bias = (T*)pcs.tensor_bias + uint64_t(b) * pcs.strides_bias.batch;
    // activation and weight column indexed in vector units: iteration i puts
    // lane's VW elements at element i*lanes*VW + lane*VW = vector (i*lanes + lane)

    if (LAYOUT == 1)
    {
        uint lanes = WaveGetLaneCount();
        uint wave = ti / lanes;
        uint lane = ti % lanes;
        uint waves = WG / lanes; // output subgroups per workgroup

        uint step = lanes * VW; // k-elements per subgroup iteration
        uint iters = pcs.K / step;

        // iteration i puts lane's VW elements at vector index i*lanes + lane.
        // The unrolled-by-two body issues both iterations' weight and
        // activation loads before either accumulator chain consumes them, so
        // the wave holds four wide loads in flight instead of two.
        uint n = wg.x * waves + wave;
        if (n >= pcs.N) return;

        uint64_t row = uint64_t(n) * pcs.strides_B.col;

        Acc acc0 = Acc(0);
        Acc acc1 = Acc(0);
        if (pcs.packed == 1)
        {
            // packed 16-byte loads: one 8-element group per lane per
            // iteration, dequantized as whole-vector even/odd ops (see
            // accumGroup8). The accumulator is a vector too - slangc does not
            // unroll, so per-element accumulation would become a runtime loop
            // over scratch memory. The horizontal reduce happens once, after
            // the loop.
            uint step = lanes * 8;
            uint iters = pcs.K / step;
            uint pairs = iters / 2;
            vector<Acc, 4> acc0a, acc0b, acc1a, acc1b;
            acc0a = vector<Acc, 4>(Acc(0), Acc(0), Acc(0), Acc(0));
            acc0b = acc0a;
            acc1a = acc0a;
            acc1b = acc0a;
            for (uint p = 0; p < pairs; ++p)
            {
                uint64_t g = uint64_t(2 * p * lanes + lane);
                Group8<Acc> w0 = castGroup8<W, Acc>(W.accumGroup8(b_ + row, g));
                Group8<Acc> x0 = castGroup8<T, Acc>(T.accumGroup8(a, g));
                Group8<Acc> w1 = castGroup8<W, Acc>(W.accumGroup8(b_ + row, g + lanes));
                Group8<Acc> x1 = castGroup8<T, Acc>(T.accumGroup8(a, g + lanes));
                acc0a += w0.lo * x0.lo;
                acc0b += w0.hi * x0.hi;
                acc1a += w1.lo * x1.lo;
                acc1b += w1.hi * x1.hi;
            }
            acc0 = (acc0a[0] + acc0a[1] + acc0a[2] + acc0a[3])
                 + (acc0b[0] + acc0b[1] + acc0b[2] + acc0b[3]);
            acc1 = (acc1a[0] + acc1a[1] + acc1a[2] + acc1a[3])
                 + (acc1b[0] + acc1b[1] + acc1b[2] + acc1b[3]);
            if (iters & 1)
            {
                uint64_t g = uint64_t(2 * pairs * lanes + lane);
                Group8<Acc> w0 = castGroup8<W, Acc>(W.accumGroup8(b_ + row, g));
                Group8<Acc> x0 = castGroup8<T, Acc>(T.accumGroup8(a, g));
                acc1 += (w0.lo[0] * x0.lo[0] + w0.hi[0] * x0.hi[0])
                      + (w0.lo[1] * x0.lo[1] + w0.hi[1] * x0.hi[1])
                      + (w0.lo[2] * x0.lo[2] + w0.hi[2] * x0.hi[2])
                      + (w0.lo[3] * x0.lo[3] + w0.hi[3] * x0.hi[3]);
            }
            for (uint k = iters * step + lane; k < pcs.K; k += lanes)
                acc1 += wideScalar<W, Acc>(b_ + row, k) * a[k].toAccum();
        }
        else
        {
        uint pairs = iters / 2;
        for (uint p = 0; p < pairs; ++p)
        {
            uint v = 2 * p * lanes + lane;
            vector<Acc, VW> w0 = wideLoad<W, Acc, VW>(b_ + row, v);
            vector<Acc, VW> x0 = wideLoad<T, Acc, VW>(a, v);
            vector<Acc, VW> w1 = wideLoad<W, Acc, VW>(b_ + row, v + lanes);
            vector<Acc, VW> x1 = wideLoad<T, Acc, VW>(a, v + lanes);
            [unroll]
            for (int j = 0; j < VW; ++j)
            {
                acc0 += w0[j] * x0[j];
                acc1 += w1[j] * x1[j];
            }
        }
        if (iters & 1)
        {
            uint v = (2 * pairs) * lanes + lane;
            vector<Acc, VW> w0 = wideLoad<W, Acc, VW>(b_ + row, v);
            vector<Acc, VW> x0 = wideLoad<T, Acc, VW>(a, v);
            [unroll]
            for (int j = 0; j < VW; ++j) acc1 += w0[j] * x0[j];
        }
        for (uint k = iters * step + lane; k < pcs.K; k += lanes)
            acc1 += wideScalar<W, Acc>(b_ + row, k) * a[k].toAccum();
        }

        acc0 = WaveActiveSum(acc0 + acc1);
        if (lane == 0)
        {
            Acc value = gemv_epilogue<T>(acc0, pcs.alpha, pcs.beta, bias, n, pcs.strides_bias.col);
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
                acc += wideScalar<W, Acc>(b_, uint64_t(k) * row + col) * a[k * pcs.strides_A.col].toAccum();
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
    else if (LAYOUT == 4)
    {
        // k-contiguous weight with K split across the workgroup's waves. For
        // small N the one-subgroup-per-column grid starves the machine: at
        // N = 1024 every SIMD holds only ~7 waves and the column dot runs at
        // half the streaming rate the same bytes reach at N = 4096. Splitting
        // K multiplies the wave count by WG/lanes (K = 1024, 4 waves -> one
        // 256-element chunk per wave), and the per-column partials fold
        // through shared memory.
        uint lanes = WaveGetLaneCount();
        uint wave = ti / lanes;
        uint lane = ti % lanes;
        uint waves = WG / lanes;

        uint n = wg.x; // one output column per workgroup
        if (n >= pcs.N) return;

        uint64_t row = uint64_t(n) * pcs.strides_B.col;
        uint step = lanes * VW;

        Acc acc = Acc(0);
        if (pcs.packed == 1)
        {
            // packed 16-byte loads: one 8-element group per lane per wave
            // step, whole-vector even/odd dequant (see accumGroup8), vector
            // accumulator, one horizontal reduce after the loop
            uint full_groups = (pcs.K / 8) * 8; // elements covered by group loads
            vector<Acc, 4> acca, accb;
            acca = vector<Acc, 4>(Acc(0), Acc(0), Acc(0), Acc(0));
            accb = acca;
            for (uint g = wave * lanes + lane; g < full_groups / 8; g += waves * lanes)
            {
                Group8<Acc> w0 = castGroup8<W, Acc>(W.accumGroup8(b_ + row, g));
                Group8<Acc> x0 = castGroup8<T, Acc>(T.accumGroup8(a, g));
                acca += w0.lo * x0.lo;
                accb += w0.hi * x0.hi;
            }
            acc += (acca[0] + acca[1] + acca[2] + acca[3])
                 + (accb[0] + accb[1] + accb[2] + accb[3]);
            if (wave == 0)
            {
                // K % 8 elements are not group-loadable: one scalar per lane
                for (uint k = full_groups + lane; k < pcs.K; k += lanes)
                    acc += wideScalar<W, Acc>(b_ + row, k) * a[k].toAccum();
            }
        }
        else
        {
        uint full_vec = (pcs.K / VW) * VW; // elements covered by wide loads
        // wave w walks chunks w*step, (w+waves)*step, ...: lane's chunk sits at
        // vector index (wave*lanes + lane), the wave stride is waves*lanes
        for (uint v = wave * lanes + lane; v < full_vec / VW; v += waves * lanes)
        {
            vector<Acc, VW> w0 = wideLoad<W, Acc, VW>(b_ + row, v);
            vector<Acc, VW> x0 = wideLoad<T, Acc, VW>(a, v);
            [unroll]
            for (int j = 0; j < VW; ++j) acc += w0[j] * x0[j];
        }
        if (wave == 0)
        {
            // K % VW elements are not wide-loadable: one scalar per lane
            for (uint k = full_vec + lane; k < pcs.K; k += lanes)
                acc += wideScalar<W, Acc>(b_ + row, k) * a[k].toAccum();
        }
        }

        static groupshared Acc partial[MAX_WAVES];
        partial[wave] = WaveActiveSum(acc);
        GroupMemoryBarrierWithGroupSync();

        if (wave == 0 && lane == 0)
        {
            Acc total = partial[0];
            for (uint w = 1; w < waves; ++w) total += partial[w];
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
            Acc w = wideScalar<W, Acc>(b_, uint64_t(k) * pcs.strides_B.row + uint64_t(n) * pcs.strides_B.col);
            Acc x = a[k * pcs.strides_A.col].toAccum();
            acc += w * x;
        }

        Acc value = gemv_epilogue<T>(acc, pcs.alpha, pcs.beta, bias, n, pcs.strides_bias.col);
        out[n * pcs.strides_C.col] = T.fromAccum(value);
    }
}
