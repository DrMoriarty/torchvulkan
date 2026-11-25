module rms_norm;

// Fused RMSNorm: out[r, :] = x[r, :] * rsqrt(mean(x[r,:]^2) + eps) * w[:].
//
// Replaces the 9-kernel aten composition (cast fp32, mul, 2-stage mean, add,
// rsqrt, mul, cast back, weight mul) with one kernel: statistics and the
// weighted scale accumulate in fp32, one subgroup per row. Requires WG to be a
// multiple of the subgroup size and x contiguous (rows major, last dim =
// hidden).

__exported import core.dtype;

[[vk::constant_id(0)]] public const uint WG = 0;
[[vk::constant_id(1)]] public const uint ROW_W = 0; // 1: w is (rows, hidden), per-row weights

public struct RmsNormPushConstants
{
    public uint64_t tensor_x;
    public uint64_t tensor_w;
    public uint64_t tensor_out;
    public uint rows;
    public uint hidden;
    public float eps;
}

[shader("compute")]
[numthreads(WG, 1, 1)]
void rms_norm_main<T : ITorchVulkan>(
    uint ti : SV_GroupIndex,
    uint3 wg : SV_GroupID,
    uniform RmsNormPushConstants pcs)
{
    uint lanes = WaveGetLaneCount();
    uint wave = ti / lanes;
    uint lane = ti % lanes;
    uint waves = WG / lanes; // rows per workgroup

    uint r = wg.x * waves + wave;
    if (r >= pcs.rows) return;

    T* x = (T*)pcs.tensor_x + uint64_t(r) * pcs.hidden;
    T* w = (T*)pcs.tensor_w;
    T* out = (T*)pcs.tensor_out + uint64_t(r) * pcs.hidden;

    // 4 independent accumulator chains: the row is short (hidden/4/lanes loads
    // per chain), so the serial dependency of a single accumulator leaves the
    // memory pipeline empty and the sum costs more than the dispatch itself.
    // Four chains keep four loads in flight per lane, which is what turns the
    // decode RMSNorm from ~20 us into ~6 us on the reference driver.
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    uint j = lane;
    for (; j + 3 * lanes < pcs.hidden; j += 4 * lanes)
    {
        float v0 = castValue<T, float>(x[j]);
        float v1 = castValue<T, float>(x[j + lanes]);
        float v2 = castValue<T, float>(x[j + 2 * lanes]);
        float v3 = castValue<T, float>(x[j + 3 * lanes]);
        a0 += v0 * v0;
        a1 += v1 * v1;
        a2 += v2 * v2;
        a3 += v3 * v3;
    }
    for (; j < pcs.hidden; j += lanes)
    {
        float v = castValue<T, float>(x[j]);
        a0 += v * v;
    }
    float acc = WaveActiveSum((a0 + a1) + (a2 + a3));

    float rrms = rsqrt(acc / float(pcs.hidden) + pcs.eps);
    uint w_row = (ROW_W != 0) ? r * pcs.hidden : 0;
    for (uint j2 = lane; j2 < pcs.hidden; j2 += lanes)
        out[j2] = castValue<float, T>(castValue<T, float>(x[j2]) * rrms * castValue<T, float>(w[w_row + j2]));
}

// Train-path fused RMSNorm forward, saving the per-row rrms (fp32) for the
// backward kernel (rms_norm_bwd.slang). Replicates the transformers
// decomposition (Lfm2RMSNorm) op-for-op at the rounding level so train-path
// equivalence holds against eager autograd:
//   x32 = f32(x);  r = rsqrt(mean(x32^2) + eps)        (fp32 statistics)
//   rrms[r] = r                                        (saved for backward)
//   out[r,j] = round_T( f32(round_T(x32[r,j]*r)) * w[j] )
// (the eager chain materialises round_T(x32*r) via .to(input_dtype), then
// multiplies by the weight in T). w: (hidden,).
public struct RmsNormTrainPushConstants
{
    public uint64_t tensor_x;
    public uint64_t tensor_w;
    public uint64_t tensor_rrms; // (rows,) float
    public uint64_t tensor_out;
    public uint rows;
    public uint hidden;
    public float eps;
}

[shader("compute")]
[numthreads(WG, 1, 1)]
void rms_norm_train_main<T : ITorchVulkan>(
    uint ti : SV_GroupIndex,
    uint3 wg : SV_GroupID,
    uniform RmsNormTrainPushConstants pcs)
{
    uint lanes = WaveGetLaneCount();
    uint wave = ti / lanes;
    uint lane = ti % lanes;
    uint waves = WG / lanes; // rows per workgroup

    uint r = wg.x * waves + wave;
    if (r >= pcs.rows) return;

    T* x = (T*)pcs.tensor_x + uint64_t(r) * pcs.hidden;
    T* w = (T*)pcs.tensor_w;
    float* rrms_out = (float*)pcs.tensor_rrms;
    T* out = (T*)pcs.tensor_out + uint64_t(r) * pcs.hidden;

    // same 4-chain sum as rms_norm_main (keeps the rounding pattern of the
    // eager decomposition, only the summation order changes)
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    uint j = lane;
    for (; j + 3 * lanes < pcs.hidden; j += 4 * lanes)
    {
        float v0 = castValue<T, float>(x[j]);
        float v1 = castValue<T, float>(x[j + lanes]);
        float v2 = castValue<T, float>(x[j + 2 * lanes]);
        float v3 = castValue<T, float>(x[j + 3 * lanes]);
        a0 += v0 * v0;
        a1 += v1 * v1;
        a2 += v2 * v2;
        a3 += v3 * v3;
    }
    for (; j < pcs.hidden; j += lanes)
    {
        float v = castValue<T, float>(x[j]);
        a0 += v * v;
    }
    float acc = WaveActiveSum((a0 + a1) + (a2 + a3));

    float rr = rsqrt(acc / float(pcs.hidden) + pcs.eps);
    if (lane == 0) rrms_out[r] = rr;
    for (uint j2 = lane; j2 < pcs.hidden; j2 += lanes)
    {
        float xn = castValue<T, float>(x[j2]) * rr;
        float xn16 = castValue<T, float>(castValue<float, T>(xn));
        out[j2] = castValue<float, T>(xn16 * castValue<T, float>(w[j2]));
    }
}

// Fused residual-add + RMSNorm with two outputs (decode hotpath): one kernel
// instead of aten add + rms_norm (two dispatches per decoder layer).
//   sum[r, :] = x1[r, :] + x2[r, :]                       (residual, fp16-rounded)
//   out[r, :] = fp16(sum)[r, :] * rsqrt(mean(sum^2)+eps) * w[:]
// Statistics in fp32; out normalizes the fp16-rounded sum so the result matches
// the split aten path (add writes fp16, rms reads it back) bit-close. w: (hidden,).
public struct RmsNormAddPushConstants
{
    public uint64_t tensor_x1;
    public uint64_t tensor_x2;
    public uint64_t tensor_w;
    public uint64_t tensor_sum;
    public uint64_t tensor_out;
    public uint rows;
    public uint hidden;
    public float eps;
}

[shader("compute")]
[numthreads(WG, 1, 1)]
void rms_norm_add_main<T : ITorchVulkan>(
    uint ti : SV_GroupIndex,
    uint3 wg : SV_GroupID,
    uniform RmsNormAddPushConstants pcs)
{
    uint lanes = WaveGetLaneCount();
    uint wave = ti / lanes;
    uint lane = ti % lanes;
    uint waves = WG / lanes; // rows per workgroup

    uint r = wg.x * waves + wave;
    if (r >= pcs.rows) return;

    T* x1 = (T*)pcs.tensor_x1 + uint64_t(r) * pcs.hidden;
    T* x2 = (T*)pcs.tensor_x2 + uint64_t(r) * pcs.hidden;
    T* w = (T*)pcs.tensor_w;
    T* sum = (T*)pcs.tensor_sum + uint64_t(r) * pcs.hidden;
    T* out = (T*)pcs.tensor_out + uint64_t(r) * pcs.hidden;

    // 4 chains again: the sum pass is the latency-bound part of the decode norm
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    uint j = lane;
    for (; j + 3 * lanes < pcs.hidden; j += 4 * lanes)
    {
        float s0 = castValue<T, float>(x1[j]) + castValue<T, float>(x2[j]);
        float s1 = castValue<T, float>(x1[j + lanes]) + castValue<T, float>(x2[j + lanes]);
        float s2 = castValue<T, float>(x1[j + 2 * lanes]) + castValue<T, float>(x2[j + 2 * lanes]);
        float s3 = castValue<T, float>(x1[j + 3 * lanes]) + castValue<T, float>(x2[j + 3 * lanes]);
        T t0 = castValue<float, T>(s0), t1 = castValue<float, T>(s1);
        T t2 = castValue<float, T>(s2), t3 = castValue<float, T>(s3);
        sum[j] = t0;
        sum[j + lanes] = t1;
        sum[j + 2 * lanes] = t2;
        sum[j + 3 * lanes] = t3;
        a0 += castValue<T, float>(t0) * castValue<T, float>(t0);
        a1 += castValue<T, float>(t1) * castValue<T, float>(t1);
        a2 += castValue<T, float>(t2) * castValue<T, float>(t2);
        a3 += castValue<T, float>(t3) * castValue<T, float>(t3);
    }
    for (; j < pcs.hidden; j += lanes)
    {
        float s = castValue<T, float>(x1[j]) + castValue<T, float>(x2[j]);
        T s16 = castValue<float, T>(s);
        sum[j] = s16;
        a0 += castValue<T, float>(s16) * castValue<T, float>(s16);
    }
    float acc = WaveActiveSum((a0 + a1) + (a2 + a3));

    float rrms = rsqrt(acc / float(pcs.hidden) + pcs.eps);
    for (uint j2 = lane; j2 < pcs.hidden; j2 += lanes)
    {
        // повторно из x1/x2 (регистры, без чтения собственной записи в global):
        // то же fp16-округление суммы, что в sum[j]
        float s = castValue<T, float>(x1[j2]) + castValue<T, float>(x2[j2]);
        out[j2] = castValue<float, T>(castValue<T, float>(castValue<float, T>(s)) * rrms * castValue<T, float>(w[j2]));
    }
}
