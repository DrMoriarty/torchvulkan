module dwconv_decode;

// Fused decode-path depthwise causal conv1d update of the LFM2 short-conv
// layers. The eager reference per decode step is transformers'
// causal_conv1d_update (modeling_lfm2.py) — the pure-PyTorch fallback used
// whenever the causal_conv1d package is absent:
//
//   new  = cat([conv_state, m], dim=-1)          [B, C, k+1]  (state keeps k)
//   conv_state.copy_(new[..., -k:])              in-place ring shift
//   out  = F.conv1d(new, w[:, None], bias, groups=C)[..., -1:]
//   y    = C_chunk * out
//
// with m = round_T(B_chunk * x_chunk) taken from the in_proj output
// [B, 1, 3C] (chunks [gate B | mix C | x]). Eight-ish aten dispatches over
// ~4 KB of data per layer collapse into one kernel that consumes the proj
// output in place and shifts the conv state in place:
//
//   out[b, c]     = round_T(bias[c] + sum_{j<k-1} w[c,j] * state[b,c,j+1]
//                                    + w[c,k-1] * m)
//   state[b, c, j] = state[b, c, j+1]  (j < k-1),  state[b, c, k-1] = m
//   y[b, 0, c]    = round_T(Cc * out)
//
// The window is exactly the last k entries of [state | m], matching
// F.conv1d(cat([state, m]), w, groups=C)[..., -1:]: the reference's conv
// produces two outputs from the k+1 columns and slices the last one, so the
// oldest state column is dead and only state[1..k-1] take part in the sum.
//
// One thread per (b, c) — the row is read into registers before the in-place
// shift, so there is no cross-thread hazard. Rounding follows the train-path
// kernel (integer RNE onto the fp16 grid, identity for fp32) so the fused
// decode output matches the eager chain bit-for-bit at fp32 and at
// fp16-rounding level. NB: variable names avoid MSL reserved words (`half`).

__exported import core.dtype;

// round-to-nearest-even of an fp32 value onto the fp16 grid, in pure integer
// arithmetic — cannot be folded by the compiler (see dwconv_train.slang /
// rope_train.slang for the full algorithm note; fp16 subnormals round onto the
// m*2^-24 grid).
float round16(float v)
{
    uint b = asuint(v);
    uint sgn = b & 0x80000000u;
    uint exp32 = (b >> 23) & 0xFFu;
    uint man = b & 0x7FFFFFu;
    if (exp32 == 0xFFu || (exp32 == 0u && man == 0u))
        return v;                       // NaN/Inf/±0
    int e = int(exp32) - 127;
    uint hb;
    if (e > 15)
    {
        hb = 0x7C00u;                   // overflow → fp16 Inf
    }
    else if (e >= -14)
    {
        uint r = man + 0x0FFFu + ((man >> 13) & 1u);
        uint e16 = uint(e + 15);
        if ((r & 0x800000u) != 0u) { r = 0u; e16 += 1u; } // carry into exponent
        hb = (e16 << 10) | (r >> 13);
    }
    else
    {
        int shift = -e - 1;             // right shift of the 24-bit significand
        if (shift > 24)
            hb = 0u;
        else
        {
            uint m = 0x800000u | man;
            uint keep = m >> shift;
            uint rem = m & ((1u << shift) - 1u);
            uint halfs = 1u << (shift - 1);
            if (rem > halfs || (rem == halfs && (keep & 1u) != 0u))
                keep += 1u;
            hb = keep;                  // 1024 == 0x400 — уже биты мин. нормали fp16
        }
    }
    uint e16 = hb >> 10;
    uint m16 = hb & 0x3FFu;
    if (e16 == 0u)
        return (sgn != 0u ? -1.0 : 1.0) * float(m16) * asfloat((127u - 24u) << 23);
    return asfloat(sgn | ((e16 + 112u) << 23) | (m16 << 13));
}

// round_T: fp16 through the integer RNE, fp32 identity
float roundT<T : ITorchVulkan>(float v)
{
    if (sizeof(T) == 2)
        return round16(v);
    return v;
}

public struct DwConvDecodePushConstants
{
    public uint64_t tensor_proj;  // (B, 1, 3C) T contiguous: [gate B | mix C | x]
    public uint64_t tensor_state; // (B, C, k) T — in/out conv ring
    public uint64_t tensor_w;     // (C, k) T
    public uint64_t tensor_bias;  // (C,) T or 0
    public uint64_t tensor_out;   // (B, 1, C) T
    public uint numel;            // B * C
    public uint chan;             // C
    public uint kern;             // k, 1..4
}

// decode, one thread per (b, c):
//   m      = round_T(B * x)                        (proj chunks, in place)
//   acc    = bias + sum_j w[c,j] * state[b,c,j+1]   (j < k-1) + w[c,k-1] * m
//   out    = round_T(acc)
//   state  = [state[1..k-1], m]                     (in-place shift)
//   y      = round_T(Cc * out)
[shader("compute")]
[numthreads(WG, 1, 1)]
void dwconv_decode_main<T : ITorchVulkan, let WG : int>(
    uint3 gi : SV_DispatchThreadID,
    uniform DwConvDecodePushConstants pcs)
{
    if (gi.x >= pcs.numel) return;
    uint c = gi.x % pcs.chan;
    uint b = gi.x / pcs.chan;
    uint pc3 = pcs.chan * 3u;
    uint k = pcs.kern;

    T* proj = (T*)pcs.tensor_proj;
    T* w = (T*)pcs.tensor_w;
    T* state = (T*)pcs.tensor_state;
    T* out = (T*)pcs.tensor_out;
    uint64_t rowp = uint64_t(b) * pc3;              // (b, 0, 0) in proj
    uint64_t rowbase = uint64_t(b) * pcs.chan * k + uint64_t(c) * k; // (b, c, 0) in state

    // m = round_T(B * x) — the eager mul's store
    float m = roundT<T>(
        castValue<T, float>(proj[rowp + c])
        * castValue<T, float>(proj[rowp + 2u * pcs.chan + c]));

    // state row in registers, then the in-place shift (k <= 4)
    float s[4];
    for (uint j = 0; j < k; j++)
        s[j] = castValue<T, float>(state[rowbase + uint64_t(j)]);

    float acc = pcs.tensor_bias != 0u
        ? castValue<T, float>(((T*)pcs.tensor_bias)[c])
        : 0.0;
    for (uint j = 0; j + 1u < k; j++)
        acc += castValue<T, float>(w[uint64_t(c) * k + j]) * s[j + 1u];
    acc += castValue<T, float>(w[uint64_t(c) * k + (k - 1u)]) * m;

    float h16 = roundT<T>(acc);
    for (uint j = 0; j + 1u < k; j++)
        state[rowbase + uint64_t(j)] = castValue<float, T>(s[j + 1u]);
    state[rowbase + uint64_t(k - 1u)] = castValue<float, T>(m);

    float cc = castValue<T, float>(proj[rowp + pcs.chan + c]);
    out[uint64_t(b) * pcs.chan + c] = castValue<float, T>(roundT<T>(cc * h16));
}
