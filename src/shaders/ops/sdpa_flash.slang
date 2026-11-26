module sdpa_flash;

// Single-pass "flash" SDPA forward for the inference path: QK^T, softmax and
// P*V in one pass over the key range, with the raw scores of the split's key
// block kept in groupshared memory so K is read once and QK^T is not
// recomputed. Split-KV partial outputs are reduced by sdpa_combine_main in
// sdpa.slang. Probabilities are never materialised — the training path keeps
// sdpa_fwd_main in sdpa.slang, whose probs output the backward consumes.
//
// Lives in its own module so the 16 KB groupshared score buffer does not raise
// the LDS footprint (and so the occupancy) of the training kernels.

__exported import core.dtype;
import core.indexing;
import sdpa_common;

static const uint HD_CAP = 128;

// ---------------------------------------------------------------------------
// single-pass flash forward (inference path)
//
// sdpa_fwd_main above is two-pass: the normalised weights exp(s - m) are only
// known after the whole key range has been seen, so pass 2 re-reads K and
// recomputes QK^T. On the reference 4 GB Polaris the kernel is DRAM-bound and
// that second pass is a third of the global traffic — measured 25.8 ms at
// l = s = 512 (fp32, 16/8 GQA, head_dim 64) against a ~0.02 ms roofline, with
// the growth superlinear in S because the traffic is O(L*S*d) per row-tile.
//
// This variant keeps the raw scores of the split's key range in groupshared
// memory, so K is read ONCE and QK^T runs once: global traffic per tile drops
// from 3*S*hd to 2*S*hd (K once + V once) and the row-tiling amortises it over
// R q-rows, i.e. O(L*S*d/R) instead of O(L*S*d). The groupshared score buffer
// bounds the key range, so the host splits the range into <= SCAP-key chunks
// (SCAP = 512, a multiple of WG) and sdpa_combine_main reduces the partial
// outputs exactly as for the split-KV decode path.
//
// No probability materialisation: this is the inference path only (has_probs is
// ignored, tensor_probs is not read). The training path keeps sdpa_fwd_main,
// whose probs output the backward consumes.
// ---------------------------------------------------------------------------

// raw scores of the split's key range, R rows x SCAP keys. Slang only allows
// groupshared at module scope, so the buffer is sized by the maxima the host
// launches (R = 8, SCAP = 512 -> 16 KB of LDS per workgroup); a launch with
// larger generics would overrun it, so the constants must match the
// sdpa_flash entry in scripts/config.py.
groupshared float smem_scores[8 * 512];

// lane reduction scratch (max / den / weights), R строк тайла рядами:
// smem_red[r * WG + t]; R-цепочки сканов чередуются, чтобы латентность скана
// не росла с числом строк. 4 KB рядом с 16 KB скоров — 20 KB LDS на WG.
// (Own copy per module: a groupshared in an imported module is not visible from
// the importing module's entry points.)
groupshared float smem_red[8 * 128];

[shader("compute")]
[numthreads(128, 1, 1)]
void sdpa_flash_main<T : ITorchVulkan, let WG : int, let R : int, let SCAP : int>(
    uint ti : SV_GroupIndex,
    uint3 wg : SV_GroupID,
    uniform SdpaFwdPushConstants pcs)
{
    // R <= 8 and SCAP <= 512 are guaranteed by the host's constants
    uint tile = wg.y * pcs.rows_x + wg.x;
    uint head = tile / pcs.tph;
    uint i0 = (tile - head * pcs.tph) * R;
    if (i0 >= pcs.l_dim) return;
    uint split = wg.z;
    uint kv_lo = split * pcs.kv_chunk;
    uint kv_hi = min(kv_lo + pcs.kv_chunk, pcs.s_dim);
    if (kv_lo >= kv_hi) return;
    uint b_idx = head / pcs.hq;
    uint h = head - b_idx * pcs.hq;
    uint g = h / pcs.qpg;

    T* K = (T*)pcs.tensor_k + (b_idx * pcs.hkv + g) * pcs.s_dim * pcs.hd;
    T* V = (T*)pcs.tensor_v + (b_idx * pcs.hkv + g) * pcs.s_dim * pcs.hd;
    float* M = (float*)pcs.tensor_mask;

    bool vec = (sizeof(T) == 2) && (pcs.hd % 8 == 0);
    uint wcnt = vec ? pcs.hd / 8 : 0;
    uint4* k4 = (uint4*)pcs.tensor_k;
    uint kbase4 = (b_idx * pcs.hkv + g) * pcs.s_dim * wcnt;
    bool vec4 = (sizeof(T) == 4) && (pcs.hd % 4 == 0);
    uint wcnt4 = vec4 ? pcs.hd / 4 : 0;
    float4* kf4 = (float4*)pcs.tensor_k;
    uint kbasef4 = (b_idx * pcs.hkv + g) * pcs.s_dim * wcnt4;
    uint4* q4 = (uint4*)pcs.tensor_q;
    uint qbase4 = head * pcs.l_dim * wcnt + i0 * wcnt;
    float4* qf4 = (float4*)pcs.tensor_q;
    uint qbasef4 = head * pcs.l_dim * wcnt4 + i0 * wcnt4;

    float m_lane[R];
    float den_lane[R];
    // верхняя граница ключей, которые вообще могут дать вклад: при causal это
    // последняя АКТИВНАЯ строка тайла (i0 + число строк в тайле), а не i0 + R —
    // иначе decode (L == 1) читал бы R ключей там, где строка одна
    uint rows_here = min(R, pcs.l_dim - i0);
    uint jmax_hi = (pcs.causal != 0) ? min(i0 + rows_here, pcs.s_dim) : pcs.s_dim;
    jmax_hi = min(jmax_hi, kv_hi);
    [ForceUnroll]
    for (uint r = 0; r < R; r++)
    {
        m_lane[r] = -3.4e38;
        den_lane[r] = 0.0;
    }

    // ---- single pass: счёт потока (j = ti, ti+WG, ...) по всем R строкам,
    // онлайн-максимум/знаменатель в регистрах, СЫРОЙ скор — в groupshared.
    // Это и есть весь K-трафик: второй проход по K не нужен.
    float acc0[R], acc1[R], acc2[R], acc3[R];
    for (uint j = kv_lo + ti; j < jmax_hi; j += WG)
    {
        [ForceUnroll]
        for (uint r = 0; r < R; r++)
        {
            acc0[r] = 0.0; acc1[r] = 0.0; acc2[r] = 0.0; acc3[r] = 0.0;
        }
        if (vec)
        {
            uint kb = kbase4 + j * wcnt;
            for (uint c = 0; c < wcnt; c++)
            {
                uint4 wk = k4[kb + c];
                float4 kl = f16tof32(wk), kh = f16tof32(wk >> 16);
                [ForceUnroll]
                for (uint r = 0; r < R; r++)
                {
                    uint4 pq = q4[qbase4 + r * wcnt + c];
                    float4 ql = f16tof32(pq), qh = f16tof32(pq >> 16);
                    acc0[r] += ql.x * kl.x + qh.x * kh.x;
                    acc1[r] += ql.y * kl.y + qh.y * kh.y;
                    acc2[r] += ql.z * kl.z + qh.z * kh.z;
                    acc3[r] += ql.w * kl.w + qh.w * kh.w;
                }
            }
        }
        else if (vec4)
        {
            uint kb = kbasef4 + j * wcnt4;
            for (uint c = 0; c < wcnt4; c++)
            {
                float4 kl = kf4[kb + c];
                [ForceUnroll]
                for (uint r = 0; r < R; r++)
                {
                    float4 ql = qf4[qbasef4 + r * wcnt4 + c];
                    acc0[r] += ql.x * kl.x;
                    acc1[r] += ql.y * kl.y;
                    acc2[r] += ql.z * kl.z;
                    acc3[r] += ql.w * kl.w;
                }
            }
        }
        else
        {
            T* krow = K + j * pcs.hd;
            [ForceUnroll]
            for (uint r = 0; r < R; r++)
            {
                T* qrow = (T*)pcs.tensor_q
                    + (head * pcs.l_dim + i0 + r) * pcs.hd;
                for (uint d = 0; d < pcs.hd; d++)
                {
                    float kv = castValue<T, float>(krow[d]);
                    if (d % 4 == 0) acc0[r] += castValue<T, float>(qrow[d]) * kv;
                    if (d % 4 == 1) acc1[r] += castValue<T, float>(qrow[d]) * kv;
                    if (d % 4 == 2) acc2[r] += castValue<T, float>(qrow[d]) * kv;
                    if (d % 4 == 3) acc3[r] += castValue<T, float>(qrow[d]) * kv;
                }
            }
        }
        uint jj = j - kv_lo;
        [ForceUnroll]
        for (uint r = 0; r < R; r++)
        {
            uint im = i0 + r;
            float s = -3.4e38; // за каузальной границей / вне l_dim — не читается
            if (im < pcs.l_dim && j < pcs.s_dim && (pcs.causal == 0 || j <= im))
            {
                float mv = (pcs.has_mask != 0)
                    ? M[im * pcs.mask_stride0 + j * pcs.mask_stride1] : 0.0;
                s = ((acc0[r] + acc1[r]) + (acc2[r] + acc3[r])) * pcs.scale + mv;
                float m_new = max(m_lane[r], s);
                den_lane[r] = den_lane[r] * exp(m_lane[r] - m_new) + exp(s - m_new);
                m_lane[r] = m_new;
            }
            smem_scores[r * SCAP + jj] = s;
        }
    }

    // ---- групповая редукция (max, den) — как в двухпроходном ядре
    [ForceUnroll]
    for (uint r = 0; r < R; r++) smem_red[r * WG + ti] = m_lane[r];
    GroupMemoryBarrierWithGroupSync();
    float m_glob[R];
    [ForceUnroll]
    for (uint r = 0; r < R; r++) m_glob[r] = -3.4e38;
    for (uint t = 0; t < WG; t++)
    {
        [ForceUnroll]
        for (uint r = 0; r < R; r++) m_glob[r] = max(m_glob[r], smem_red[r * WG + t]);
    }
    GroupMemoryBarrierWithGroupSync();
    [ForceUnroll]
    for (uint r = 0; r < R; r++)
        smem_red[r * WG + ti] = den_lane[r] * exp(m_lane[r] - m_glob[r]);
    GroupMemoryBarrierWithGroupSync();
    float inv_den[R];
    [ForceUnroll]
    for (uint r = 0; r < R; r++) inv_den[r] = 0.0;
    for (uint t = 0; t < WG; t++)
    {
        [ForceUnroll]
        for (uint r = 0; r < R; r++) inv_den[r] += smem_red[r * WG + t];
    }
    [ForceUnroll]
    for (uint r = 0; r < R; r++) inv_den[r] = (inv_den[r] > 0.0) ? 1.0 / inv_den[r] : 0.0;
    GroupMemoryBarrierWithGroupSync();

    // ---- P*V из закэшированных скоров: exp(s - m_glob) вместо пересчёта QK^T.
    // V читается ОДИН раз на все R строк; веса чанка обмениваются через
    // smem_red, как в двухпроходном ядре.
    float acc0o[R], acc1o[R];
    [ForceUnroll]
    for (uint r = 0; r < R; r++)
    {
        acc0o[r] = 0.0;
        acc1o[r] = 0.0;
    }
    // ключи за jmax_hi дают вес 0 (за каузальной границей / вне s_dim), поэтому
    // их V не читается вовсе — цикл ограничен jmax_hi, а не kv_hi
    for (uint c0 = kv_lo; c0 < jmax_hi; c0 += WG)
    {
        uint j = c0 + ti;
        uint jj = j - kv_lo;
        float w[R];
        [ForceUnroll]
        for (uint r = 0; r < R; r++) w[r] = 0.0;
        if (j < jmax_hi)
        {
            [ForceUnroll]
            for (uint r = 0; r < R; r++)
            {
                // строка вне l_dim / за каузальной границей: скор -3.4e38,
                // exp(-inf) = 0 — тот же ноль, что и в двухпроходном ядре
                w[r] = exp(smem_scores[r * SCAP + jj] - m_glob[r]);
            }
        }
        [ForceUnroll]
        for (uint r = 0; r < R; r++) smem_red[r * WG + ti] = w[r];
        GroupMemoryBarrierWithGroupSync();

        if (ti < pcs.hd)
        {
            // j0 / jm — абсолютные границы каузальности (первая и последняя
            // активная строка тайла); вычитание c0 насыщается нулём, иначе чанк
            // целиком за границей читал бы весь свой V-диапазон вхолостую
            uint j0 = (pcs.causal != 0) ? min(i0 + 1, pcs.s_dim) : pcs.s_dim;
            uint i_last = i0 + rows_here - 1;
            uint jm = (pcs.causal != 0) ? min(i_last + 1, pcs.s_dim) : pcs.s_dim;
            uint jstop_0 = (j0 > c0) ? j0 - c0 : 0;
            uint jstop_max = (jm > c0) ? jm - c0 : 0;
            uint chunk = min(kv_hi - c0, (uint)WG);
            uint main_stop = min(jstop_0, chunk);
            uint main4 = main_stop & ~3u;
            uint jx = 0;
            for (; jx < main4; jx += 4)
            {
                float v0 = castValue<T, float>(V[(c0 + jx) * pcs.hd + ti]);
                float v1 = castValue<T, float>(V[(c0 + jx + 1) * pcs.hd + ti]);
                float v2 = castValue<T, float>(V[(c0 + jx + 2) * pcs.hd + ti]);
                float v3 = castValue<T, float>(V[(c0 + jx + 3) * pcs.hd + ti]);
                [ForceUnroll]
                for (uint r = 0; r < R; r++)
                {
                    acc0o[r] += smem_red[r * WG + jx] * v0
                        + smem_red[r * WG + jx + 2] * v2;
                    acc1o[r] += smem_red[r * WG + jx + 1] * v1
                        + smem_red[r * WG + jx + 3] * v3;
                }
            }
            for (; jx + 1 < main_stop; jx += 2)
            {
                float v0 = castValue<T, float>(V[(c0 + jx) * pcs.hd + ti]);
                float v1 = castValue<T, float>(V[(c0 + jx + 1) * pcs.hd + ti]);
                [ForceUnroll]
                for (uint r = 0; r < R; r++)
                {
                    acc0o[r] += smem_red[r * WG + jx] * v0;
                    acc1o[r] += smem_red[r * WG + jx + 1] * v1;
                }
            }
            if (main_stop & 1)
            {
                uint jx1 = main_stop - 1;
                float v0 = castValue<T, float>(V[(c0 + jx1) * pcs.hd + ti]);
                [ForceUnroll]
                for (uint r = 0; r < R; r++) acc0o[r] += smem_red[r * WG + jx1] * v0;
            }
            for (uint jx2 = main_stop; jx2 < min(jstop_max, chunk); jx2++)
            {
                float v0 = castValue<T, float>(V[(c0 + jx2) * pcs.hd + ti]);
                [ForceUnroll]
                for (uint r = 0; r < R; r++)
                {
                    uint jstop = (i0 + r < pcs.l_dim)
                        ? (((pcs.causal != 0) ? min(i0 + r + 1, pcs.s_dim) : pcs.s_dim) - c0) : 0;
                    if (jx2 < jstop) acc0o[r] += smem_red[r * WG + jx2] * v0;
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (ti < pcs.hd)
    {
        [ForceUnroll]
        for (uint r = 0; r < R; r++)
        {
            if (i0 + r < pcs.l_dim)
            {
                uint row = head * pcs.l_dim + i0 + r;
                float v = (acc0o[r] + acc1o[r]) * inv_den[r];
                if (pcs.kv_splits > 1)
                {
                    ((float*)pcs.tensor_partial)[(split * pcs.rows + row) * pcs.hd + ti] = v;
                    if (ti == 0)
                    {
                        float* ml = (float*)pcs.tensor_ml + (split * pcs.rows + row) * 2;
                        ml[0] = m_glob[r];
                        ml[1] = (inv_den[r] > 0.0) ? 1.0 / inv_den[r] : 0.0;
                    }
                }
                else
                {
                    T* out_row = (T*)pcs.tensor_out + row * pcs.hd;
                    out_row[ti] = castValue<float, T>(v);
                }
            }
        }
    }
}

