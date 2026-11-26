module sdpa_common;

// Push-constant layouts shared by the SDPA kernels (sdpa.slang: training
// forward/backward, sdpa_flash.slang: single-pass inference forward). They live
// in their own module so both kernel modules read the same declaration — the
// host's PushConstantBuilder pushes field by field in this exact order, so a
// divergence between the two would silently shift every offset.

__exported import core.dtype;

// Layout note: all 64-bit fields come first, then the 32-bit ones. The host
// PushConstantBuilder memcpy's field by field with no alignment padding, so a
// uint64_t that follows an odd number of 32-bit fields would land 4 bytes off
// the offset the shader's (8-byte aligned) struct layout uses. Keep the
// pointers first and the host push order in sync with this declaration.
public struct SdpaFwdPushConstants
{
    public uint64_t tensor_q;     // (B, Hq, L, hd) contiguous
    public uint64_t tensor_k;     // (B, Hkv, S, hd) contiguous
    public uint64_t tensor_v;     // (B, Hkv, S, hd) contiguous
    public uint64_t tensor_out;   // (B, Hq, L, hd)
    public uint64_t tensor_probs; // (B, Hkv, qpg, L, S)
    public uint64_t tensor_mask;  // additive fp32 mask, read via the strides
                                  // below; 0 when has_mask == 0
    public uint64_t tensor_partial; // (kv_splits, rows, hd) fp32
    public uint64_t tensor_ml;      // (kv_splits, rows, 2) fp32 — (m, den)
    public uint rows;             // B * Hq * L
    public uint hq;
    public uint hkv;
    public uint qpg;              // Hq / Hkv (1 when there is no GQA)
    public uint l_dim;            // L (<= SMEM_L_CAP)
    public uint s_dim;            // S (<= SMEM_L_CAP)
    public uint hd;               // (<= HD_CAP)
    public uint rows_x;           // row-groups per y slice (grid y-split)
    public uint tph;              // tiles per head: ceil(L / R)
    public float scale;           // effective multiplier on q.k^T
    public uint mask_stride0;     // elements, per L index (0 for broadcast)
    public uint mask_stride1;     // elements, per S index (0 for broadcast)
    public uint has_mask;
    public uint causal;           // 1 = top-left aligned tril j <= i
    // ---- split-KV (decode / короткие L) и «без probs» (inference) ----
    // kv_splits > 1: каждый WG считает только свой диапазон ключей
    // [split*kv_chunk, min(+kv_chunk, S)) и пишет частичный выход + (m, den)
    // в tensor_partial / tensor_ml; sdpa_combine_main их сводит. Это
    // единственный способ занять 36 CU на decode, где тайлов всего B*Hq.
    // has_probs = 0: P не материализуется (inference; см. #c90e2557).
    public uint kv_splits;
    public uint kv_chunk;
    public uint has_probs;
}
