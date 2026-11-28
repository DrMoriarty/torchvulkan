"""Fused kernels with autograd pairs, and the patchers that install them.

The decode hotpath kernels (rms_norm_add, rms_rope, ...) have no backward; the
training path needs fwd+bwd pairs. This module wraps them in
torch.autograd.Function so a training script can patch RMSNorm-like modules
(Lfm2RMSNorm, nn.RMSNorm) without touching the rest of the model — and so the
*inference* path can share the same kernels through the grad-aware forwards
(``enable_inference_fusion`` is the one-call entry point for that).

Fused RMSNorm train: 3 dispatches per fwd+bwd instead of ~18 aten kernels
(~450 dispatches/iter in LFM2.5-230M B2 T128, see
experiments/lfm2_train_profile.md). The rounding pattern replicates the
transformers decomposition (Lfm2RMSNorm: x32 = x.to(f32);
r = rsqrt(mean(x32^2)+eps); out = w * round_T(x32*r)) so gradients match the
eager path at fp16-rounding level.

Every installed forward is grad-aware: with gradients in play it dispatches to
the autograd pair above, without them (``torch.no_grad()``, inference, frozen
parameters) to the plain single-dispatch kernel. Training equivalence is
therefore unchanged, and inference gets the same kernels without the autograd
wrapper or the saved-for-backward state.
"""
import torch

_rms_norm_op = torch.ops.torchvulkan.rms_norm
_rms_fwd_op = torch.ops.torchvulkan.rms_norm_train_fwd
_rms_bwd_op = torch.ops.torchvulkan.rms_norm_train_bwd
_ce_fwd_op = torch.ops.torchvulkan.ce_fwd
_ce_bwd_op = torch.ops.torchvulkan.ce_bwd
_rope_fwd_op = torch.ops.torchvulkan.rope_train_fwd
_rope_bwd_op = torch.ops.torchvulkan.rope_train_bwd
_dwconv_fwd_op = torch.ops.torchvulkan.dwconv_train_fwd
_dwconv_bwd_op = torch.ops.torchvulkan.dwconv_train_bwd
_dwconv_decode_op = torch.ops.torchvulkan.dwconv_decode
_rope_rotate_half_op = torch.ops.torchvulkan.rope_rotate_half
_linear_op = torch.ops.torchvulkan.linear

# The 16-bit float dtypes the fused kernels can take. fp16/bf16 run as raw
# 16-bit patterns with float32 compute on devices that expose
# VK_KHR_16bit_storage without the fp16/bf16 arithmetic, so the bf16 model
# weights decode on the GPU there too; the capability check is the backend's
# amp dtype list (native or storage — see _amp_supported_dtypes), made once
# at import (the fusion patchers are per-model anyway).
def _fused_dtypes():
    try:
        import torchvulkan as _tv
        dtypes = list(_tv.get_amp_supported_dtype())
    except Exception:  # pragma: no cover - bare torch import
        dtypes = [torch.float16]
    if torch.float32 not in dtypes:
        dtypes.append(torch.float32)
    return tuple(dtypes)


_FUSED_DTYPES = _fused_dtypes()


class _FusedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        out, rrms = _rms_fwd_op(x, weight, eps)
        ctx.save_for_backward(x, weight, rrms)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, weight, rrms = ctx.saved_tensors
        grad_x, grad_w = _rms_bwd_op(grad_out, x, weight, rrms)
        return grad_x, grad_w, None


def rms_norm_train(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Fused train-path RMSNorm: out = w * x * rsqrt(mean(x^2, dim=-1) + eps).

    x: (..., hidden) fp16/fp32 vulkan tensor; weight: (hidden,) same dtype.
    Forward is 1 dispatch, backward 2; statistics in fp32, rounding pattern
    replicates the eager transformers decomposition (Lfm2RMSNorm).
    """
    return _FusedRMSNorm.apply(x, weight, eps)


_RMS_NORM_CLASS_NAMES = ("Lfm2RMSNorm", "RMSNorm")


def _module_eps(module) -> float:
    for attr in ("variance_epsilon", "eps"):
        if hasattr(module, attr):
            return float(getattr(module, attr))
    return 1e-6


def rms_norm_forward(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """One fused RMSNorm dispatch, routed by the autograd need.

    With gradients in play this is ``_FusedRMSNorm`` (1 fwd + 2 bwd dispatches,
    train equivalence with the eager decomposition); without them — inference,
    ``torch.no_grad()``, or frozen parameters — it is the plain
    ``torch.ops.torchvulkan.rms_norm`` kernel, which needs no saved state and
    no autograd wrapper.
    """
    if torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad):
        return _FusedRMSNorm.apply(x, weight, eps)
    return _rms_norm_op(x, weight, eps)


_RMS_NORM_PATCH_ATTR = "_torchvulkan_fused_rms_orig"


def patch_rms_norm_modules(model: torch.nn.Module, eps: float = None) -> int:
    """Replace the forward of RMSNorm-like modules with the fused kernel.

    Patches every instance whose class is named Lfm2RMSNorm / RMSNorm (the
    transformers decoder norms and the attention q/k norms share the class).
    `eps` overrides the module's own; by default it is taken from the module
    (variance_epsilon / eps). The installed forward is grad-aware: training
    goes through the autograd pair, inference through the single-dispatch
    kernel (see ``rms_norm_forward``). Returns the number of patched modules.
    Idempotent.
    """
    patched = 0
    for module in model.modules():
        if type(module).__name__ not in _RMS_NORM_CLASS_NAMES or not hasattr(module, "weight"):
            continue
        if hasattr(module, _RMS_NORM_PATCH_ATTR):
            continue
        e = eps if eps is not None else _module_eps(module)

        def make_forward(mod, e):
            def forward(hidden_states):
                return rms_norm_forward(hidden_states, mod.weight, e)
            return forward

        setattr(module, _RMS_NORM_PATCH_ATTR, module.__dict__.get("forward"))
        module.forward = make_forward(module, e)
        patched += 1
    return patched


def unpatch_rms_norm_modules(model: torch.nn.Module) -> int:
    """Remove instance-level forward overrides installed by patch_rms_norm_modules."""
    removed = 0
    for module in model.modules():
        if _RMS_NORM_PATCH_ATTR not in module.__dict__:
            continue
        orig = module.__dict__[_RMS_NORM_PATCH_ATTR]
        if orig is None:
            # the module had no instance-level forward before patching
            del module.__dict__["forward"]
        else:
            module.forward = orig
        del module.__dict__[_RMS_NORM_PATCH_ATTR]
        removed += 1
    return removed


class _FusedCrossEntropy(torch.autograd.Function):
    """Fused chunked-memory cross-entropy over the lm_head projection.

    forward:  logits = h @ weight.T      (single fp16 [N, V] buffer, the only
                                          [N, V] materialization — no fp32 copy)
              loss_r = -((x32[t] - max) - log(sum(exp)))  (fused kernel, per row;
                                          the sum replays reduce_tree's order, so
                                          the loss is bit-identical to aten CE)
    backward: grad_logits = (softmax - onehot) * g_row   (fused kernel, in place
                                          over the saved logits buffer)
              grad_h   = grad_logits @ weight
              grad_W   = grad_logits.T @ h          (with tied embeddings this
                                          is the embedding gradient)
    5 dispatches per fwd+bwd instead of ~15 aten ops; peak CE memory is one
    [N, V] activation-dtype buffer (~256 MB fp16 at N=2048, V=65536) instead of
    ~1.5 GB of fp32 logits + intermediates.
    """

    @staticmethod
    def forward(ctx, h, weight, target, ignore_index, reduction):
        h2d = h.reshape(-1, h.shape[-1])
        tgt = target.reshape(-1)
        loss_rows, logits, mx, log_s = _ce_fwd_op(h2d, weight, tgt, ignore_index)
        ctx.save_for_backward(h2d, weight, mx, log_s, tgt)
        ctx.logits = logits  # consumed in place by the backward kernel
        ctx.h_shape = h.shape
        ctx.ignore_index = ignore_index
        ctx.reduction = reduction
        if reduction == "none":
            return loss_rows.view(target.shape)
        if reduction == "sum":
            return loss_rows.sum()
        # 'mean': aten divides the sum by the number of non-ignored targets
        valid = (tgt != ignore_index).sum()
        return loss_rows.sum() / valid

    @staticmethod
    def backward(ctx, grad_out):
        h2d, weight, mx, log_s, tgt = ctx.saved_tensors
        n = tgt.numel()
        if ctx.reduction == "none":
            grad_rows = grad_out.reshape(-1).float()
        else:
            g = grad_out
            if ctx.reduction == "mean":
                valid = (tgt != ctx.ignore_index).sum()
                g = g / valid
            # materialize the uniform per-row scales as one fp32 vector
            grad_rows = g.float().expand(n).contiguous()
        grad_h2d, grad_w = _ce_bwd_op(
            grad_rows, ctx.logits, mx, log_s, tgt, h2d, weight, ctx.ignore_index)
        return grad_h2d.reshape(ctx.h_shape), grad_w, None, None, None


def fused_cross_entropy(h: torch.Tensor, weight: torch.Tensor, target: torch.Tensor,
                        ignore_index: int = -100, reduction: str = "mean") -> torch.Tensor:
    """Fused train-path cross-entropy over the lm_head projection.

    h: (..., H) fp16/fp32 vulkan hidden states; weight: (V, H) lm_head /
    tied-embedding matrix (logits = h @ weight.T); target: (...,) int64 labels
    aligned with the leading dims of h (values >= V or == ignore_index are
    ignored — only ignore_index semantics of aten cross_entropy, no class
    weights / label smoothing). reduction: 'mean' | 'sum' | 'none'.

    Replaces `cross_entropy(h @ weight.T, target)` without materializing fp32
    logits: peak CE memory is one [N, V] buffer in the dtype of h.
    """
    return _FusedCrossEntropy.apply(h, weight, target, ignore_index, reduction)


class _FusedRotaryPosEmb(torch.autograd.Function):
    """Fused train-path rotate-half RoPE over q and k (2 dispatches per
    fwd+bwd instead of the ~14-17-kernel eager chain of apply_rotary_pos_emb).

    rotate-half is a signed permutation P (skew-symmetric, P^T = -P), so the
    composite is linear: y = x*cos + P(x)*sin, grad_x = g*cos - P(g)*sin — the
    backward kernel is the forward one with the sin term's sign flipped. Only
    the (small) cos/sin tables are saved for backward; grad wrt cos/sin is not
    produced (they come from the no-grad rotary-embedding buffers upstream).
    """

    @staticmethod
    def forward(ctx, q, k, cos, sin):
        q_embed, k_embed = _rope_fwd_op(q, k, cos, sin)
        ctx.save_for_backward(cos, sin)
        return q_embed, k_embed

    @staticmethod
    def backward(ctx, grad_q, grad_k):
        cos, sin = ctx.saved_tensors
        dq, dk = _rope_bwd_op(grad_q, grad_k, cos, sin)
        return dq, dk, None, None


def rope_train(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """Fused train-path rotate-half RoPE: (q_embed, k_embed) = rope(q, k, cos, sin).

    q: (B, n_q, T, hd), k: (B, n_kv, T, hd) fp16/fp32 vulkan tensors (GQA
    supported — head counts may differ); cos/sin: (B, T, hd) rows of the
    precomputed full-size tables, same dtype. Rounding pattern replicates the
    eager apply_rotary_pos_emb chain (two rounded muls, one rounded add), so
    forward and gradients match eager autograd at fp16-rounding level.
    """
    return _FusedRotaryPosEmb.apply(q, k, cos, sin)


def rope_forward(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """One fused rotate-half RoPE dispatch over q and k, routed by the autograd need.

    With gradients in play this is ``_FusedRotaryPosEmb`` (fwd + bwd kernels);
    without them — inference — it is the plain ``rope_train_fwd`` kernel, which
    computes the same values without saving anything for a backward.
    """
    if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad):
        return _FusedRotaryPosEmb.apply(q, k, cos, sin)
    return _rope_fwd_op(q, k, cos, sin)


_ROTARY_MODULE_NAMES = ("transformers.models.lfm2.modeling_lfm2",)
_PATCH_ATTR = "_torchvulkan_fused_rope_orig"


def patch_apply_rotary_pos_emb(module_names=_ROTARY_MODULE_NAMES) -> int:
    """Route apply_rotary_pos_emb of the given transformers model modules
    through the fused RoPE kernel when the inputs fit (vulkan 4D fp16/fp32
    q/k with (B, T, hd) tables of the same dtype); everything else — CPU
    tensors, exotic dtypes, another unsqueeze axis — falls back to the
    original function. The installed function is grad-aware: training goes
    through the autograd pair, inference through the single-dispatch kernel
    (see ``rope_forward``).

    Returns the number of patched modules. Idempotent.
    """
    import importlib

    patched = 0
    for name in module_names:
        mod = importlib.import_module(name)
        fn = getattr(mod, "apply_rotary_pos_emb", None)
        if fn is None or hasattr(fn, _PATCH_ATTR):
            continue

        def make_patched(orig):
            def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
                if (unsqueeze_dim == 1 and q.dim() == 4 and k.dim() == 4 and cos.dim() == 3
                        and q.device.type == "vulkan" and q.dtype == k.dtype == cos.dtype == sin.dtype
                        and q.dtype in _FUSED_DTYPES):
                    return rope_forward(q, k, cos, sin)
                return orig(q, k, cos, sin, unsqueeze_dim)

            setattr(apply_rotary_pos_emb, _PATCH_ATTR, orig)
            return apply_rotary_pos_emb

        mod.apply_rotary_pos_emb = make_patched(fn)
        patched += 1
    return patched


def unpatch_apply_rotary_pos_emb(module_names=_ROTARY_MODULE_NAMES) -> int:
    """Restore the original apply_rotary_pos_emb (inverse of the patcher)."""
    import importlib

    restored = 0
    for name in module_names:
        mod = importlib.import_module(name)
        fn = getattr(mod, "apply_rotary_pos_emb", None)
        if fn is not None and hasattr(fn, _PATCH_ATTR):
            mod.apply_rotary_pos_emb = getattr(fn, _PATCH_ATTR)
            restored += 1
    return restored


class _FusedCausalConv(torch.autograd.Function):
    """Fused train-path depthwise causal conv1d of the LFM2 short-conv layer
    body (1 dispatch fwd + 3 bwd instead of the ~6-10-dispatch eager chain per
    phase, no transposed copies of [B, C, T]).

    forward:  proj = in_proj(h)               [B, T, 3C] contiguous, chunks
                                              [gate B | mix C | x]
              out = C * act(depthwise_causal_conv(B * x, w, bias))
              (conv output rounded and cached for the backward)
    backward: grad of the three proj chunks (one kernel), grad_w/grad_bias via
              fp32 per-batch partials + one aten sum.

    grad wrt w/bias follows the same math as autograd through the eager chain
    (F.conv1d(padding=k-1, groups=C) sliced to T); see dwconv_train.slang for
    the replicated fp16 roundings.
    """

    @staticmethod
    def forward(ctx, proj, w, bias, act):
        out, cache = _dwconv_fwd_op(proj, w, bias, act)
        ctx.save_for_backward(proj, w, cache)
        ctx.act = act
        ctx.has_bias = bias is not None
        return out

    @staticmethod
    def backward(ctx, grad_out):
        proj, w, cache = ctx.saved_tensors
        gp, gw, gb = _dwconv_bwd_op(grad_out, proj, w, cache, ctx.act, ctx.has_bias)
        return gp, gw, gb if ctx.has_bias else None, None


def causal_conv_gate_train(proj: torch.Tensor, w: torch.Tensor, bias: torch.Tensor = None,
                           activation: str = None) -> torch.Tensor:
    """Fused train-path short-conv body: out = C * act(dw_causal_conv(B * x)).

    proj: (B, T, 3C) contiguous fp16/fp32 vulkan tensor — the in_proj output
    with chunks [gate B | mix C | x] along the last dim; w: (C, k) contiguous
    (nn.Conv1d(groups=C).weight.squeeze(1)); bias: (C,)?; activation: None or
    'silu' (LFM2 trains with none). The conv output is cached for backward.
    """
    act = 1 if activation == "silu" else 0
    if activation is not None and act == 0:
        raise ValueError(f"unsupported activation {activation!r} for the fused causal conv")
    return _FusedCausalConv.apply(proj, w, bias, act)


_SHORTCONV_CLASS_NAMES = ("Lfm2ShortConv",)
_SHORTCONV_PATCH_ATTR = "_torchvulkan_fused_conv_orig"


def causal_conv_gate_forward(proj: torch.Tensor, w: torch.Tensor, bias: torch.Tensor,
                             act: int = 0) -> torch.Tensor:
    """One fused short-conv body dispatch, routed by the autograd need.

    With gradients in play this is ``_FusedCausalConv`` (fwd + bwd kernels, the
    pre-activation conv output saved for the backward); without them —
    inference — it is the plain ``dwconv_train_fwd`` kernel, whose returned
    conv cache is dropped.
    """
    if torch.is_grad_enabled() and (proj.requires_grad or w.requires_grad
                                    or (bias is not None and bias.requires_grad)):
        return _FusedCausalConv.apply(proj, w, bias, act)
    return _dwconv_fwd_op(proj, w, bias, act)[0]


def patch_lfm2_shortconv(model: torch.nn.Module) -> int:
    """Replace the forward of Lfm2ShortConv modules with the fused kernels.

    Two fused paths, both vulkan fp16/fp32 with no padding mask:

    * single-token cached decode (``cache`` has a conv state, ``seq_len == 1``,
      no past recording) — ``dwconv_decode``: one dispatch consumes the in_proj
      output in place, sums the conv window over the last k entries of the
      conv-state ring, shifts the ring in place and writes the C-mixed output.
      This replaces the transformers ``causal_conv1d_update`` fallback chain
      (cat + copy_ + conv1d + slice + two muls per layer).
    * prefill with no PREVIOUS conv state (``cache`` is None or a fresh cache —
      the training-prefill case; the fresh DynamicCache the model creates per
      forward is fine) — ``dwconv_train_fwd``: the last-k conv-state tail is
      updated from the proj chunks without the [B, C, T] transpose.

    Everything else — cache continuation with left context, recorded past
    (rollback), a padding mask, non-vulkan or non-fp16/fp32 inputs — falls back
    to the original forward. Returns the number of patched modules. Idempotent.
    """
    patched = 0
    for module in model.modules():
        if type(module).__name__ not in _SHORTCONV_CLASS_NAMES or not hasattr(module, "conv"):
            continue
        if hasattr(module, _SHORTCONV_PATCH_ATTR):
            continue
        orig = module.forward

        def make_forward(mod, orig):
            # the depthwise weight as a (C, k) view — captured once, so the hot
            # path does not spend an aten squeeze per call; optimizers mutate the
            # parameter in place, so the view stays valid
            w = mod.conv.weight.squeeze(1)
            bias = mod.conv.bias

            def forward(hidden_states, cache=None, attention_mask=None, past_key_values=None, **kwargs):
                # `cache` is the current transformers kwarg; `past_key_values`
                # is the deprecated one the original forward still accepts
                cache = cache if cache is not None else past_key_values
                if not (hidden_states.dim() == 3
                        and hidden_states.device.type == "vulkan"
                        and hidden_states.dtype in _FUSED_DTYPES
                        and attention_mask is None):
                    return orig(hidden_states, cache, attention_mask, **kwargs)
                conv_state = None
                if cache is not None:
                    conv_state = cache.get_conv_state(mod.layer_idx, state_idx=0)
                dtypes = {hidden_states.dtype, w.dtype}
                if bias is not None:
                    dtypes.add(bias.dtype)
                if conv_state is not None:
                    dtypes.add(conv_state.dtype)
                if len(dtypes) != 1:
                    return orig(hidden_states, cache, attention_mask, **kwargs)
                seq_len = hidden_states.shape[1]
                if (conv_state is not None and seq_len == 1
                        and not cache.is_recording_past(mod.layer_idx)):
                    # single-token decode: the kernel shifts the conv ring in place
                    proj = mod.in_proj(hidden_states)
                    return mod.out_proj(_dwconv_decode_op(proj, conv_state, w, bias))
                if conv_state is None and (cache is None or not cache.is_recording_past(mod.layer_idx)):
                    proj = mod.in_proj(hidden_states)
                    out = causal_conv_gate_forward(proj, w, bias, 0)
                    if cache is not None:
                        # conv-state bookkeeping of the original forward: the
                        # state keeps the last k columns of m = B*x — computed
                        # here from the proj chunks as a small [B, C, k] copy
                        ksz = mod.conv_kernel_size
                        c = proj.shape[-1] // 3
                        m_tail = (proj[:, -ksz:, :c] * proj[:, -ksz:, 2 * c:]).transpose(1, 2)
                        if hidden_states.shape[1] < ksz:
                            m_tail = torch.nn.functional.pad(m_tail, (ksz - hidden_states.shape[1], 0))
                        cache.update_conv_state(m_tail, mod.layer_idx, conv_kernel_size=ksz)
                    return mod.out_proj(out)
                return orig(hidden_states, cache, attention_mask, **kwargs)

            return forward

        module.forward = make_forward(module, orig)
        setattr(module, _SHORTCONV_PATCH_ATTR, orig)
        patched += 1
    return patched


def unpatch_lfm2_shortconv(model: torch.nn.Module) -> int:
    """Restore the original Lfm2ShortConv.forward (inverse of the patcher)."""
    restored = 0
    for module in model.modules():
        orig = getattr(module, _SHORTCONV_PATCH_ATTR, None)
        if orig is not None:
            module.forward = orig
            delattr(module, _SHORTCONV_PATCH_ATTR)
            restored += 1
    return restored


# ---------------------------------------------------------------------------
# Fused decode attention (the sdpa/eager attention interface)
# ---------------------------------------------------------------------------

_attn_decode_op = torch.ops.torchvulkan.attn_decode
_ATTN_PATCH_ATTR = "_torchvulkan_fused_attn_orig"
_ATTN_INTERFACE_KEYS = ("sdpa", "eager")
_ATTN_DECODE_MAX_CACHE = 4096   # attn_decode's groupshared score cap
_ATTN_DECODE_MAX_HEAD = 128     # attn_decode's per-thread head-dim cap


def attn_decode_forward(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                        scaling: float) -> torch.Tensor:
    """One fused decode-attention dispatch: softmax(q k^T) v for a single token.

    query: (B, n_q, 1, hd) — the already-roped, already-normalised q of the
    current token; key/value: (B, n_kv, L, hd) — the full cached k/v including
    the current token. GQA is handled by the kernel (``n_q % n_kv == 0``), so
    the k/v heads are never expanded. Returns (B, 1, n_q, hd), the same layout
    the transformers attention interfaces return.

    ``scaling`` is folded into q before the dispatch (the kernel's softmax is
    unscaled), so the query is scaled once instead of the [n_q, L] score matrix.
    """
    n_q = query.shape[1]
    n_kv = key.shape[1]
    hd = query.shape[-1]
    q = (query.reshape(n_kv, n_q // n_kv, hd) * scaling).contiguous()
    out = _attn_decode_op(q, key.contiguous(), value.contiguous(), key.shape[2] - 1,
                          None, None, None, None, None, None)
    return out.reshape(1, 1, n_q, hd)


def _attn_decode_ok(module, query, key, value, attention_mask, dropout, position_bias, kwargs) -> bool:
    """Whether the fused decode kernel can serve this attention call."""
    if module.training or dropout or attention_mask is not None or position_bias is not None:
        return False
    if kwargs.get("softcap") is not None or kwargs.get("output_attentions"):
        return False
    if query.dim() != 4 or key.dim() != 4 or value.dim() != 4:
        return False
    if query.shape[0] != 1 or query.shape[2] != 1:
        return False
    if query.device.type != "vulkan":
        return False
    if query.dtype not in _FUSED_DTYPES:
        return False
    if query.dtype != key.dtype or query.dtype != value.dtype:
        return False
    n_q = query.shape[1]
    n_kv = key.shape[1]
    if n_kv < 1 or n_q % n_kv != 0 or value.shape[1] != n_kv:
        return False
    hd = query.shape[-1]
    if hd != key.shape[-1] or hd != value.shape[-1] or hd > _ATTN_DECODE_MAX_HEAD:
        return False
    if key.shape[2] != value.shape[2] or key.shape[2] > _ATTN_DECODE_MAX_CACHE:
        return False
    return True


def patch_attention_decode(interface_keys=_ATTN_INTERFACE_KEYS) -> int:
    """Route the transformers attention interfaces through the fused decode kernel.

    The installed interface wrapper takes the single-token cached path
    (``seq_len == 1``, no mask, no position bias, no dropout, eval mode, vulkan
    fp16/fp32) through ``torch.ops.torchvulkan.attn_decode`` — one dispatch for
    the whole ``softmax(q k^T) v`` — and calls the original interface for
    everything else (prefill, padded batches, training, other dtypes/devices).
    The decode path replaces the eager/SDPA composition of bmm + amax + sub +
    exp + sum + bmm (+ the GQA ``repeat_interleave`` expansion of k/v) with a
    single kernel.

    Like the RoPE patch this is module-level: the wrapper lives in the
    transformers attention registry, so it is shared by every model using that
    interface. Returns the number of patched interfaces. Idempotent.
    """
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    except Exception:  # pragma: no cover - transformers without the registry
        return 0

    patched = 0
    for key in interface_keys:
        try:
            orig = ALL_ATTENTION_FUNCTIONS[key]
        except Exception:
            continue
        if orig is None or hasattr(orig, _ATTN_PATCH_ATTR):
            continue

        def make_patched(orig):
            def attention_forward(module, query, key, value, attention_mask=None,
                                  dropout=0.0, scaling=None, position_bias=None, **kwargs):
                if _attn_decode_ok(module, query, key, value, attention_mask, dropout,
                                   position_bias, kwargs):
                    scale = 1.0 if scaling is None else float(scaling)
                    return attn_decode_forward(query, key, value, scale), None
                return orig(module, query, key, value, attention_mask,
                            dropout=dropout, scaling=scaling,
                            position_bias=position_bias, **kwargs)

            setattr(attention_forward, _ATTN_PATCH_ATTR, orig)
            return attention_forward

        ALL_ATTENTION_FUNCTIONS[key] = make_patched(orig)
        patched += 1
    return patched


def unpatch_attention_decode(interface_keys=_ATTN_INTERFACE_KEYS) -> int:
    """Restore the original attention interfaces (inverse of the patcher)."""
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    except Exception:  # pragma: no cover
        return 0

    restored = 0
    for key in interface_keys:
        try:
            fn = ALL_ATTENTION_FUNCTIONS[key]
        except Exception:
            continue
        if fn is not None and hasattr(fn, _ATTN_PATCH_ATTR):
            ALL_ATTENTION_FUNCTIONS[key] = getattr(fn, _ATTN_PATCH_ATTR)
            restored += 1
    return restored


# ---------------------------------------------------------------------------
# Inference fusion: the one-call entry point
# ---------------------------------------------------------------------------

_LINEAR_PATCH_ATTR = "_torchvulkan_fused_linear_orig"


def linear_forward(x: torch.Tensor, weight: torch.Tensor, bias, orig) -> torch.Tensor:
    """One fused projection dispatch, or the original ``nn.Linear`` when it does not fit.

    ``torch.ops.torchvulkan.linear`` replaces the aten composite
    ``linear -> matmul -> reshape -> t -> mm`` (~21 profiler events per call) with
    a single private op on the matmul dispatcher. It has no autograd kernel, so
    anything that needs gradients — or a shape/dtype/device outside the fast
    path — goes through the original module instead.
    """
    if (orig is not None
            and not torch.is_grad_enabled()
            and not x.requires_grad
            and x.dim() >= 1 and x.numel() > 0
            and x.device.type == "vulkan"
            and x.dtype in _FUSED_DTYPES
            and x.dtype == weight.dtype
            and (bias is None or bias.dtype == x.dtype)):
        return _linear_op(x, weight, bias)
    return orig(x)


def patch_linear_modules(model: torch.nn.Module) -> int:
    """Route plain ``nn.Linear`` forwards through the fused projection op.

    Only exact ``torch.nn.Linear`` instances are patched — subclasses that
    override ``forward`` (quantized or LoRA-style wrappers) keep their own
    implementation. The installed forward is grad-aware and falls back to the
    original module for anything the fused op does not take. Returns the number
    of patched modules. Idempotent.
    """
    patched = 0
    for module in model.modules():
        if type(module) is not torch.nn.Linear or hasattr(module, _LINEAR_PATCH_ATTR):
            continue
        orig = module.forward
        weight = module.weight
        bias = module.bias

        def make_forward(orig, weight, bias):
            def forward(x):
                return linear_forward(x, weight, bias, orig)
            return forward

        setattr(module, _LINEAR_PATCH_ATTR, orig)
        module.forward = make_forward(orig, weight, bias)
        patched += 1
    return patched


def unpatch_linear_modules(model: torch.nn.Module) -> int:
    """Restore the original nn.Linear forwards (inverse of patch_linear_modules)."""
    restored = 0
    for module in model.modules():
        orig = getattr(module, _LINEAR_PATCH_ATTR, None)
        if orig is not None:
            module.forward = orig
            delattr(module, _LINEAR_PATCH_ATTR)
            restored += 1
    return restored


# ---------------------------------------------------------------------------
# Fused gated MLP (silu(gate) * up in one dispatch)
# ---------------------------------------------------------------------------

_silu_mul_op = torch.ops.torchvulkan.silu_mul
_MLP_PATCH_ATTR = "_torchvulkan_fused_mlp_orig"
# LFM2 (w1/w2/w3) and the Llama-style gate_proj/up_proj/down_proj MLPs share the
# same body, so both are matched by class name.
_MLP_MODULE_NAMES = ("Lfm2MLP", "Lfm2Mlp", "LlamaMLP", "MistralMLP", "Qwen2MLP")


def mlp_forward(x: torch.Tensor, gate, up, down, orig) -> torch.Tensor:
    """A gated MLP's body as one fused ``silu_mul`` dispatch.

    The eager SwiGLU body runs ``silu`` as a sigmoid plus a mul and then a third
    mul for the gate — three elementwise dispatches per layer, each a few
    microseconds of arithmetic on a 1 x hidden row during decode. The fused
    ``silu_mul`` computes ``silu(gate(x)) * up(x)`` in one kernel with the same
    arithmetic order (``a * sigmoid(a) * b``), so the result is bit-close to the
    eager chain. Like the projection op it has no autograd kernel, so anything
    that needs gradients goes through the original forward instead.
    """
    if (orig is not None
            and not torch.is_grad_enabled()
            and not x.requires_grad
            and x.numel() > 0
            and x.device.type == "vulkan"
            and x.dtype in _FUSED_DTYPES
            and gate.weight.dtype == x.dtype
            and up.weight.dtype == x.dtype
            and down.weight.dtype == x.dtype):
        return down(_silu_mul_op(gate(x), up(x)))
    return orig(x)


def _mlp_projections(module):
    """(gate, up, down) projections of a gated MLP, or None for another shape."""
    w1 = getattr(module, "w1", None)
    w2 = getattr(module, "w2", None)
    w3 = getattr(module, "w3", None)
    if w1 is not None and w2 is not None and w3 is not None:
        return w1, w3, w2
    gate = getattr(module, "gate_proj", None)
    up = getattr(module, "up_proj", None)
    down = getattr(module, "down_proj", None)
    if gate is not None and up is not None and down is not None:
        return gate, up, down
    return None


def patch_mlp_modules(model: torch.nn.Module) -> int:
    """Route gated MLP bodies through the fused ``silu_mul`` kernel.

    Replaces ``down(silu(gate(x)) * up(x))`` with ``down(silu_mul(gate(x), up(x)))``
    — one elementwise dispatch instead of three — for LFM2's ``w1``/``w2``/``w3``
    MLP and the Llama-style ``gate_proj``/``up_proj``/``down_proj`` MLP. The
    installed forward is grad-aware: with gradients in play it runs the original
    body. Returns the number of patched modules. Idempotent.
    """
    patched = 0
    for module in model.modules():
        if type(module).__name__ not in _MLP_MODULE_NAMES:
            continue
        if hasattr(module, _MLP_PATCH_ATTR):
            continue
        proj = _mlp_projections(module)
        if proj is None:
            continue
        gate, up, down = proj
        orig = module.forward

        def make_forward(orig, gate, up, down):
            def forward(x):
                return mlp_forward(x, gate, up, down, orig)
            return forward

        setattr(module, _MLP_PATCH_ATTR, orig)
        module.forward = make_forward(orig, gate, up, down)
        patched += 1
    return patched


def unpatch_mlp_modules(model: torch.nn.Module) -> int:
    """Restore the original MLP forwards (inverse of patch_mlp_modules)."""
    restored = 0
    for module in model.modules():
        orig = getattr(module, _MLP_PATCH_ATTR, None)
        if orig is not None:
            module.forward = orig
            delattr(module, _MLP_PATCH_ATTR)
            restored += 1
    return restored


def enable_inference_fusion(model: torch.nn.Module, module_names=_ROTARY_MODULE_NAMES,
                            linear: bool = False, attention: bool = True):
    """Route an inference model's hot-path modules through the fused kernels.

    One call, no per-module knowledge required: the model's RMSNorm-like
    modules, the transformers RoPE entry point, the LFM2 short-conv layers, the
    attention interfaces' single-token decode path and (optionally) plain
    ``nn.Linear`` projections are switched to the fused kernels wherever the
    inputs fit, and fall back to the eager decomposition everywhere else (CPU
    tensors, unsupported dtypes, padded batches, cache continuations, recorded
    past, prefill). Every installed forward is grad-aware — with gradients on it
    dispatches to the same autograd pairs the training path uses, so a model
    patched for inference can still be fine-tuned.

    Applied to a transformers LFM2-style decoder this replaces, per decode step:

      * RMSNorm — 1 dispatch instead of the ~9-kernel decomposition
        (to/pow/mean/rsqrt/mul/mul + casts), 41 modules in LFM2.5-230M;
      * RoPE — 1 dispatch instead of the rotate-half chain for q and k together;
      * short conv — 1 dispatch for the whole single-token cached conv layer
        body (``causal_conv1d_update``'s cat/copy_/conv1d/slice + the two muls);
      * decode attention — 1 dispatch for the whole ``softmax(q k^T) v`` instead
        of the bmm/amax/sub/exp/sum/bmm chain plus the GQA k/v expansion;
      * gated MLP body — 1 ``silu_mul`` dispatch instead of ``silu`` (itself a
        sigmoid plus a mul) and the gate mul, 14 MLPs in LFM2.5-230M;
      * nn.Linear (``linear=True`` only) — 1 private op instead of the aten
        composite (linear -> matmul -> reshape -> t -> mm), 83 projections per
        step; measured neutral on this driver, so off by default.

    Measured on LFM2.5-230M fp32 / RX 580, single-token decode at ctx=32: async
    step 9.2 -> 5.9 ms (host 8.1 -> 4.0 ms), aten events per step 6074 -> 2220.
    The marginal gains of the installed families, in the order they are applied
    (each measured on top of the previous ones): RMSNorm ~0.86 ms, RoPE ~0.51 ms,
    short conv ~0.45 ms, decode attention + gated MLP ~0.57 ms.

    ``linear=False`` (the default) keeps the projections on aten — the private
    projection op is neutral in events and slower per step on this driver, so it
    is opt-in; ``attention=False`` keeps the attention interface on the
    eager/SDPA composition. ``model`` is patched in place; the return value is
    the number of patched modules. Idempotent. Undo with
    ``disable_inference_fusion(model)``. The RoPE and attention patches are
    module-level (transformers' ``apply_rotary_pos_emb`` and the attention
    interface registry), so they are shared by every model using that module —
    undo them to remove them.
    """
    patched = patch_rms_norm_modules(model)
    patched += patch_apply_rotary_pos_emb(module_names)
    patched += patch_lfm2_shortconv(model)
    patched += patch_mlp_modules(model)
    if attention:
        patched += patch_attention_decode()
    if linear:
        patched += patch_linear_modules(model)
    return patched


def disable_inference_fusion(model: torch.nn.Module, module_names=_ROTARY_MODULE_NAMES) -> int:
    """Undo ``enable_inference_fusion`` (restores the eager forwards)."""
    restored = unpatch_linear_modules(model)
    restored += unpatch_attention_decode()
    restored += unpatch_mlp_modules(model)
    restored += unpatch_lfm2_shortconv(model)
    restored += unpatch_apply_rotary_pos_emb(module_names)
    restored += unpatch_rms_norm_modules(model)
    return restored
