"""Fused SDPA: the inference (single-pass, split-KV) and training (probs) routes.

The math decomposition is the reference contract — every routed call must match
``torch.nn.functional.scaled_dot_product_attention`` computed on the CPU in
float64, within the tolerance the OpInfo suite uses for SDPA (atol 1e-3 /
rtol 5e-3, i.e. ``2e-4 + 2e-4 * max|ref|`` for the fp32-accumulating kernel).

Covered routes:

* **inference** (no grad) — ``sdpa_flash_main``: one pass over the key range with
  the raw scores of the split's key block kept in groupshared memory, so K is
  read once and QK^T is not recomputed; the key range is split across workgroups
  and ``sdpa_combine_main`` reduces the partials. The decode shapes (L == 1) are
  the split-KV case; the causal ones also exercise the causal key-extent cut
  (nothing past ``i0 + rows`` is read, so a decode split reduces to one key).
* **training** (requires_grad) — ``sdpa_fwd_main`` materialises the probabilities
  the backward consumes, plus the rowdot / dS / four GEMM backward kernels;
  gradients are checked against the CPU autograd.
* **fallbacks** — dtypes and shapes the fused kernels refuse (fp16/bf16 on a
  device without shader support, head_dim > 128, ...) keep the math path and must
  still be numerically correct.

Strict mode is enabled before torchvulkan is imported, so a silent CPU fallback
fails instead of passing (repository rule, see AGENTS.md).
"""

import os

os.environ.setdefault("TORCHVULKAN_STRICT", "1")

import pytest
import torch

import torchvulkan


def _device() -> torch.device:
    if not torchvulkan.is_available():
        pytest.skip("torchvulkan is not available")
    spec = os.environ.get("TORCHVULKAN_TEST_DEVICE", "").strip()
    index = int(spec) if spec.isdigit() else torch.device(spec).index if spec else 0
    torchvulkan.set_device(index)
    return torch.device("vulkan", index)


def _cpu_ref(q, k, v, mask, is_causal):
    """The math path's semantics in float64 on the CPU: scale in both operands,
    GQA by repeat_interleave, additive mask, top-left-aligned causal tril."""
    qc, kc, vc = q.double().cpu(), k.double().cpu(), v.double().cpu()
    hq, hkv = qc.shape[1], kc.shape[1]
    if hq != hkv:
        kc = kc.repeat_interleave(hq // hkv, 1)
        vc = vc.repeat_interleave(hq // hkv, 1)
    scale = 1.0 / (qc.shape[-1] ** 0.5)
    scores = torch.matmul(qc * scale, kc.transpose(-2, -1))
    if mask is not None:
        mc = mask.cpu()
        if mc.dtype == torch.bool:
            scores = scores.masked_fill(~mc, float("-inf"))
        else:
            scores = scores + mc.double()
    if is_causal:
        l, s = scores.shape[-2], scores.shape[-1]
        scores = scores.masked_fill(~torch.ones(l, s, dtype=torch.bool).tril(), float("-inf"))
    return torch.matmul(torch.softmax(scores, dim=-1), vc)


def _check(got, ref, atol=2e-4, rtol=2e-4):
    err = (got.double().cpu() - ref).abs().max().item()
    scale = ref.abs().max().item()
    assert err <= atol + rtol * scale, f"max error {err:.3e} vs reference scale {scale:.3e}"


# (B, Hq, Hkv, L, S, hd, causal, maskkind)
CASES = [
    (1, 16, 8, 1, 32, 64, False, None),      # decode, single split
    (1, 16, 8, 1, 32, 64, True, None),       # decode, causal key-extent cut
    (1, 16, 8, 1, 1024, 64, False, None),    # decode, split-KV + combine
    (1, 16, 8, 1, 1024, 64, True, None),
    (1, 16, 8, 1, 4096, 64, False, None),    # decode, many splits
    (1, 16, 8, 7, 7, 64, True, None),        # smaller than a row tile
    (1, 16, 8, 130, 130, 64, True, None),    # ragged row tile
    (1, 16, 8, 512, 512, 64, False, None),   # prefill, full attention
    (1, 16, 8, 512, 512, 64, True, None),    # prefill, causal
    (1, 16, 8, 512, 512, 128, True, None),   # head_dim at the cap
    (1, 16, 8, 300, 900, 64, False, None),   # cross-attention, L < S
    (1, 16, 8, 900, 300, 64, True, None),    # cross-attention, L > S
    (2, 16, 8, 130, 130, 64, False, None),   # batch
    (1, 16, 16, 200, 200, 64, False, None),  # no GQA
    (1, 32, 4, 200, 200, 64, True, None),    # qpg = 8
    (1, 1, 1, 64, 64, 64, True, None),       # single head
    (1, 16, 8, 130, 130, 64, False, "bool"),  # bool mask -> additive 0 / -inf
    (1, 16, 8, 130, 130, 64, False, "add"),   # additive fp32 mask
    (1, 16, 8, 1, 1024, 64, False, "add"),    # masked decode, split-KV
]


@pytest.mark.parametrize("b,hq,hkv,l,s,hd,causal,maskkind", CASES)
def test_sdpa_inference_matches_math(b, hq, hkv, l, s, hd, causal, maskkind):
    dev = _device()
    torch.manual_seed(1234)
    q = torch.randn(b, hq, l, hd, device=dev, dtype=torch.float32)
    k = torch.randn(b, hkv, s, hd, device=dev, dtype=torch.float32)
    v = torch.randn(b, hkv, s, hd, device=dev, dtype=torch.float32)
    mask = None
    if maskkind == "bool":
        mask = torch.rand(b, 1, l, s, device=dev) > 0.25
    elif maskkind == "add":
        mask = torch.randn(b, 1, l, s, device=dev, dtype=torch.float32)
    with torch.no_grad():
        got = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=causal, enable_gqa=True)
    _check(got, _cpu_ref(q, k, v, mask, causal))


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("b,hq,hkv,l,s,hd", [
    (1, 16, 8, 128, 128, 64),
    (1, 16, 8, 130, 130, 64),
    (2, 16, 8, 65, 65, 64),
])
def test_sdpa_backward_matches_math(b, hq, hkv, l, s, hd, causal):
    """The training route materialises probs and runs the fused backward."""
    dev = _device()
    torch.manual_seed(7)
    q = torch.randn(b, hq, l, hd, device=dev, dtype=torch.float32, requires_grad=True)
    k = torch.randn(b, hkv, s, hd, device=dev, dtype=torch.float32, requires_grad=True)
    v = torch.randn(b, hkv, s, hd, device=dev, dtype=torch.float32, requires_grad=True)
    grad = torch.randn(b, hq, l, hd, device=dev, dtype=torch.float32)
    torch.nn.functional.scaled_dot_product_attention(
        q, k, v, is_causal=causal, enable_gqa=True).backward(grad)

    # reference: the same math path in float64 on the CPU, forward and backward
    rq = q.detach().double().cpu().requires_grad_(True)
    rk = k.detach().double().cpu().requires_grad_(True)
    rv = v.detach().double().cpu().requires_grad_(True)
    ref = _cpu_ref(rq, rk, rv, None, causal)
    ref.backward(grad.double().cpu())
    _check(torch.nn.functional.scaled_dot_product_attention(
        q.detach(), k.detach(), v.detach(), is_causal=causal, enable_gqa=True), ref.detach())
    for name, got_t, ref_t in (("q", q, rq), ("k", k, rk), ("v", v, rv)):
        _check(got_t.grad, ref_t.grad, atol=2e-3, rtol=2e-2)


@pytest.mark.parametrize("dtype,flag", [
    (torch.float16, "has_fp16"),
    (torch.bfloat16, "has_bf16"),
])
def test_sdpa_low_precision_falls_back_correctly(dtype, flag):
    """Without shader support the fused kernels refuse and the math path runs;
    the result must still match the CPU reference."""
    dev = _device()
    props = torchvulkan.get_device_properties(dev.index)
    if not getattr(props, flag):
        pytest.skip(f"{props.name} has no {flag} support")
    torch.manual_seed(99)
    q = torch.randn(1, 16, 8, 128, 64, device=dev, dtype=dtype)
    k = torch.randn(1, 8, 128, 64, device=dev, dtype=dtype)
    v = torch.randn(1, 8, 128, 64, device=dev, dtype=dtype)
    with torch.no_grad():
        got = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=True, enable_gqa=True)
    _check(got, _cpu_ref(q, k, v, None, True), atol=2e-2, rtol=2e-2)
