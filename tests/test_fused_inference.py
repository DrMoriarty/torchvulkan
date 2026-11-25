"""Fused inference-path kernels and the ``enable_inference_fusion`` patchers.

Two layers of coverage:

* the private decode kernels — ``attn_decode``
  (``src/shaders/ops/attn_decode.slang``) and ``dwconv_decode``
  (``src/shaders/ops/dwconv_decode.slang``) — against eager references computed
  on the same device, in fp32 and (where the device has fp16 shader support)
  fp16. These are the kernels the decode path leans on and the ones with the
  most index arithmetic (ring offset, GQA head mapping, groupshared score
  staging, in-place conv-state shift), so they get the shape sweep.

* ``enable_inference_fusion`` — the one-call patcher — on a tiny randomly
  initialised LFM2 decoder: a training step (loss + every parameter gradient)
  must match the unpatched eager decomposition, a cached single-token decode
  (prefill, then one token per step, which is the path the decode A/B numbers
  are measured on) must reproduce the eager logits while actually calling the
  fused ``attn_decode``/``dwconv_decode`` kernels, and the patch must be
  undoable and idempotent. The transformers tests skip when transformers is not
  installed (it is not a test dependency of the package).

Strict mode is enabled before torchvulkan is imported, so a silent CPU fallback
fails instead of passing (repository rule, see AGENTS.md).
"""

import os

os.environ.setdefault("TORCHVULKAN_STRICT", "1")

import pytest
import torch

import torchvulkan


def vulkan_device(require_fp16: bool = False) -> torch.device:
    """The Vulkan device to test on, or ``pytest.skip`` when there is none.

    Mirrors ``tests/test_llm_inference.py``: ``TORCHVULKAN_TEST_DEVICE`` overrides
    the device index; ``require_fp16`` asks for fp16 *shader* support."""
    if not torchvulkan.is_available():
        pytest.skip("torchvulkan is not available")
    spec = os.environ.get("TORCHVULKAN_TEST_DEVICE", "").strip()
    if spec:
        index = int(spec) if spec.isdigit() else torch.device(spec).index
    else:
        index = torchvulkan.current_device()
    if index is None:
        index = 0
    if index >= torchvulkan.device_count():
        pytest.skip(f"TORCHVULKAN_TEST_DEVICE={spec}: only {torchvulkan.device_count()} device(s)")
    if require_fp16 and not torchvulkan.get_device_properties(index).has_fp16:
        if spec:
            pytest.skip(f"{torchvulkan.get_device_name(index)} has no fp16 shader support")
        candidates = [i for i in range(torchvulkan.device_count())
                      if torchvulkan.get_device_properties(i).has_fp16]
        if not candidates:
            pytest.skip("no Vulkan device has fp16 shader support")
        index = candidates[0]
    torchvulkan.set_device(index)
    return torch.device("vulkan", index)


def _eager_decode_attention(q, k, v):
    """Reference decode attention for one cached token.

    ``q`` is (n_kv, q_per_kv, hd) and already scaled (the fused kernel takes the
    scaling baked in, exactly like the decode path does when it folds ``scaling``
    into the query); ``k``/``v`` are the (1, n_kv, L, hd) caches."""
    n_kv, q_per_kv, _ = q.shape
    group = q_per_kv
    kk = k.repeat_interleave(group, dim=1)          # (1, n_kv * q_per_kv, L, hd)
    vv = v.repeat_interleave(group, dim=1)
    qq = q.reshape(1, n_kv * group, 1, q.shape[-1])
    scores = torch.matmul(qq, kk.transpose(-2, -1))  # (1, n_kv * q_per_kv, 1, L)
    probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
    out = torch.matmul(probs, vv)                    # (1, n_kv * q_per_kv, 1, hd)
    return out.reshape(n_kv, q_per_kv, q.shape[-1])


def _tol(dtype):
    # fp32 runs the whole kernel in fp32; fp16 accumulates in fp32 and rounds once
    return 2e-6 if dtype is torch.float32 else 2e-2


DECODE_SHAPES = [
    # (n_kv, q_per_kv, ctx, head_dim)
    (4, 1, 1, 16),    # MHA, single cached token
    (2, 2, 1, 16),    # GQA group 2, single cached token
    (2, 2, 7, 16),    # GQA group 2, short context
    (2, 4, 64, 32),   # GQA group 4, longer context
    (1, 4, 32, 64),   # MQA
]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("n_kv,q_per_kv,ctx,head_dim", DECODE_SHAPES)
def test_attn_decode_matches_eager(dtype, n_kv, q_per_kv, ctx, head_dim):
    """The fused decode kernel must reproduce matmul+softmax+matmul."""
    device = vulkan_device(require_fp16=dtype is torch.float16)
    torch.manual_seed(0)
    # caches are longer than the context: only [0, cur] may be read
    max_len = ctx + 3
    q = torch.randn(n_kv, q_per_kv, head_dim, device=device, dtype=dtype)
    k = torch.randn(1, n_kv, max_len, head_dim, device=device, dtype=dtype)
    v = torch.randn(1, n_kv, max_len, head_dim, device=device, dtype=dtype)

    expected = _eager_decode_attention(q, k[:, :, :ctx], v[:, :, :ctx])
    got = torch.ops.torchvulkan.attn_decode(q, k, v, ctx - 1)
    torchvulkan.synchronize()

    assert got.shape == expected.shape
    tol = _tol(dtype)
    torch.testing.assert_close(got.float(), expected.float(), atol=tol, rtol=tol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_attn_decode_writes_current_slot(dtype):
    """Passing ``k_cur``/``v_cur`` writes the current token into the cache tail.

    The decode path hands the freshly projected (and rotated) k/v to the kernel
    instead of cat-ing them into the cache first; the kernel reads them for the
    current position and stores them in the cache slot, so the *next* step's
    cache read has to see them."""
    device = vulkan_device(require_fp16=dtype is torch.float16)
    torch.manual_seed(1)
    n_kv, q_per_kv, ctx, head_dim = 2, 2, 5, 16
    max_len = ctx + 2
    q = torch.randn(n_kv, q_per_kv, head_dim, device=device, dtype=dtype)
    k = torch.randn(1, n_kv, max_len, head_dim, device=device, dtype=dtype)
    v = torch.randn(1, n_kv, max_len, head_dim, device=device, dtype=dtype)
    k_cur = torch.randn(1, n_kv, 1, head_dim, device=device, dtype=dtype)
    v_cur = torch.randn(1, n_kv, 1, head_dim, device=device, dtype=dtype)

    # the reference window is the cached [0, cur-1] plus the new token at cur
    ref_k = torch.cat([k[:, :, :ctx - 1], k_cur], dim=2)
    ref_v = torch.cat([v[:, :, :ctx - 1], v_cur], dim=2)
    expected = _eager_decode_attention(q, ref_k, ref_v)
    got = torch.ops.torchvulkan.attn_decode(q, k, v, ctx - 1, k_cur, v_cur)
    torchvulkan.synchronize()

    tol = _tol(dtype)
    torch.testing.assert_close(got.float(), expected.float(), atol=tol, rtol=tol)
    # the kernel consumed the new token as its last window entry, so the cache
    # must now hold it there
    torch.testing.assert_close(k[:, :, ctx - 1].float(), k_cur[:, :, 0].float(), atol=0, rtol=0)
    torch.testing.assert_close(v[:, :, ctx - 1].float(), v_cur[:, :, 0].float(), atol=0, rtol=0)


def _eager_conv_decode(proj, state, w, bias):
    """Reference ``causal_conv1d_update`` for one token, as transformers runs it.

    ``proj`` is (B, 1, 3C) — the in_proj output split into the gate/mix/x chunks;
    ``state`` is the (B, C, k) conv ring *before* the update. Returns the (B, C)
    gate-mixed output and the shifted ring."""
    c = proj.shape[2] // 3
    gate = proj[:, 0, :c]
    mix = proj[:, 0, c:2 * c]
    x = proj[:, 0, 2 * c:]
    m = gate * x                                    # (B, C)
    window = torch.cat([state, m.unsqueeze(-1)], dim=-1)   # (B, C, k + 1)
    conv = torch.nn.functional.conv1d(window, w.unsqueeze(1), bias, groups=c)[..., -1]
    return mix * conv, window[..., 1:]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("kern", [1, 2, 3, 4])
def test_dwconv_decode_matches_eager(dtype, kern):
    """The fused short-conv update must reproduce the reference chain."""
    device = vulkan_device(require_fp16=dtype is torch.float16)
    torch.manual_seed(2)
    batch, channels = 2, 8
    proj = torch.randn(batch, 1, 3 * channels, device=device, dtype=dtype)
    w = torch.randn(channels, kern, device=device, dtype=dtype)
    bias = torch.randn(channels, device=device, dtype=dtype)
    state = torch.randn(batch, channels, kern, device=device, dtype=dtype)

    expected, expected_state = _eager_conv_decode(proj, state, w, bias)
    got = torch.ops.torchvulkan.dwconv_decode(proj, state, w, bias)
    torchvulkan.synchronize()

    assert got.shape == (batch, 1, channels)
    tol = _tol(dtype)
    torch.testing.assert_close(got.float().reshape(batch, channels), expected.float(), atol=tol, rtol=tol)
    # the conv ring is shifted in place: the new token lands in the last slot
    torch.testing.assert_close(state.float(), expected_state.float(), atol=tol, rtol=tol)


def test_dwconv_decode_rejects_wrong_state_shape():
    """A malformed conv state must be rejected, not silently mis-indexed."""
    device = vulkan_device()
    proj = torch.randn(1, 1, 12, device=device, dtype=torch.float32)
    w = torch.randn(4, 3, device=device, dtype=torch.float32)
    bad = torch.randn(1, 4, 2, device=device, dtype=torch.float32)
    with pytest.raises(RuntimeError):
        torch.ops.torchvulkan.dwconv_decode(proj, bad, w, None)


def _tiny_lfm2():
    """A 4-layer LFM2 decoder (2 conv + 2 attention layers) small enough to train."""
    from transformers import Lfm2Config, Lfm2ForCausalLM

    torch.manual_seed(0)
    config = Lfm2Config(
        vocab_size=128, hidden_size=64, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, intermediate_size=128,
        conv_L_cache=3, tie_word_embeddings=True,
        layer_types=["conv", "full_attention", "conv", "full_attention"],
    )
    return Lfm2ForCausalLM(config)


def _training_step(model, ids, labels):
    model.zero_grad(set_to_none=True)
    loss = model(input_ids=ids, labels=labels).loss
    loss.backward()
    grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}
    return loss.detach(), grads


def test_inference_fusion_train_equivalence():
    """The fused patchers must not change a training step's loss or gradients.

    ``enable_inference_fusion`` installs grad-aware forwards: with gradients in
    play they dispatch to the same autograd pairs the training path uses, so a
    model patched for inference can still be fine-tuned without drift."""
    pytest.importorskip("transformers")
    device = vulkan_device()
    torch.manual_seed(0)
    ids = torch.randint(0, 128, (2, 16), device=device)
    labels = torch.randint(0, 128, (2, 16), device=device)

    eager = _tiny_lfm2().to(device).train()
    fused = _tiny_lfm2().to(device).train()
    fused.load_state_dict(eager.state_dict())

    loss_eager, grads_eager = _training_step(eager, ids, labels)
    patched = torchvulkan.enable_inference_fusion(fused)
    assert patched > 0, "enable_inference_fusion patched nothing"
    try:
        loss_fused, grads_fused = _training_step(fused, ids, labels)
    finally:
        torchvulkan.disable_inference_fusion(fused)
    torchvulkan.synchronize()

    torch.testing.assert_close(loss_fused, loss_eager, atol=1e-5, rtol=1e-5)
    assert set(grads_fused) == set(grads_eager)
    for name, grad in grads_eager.items():
        torch.testing.assert_close(grads_fused[name], grad, atol=2e-5, rtol=2e-4)


def test_inference_fusion_is_idempotent_and_undoable():
    """A second enable must be a no-op and ``disable`` must restore every forward."""
    pytest.importorskip("transformers")
    device = vulkan_device()
    model = _tiny_lfm2().to(device).eval()

    first = torchvulkan.enable_inference_fusion(model)
    assert first > 0
    second = torchvulkan.enable_inference_fusion(model)
    assert second == 0, "enable_inference_fusion is not idempotent"

    restored = torchvulkan.disable_inference_fusion(model)
    assert restored == first
    again = torchvulkan.disable_inference_fusion(model)
    assert again == 0, "disable_inference_fusion is not idempotent"


def test_inference_fusion_decode_matches_eager():
    """A fused decoder must produce the same logits as the eager decomposition.

    Re-runs the growing sequence each step (no cache), so this covers the whole
    installed chain on the *prefill* path: fused RMSNorm, fused RoPE and the
    fused gated MLP. The cached single-token decode path — the one the decode
    A/B numbers are measured on — is covered by
    ``test_inference_fusion_cached_decode_matches_eager``. Logits are compared
    instead of tokens so a near-tie in the argmax does not make the test
    flaky."""
    pytest.importorskip("transformers")
    device = vulkan_device()
    torch.manual_seed(0)
    model = _tiny_lfm2().to(device).eval()
    ids = torch.randint(0, 128, (1, 6), device=device)

    def decode_logits(steps=4):
        tokens = ids.clone()
        out = []
        for _ in range(steps):
            with torch.no_grad():
                logits = model(input_ids=tokens).logits[:, -1]
            out.append(logits.clone())
            tokens = torch.cat([tokens, logits.argmax(-1, keepdim=True)], dim=1)
        return out

    eager = decode_logits()
    patched = torchvulkan.enable_inference_fusion(model)
    assert patched > 0
    try:
        fused = decode_logits()
    finally:
        torchvulkan.disable_inference_fusion(model)
    torchvulkan.synchronize()

    for step, (got, want) in enumerate(zip(fused, eager)):
        torch.testing.assert_close(got.float(), want.float(), atol=2e-5, rtol=2e-4,
                                   msg=f"decode step {step} logits diverged")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_inference_fusion_cached_decode_matches_eager(dtype):
    """The cached decode path — prefill, then one token per step — must match.

    This is the path the decode A/B numbers are measured on: prefill once, then
    feed a single token per step so the short-conv layers take their cached
    ``dwconv_decode`` branch and the attention interfaces take ``attn_decode``.
    The op counters assert the fused kernels actually ran instead of silently
    falling back to the eager decomposition."""
    pytest.importorskip("transformers")
    from torchvulkan import fused_train

    device = vulkan_device(require_fp16=dtype is torch.float16)
    torch.manual_seed(0)
    model = _tiny_lfm2().to(device).to(dtype).eval()
    ids = torch.randint(0, 128, (1, 6), device=device)

    def decode_logits(steps=4):
        out = []
        with torch.no_grad():
            prefill = model(input_ids=ids, use_cache=True)
            logits = prefill.logits[:, -1]
            cache = prefill.past_key_values
            out.append(logits.clone())
            for _ in range(steps - 1):
                tok = logits.argmax(-1, keepdim=True)
                logits = model(input_ids=tok, past_key_values=cache,
                               use_cache=True).logits[:, -1]
                out.append(logits.clone())
        return out

    eager = decode_logits()

    # count the fused decode ops the installed forwards actually call
    calls = {"attn_decode": 0, "dwconv_decode": 0}
    saved = {name: getattr(fused_train, f"_{name}_op") for name in calls}

    def counted(name):
        orig = saved[name]

        def op(*args, **kwargs):
            calls[name] += 1
            return orig(*args, **kwargs)

        return op

    patched = torchvulkan.enable_inference_fusion(model)
    assert patched > 0
    try:
        for name in calls:
            setattr(fused_train, f"_{name}_op", counted(name))
        fused = decode_logits()
    finally:
        for name, op in saved.items():
            setattr(fused_train, f"_{name}_op", op)
        torchvulkan.disable_inference_fusion(model)
    torchvulkan.synchronize()

    assert calls["dwconv_decode"] > 0, "the cached short-conv kernel never ran"
    assert calls["attn_decode"] > 0, "the fused decode attention never ran"
    atol, rtol = (2e-5, 2e-4) if dtype is torch.float32 else (2e-2, 2e-2)
    for step, (got, want) in enumerate(zip(fused, eager)):
        torch.testing.assert_close(got.float(), want.float(), atol=atol, rtol=rtol,
                                   msg=f"cached decode step {step} logits diverged")
