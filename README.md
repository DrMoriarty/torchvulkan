<h1 align="center">torchvulkan</h1>
<p align="center">
  <i>A Cross-Platform Vulkan Backend for PyTorch</i>
</p>

<p align="center">
  <a href="https://github.com/zainsharief/torchvulkan/actions/workflows/test_torchvulkan.yml"><img alt="CI" src="https://github.com/zainsharief/torchvulkan/actions/workflows/test_torchvulkan.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-blue.svg"></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-blue">
  <img alt="Status: experimental" src="https://img.shields.io/badge/status-experimental-orange">
</p>

`torchvulkan` registers a `vulkan` device with PyTorch and runs tensor operations as [Vulkan](https://www.vulkan.org/) compute shaders. Vulkan runs on GPUs from AMD, Intel, NVIDIA, and Apple (via MoltenVK), plus software rasterizers, so you get one vendor-neutral GPU backend across Linux, macOS, and Windows.

You use it like any other PyTorch device:

```python
import torch
import torchvulkan  # registers the 'vulkan' device on import

x = torch.randn(1024, 1024).to("vulkan")
y = torch.randn(1024, 1024).to("vulkan")

z = (x @ y).relu()      # runs on the GPU via Vulkan compute shaders
print(z.sum().item())   # move a scalar back to the CPU
```

> [!WARNING]
> **Experimental.** `torchvulkan` is an early-stage project. Most of PyTorch's operators run natively on the GPU; the few that don't fall back to the CPU. Expect breaking changes before `1.0`.

## Table of contents

- [Installation](#installation)
- [Quickstart](#quickstart)
- [Examples](#examples)
- [Benchmarks](#benchmarks)
- [Python API](#python-api)
- [Inference fusion](#inference-fusion)
- [CPU fallback](#cpu-fallback)
- [Environment variables](#environment-variables)
- [Limitations](#limitations)
- [How it works](#how-it-works)

## Installation

```bash
pip install torchvulkan
```

At runtime you need a **Vulkan 1.3 (or newer) driver**: your GPU's driver on Linux and Windows. On macOS the wheel bundles [MoltenVK](https://github.com/KhronosGroup/MoltenVK), so nothing else is needed; set `TORCHVULKAN_SYSTEM_VULKAN=1` to use the system Vulkan loader instead. Verify it worked:

```python
import torchvulkan
print(torchvulkan.is_available(), torchvulkan.device_count())
```

## Quickstart

```python
import torch
import torchvulkan

# Move tensors to the Vulkan device
a = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device="vulkan")
b = torch.ones(2, 2, device="vulkan")

c = a @ b + 1.0          # matmul + broadcasted add
d = c.exp().sum(dim=0)   # elementwise + reduction

print(d.cpu())           # bring the result back to the CPU
```

`nn.Module`s move to the device the usual way:

```python
model = torch.nn.Linear(128, 10).to("vulkan")
out = model(torch.randn(32, 128).to("vulkan"))
```

## Examples

Each example trains a model end to end on the Vulkan device: forward pass, loss, backward pass and optimizer step all run through the backend.

| Example | Model | Data |
| --- | --- | --- |
| [`examples/mlp.py`](examples/mlp.py) | A multi-layer perceptron with GELU and dropout, trained with AdamW | MNIST |
| [`examples/llm.py`](examples/llm.py) | A small modern decoder-only transformer: RMSNorm, rotary embeddings, grouped-query attention, a SwiGLU MLP and tied embeddings. Samples text when it's done | Its own source code, character by character |
| [`examples/resnet.py`](examples/resnet.py) | A ResNet with residual blocks, batch norm and global average pooling, trained with SGD and a one-cycle schedule | CIFAR-10 |

```bash
pip install torchvision     # for the MNIST and CIFAR-10 datasets
python examples/mlp.py
python examples/llm.py
python examples/resnet.py
```

Training looks the same as on any other device:

```python
device = torch.device("vulkan" if torchvulkan.is_available() else "cpu")
model = ResNet().to(device)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)

for data, targets in train_loader:
    data, targets = data.to(device), targets.to(device)
    loss = criterion(model(data), targets)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

## Benchmarks

[`benchmark/benchmark.py`](benchmark/benchmark.py) times a combined forward + backward pass (`float16` on accelerators, `float32` on CPU) on every available backend, sweeping each model's size. Each backend runs in its own subprocess. The models are the ones from the [examples](#examples):

- `mlp`: sweeps the hidden width, up to ~141M parameters.
- `llm`: sweeps the model width (`n_embd`), up to ~26M parameters.
- `resnet`: sweeps the base channel width, up to ~6M parameters.

<p align="center">
  <img alt="Forward + backward pass time vs. model size for the MLP, LLM and ResNet on an NVIDIA GPU: vulkan vs. CUDA and CPU" src="media/benchmark-cuda.png" width="100%">
</p>

<p align="center">
  <i>Vulkan vs. CUDA vs. CPU.</i>
</p>

```bash
pip install matplotlib
python benchmark/benchmark.py all    # every model
```

## Python API

`torchvulkan` mirrors the `torch.cuda` module, and is also reachable as `torch.vulkan`:

```python
import torchvulkan

# devices
torchvulkan.is_available()            # -> bool: a usable Vulkan device was found
torchvulkan.device_count()            # -> int: number of Vulkan devices (discrete GPUs first)
torchvulkan.current_device()          # -> int: index of the current device
torchvulkan.set_device(1)             # make "vulkan" mean "vulkan:1"
torchvulkan.get_device_name()         # -> str
torchvulkan.get_device_properties()   # -> name, total_memory, vendor_id, api_version, subgroup_size, ...
torchvulkan.synchronize()             # block until queued GPU work has finished

# memory
torchvulkan.memory_allocated()        # bytes held by tensors
torchvulkan.max_memory_allocated()    # peak since the last reset_peak_memory_stats()
torchvulkan.memory_reserved()         # bytes held by the allocator, including its cache
torchvulkan.memory_stats()            # -> dict
torchvulkan.mem_get_info()            # -> (free, total): what can be allocated given the budget
torchvulkan.empty_cache()             # release cached device memory back to the driver

# random numbers (per-device)
torchvulkan.manual_seed(0)            # also: manual_seed_all, seed, seed_all, initial_seed
torchvulkan.get_rng_state()           # also: set_rng_state, get_rng_state_all, set_rng_state_all

torchvulkan.is_bf16_supported()       # -> bool: bfloat16 runs on the GPU
torchvulkan.__version__               # package version
```

Importing `torchvulkan` registers the backend, after which the device is addressed as `"vulkan"` / `torch.device("vulkan")` throughout PyTorch.

## Inference fusion

A single-token decode step is dominated by dispatch overhead: a 230M-parameter model runs ~6000 aten operations per step, most of them a few microseconds of arithmetic on a few kilobytes. `enable_inference_fusion` swaps those chains for one fused kernel each, in one call:

```python
import torch, torchvulkan
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained("LiquidAI/LFM2.5-230M", dtype=torch.float32).to("vulkan").eval()
torchvulkan.enable_inference_fusion(model)          # returns the number of patched modules

# ... generate as usual; decode steps now run the fused kernels ...
torchvulkan.disable_inference_fusion(model)         # restores the eager forwards
```

It patches, wherever the inputs fit and keeps the eager decomposition everywhere else:

| Layer | Fused into |
| --- | --- |
| RMSNorm-like modules (`Lfm2RMSNorm`, `nn.RMSNorm`) | one `rms_norm` dispatch instead of the ~9-kernel `pow`/`mean`/`rsqrt`/`mul` decomposition |
| `apply_rotary_pos_emb` | one `rope_rotate_half` dispatch for the rotate-half chain |
| LFM2 short-conv layers (`Lfm2ShortConv`) | one depthwise causal conv1d with an in-place conv-state ring, replacing `causal_conv1d_update`'s reference implementation (8 conv1d dispatches + `cat`/`copy_`/slice per step) |
| the attention interfaces' single-token decode path | one `attn_decode` dispatch for QK^T + softmax + PV, replacing the bmm/softmax/bmm chain and the GQA expansion |
| gated MLP bodies (`Lfm2MLP`, `LlamaMLP`) | one `silu_mul` dispatch for `silu(gate(x)) * up(x)`, replacing `silu`'s sigmoid + mul and the gate mul (3 dispatches) |
| `nn.Linear` (opt-in, `linear=True`) | one private projection op instead of the `linear` → `mm` composite |

Every installed forward is grad-aware: with gradients in play it dispatches to the same fused kernels wrapped in their autograd `Function`, so a model patched for inference can still be fine-tuned without drift. Prefill, padded batches, training and unsupported dtypes/devices fall back to the original forward. The patches are idempotent and undoable, and the attention patch is module-level in transformers' interface registry — undo it if you share the process with another model.

Measured on LFM2.5-230M fp32 on a Radeon RX 580 (4 GB), single-token decode at context 32, no per-token sync (`data/ab_decode_fixedctx.py --fusion`, 32 steps): eager **9.2 ms → 7.6 ms per step** with the current GEMV kernel (host-side recording 8.0 ms — the eager step is host-bound), fused **5.9 → 5.4 ms** (host 3.9 ms, ~184 tok/s). The context sweep is in `data/decode_vs_context_{eager,fused}.json`; the layer-by-layer A/B is in `data/ab_inference_fusion.py`.

What is left per step is the 919 MB of fp32 weights (83 projections, ~4.6 ms at the measured ~200 GB/s of the dedicated GEMV kernel) plus ~200 dispatches of elementwise work; the decode is therefore bandwidth-bound, and the remaining dispatch overhead is dominated by the 41 RMSNorm calls.

## CPU fallback

By default, any operation, dtype, or tensor shape the backend doesn't implement natively runs on the **CPU**, so models keep working despite partial coverage. The warning is printed once, for the first operation that falls back; call `torch.set_warn_always(True)` to see every one.

Set `TORCHVULKAN_STRICT=1` to turn those silent fallbacks into errors. This is useful for finding which operators a workload actually needs:

```bash
TORCHVULKAN_STRICT=1 python your_script.py
```

## Environment variables

| Variable | Effect |
| --- | --- |
| `TORCHVULKAN_STRICT=1` | Raise an error instead of falling back to the CPU. |
| `TORCHVULKAN_STRICT_ALLOCATION=1` | Raise an out-of-memory error instead of allocating past the VRAM budget. By default torchvulkan allocates anyway (with a one-time warning), and the driver may put the memory in system RAM, which is much slower — up to `TORCHVULKAN_HOST_FALLBACK_LIMIT`. |
| `TORCHVULKAN_HOST_FALLBACK_LIMIT` | Cap, in bytes, on how much memory the host-memory fallback may spill into system RAM in total. Defaults to a quarter of the VRAM budget, at most 1 GiB; `0` removes the cap. A multi-GB spill fills system RAM until the driver loses the device (`vkQueueSubmit` → `VK_ERROR_DEVICE_LOST`), so the cap turns exhaustion into a diagnosable out-of-memory error. |
| `TORCHVULKAN_SYSTEM_VULKAN=1` | macOS: use the system Vulkan loader instead of the bundled MoltenVK. |
| `TORCHVULKAN_VALIDATION=1` | Enable the Khronos validation layer, if it's installed. `=sync` also enables synchronization validation. On macOS this needs `TORCHVULKAN_SYSTEM_VULKAN=1`. |
| `TORCHVULKAN_PROFILE=1` | Print each compute pipeline's driver statistics (such as register use) when it's compiled, on drivers that support `VK_KHR_pipeline_executable_properties`. |
| `TORCHVULKAN_PIPELINE_CACHE=0` | Don't cache compiled pipelines between runs. By default they're cached in `%LOCALAPPDATA%\torchvulkan` on Windows and `$XDG_CACHE_HOME/torchvulkan` (or `~/.cache/torchvulkan`) elsewhere. |
| `TORCHVULKAN_CACHE_DIR` | Directory for the pipeline cache. |
| `TORCHVULKAN_GEMV_LAYOUT=n` | Force the GEMV weight layout (see `src/shaders/ops/matmul_gemv.slang`): `0` = the dispatch heuristic, `1` = one subgroup per output column, `2` = row-major, one lane per column, `4` = k-contiguous with K split across the workgroup's waves. |
| `TORCHVULKAN_GEMV_WG=n` | Force the GEMV workgroup size (a multiple of the subgroup size). |
| `TORCHVULKAN_GEMV_DEBUG=1` | Print each GEMV dispatch's shape, layout, workgroup and grid. |
| `TORCHVULKAN_GEMV_TIME=1` | Time the GEMV kernels with device timestamps instead of the batched queue (`TORCHVULKAN_GEMV_TIME_RUNS` sets the amortized run count). |

## Limitations

- `torch.compile` with the default Inductor backend doesn't support the `vulkan` device. Run eagerly, or use `torch.compile(model, backend="aot_eager")`.
- Optimizers created with `fused=True` (such as `torch.optim.AdamW(..., fused=True)`) run their update on the CPU. The default (foreach) implementation runs on the GPU.
- `float64` runs on the GPU only on devices with `shaderFloat64`; elsewhere it falls back to the CPU. Transcendental functions such as `exp`, `sin` and `tanh` are computed in `float32` precision for `float64` tensors.
- `bfloat16` runs on the GPU only on devices with `VK_KHR_shader_bfloat16`; elsewhere it falls back to the CPU.
- Complex tensors can live on the device and FFTs run on the GPU, but most complex arithmetic falls back to the CPU.
- APIs and coverage may change before `1.0.0`.

## How it works

1. Importing the package registers a PyTorch `PrivateUse1` backend and renames it to `vulkan`.
2. Operations dispatched to a `vulkan` tensor are routed to native implementations that record and submit **Vulkan compute shaders**. The shaders are written in [Slang](https://github.com/shader-slang/slang), compiled to SPIR-V at build time, and embedded into the extension.
3. Device memory is managed with [VMA](https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator); Vulkan entry points are loaded with [volk](https://github.com/zeux/volk).
4. Anything without a native implementation is handled by [CPU fallback](#cpu-fallback).


> [!NOTE]
> **Disclaimer:** `torchvulkan` is an independent open-source project and is not affiliated with or endorsed by PyTorch or the Linux Foundation.
