# AGENTS.md

`torchvulkan` registers a PyTorch out-of-tree backend (`PrivateUse1`, renamed to
`vulkan` on import) that executes aten ops as Vulkan compute shaders. The Slang
kernels are compiled to SPIR-V **at build time** and embedded in the C++
extension — there is no runtime shader compilation.

## Where things live

- `torchvulkan/` — Python surface: `__init__.py` (backend registration, the
  `torch.cuda`-style API, device/stream/memory helpers) plus autograd wrappers over
  private ops (`fused_train.py`, `quantize.py`, `lora.py`, `optim.py`).
- `src/api/` — PyTorch integration: `registration.cpp` (the private
  `torchvulkan::*` ops, autocast and SDPA overrides), `backend.cpp` (the `_C`
  pybind11 module), `hook.cpp` / `guard.cpp` (PrivateUse1 hooks, device guard,
  streams), `fallback.cpp` (catch-all CPU fallback), `decompositions.cpp`
  (composite ops built from existing aten pieces), `tensor/` (allocation,
  transfer, views, cast).
- `src/api/ops/*.cpp` — one file per op family. Each ends with its **own**
  `TORCH_LIBRARY_IMPL(aten, PrivateUse1, m)` block; there is no central op table.
- `src/shaders/{core,ops}/*.slang` — kernels. `scripts/config.py` is the single
  source of truth for which kernels exist and which dtypes each is specialised
  for; `scripts/build_shaders.py` (run at CMake configure time) generates the
  `Kernel` enum and per-variant `slangc` commands, `scripts/pack_shaders.py`
  embeds the `.spv` files into `build/generated/shader_registry.cpp`.
- `src/vulkan/` — runtime: `vulkan_context` (device enumeration, queues),
  `device_context`, `allocator` + `cache` (VMA pools, VRAM budget), `shader`
  (pipelines, batched submit queue), `dispatch` (DAG + memory barriers),
  `autotuner`, `generator` (Philox RNG).

## Build

scikit-build-core + CMake; the shaders need the **Slang** compiler.

```bash
pip install "torch==2.15.0" scikit-build-core setuptools_scm ninja
pip install . --no-build-isolation -v      # -e . for an editable install
```

- `--no-build-isolation` is required for local work: with isolation the build
  downloads its own torch. Install `build-system.requires` first.
- Prereqs: CMake ≥3.18, Vulkan headers + loader (`find_package(Vulkan REQUIRED)`),
  and `slangc` on `PATH` or in `SLANG_DIR`. `.github/actions/setup-toolchain/action.yml`
  is the canonical pinned recipe per OS (lavapipe as the driver on Linux/Windows,
  MoltenVK on macOS).
- macOS additionally needs
  `SKBUILD_CMAKE_DEFINE=TORCHVULKAN_MOLTENVK=<path>/libMoltenVK.dylib`
  (see `[tool.cibuildwheel.macos]`).
- Build products (`build/{wheel_tag}/`, `build/generated/*`,
  `torchvulkan/_version.py`, `torchvulkan/_build_info.py`) are generated — never
  edit them. Any change to `src/**`, `src/shaders/**` or `scripts/config.py`
  needs the pip install re-run; nothing is compiled at import time.
- Scripts under `data/` put their own directory first on `sys.path`, so
  `python data/<script>.py` imports the **installed** copy from `.venv`, not the
  working tree. Run them as `PYTHONPATH=. python data/<script>.py ...`, or re-run
  `pip install . --no-build-isolation` after a build; otherwise a stale extension
  (e.g. one missing `enable_inference_fusion`) fails at import.
- `torchvulkan/__init__.py` refuses to import when the running torch minor version
  differs from the one the extension was built against — rebuild after touching
  torch.
- `requirements.txt` is stale (`torch==2.13.0`) and referenced by nothing; the pin
  that matters is `torch>=2.15.0,<2.16` in `pyproject.toml`.

## Tests

```bash
tox -e py                                             # what CI runs
pytest tests/test_pytorch_ops.py -k "test_correctness_add" -n 0
pytest tests/test_llm_inference.py -k prefill -n 0
python tests/run_pytorch_suites.py fetch
python tests/run_pytorch_suites.py run test_nn.py
```

- The `[pytest]` section of `tox.ini` applies to **every** pytest invocation:
  `-n auto --maxprocesses 8 --dist worksteal`. `pytest-xdist` is therefore
  mandatory, and the 8-worker cap exists because every worker keeps its own
  pipeline cache (the reference machine has 4 GB VRAM). Use `-n 0` for serial.
- `tests/test_pytorch_ops.py` instantiates PyTorch's whole OpInfo table for every
  dtype in `VULKAN_DTYPES` — thousands of tests, hours of runtime. Always narrow
  with `-k`.
- Set `TORCHVULKAN_STRICT=1` **before** importing torchvulkan in correctness
  tests, so a silent CPU fallback fails instead of passing
  (`test_llm_inference.py` does this at import time). `test_pytorch_ops.py` is the
  deliberate exception: it needs non-strict mode to turn unimplemented ops into
  skips, so a green run says nothing about coverage.
- `tests/run_pytorch_suites.py` runs PyTorch's own device-generic test files on
  the privateuse1 device; it needs `expecttest hypothesis pyyaml numpy`, fetches
  PyTorch's `test/` tree into the torchvulkan cache dir, reruns failures on the
  CPU, and writes `pytorch-test-results/summary.md`.
- `TORCHVULKAN_TEST_DEVICE=1` (or `vulkan:1`) selects a non-default GPU for
  `test_llm_inference.py`.
- `test_pytorch_ops.py` calls `empty_cache()` in teardown because MoltenVK's
  per-dispatch cost grows with every live buffer; new tests should not hoard
  buffers across a run either.

## Adding an op or kernel

1. Write the kernel in `src/shaders/ops/<name>.slang` with a generic entry point,
   then declare it in `KERNELS` in `scripts/config.py` (module, entry function,
   dtypes). Only the listed (kernel, dtype) pairs get a `.spv`; any other dtype
   must fall back. Supporting a new **dtype** is a change to that same file
   (`DType`, `VALUE_ARGS`) — the host reads the resulting vector width back from
   the generated `VEC_SIZE_FOR_BYTES` (`src/api/ops/helpers.h`), so the shader
   and host sides must agree there.
2. Add the host implementation to the matching `src/api/ops/*.cpp` and
   `m.impl(...)` it in that file's `TORCH_LIBRARY_IMPL(aten, PrivateUse1, m)`
   block. Reject unsupported dtypes/shapes with the `TORCHVULKAN_FALLBACK` /
   `TORCH_CHECK` macros from `src/api/fallback.h` rather than computing a wrong
   result.
3. Ops that can be expressed with existing aten calls belong in
   `src/api/decompositions.cpp` — no new kernel needed.
4. Private ops (`torch.ops.torchvulkan.*`, e.g. the fused train-path kernels) are
   declared in `src/api/registration.cpp`, their signatures go in
   `src/api/ops/internal.h`, and their autograd `Function` wrappers live in
   `torchvulkan/*.py`.
5. Launch through
   `dispatchShader(ShaderKey{Kernel::X, dtype}, ..., read, write, groupsX, Y, Z)`
   with `SpecializationBuilder` + `PushConstantBuilder` / `MetadataBuilder`
   (`src/vulkan/builders.h`). Push constants are capped at 160 bytes.
6. Rebuild (shaders are baked into the extension) and re-run the matching `-k`
   selection.

## Runtime behaviour that bites

- Dispatch is **asynchronous and batched**: ops are recorded into a command
  buffer and only submitted when the queue reaches `TORCHVULKAN_MAX_PENDING_OPS`
  (default 512), the memory budget, or a flush — host readback (`.cpu()`,
  `.item()`), `synchronize()`, `empty_cache()`, stream sync. Driver and validation
  errors surface at the flush, not at the op call; time work around
  `synchronize()`. A submit no longer waits for its fence: up to 8 batches stay
  in flight so the host keeps recording while the GPU runs (the ring bounds how
  far ahead it may run), and only a full ring or a flush waits. A step's host
  work therefore overlaps the GPU's, but a per-step `synchronize()` still drains
  the ring, so the step costs `max(host, GPU)` plus the drain.
- Unimplemented ops go to `at::native::cpu_fallback` with a warn-once message
  (`TORCHVULKAN_STRICT=1` makes it an error). Allocating past the VRAM budget
  spills into host memory unless `TORCHVULKAN_STRICT_ALLOCATION=1`;
  `memory_stats()["host_memory_fallback.count"]` exposes the spill. The spill is
  capped (`TORCHVULKAN_HOST_FALLBACK_LIMIT`, default a quarter of the VRAM
  budget / 1 GiB, `0` = uncapped): past the cap the allocation raises a
  diagnosable `OutOfMemoryError` instead of spilling. Do not lift the cap on a
  discrete GPU — a multi-GB spill fills system RAM until the driver loses the
  device (`vkQueueSubmit` → `VK_ERROR_DEVICE_LOST`), which is unrecoverable in
  the process.
- A forked child cannot use the backend once the parent initialised it — use the
  `spawn` start method (`torch.multiprocessing`, DataLoader workers).
- Eager fusion silently replaces op pairs (`add`+`relu`, `addmm`+`gelu`) and
  fused SDPA/batch-norm live in the same queue. Debug switches, undocumented in
  the README: `TORCHVULKAN_NO_FUSION=1`, `TORCHVULKAN_NO_FUSED_SDPA=1`,
  `TORCHVULKAN_NO_FUSED_BN=1`; also `TORCHVULKAN_MAX_PENDING_OPS`,
  `TORCHVULKAN_MM_SPLIT_MAX` / `TORCHVULKAN_MM_SPLIT_CUS` (split-K tuning) and
  `TORCHVULKAN_ALLOC_TRACE=1` (attribute allocations to aten ops).
- `TORCHVULKAN_VALIDATION=1` (or `=sync` for synchronization validation) enables
  the Khronos validation layer — the first thing to try on a crash or a wrong
  result. It needs the layer installed; on macOS also
  `TORCHVULKAN_SYSTEM_VULKAN=1`.
- Autotuning runs on the first sight of a shape and persists to
  `<cache dir>/tuning.txt` (`TORCHVULKAN_CACHE_DIR`, default
  `$XDG_CACHE_HOME/torchvulkan`), so cold-cache benchmark numbers include tuning.
- The reference dev machine is a 4 GB AMD Radeon Pro 5300M. Kernel heuristics, the
  fp64/bf16 fallbacks and the compact-fp16 AdamW states are shaped by that budget;
  probe `is_bf16_supported()` / device properties instead of assuming fp64 or
  bf16 compute.

## Stale docs — trust the code

- The README says optimizers with `fused=True` run on the CPU. False:
  `_fused_adam_`, `_fused_adamw_`, `_fused_sgd_` and `_fused_adagrad_` are
  implemented for PrivateUse1 in `src/api/ops/optim.cpp` (with a per-parameter
  fallback to the eager decomposition for layouts the kernel won't take).
- The README links `examples/resnet.py`; the ResNet lives in `examples/conv.py`
  and `benchmark/benchmark.py` imports `examples.conv.ResNet`.
- Several docstrings cite `experiments/...` (training profiles,
  `experiments/quantize.py` as the quant-format source of truth). That directory
  is not in the repository.

## Conventions

- C++20, standard library only. There is no formatter or linter config
  (`pyproject.toml` is build metadata, `tox.ini` runs pytest) — match the
  surrounding style instead of introducing tooling.
