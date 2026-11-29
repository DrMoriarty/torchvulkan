# PyTorch test files on vulkan (AMD Radeon RX 580 Series (RADV POLARIS10))

| file | tests | passed | failed | fallback | crashed | timeout | unsupported dtype | expected | fails on CPU too | skipped | xfailed | xpassed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| test_binary_ufuncs.py | 13464 | 12801 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 634 | 28 | 0 |
| test_indexing.py | 199 | 197 | 0 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 |
| test_masked.py | 188 | 147 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 40 | 0 | 0 |
| test_scatter_gather_ops.py | 95 | 88 | 0 | 0 | 0 | 0 | 0 | 4 | 0 | 3 | 0 | 0 |
| test_tensor_creation_ops.py | 452 | 416 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 36 | 0 | 0 |
| test_torch.py | 833 | 700 | 0 | 0 | 0 | 0 | 0 | 19 | 0 | 114 | 0 | 0 |
| test_unary_ufuncs.py | 23611 | 22953 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 654 | 4 | 0 |
| **total** | 38842 | 37302 | 0 | 0 | 0 | 0 | 0 | 27 | 0 | 1481 | 32 | 0 |

`fallback`: failed under TORCHVULKAN_STRICT=1 because an op would run on the CPU.
`unsupported dtype`: a fallback in a dtype this device can't compute in (none).
`expected`: a failure no PrivateUse1 backend can avoid (EXPECTED in this script).
`fails on CPU too`: failed on vulkan, and the same test fails (or is an expected failure) on the CPU.

## Expected failures (tests)

- 12 the test expects the CPU's storage class off CUDA, but torch's _get_legacy_storage_class looks it up on the PrivateUse1 module (torch.vulkan.FloatStorage, ...)
- 4 the >2 GiB shapes the test sizes for 22 GB GPUs (its own comment: 'avoid OOM on CI (22GB GPUs)') can't fit 4 GB of VRAM; CUDA OOMs the same way on this card
- 2 the test reads CUDA/XPU-only device properties and raises for any other device
- 2 the test skips map_/map2_ only for CUDA tensors; torch implements them for CPU tensors alone
- 2 the test asserts every accelerator lacks complex scatter multiply (CUDA has no kernel); vulkan multiplies in source order as the CPU does, which test_scatter_gather_ops checks
- 1 PyTorch's own pow_ kernel rejects a CPU self with an accelerator exponent; the test expects that only from CUDA and XPU
- 1 the dense reference reduces one dim at a time, rounding to half between them, and lands 2 ulps (1.1e-3) from the product; the sparse result is the correctly rounded one
- 1 the test builds torch.cpu.amp.GradScaler off CUDA but expects the warning to name the device type
- 1 the test expects a lazily made scale to be a torch.FloatTensor (a CPU tensor type) on every device but CUDA
- 1 a [1, 32, 16384, 6144] bfloat16 output (6.4 GiB) next to the input and its expected copy: ~7 GiB of shapes the test sizes for large GPUs, and PyTorch skips it on CUDA for exactly this ('This UT throws an OOM error on CUDA')
