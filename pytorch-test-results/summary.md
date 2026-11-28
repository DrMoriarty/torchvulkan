# PyTorch test files on vulkan (AMD Radeon RX 580 Series (RADV POLARIS10))

| file | tests | passed | failed | fallback | crashed | timeout | unsupported dtype | expected | fails on CPU too | skipped | xfailed | xpassed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| test_unary_ufuncs.py | 23611 | 22953 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 654 | 4 | 0 |
| **total** | 23611 | 22953 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 654 | 4 | 0 |

`fallback`: failed under TORCHVULKAN_STRICT=1 because an op would run on the CPU.
`unsupported dtype`: a fallback in a dtype this device can't compute in (none).
`expected`: a failure no PrivateUse1 backend can avoid (EXPECTED in this script).
`fails on CPU too`: failed on vulkan, and the same test fails (or is an expected failure) on the CPU.
