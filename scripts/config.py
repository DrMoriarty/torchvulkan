"""
Which shader variants are compiled ahead of time.

Each Kernel names a Slang module and its generic entry point; each Entry lists
the dtypes to specialise it for. One variant is built as:

    slangc ops/binary.slang -entry binary_main -specialize float32_t -specialize 4

The host looks a variant up by ShaderKey{Kernel::BINARY, dtype}. To add a
kernel, write its module in src/shaders/ops/ and add a Kernel here.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class DType:
    name:  str   # short name; part of the generated .spv filename
    slang: str   # the Slang type the entry point is specialised with
    bytes: int   # size in bytes
    aten:  tuple # the c10::ScalarType values this variant serves
    storage: bool = False  # a storage dtype: fp32 compute, 16-bit storage only


U64 = DType('u64', 'uint64_t', 8, ('UInt64',))
U32 = DType('u32', 'uint32_t', 4, ('UInt32',))
U16 = DType('u16', 'uint16_t', 2, ('UInt16',))
U8  = DType('u8',  'uint8_t',  1, ('Byte', 'Bool'))

I64 = DType('i64', 'int64_t', 8, ('Long',))
I32 = DType('i32', 'int32_t', 4, ('Int',))
I16 = DType('i16', 'int16_t', 2, ('Short',))
I8  = DType('i8',  'int8_t',  1, ('Char',))

F64 = DType('f64', 'float64_t', 8, ('Double',))
F32 = DType('f32', 'float32_t', 4, ('Float',))
F16 = DType('f16', 'float16_t', 2, ('Half',))

BF16 = DType('bf16', 'BFloat16', 2, ('BFloat16',))

# The storage-only 16-bit float dtypes (core/dtype.slang storage dtypes): raw 16-bit
# patterns, every kernel computes in float32. They serve the same aten dtypes
# as their native counterparts, so the shader manager picks between the two
# variants per device: native ones need fp16/bf16 arithmetic (shaderFloat16 /
# VK_KHR_shader_bfloat16), the storage ones need only VK_KHR_16bit_storage.
F16S = DType('f16s', 'HalfStorage', 2, ('Half',), storage=True)
BF16S = DType('bf16s', 'BFloat16Storage', 2, ('BFloat16',), storage=True)

# Weight side of the mixed-dtype GEMV (a 16-bit weight, fp32 activations and
# output): the aten tuple names the weight; the activation's aten rides
# Entry.extra_aten, so the packed ShaderKey row is (weight, Float).
F16S_MIXED = DType('f16s', 'HalfStorage', 2, ('Half',), storage=True)
BF16S_MIXED = DType('bf16s', 'BFloat16Storage', 2, ('BFloat16',), storage=True)

UNSIGNED_INTEGERS = [U64, U32, U16, U8]
SIGNED_INTEGERS = [I64, I32, I16, I8]
INTEGERS = UNSIGNED_INTEGERS + SIGNED_INTEGERS
BUILTIN_FLOATS = [F64, F32, F16]
FLOATS = BUILTIN_FLOATS + [BF16]
DTYPES = INTEGERS + FLOATS

# Kernels whose storage variants must NOT be generated: the *_wide kernels'
# 128-bit paths unpack fp16 through the f16tof32 bit-convert intrinsic, which
# is bound to the fp16 bit layout, and the native fp16 variants they pair with
# still run correctly on 16-bit-storage devices through the driver's own
# float16 lowering. The cooperative-matrix GEMMs feed the elements straight
# into OpCooperativeMatrixMulAdd, which has no storage-only element type.
STORAGE_EXCLUDED_KERNELS = {'binary_wide', 'unary_wide', 'where_wide',
                            'matmul_coop_8', 'matmul_coop_16',
                            'matmul_coop_32', 'matmul_coop_64'}

STORAGE_OF = {F16: F16S, BF16: BF16S}

BYTE_WIDTHS = [
    DType('16', 'uint4',    16, ('ComplexDouble',)),
    DType('8',  'uint64_t', 8,  ('UInt64',)),
    DType('4',  'uint32_t', 4,  ('UInt32',)),
    DType('2',  'uint16_t', 2,  ('UInt16',)),
    DType('1',  'uint8_t',  1,  ('Byte',)),
]


def vec_size(nbytes):
    """
    How many elements a thread handles per step: as many as fit in 128 bits,
    capped at 4. The host reads it from VEC_SIZE_FOR_BYTES in shader_kernels.h.
    """
    return int(min(16 / nbytes, 4))


# The integer arguments an entry point takes after its type arguments, derived
# from the dtype's size. For a pairwise entry point they come from the wider of
# the two dtypes, since both tensors are stepped by the same amount.
VALUE_ARGS = {
    'vec': vec_size,
    'wide_vec': lambda nbytes: int(min(16 / nbytes, 8)),  # full 128-bit loads
}


@dataclass(frozen=True)
class Entry:
    function: str          # the entrypoint in the kernel's module
    dtypes: list           # the dtypes to specialise it for
    value_args: tuple = () # names from VALUE_ARGS, in the order the entry point declares them
    constants: tuple = ()  # literal integer arguments that follow the value args
    pairwise: bool = False # specialise over every (src, dst) pair rather than one dtype
    # the entry point takes the dtype as its second type argument as well (a
    # two-tensor kernel like the GEMV, specialised as <activation, weight>);
    # set to the activation type to pin it while the weight dtype varies
    extra_slang: str = ''
    # the aten dtype the extra_slang type argument serves (the mixed GEMV's
    # fp32 activation) - packed as the ShaderKey's dtype2 beside the weight's
    extra_aten: tuple = ()
    # the entry point takes the dtype as its second type argument too (the
    # native GEMV specialises <activation, weight> with the same dtype)
    two_type_args: bool = False


@dataclass(frozen=True)
class Kernel:
    name: str
    module: str # path relative to src/shaders
    entries: list 


KERNELS = [
    Kernel('binary', 'ops/binary.slang', [
        Entry('binary_main', DTYPES, ('vec',)),
    ]),
    Kernel('unary', 'ops/unary.slang', [
        Entry('unary_main', DTYPES, ('vec',)),
    ]),
    # wide fp16 pointwise variants (A1, training_speedup.md): full 128-bit
    # uint4 loads/stores = 8 halfs per access instead of VEC_SIZE scalar
    # 2-byte ones; the host routes only contiguous, 16-byte-aligned shapes
    Kernel('binary_wide', 'ops/binary.slang', [
        Entry('binary_main', [F16], ('wide_vec',)),
    ]),
    Kernel('unary_wide', 'ops/unary.slang', [
        Entry('unary_main', [F16], ('wide_vec',)),
    ]),
    Kernel('compare', 'ops/compare.slang', [
        Entry('compare_main', DTYPES, ('vec',)),
    ]),
    Kernel('integer_binary', 'ops/integer_binary.slang', [
        Entry('integer_binary_main', INTEGERS),
    ]),
    Kernel('special', 'ops/special.slang', [
        Entry('special_main', FLOATS),
    ]),
    Kernel('fill', 'ops/fill.slang', [
        Entry('fill_main', DTYPES, ('vec',)),
    ]),
    Kernel('where', 'ops/where.slang', [
        Entry('where_main', DTYPES),
    ]),
    Kernel('where_wide', 'ops/where.slang', [
        Entry('where_main_w', [F16], ('wide_vec',)),
    ]),
    Kernel('addc', 'ops/addc.slang', [
        Entry('addc_main', DTYPES),
    ]),
    Kernel('reduce', 'ops/reduce.slang', [
        Entry('reduce_main', DTYPES),
    ]),
    Kernel('reduce_subgroup', 'ops/reduce_subgroup.slang', [
        Entry('reduce_subgroup_main', [F32, F16]),
    ]),
    Kernel('arg_reduce', 'ops/arg_reduce.slang', [
        Entry('arg_reduce_main', DTYPES),
    ]),
    # two-phase tree sum/prod/amax/amin for long reduce dims on contiguous
    # fp16/fp32 (full-tensor sum, batch_norm train stats, wgrad chains): the
    # base reduce scans per-thread chunks with uncoalesced lanes (~4 GB/s);
    # fp32 accumulation for every input dtype, partials/output fp32 (A2,
    # training_speedup.md)
    Kernel('reduce_tree', 'ops/reduce_tree.slang', [
        Entry('reduce_tree_main', [F16, F32]),
    ]),
    # fused native batch_norm train fwd / backward (A4, training_speedup.md):
    # three kernels per call instead of the 15-20-kernel aten composition.
    # bn_partials: per (channel, chunk) fp32 (sum, sumsq) [fwd] or
    # (sum_dy, sum_dy*xhat) [backward]; bn_finalize: per-channel fold -> mean/
    # rstd/saves/running stats [fwd, T = running dtype] or grad_bias/grad_weight
    # [backward, T = parameter dtype]; bn_apply: normalization / grad_input.
    Kernel('bn_partials', 'ops/batch_norm.slang', [
        Entry('bn_partials_main', [F16, F32]),
    ]),
    Kernel('bn_finalize', 'ops/batch_norm.slang', [
        Entry('bn_finalize_main', [F16, F32]),
    ]),
    Kernel('bn_apply', 'ops/batch_norm.slang', [
        Entry('bn_apply_main', [F16, F32]),
    ]),
    Kernel('scan', 'ops/scan.slang', [
        Entry('scan_main', DTYPES),
    ]),
    Kernel('scan_arg', 'ops/scan_arg.slang', [
        Entry('scan_arg_main', DTYPES),
    ]),
    Kernel('nllloss', 'ops/nllloss.slang', [
        Entry('nllloss_main', FLOATS),
    ]),
    Kernel('copy', 'ops/copy.slang', [
        Entry('copy_main', BYTE_WIDTHS),
    ]),
    # wide strided copy for 2-byte element tensors: uint4 loads/stores along a
    # contiguous innermost dimension (host-checked strides and alignment)
    Kernel('copy_wide', 'ops/copy.slang', [
        Entry('copy_main_w', [U16], ()),
    ]),
    Kernel('index_gather', 'ops/index_gather.slang', [
        Entry('index_gather_main', BYTE_WIDTHS),
    ]),
    Kernel('embedding_backward', 'ops/embedding_backward.slang', [
        Entry('embedding_backward_main', FLOATS),
    ]),
    Kernel('sort', 'ops/sort.slang', [
        Entry('sort_main', DTYPES),
    ]),
    Kernel('scatter', 'ops/scatter.slang', [
        Entry('scatter_main', DTYPES),
    ]),
    Kernel('searchsorted', 'ops/searchsorted.slang', [
        Entry('searchsorted_main', DTYPES),
    ]),
    Kernel('pool', 'ops/pool.slang', [
        Entry('pool_main', DTYPES),
    ]),
    Kernel('resample', 'ops/resample.slang', [
        Entry('resample_main', [F64, F32]),
    ]),
    Kernel('resample_u8', 'ops/resample_u8.slang', [
        Entry('resample_u8_main', [U8]),
    ]),
    Kernel('grid_sample', 'ops/grid_sample.slang', [
        Entry('grid_sample_main', [F64, F32]),
    ]),
    Kernel('ctc', 'ops/ctc.slang', [
        Entry('ctc_main', [F64, F32]),
    ]),
    Kernel('cholesky', 'ops/cholesky.slang', [
        Entry('cholesky_main', [F64, F32]),
    ]),
    Kernel('lu', 'ops/lu.slang', [
        Entry('lu_main', [F64, F32]),
    ]),
    Kernel('triangular_solve', 'ops/triangular_solve.slang', [
        Entry('triangular_solve_main', [F64, F32]),
    ]),
    Kernel('householder', 'ops/householder.slang', [
        Entry('householder_main', [F64, F32]),
    ]),
    Kernel('jacobi', 'ops/jacobi.slang', [
        Entry('jacobi_main', [F64, F32]),
    ]),
    Kernel('ldl', 'ops/ldl.slang', [
        Entry('ldl_main', [F64, F32]),
    ]),
    Kernel('eig', 'ops/eig.slang', [
        Entry('eig_main', [F64, F32]),
    ]),
    Kernel('complex_arc', 'ops/complex_arc.slang', [
        Entry('complex_arc_main', [F32]),
    ]),
    Kernel('fft', 'ops/fft.slang', [
        Entry('fft_main', [F64, F32]),
    ]),
    Kernel('cast', 'ops/cast.slang', [
        Entry('cast_main', DTYPES, ('vec',), pairwise=True),
    ]),
    Kernel('matmul_simd_128', 'ops/matmul_simd.slang', [
        Entry('matmul_simd_main', [d for d in DTYPES if d.bytes < 8], ('vec',), constants=(128,), two_type_args=True),
    ]),
    Kernel('matmul_simd_64', 'ops/matmul_simd.slang', [
        Entry('matmul_simd_main', DTYPES, ('vec',), constants=(64,), two_type_args=True),
    ]),
    # short-M variant: a 32-row tile keeps the row waste down when M is far below
    # the 128-row tile (a 1-row prefill or a short prompt), where the arithmetic
    # of the taller tile is 4-8x the useful work
    Kernel('matmul_simd_32', 'ops/matmul_simd.slang', [
        Entry('matmul_simd_main', [d for d in DTYPES if d.bytes < 8], ('vec',), constants=(32,), two_type_args=True),
    ]),
    # shortest-M variant: a 16-row tile, for the M = 1..16 rows of a short prompt
    # (the 128-row tile computes 8x the useful work there)
    Kernel('matmul_simd_16', 'ops/matmul_simd.slang', [
        Entry('matmul_simd_main', [d for d in DTYPES if d.bytes < 8], ('vec',), constants=(16,), two_type_args=True),
    ]),
    # mixed-dtype prefill GEMM: a 16-bit-storage weight (raw bits, dequantized
    # to fp32 in registers) beside fp32 activations, bias and output — the tile
    # counterpart of matmul_gemv_mixed. Separate kernel names because the variant
    # id (kernel + dtype pair) would collide with the plain variants' own storage
    # dtypes; the weight side is the key dtype, fp32 activations ride dtype2.
    Kernel('matmul_simd_mixed_128', 'ops/matmul_simd.slang', [
        Entry('matmul_simd_main', [F16S_MIXED], ('vec',), extra_slang='float32_t', extra_aten=('Float',), constants=(128,)),
        Entry('matmul_simd_main', [BF16S_MIXED], ('vec',), extra_slang='float32_t', extra_aten=('Float',), constants=(128,)),
    ]),
    Kernel('matmul_simd_mixed_64', 'ops/matmul_simd.slang', [
        Entry('matmul_simd_main', [F16S_MIXED], ('vec',), extra_slang='float32_t', extra_aten=('Float',), constants=(64,)),
        Entry('matmul_simd_main', [BF16S_MIXED], ('vec',), extra_slang='float32_t', extra_aten=('Float',), constants=(64,)),
    ]),
    Kernel('matmul_simd_mixed_32', 'ops/matmul_simd.slang', [
        Entry('matmul_simd_main', [F16S_MIXED], ('vec',), extra_slang='float32_t', extra_aten=('Float',), constants=(32,)),
        Entry('matmul_simd_main', [BF16S_MIXED], ('vec',), extra_slang='float32_t', extra_aten=('Float',), constants=(32,)),
    ]),
    Kernel('matmul_simd_mixed_16', 'ops/matmul_simd.slang', [
        Entry('matmul_simd_main', [F16S_MIXED], ('vec',), extra_slang='float32_t', extra_aten=('Float',), constants=(16,)),
        Entry('matmul_simd_main', [BF16S_MIXED], ('vec',), extra_slang='float32_t', extra_aten=('Float',), constants=(16,)),
    ]),
    Kernel('matmul_gemv', 'ops/matmul_gemv.slang', [
        Entry('matmul_gemv_main', FLOATS, ('wide_vec',), two_type_args=True),
    ]),
    # mixed-dtype decode GEMV: a 16-bit-storage weight (raw bits, dequantized
    # to fp32 in registers), fp32 activations, bias and output. Halves the
    # decode weight traffic with no fp32 weight copy and no fp16 arithmetic.
    # WV is the activation vector width (4 x fp32); the weight side walks the
    # same bytes through vector<uint16_t, WV> loads.
    Kernel('matmul_gemv_mixed', 'ops/matmul_gemv.slang', [
        Entry('matmul_gemv_main', [F16S_MIXED], (), extra_slang='float32_t', extra_aten=('Float',), constants=(4,)),
        Entry('matmul_gemv_main', [BF16S_MIXED], (), extra_slang='float32_t', extra_aten=('Float',), constants=(4,)),
    ]),
    # streaming kernels for the small-M shapes the tile grid cannot fill (see
    # the module comment in ops/matmul_skinny.slang): one wave covers
    # lanes*VEC consecutive columns and walks k, so the wave count scales with
    # the K split instead of stalling at a handful of column tiles. SKINNY_M is
    # a compile-time bound because the accumulator registers cannot be indexed
    # dynamically on GCN; the host routes M <= 4 / 8 / 16 to the matching variant.
    Kernel('matmul_skinny_4', 'ops/matmul_skinny.slang', [
        Entry('matmul_skinny_main', [d for d in FLOATS if d.bytes < 8], ('vec',), constants=(4,)),
    ]),
    Kernel('matmul_skinny_8', 'ops/matmul_skinny.slang', [
        Entry('matmul_skinny_main', [d for d in FLOATS if d.bytes < 8], ('vec',), constants=(8,)),
    ]),
    Kernel('matmul_skinny_16', 'ops/matmul_skinny.slang', [
        Entry('matmul_skinny_main', [d for d in FLOATS if d.bytes < 8], ('vec',), constants=(16,)),
    ]),
    # the [N, K] -> [K, N] transpose that lets the row-major loaders (the skinny
    # kernel and the tile kernels' aligned path) serve an nn.Linear weight: the
    # cache in api/ops/transposed_weight.h runs it once per weight buffer
    Kernel('transpose_weight', 'ops/matmul_skinny.slang', [
        Entry('transpose_weight_main', [d for d in FLOATS if d.bytes < 8], ('vec',)),
    ]),
    # fused residual add + relu (training hotpath, resnet's `relu(out + shortcut)`):
    # one kernel, two outputs — the pre-activation (relu's backward needs it) and
    # the activated result
    Kernel('add_relu', 'ops/add_relu.slang', [
        Entry('add_relu_main', [F16, F32]),
    ]),
    # weight-only quantized GEMV (M == 1): fp16/fp32 activations, int8/int4/NF4
    # weights dequantized in registers; PACK is the payload tag: 8 = int8 byte,
    # 4 = int4 nibble (+ per-group zero point), 2 = NF4 nibble (codebook lookup,
    # same nibble layout as int4)
    Kernel('quant_gemv_w8', 'ops/quant_gemv.slang', [
        Entry('quant_gemv_main', [F16, F32], (), constants=(8,)),
    ]),
    Kernel('quant_gemv_w4', 'ops/quant_gemv.slang', [
        Entry('quant_gemv_main', [F16, F32], (), constants=(4,)),
    ]),
    Kernel('quant_gemv_nf4', 'ops/quant_gemv.slang', [
        Entry('quant_gemv_main', [F16, F32], (), constants=(2,)),
    ]),
    # fused RMSNorm (statistics in fp32, one subgroup per row, weight applied
    # in-kernel) and fused rotate-half RoPE for precomputed full-size tables:
    # one kernel instead of the 9- and 4-kernel aten compositions
    # two-phase tree argmax/argmin for long reduce dims (vocab-size argmax in
    # LLM decode): the base arg_reduce scans sequentially with one thread and
    # costs ~30 ms on a 151936-element fp16 row
    Kernel('arg_reduce_tree', 'ops/arg_reduce_tree.slang', [
        Entry('arg_reduce_tree_main', [F16, F32]),
    ]),
    Kernel('rms_norm', 'ops/rms_norm.slang', [
        Entry('rms_norm_main', [F16, BF16, F32]),
    ]),
    # fused residual-add + RMSNorm with two outputs (sum + normed row) for the
    # decode hotpath: one kernel instead of aten add + rms_norm
    Kernel('rms_norm_add', 'ops/rms_norm.slang', [
        Entry('rms_norm_add_main', [F16, BF16, F32]),
    ]),
    Kernel('rope_half', 'ops/rope_half.slang', [
        Entry('rope_half_main', [F16, BF16, F32]),
    ]),
    # fused per-row RMSNorm + rotate-half RoPE (decode QK stage): one workgroup
    # of 128 threads per row, rrms in fp32 через groupshared-редукцию
    Kernel('rms_rope', 'ops/rms_rope.slang', [
        Entry('rms_rope_main', [F16, BF16, F32]),
    ]),
    # fused decode attention (T == 1, GQA): QK^T + softmax + P·V in one kernel,
    # one workgroup of 128 threads per output row, scores in groupshared memory
    # (cap 4096); WG is a compile-time constant (phase-B reductions walk it)
    Kernel('attn_decode', 'ops/attn_decode.slang', [
        Entry('attn_decode_main', [F16, BF16, F32], (), constants=(128,)),
    ]),
    # fused causal SDPA (training path, A5): fwd = QK^T + softmax + P·V одним
    # кернелом (один WG на R q-строк, двухпроходный streaming-softmax) + P в
    # глобальной памяти; backward — rowdot/dS-хелперы + четыре GEMM'а на
    # обычном matmul (fused-бэкворд проиграл GEMM'ам на 5300M, см. §9).
    # WG — compile-time константа
    Kernel('sdpa_fwd', 'ops/sdpa.slang', [
        # R = 8 строк на workgroup (row-tiling); должно совпадать с
        # SDPA_ROWS_R в src/api/ops/sdpa.cpp
        Entry('sdpa_fwd_main', [F16, BF16, F32], (), constants=(128, 8)),
    ]),
    # inference SDPA: то же row-tiling, но ОДИН проход — сырые скоры диапазона
    # ключей сплита кэшируются в groupshared, поэтому K читается один раз
    # (трафик 2*S*hd на тайл вместо 3*S*hd), probs не материализуются.
    # SCAP = максимум ключей на сплит (ёмкость groupshared-буфера скоров):
    # хост режет диапазон ключей на куски <= SCAP и сводит их sdpa_combine.
    # Константы (WG, R, SCAP) должны совпадать с SDPA_FLASH_* в sdpa.cpp.
    Kernel('sdpa_flash', 'ops/sdpa_flash.slang', [
        Entry('sdpa_flash_main', [F16, BF16, F32], (), constants=(128, 8, 512)),
    ]),
    Kernel('sdpa_rowdot', 'ops/sdpa.slang', [
        Entry('sdpa_rowdot_main', [F16, BF16, F32]),
    ]),
    # split-KV combine для sdpa_fwd (decode / короткие L): сводит частичные
    # выходы сплитов по online-softmax правилу
    Kernel('sdpa_combine', 'ops/sdpa.slang', [
        Entry('sdpa_combine_main', [F16, BF16, F32]),
    ]),
    Kernel('sdpa_ds', 'ops/sdpa.slang', [
        Entry('sdpa_ds_main', [F16, BF16, F32]),
    ]),
    Kernel('conv_128', 'ops/conv.slang', [
        Entry('conv_main', [d for d in FLOATS if d.bytes < 8], ('vec',), constants=(128,)),
    ]),
    Kernel('conv_64', 'ops/conv.slang', [
        Entry('conv_main', FLOATS, ('vec',), constants=(64,)),
    ]),
    Kernel('matmul_coop_8', 'ops/matmul_coop.slang', [
        Entry('matmul_coop_main', DTYPES, ('vec',), constants=(8,)),
    ]),
    Kernel('matmul_coop_16', 'ops/matmul_coop.slang', [
        Entry('matmul_coop_main', DTYPES, ('vec',), constants=(16,)),
    ]),
    Kernel('matmul_coop_32', 'ops/matmul_coop.slang', [
        Entry('matmul_coop_main', DTYPES, ('vec',), constants=(32,)),
    ]),
    Kernel('matmul_coop_64', 'ops/matmul_coop.slang', [
        Entry('matmul_coop_main', DTYPES, ('vec',), constants=(64,)),
    ]),
    Kernel('random', 'ops/random.slang', [
        Entry('random_main', DTYPES, ('vec',)),
    ]),
    Kernel('dropout', 'ops/dropout.slang', [
        Entry('dropout_main', FLOATS, ('vec',)),
    ]),
    Kernel('multinomial', 'ops/multinomial.slang', [
        Entry('multinomial_main', [F64, F32]),
    ]),
    Kernel('distribution', 'ops/distribution.slang', [
        Entry('distribution_main', FLOATS),
    ]),
    # fused RMSNorm train-path (fwd + backward; experiments/lfm2_train_profile.md
    # приоритет 1): fwd — 1 кернел (статистика fp32 + нормализация + вес +
    # сохранённый rrms), backward — 2 кернела (grad_x + построчные члены grad_w,
    # затем свёртка dw по строкам). 3 диспетча вместо ~18 fwd+bwd.
    Kernel('rms_norm_train', 'ops/rms_norm.slang', [
        Entry('rms_norm_train_main', [F16, F32]),
    ]),
    Kernel('rms_norm_bwd', 'ops/rms_norm_bwd.slang', [
        Entry('rms_norm_bwd_main', [F16, F32]),
    ]),
    # fused train-path cross-entropy (lm_head, experiments/lfm2_train_profile.md
    # приоритет 2): fwd — GEMM логитов (единственная materialизация [rows, V],
    # fp16) + кернел max/sum-exp, воспроизводящий ПОРЯДОК суммирования
    # reduce_tree (бит-в-бит с aten log_softmax), с gather'ом target-logit и
    # построчным loss; backward — кернел grad_logits поверх сохранённых логитов
    # (in place) + два обычных aten-mm (grad_h, grad_W). 5 диспетчей на fwd+bwd
    # вместо ~15, без fp32-копий [rows, V]. WG ce_lse — compile-time константа,
    # равная tree_wg reduce.cpp (128): определяет порядок суммирования
    Kernel('ce_lse', 'ops/cross_entropy.slang', [
        Entry('ce_lse_main', [F16, F32], (), constants=(128,)),
    ]),
    Kernel('ce_transpose', 'ops/cross_entropy.slang', [
        Entry('ce_transpose_main', [F16, F32]),
    ]),
    Kernel('ce_shift', 'ops/cross_entropy.slang', [
        Entry('ce_shift_main', [F16, F32], (), constants=(256,)),
    ]),
    Kernel('ce_grad', 'ops/cross_entropy.slang', [
        Entry('ce_grad_main', [F16, F32], (), constants=(256,)),
    ]),
    # fused train-path rotate-half RoPE (experiments/lfm2_train_profile.md
    # приоритет 3): fwd — 1 кернел (q и k одним диспатчем), backward — 1 кернел
    # (rotate-half — знаковая перестановка, grad_x = g*cos - P(g)*sin);
    # 2 диспетча на fwd+bwd вместо ~14-17. Автоград-пара и патчер
    # apply_rotary_pos_emb — torchvulkan/fused_train.py
    Kernel('rope_train_fwd', 'ops/rope_train.slang', [
        Entry('rope_train_fwd_main', [F16, BF16, F32]),
    ]),
    Kernel('rope_train_bwd', 'ops/rope_train.slang', [
        Entry('rope_train_bwd_main', [F16, F32]),
    ]),
    # fused train-path depthwise causal conv1d of the LFM2 short-conv layers
    # (experiments/lfm2_train_profile.md приоритет 4): fwd — 1 кернел поверх
    # in_proj-выхода [B, T, 3C] (gate*B*x -> conv -> *C без транспон/копий);
    # backward — кернел grad по трём чанкам proj + кернел wgrad-партиалов
    # (свёртка по batch — aten sum). WG — compile-time константа (256)
    Kernel('dwconv_train_fwd', 'ops/dwconv_train.slang', [
        Entry('dwconv_fwd_main', [F16, BF16, F32], (), constants=(256,)),
    ]),
    Kernel('dwconv_train_bwd', 'ops/dwconv_train.slang', [
        Entry('dwconv_bwd_main', [F16, F32], (), constants=(256,)),
    ]),
    Kernel('dwconv_wgrad', 'ops/dwconv_train.slang', [
        Entry('dwconv_wgrad_main', [F16, F32], (), constants=(256,)),
    ]),
    # fused decode-path depthwise causal conv1d update of the LFM2 short-conv
    # layers: one kernel consumes the in_proj output [B, 1, 3C] in place, sums
    # the conv window over the last k entries of the conv-state ring, shifts the
    # ring in place and writes the C_chunk-mixed output — replacing the
    # transformers causal_conv1d_update fallback (cat + copy_ + conv1d + slice +
    # mul, ~8 aten dispatches over ~4 KB per layer). WG — compile-time
    # константа (256), как у dwconv_train_*
    Kernel('dwconv_decode', 'ops/dwconv_decode.slang', [
        Entry('dwconv_decode_main', [F16, BF16, F32], (), constants=(256,)),
    ]),
    # fused AdamW/Adam optimizer step (experiments/lfm2_train_profile.md
    # приоритет 5): один flat-кернел обновляет param/m/v in place — 1 диспетч
    # на параметр вместо ~6 aten-опов eager-декомпозиции _fused_adamw_.
    # Типы парные: T — param/grad/m, U — v; компактный вариант под 4 ГБ VRAM —
    # T=fp16, U=fp32 (v в fp16 уходит под floor при g^2 ~ 1e-8 и denom
    # схлопывается в eps -> гигантские шаги, см. adamw.slang). Математика в
    # fp32 регистрах, bias-коррекции с хоста (fp64). 256 — compile-time
    # константа workgroup'а (как у dwconv)
    Kernel('adamw', 'ops/adamw.slang', [
        Entry('adamw_main', [F16, F32], (), pairwise=True, constants=(256,)),
    ]),
]
