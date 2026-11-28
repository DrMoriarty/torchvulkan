#include <torch/extension.h>
#include <c10/core/MemoryFormat.h>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include "vulkan/memory.h"
#include "vulkan/vulkan_context.h"
#include "vulkan/allocator.h"
#include "api/ops/helpers.h"
#include "api/ops/internal.h"
#include "api/ops/fusion.h"
#include "api/ops/transposed_weight.h"
#include "api/fallback.h"

namespace {

using torchvulkan::FusionOpSpan;

enum class MatmulActivation : uint32_t
{
    NONE = 0,
    RELU = 1,
    GELU = 2,
    // dual-output training epilogue (training_speedup.md Б1): the raw GEMM
    // result (+bias) lands in the pre-activation buffer (the addmm output the
    // backward's gelu_backward needs) and gelu of it in the output
    GELU_SAVE_PRE = 3,
};

struct MatmulOperands {
    at::Tensor self_b;
    at::Tensor other_b;
    at::Tensor bias_b;
};

// at::result_type goes through the dispatcher twice per matmul; the decode
// GEMVs (and most matmuls) have equal operand dtypes, so short-circuit that
// hot case and only pay the dispatch when a promotion is actually needed.
static inline c10::ScalarType matmul_result_type(const at::Tensor& a, const at::Tensor& b)
{
    return a.scalar_type() == b.scalar_type() ? a.scalar_type() : at::result_type(a, b);
}

// same idea for the operand casts: to() on an already-promoted tensor is a
// no-op dispatch, so skip it when the dtype already matches
static inline at::Tensor to_promoted(const at::Tensor& t, c10::ScalarType promoted_type)
{
    return t.scalar_type() == promoted_type ? t : t.to(promoted_type);
}

// prepare batched operand views for matmul, handling 2D inputs and optional bias.
MatmulOperands prepare_matmul_operands(
    const at::Tensor& self,
    const at::Tensor& other,
    const at::Tensor& bias_,
    bool has_bias,
    c10::ScalarType promoted_type,
    uint32_t M, uint32_t K, uint32_t N,
    int64_t B,
    const std::vector<int64_t>& batch_shape,
    c10::ScalarType other_type = c10::ScalarType::Undefined) // Undefined promotes to the activation dtype
{
    MatmulOperands result;

    if (self.dim() == 2 && other.dim() == 2) 
    {
        result.self_b = to_promoted(self, promoted_type).unsqueeze(0);
        result.other_b = other_type == c10::ScalarType::Undefined
            ? to_promoted(other, result.self_b.scalar_type()).unsqueeze(0)
            : to_promoted(other, other_type).unsqueeze(0);

        if (!has_bias) {
            result.bias_b = bias_;
            return result;
        }

        at::Tensor bias_2d = bias_.to(result.self_b.options());
        if (bias_2d.dim() != 2 || bias_2d.size(0) != (int64_t)M || bias_2d.size(1) != (int64_t)N) {
            bias_2d = bias_2d.expand({(int64_t)M, (int64_t)N});
        }
        result.bias_b = bias_2d.unsqueeze(0);
        return result;
    }

    std::vector<int64_t> self_expand_shape(batch_shape);
    self_expand_shape.push_back(M);
    self_expand_shape.push_back(K);

    std::vector<int64_t> other_expand_shape(batch_shape);
    other_expand_shape.push_back(K);
    other_expand_shape.push_back(N);

    result.self_b = to_promoted(self, promoted_type).expand(self_expand_shape).reshape({B, (int64_t)M, (int64_t)K});
    result.other_b = other_type == c10::ScalarType::Undefined
        ? to_promoted(other, result.self_b.scalar_type()).expand(other_expand_shape).reshape({B, (int64_t)K, (int64_t)N})
        : to_promoted(other, other_type).expand(other_expand_shape).reshape({B, (int64_t)K, (int64_t)N});

    if (!has_bias) {
        result.bias_b = bias_;
        return result;
    }

    std::vector<int64_t> bias_expand_shape(batch_shape);
    bias_expand_shape.push_back(M);
    bias_expand_shape.push_back(N);
    result.bias_b = bias_.to(result.self_b.options()).expand(bias_expand_shape).reshape({B, (int64_t)M, (int64_t)N});
    return result;
}

at::Tensor apply_matmul_activation(
    const at::Tensor& out,
    MatmulActivation activation)
{
    switch (activation)
    {
        case MatmulActivation::RELU: return at::relu(out);
        case MatmulActivation::GELU: return at::gelu(out);
        case MatmulActivation::GELU_SAVE_PRE: TORCH_CHECK(false, "torchvulkan [ERROR]: the dual-output gelu epilogue has no post-application form.");
        default: return out;
    }
}

c10::ScalarType matmul_accumulate_dtype(c10::ScalarType dtype)
{
    return (dtype == at::kHalf || dtype == at::kBFloat16) ? at::kFloat : dtype;
}

struct MatmulShape {
    at::Tensor self;
    at::Tensor other;
    bool self_unsqueezed = false;
    bool other_unsqueezed = false;
    bool mixed_pair = false;
    uint32_t M = 0, K = 0, N = 0;
    int64_t B = 1;
    std::vector<int64_t> batch_shape;
    std::vector<int64_t> out_shape;
};

MatmulShape get_matmul_shape(const at::Tensor& self_, const at::Tensor& other_)
{
    MatmulShape shape;
    shape.self = self_;
    shape.other = other_;
    if (shape.self.dim() < 2) {
        shape.self = shape.self.unsqueeze(0);
        shape.self_unsqueezed = true;
    }
    if (shape.other.dim() < 2) {
        shape.other = shape.other.unsqueeze(1);
        shape.other_unsqueezed = true;
    }

    TORCH_CHECK(shape.self.size(-1) == shape.other.size(-2), "mat1 and mat2 shapes cannot be multiplied (", shape.self.size(-2), "x", shape.self.size(-1),
        " and ", shape.other.size(-2), "x", shape.other.size(-1), ")");

    shape.M = static_cast<uint32_t>(shape.self.size(-2));
    shape.K = static_cast<uint32_t>(shape.self.size(-1));
    shape.N = static_cast<uint32_t>(shape.other.size(-1));

    // mixed inference pair (fp32 activations, 16-bit-storage weight): the raw
    // weight bits are read by the GEMV and the tile kernels and dequantized to
    // fp32 in registers, so no fp32 weight copy is ever made. The pair may also
    // flow into the equal-dtype paths (linear's per-parameter fallback, the CPU
    // fallback); mm_vulkan routes it by what the device actually has.
    const bool mixed_pair = shape.self.scalar_type() == at::kFloat &&
        (shape.other.scalar_type() == at::kHalf || shape.other.scalar_type() == at::kBFloat16);
    shape.mixed_pair = mixed_pair;
    TORCH_CHECK(shape.self.scalar_type() == shape.other.scalar_type() || mixed_pair,
        "expected m1 and m2 to have the same dtype, but got: ",
        shape.self.dtype().name(), " != ", shape.other.dtype().name());

    at::IntArrayRef self_batch = shape.self.sizes().slice(0, shape.self.dim() - 2);
    at::IntArrayRef other_batch = shape.other.sizes().slice(0, shape.other.dim() - 2);
    shape.batch_shape = at::infer_size(self_batch, other_batch);
    for (int64_t s : shape.batch_shape) shape.B *= s;

    shape.out_shape = shape.batch_shape;
    shape.out_shape.push_back(shape.M);
    shape.out_shape.push_back(shape.N);
    return shape;
}

at::Tensor finish_matmul_output(const at::Tensor& out, const MatmulShape& shape)
{
    at::Tensor result = out.reshape(shape.out_shape);
    if (shape.self_unsqueezed && shape.other_unsqueezed) return result.squeeze(-1).squeeze(-1);
    if (shape.self_unsqueezed) return result.squeeze(-2);
    if (shape.other_unsqueezed) return result.squeeze(-1);
    return result;
}

bool fits_matmul_indexing(const MatmulOperands& ops, const at::Tensor& out)
{
    return fits_32bit_indexing({ops.self_b, ops.other_b, ops.bias_b, out});
}

// dedicated GEMV kernel for matmuls with a single output row. The general GEMM
// kernels are tile-based and starve the memory pipeline on M == 1. The weight
// layout picks the streaming pattern (see matmul_gemv.slang): a k-contiguous
// weight gets one subgroup per output column with 16-byte vector loads along k
// (LAYOUT 1, or LAYOUT 4 when splitting K across the workgroup's waves keeps
// more SIMDs busy), a row-major weight gets one lane per output column so a
// wave instruction reads consecutive columns, and only non-contiguous weights
// fall back to the scalar column walk. The batch rides the grid's z dimension,
// so batched M == 1 matmuls (bmm) route here too.
//
// out_override (optional) routes the result into a caller-provided [B, 1, N]
// tensor instead of a fresh allocation - that is what mv/addmv.out use to
// write their result without the composite's mul-by-alpha and copy-back
// dispatches. finish=false returns that raw [B, 1, N] tensor so a caller can
// apply its own output shape (it is only valid together with out_override).
at::Tensor dispatch_matmul_gemv_shader(
    const at::Tensor& self_,
    const at::Tensor& other_,
    const at::Tensor& bias_,
    const at::Scalar& alpha,
    const at::Scalar& beta,
    MatmulActivation activation,
    std::function<at::Tensor()> cpu_fallback,
    const at::Tensor& out_override = at::Tensor(),
    bool finish = true)
{
    constexpr uint32_t WG = 128;

    uint32_t has_bias = (bias_.defined() && beta.toDouble() != 0.0) ? 1 : 0;
    MatmulShape shape = get_matmul_shape(self_, other_);
    uint32_t K = shape.K, N = shape.N;
    int64_t B = shape.B;

    DeviceContext* device = get_device_context(self_);
    c10::ScalarType result_dtype = matmul_result_type(shape.self, shape.other);
    // mixed-dtype decode GEMV: fp32 activations/bias/output with a 16-bit
    // storage weight. The weight keeps its dtype - no fp32 copy is ever
    // materialized, which is the whole point: the kernel reads the raw bf16/
    // fp16 patterns and dequantizes to float32 in registers, halving the
    // decode weight traffic without a storage-only device needing fp16 math.
    const bool mixed = result_dtype == at::kFloat &&
        (shape.other.scalar_type() == at::kHalf || shape.other.scalar_type() == at::kBFloat16) &&
        device->support_16bit_storage;
    if (!is_dtype_supported(device, result_dtype)) {
        TORCHVULKAN_FALLBACK("A ", result_dtype, " GEMV can't run on the Vulkan device. Falling back to CPU.");
        return cpu_fallback();
    }
    if (mixed && !is_dtype_supported(device, shape.other.scalar_type())) {
        TORCHVULKAN_FALLBACK("A ", shape.other.scalar_type(), "-weight GEMV can't run on the Vulkan device. Falling back to CPU.");
        return cpu_fallback();
    }

    c10::ScalarType compute_type = matmul_accumulate_dtype(result_dtype);

    TORCH_CHECK(
        activation != MatmulActivation::GELU || at::isFloatingType(result_dtype),
        "torchvulkan [ERROR]: gelu is only defined for floating point matmuls, not ", result_dtype
    );

    MatmulOperands ops = prepare_matmul_operands(shape.self, shape.other, bias_, has_bias, result_dtype, 1, K, N, B, shape.batch_shape,
        mixed ? shape.other.scalar_type() : c10::ScalarType::Undefined);
    at::Tensor out = out_override.defined()
        ? out_override.unsqueeze(0).unsqueeze(1)
        : at::empty({B, 1, N}, ops.self_b.options());

    if (N == 0 || B == 0) return finish_matmul_output(out, shape);
    if (K == 0) {
        at::Tensor result = has_bias ? (ops.bias_b * beta) : out.zero_();
        return finish_matmul_output(apply_matmul_activation(result, activation), shape);
    }
    if (!fits_matmul_indexing(ops, out)) {
        TORCHVULKAN_FALLBACK("A GEMV is too large for 32-bit indexing. Falling back to CPU.");
        return cpu_fallback();
    }
    if (WG > device->properties.limits.maxComputeWorkGroupInvocations) {
        TORCHVULKAN_FALLBACK("The GEMV workgroup of ", WG, " exceeds the device limit. Falling back to CPU.");
        return cpu_fallback();
    }

    // weight layout modes, matching the LAYOUT specialization constant in
    // matmul_gemv.slang: 0 = arbitrary strides (scalar, column-wise reads),
    // 1 = k-contiguous weight (the nn.Linear weight.t() case: one subgroup per
    // output column, 16-byte vector loads along k), 2 = n-contiguous weight
    // (the torch.mm M == 1 case: one lane per output column, coalesced reads along
    // the row, K split across the workgroup's waves), 4 = k-contiguous weight
    // with K split across the workgroup's waves (small-N shapes: the per-column
    // grid leaves every SIMD with a handful of waves and half the streaming rate;
    // the split multiplies the wave count by WG/lanes)
    constexpr uint32_t MAX_WAVES = 16; // must match matmul_gemv.slang
    constexpr uint32_t MAX_LANES = 64;

    const uint32_t subgroup = device->default_subgroup_size;
    const uint32_t wv = std::min<uint32_t>(16 / c10::elementSize(result_dtype), 8);
    auto aligned_16b = [](const at::Tensor& t) { return get_tensor_address(t) % 16 == 0; };
    auto batch_aligned = [&](const at::Tensor& t) { return B <= 1 || t.stride(0) % wv == 0; };
    auto subgroups_ok = [&]() {
        return subgroup > 0 && subgroup <= WG && WG % subgroup == 0;
    };
    // LAYOUT 1/4 read each column through vector loads: the 16-byte base
    // alignment plus the wv-multiple strides keep every wide access aligned
    auto k_contiguous = [&]() {
        return subgroups_ok() &&
            ops.other_b.stride(1) == 1 && ops.other_b.stride(2) % wv == 0 &&
            ops.self_b.stride(2) == 1 &&
            aligned_16b(ops.self_b) && aligned_16b(ops.other_b) &&
            batch_aligned(ops.self_b) && batch_aligned(ops.other_b);
    };

    uint32_t layout = 0;
    if (k_contiguous()) {
        layout = 1;
        // the wave-count starvation heuristic: the one-subgroup-per-column
        // grid gives N waves in total. Once the per-column work is shallow
        // enough to split (K >= two subgroup steps per wave) and N is small
        // enough that more waves still help, split K across the workgroup.
        // The N <= 4096 cap keeps the one-column-per-workgroup LAYOUT 4 grid
        // far below the 65535 workgroup limit at the lm_head-sized shapes,
        // where the per-column grid already has waves to spare.
        const uint32_t k_steps = K / (subgroup * wv); // splittable chunks per column
        if (k_steps >= 2 && N <= 4096) layout = 4;
    } else if (subgroups_ok() && subgroup <= MAX_LANES && ops.other_b.stride(2) == 1) {
        layout = 2;
    }

    // 16-byte packed loads for the 2-byte dtypes (matmul_gemv.slang): the
    // weight row is read as vector<uint32_t, 4> instead of vector<half, 4> /
    // vector<BFloat16, 4>, which is what keeps the load-instruction count at
    // the fp32 GEMV's level for the 16-bit-storage kernels. Needs the row
    // starts 16-byte aligned - twice as demanding as the wv-multiple rule
    // above (wv = 4 halves = 8 bytes per row step). The activation keeps the
    // plain wide loads: fp32 activations are already 16-byte loads, and a
    // 2-byte activation takes the packed read on the kernel side through the
    // same flag.
    const bool storage_weight =
        (shape.other.scalar_type() == at::kHalf || shape.other.scalar_type() == at::kBFloat16) &&
        device->support_16bit_storage;
    auto packed_ok = [&]() {
        return subgroups_ok() &&
            ops.other_b.stride(1) == 1 && ops.other_b.stride(2) % 8 == 0 &&
            ops.self_b.stride(2) == 1 &&
            aligned_16b(ops.self_b) && aligned_16b(ops.other_b) &&
            (B <= 1 || ops.other_b.stride(0) % 8 == 0) &&
            (B <= 1 || ops.self_b.stride(0) % wv == 0);
    };
    // TORCHVULKAN_GEMV_PACKED=0|1 forces the packed 16-byte 2-byte loads
    // (default: auto by alignment) for A/B runs of the microbenchmarks
    static const int32_t env_packed = [] {
        const char* env = std::getenv("TORCHVULKAN_GEMV_PACKED");
        return env ? std::atoi(env) : -1;
    }();
    uint32_t packed = storage_weight && (layout == 1 || layout == 4) && packed_ok() ? 1u : 0u;
    if (env_packed >= 0) packed = env_packed && storage_weight && (layout == 1 || layout == 4) ? 1u : 0u;

    // TORCHVULKAN_GEMV_LAYOUT=1|2|4 forces the streaming layout (0 keeps the
    // heuristic) for A/B runs of the microbenchmarks
    const uint32_t env_layout = [] {
        const char* env = std::getenv("TORCHVULKAN_GEMV_LAYOUT");
        return env ? (uint32_t)std::strtoul(env, nullptr, 10) : 0u;
    }();
    if (env_layout && env_layout != layout) {
        if (env_layout == 1 || env_layout == 4) {
            if (k_contiguous()) layout = env_layout;
        } else if (env_layout == 2 &&
                   subgroups_ok() && subgroup <= MAX_LANES && ops.other_b.stride(2) == 1) {
            layout = 2;
        }
    }

    // LAYOUT 2 and 4 divide K across the workgroup's waves, so a wider
    // workgroup keeps more waves (and more loads) in flight; LAYOUT 1 already
    // has one subgroup per column. The split is only useful while every wave
    // still gets at least one step-sized chunk of the column.
    uint32_t wg = WG;
    if ((layout == 2 || layout == 4) && device->properties.limits.maxComputeWorkGroupInvocations >= 512) {
        uint32_t wide = 512 - 512 % subgroup;
        if (layout == 4) {
            // one wave-iteration per wave: the per-lane step is the packed
            // 8-element group when the packed loads are on, else wv elements
            const uint32_t lane_step = packed ? 8 : wv;
            const uint32_t chunks = (K + subgroup * lane_step - 1) / (subgroup * lane_step);
            wide = std::min(wide, std::max(subgroup, chunks * subgroup));
        }
        if (wide >= subgroup && wide / subgroup <= MAX_WAVES) wg = wide;
    }
    // TORCHVULKAN_GEMV_WG forces the workgroup size: a multiple of the subgroup
    // size within the shader's MAX_WAVES bound and the device limits
    const uint32_t env_wg = [] {
        const char* env = std::getenv("TORCHVULKAN_GEMV_WG");
        return env ? (uint32_t)std::strtoul(env, nullptr, 10) : 0u;
    }();
    if (env_wg && env_wg % subgroup == 0 && env_wg / subgroup <= MAX_WAVES &&
        env_wg <= device->properties.limits.maxComputeWorkGroupInvocations &&
        env_wg <= device->properties.limits.maxComputeWorkGroupSize[0]) {
        wg = env_wg;
    }

    SpecializationBuilder spd{};
    spd.push(wg)
       .push(layout)
       .push(has_bias)
       .push(static_cast<uint32_t>(activation));
    SpecializationArgs specialization = spd.build();

    auto strides_of = [](const at::Tensor& t, uint32_t (&strides)[4]) {
        for (int i = 0; i < 3; i++) strides[i] = static_cast<uint32_t>(t.stride(i));
        strides[3] = 0;
    };
    uint32_t strides_a[4], strides_b[4], strides_c[4];
    uint32_t strides_bias[4] = {0, 0, 0, 0};
    strides_of(ops.self_b, strides_a);
    strides_of(ops.other_b, strides_b);
    strides_of(out, strides_c);
    if (has_bias) strides_of(ops.bias_b, strides_bias);

    std::vector<at::Tensor> readTensors = {ops.self_b, ops.other_b};
    if (has_bias) readTensors.push_back(ops.bias_b);

    materialize_cow(out);

    PushConstantBuilder pcs{};
    pcs.push(get_tensor_address(ops.self_b));
    pcs.push(get_tensor_address(ops.other_b));
    pcs.push(get_tensor_address(out));
    pcs.push(has_bias ? get_tensor_address(ops.bias_b) : (uint64_t)0);
    pcs.push_array(strides_a);
    pcs.push_array(strides_b);
    pcs.push_array(strides_c);
    pcs.push_array(strides_bias);
    pcs.push((uint32_t)1); // M
    pcs.push(N);
    pcs.push(K);
    pcs.push(packed); // 16-byte packed 2-byte loads (see matmul_gemv.slang)
    pcs.push_scalar(alpha, compute_type);
    pcs.push_scalar(beta, compute_type);

    // LAYOUT 0: one thread per output column; LAYOUT 1: one subgroup per
    // output column; LAYOUT 2: one lane per output column, waves split K;
    // LAYOUT 4: one workgroup per output column, waves split K
    uint32_t columns_per_wg = WG;
    if (layout == 1) columns_per_wg = wg / subgroup;
    else if (layout == 2) columns_per_wg = subgroup;
    else if (layout == 4) columns_per_wg = 1;
    uint32_t grid_x = (N + columns_per_wg - 1) / columns_per_wg;

    static const bool gemv_debug = [] {
        const char* env = std::getenv("TORCHVULKAN_GEMV_DEBUG");
        return env && *env && *env != '0';
    }();
    if (gemv_debug) {
        std::fprintf(stderr,
            "[gemv] K=%u N=%u B=%d dtype=%s layout=%u wg=%u cols/wg=%u grid=(%u,1,%d)\n",
            K, N, (int)B, c10::toString(result_dtype), layout, wg, columns_per_wg, grid_x, (int)B);
    }

    static const bool gemv_time = [] {
        const char* env = std::getenv("TORCHVULKAN_GEMV_TIME");
        return env && *env && *env != '0';
    }();
    // the mixed kernel's key names the weight dtype in dtype and the fp32
    // activation in dtype2 (the config's aten pair)
    const c10::ScalarType key_dtype = mixed ? shape.other.scalar_type() : result_dtype;
    const c10::ScalarType key_dtype2 = mixed ? result_dtype : c10::ScalarType::Undefined;
    const torchvulkan::Kernel gemv_kernel = mixed
        ? torchvulkan::Kernel::MATMUL_GEMV_MIXED
        : torchvulkan::Kernel::MATMUL_GEMV;
    if (gemv_time) {
        // TORCHVULKAN_GEMV_TIME=1 times the kernel itself with device
        // timestamps instead of going through the batched queue, so the
        // amortized figure separates the kernel's own bandwidth from the
        // per-dispatch cost of the queue. TORCHVULKAN_GEMV_TIME_RUNS sets the
        // number of amortized dispatches (default 24).
        static const uint32_t time_runs = [] {
            const char* env = std::getenv("TORCHVULKAN_GEMV_TIME_RUNS");
            uint32_t parsed = env ? (uint32_t)std::strtoul(env, nullptr, 10) : 0u;
            return parsed ? parsed : 24u;
        }();
        double us = device->shader_manager->timeShader(
            ShaderKey{gemv_kernel, key_dtype, key_dtype2},
            device->default_subgroup_size,
            specialization,
            pcs.build(),
            /* read = */ readTensors,
            /* write = */ {out},
            grid_x, 1, static_cast<uint32_t>(B),
            time_runs) * 1e3;
        double mb = static_cast<double>(B) * K * N * c10::elementSize(result_dtype) / 1e6;
        std::fprintf(stderr, "[gemv-time] K=%u N=%u B=%d layout=%u wg=%u runs=%u %.2f us (%.1f GB/s)\n",
            K, N, (int)B, layout, wg, time_runs, us, us > 0 ? mb / us * 1e3 : 0.0);
        return finish ? finish_matmul_output(out, shape) : out;
    }

    device->shader_manager->dispatchShader(
        ShaderKey{gemv_kernel, key_dtype, key_dtype2},
        device->default_subgroup_size,
        specialization,
        pcs.build(),
        /* read = */ readTensors,
        /* write = */ {out},
        grid_x, 1, static_cast<uint32_t>(B)
    );

    return finish ? finish_matmul_output(out, shape) : out;
}

// GEMV routing predicate: floating-point matmuls with a single output row, as
// long as the batch fits the grid's z dimension (otherwise the GEMM kernels
// batch in chunks)
bool routes_to_gemv(const MatmulShape& shape, DeviceContext* device)
{
    return at::isFloatingType(matmul_result_type(shape.self, shape.other)) &&
        shape.M == 1 &&
        shape.B <= (int64_t)device->properties.limits.maxComputeWorkGroupCount[2];
}

// folds split-K partials: one reduce dispatch over the [s, M, N] stack. The
// pairwise add tree this replaces measured 55 us for 4 levels and 138 us for 5
// on [., 16, 1024] against 22 us for the single sum — every level was a full
// dispatch. The reduce accumulates in fp32, which for the half dtypes is also
// one rounding fewer than a per-level tree. Shared by the tile and skinny
// split paths.
at::Tensor fold_split_partials(const at::Tensor& partial, int64_t /*split*/)
{
    return partial.sum(0);
}

// the tail after a fold: beta * bias, then the activation, then the caller's
// output shape
at::Tensor finish_split_result(
    at::Tensor reduced,
    bool has_bias,
    const at::Tensor& bias_,
    const at::Scalar& beta,
    MatmulActivation activation,
    const MatmulShape& shape)
{
    if (has_bias)
    {
        at::Tensor bias_2d = bias_.to(reduced.scalar_type());
        if (bias_2d.dim() != 2 || bias_2d.size(0) != (int64_t)shape.M || bias_2d.size(1) != (int64_t)shape.N)
        {
            bias_2d = bias_2d.expand({(int64_t)shape.M, (int64_t)shape.N});
        }
        reduced = torchvulkan::add_vulkan(reduced, bias_2d, beta);
    }
    return finish_matmul_output(apply_matmul_activation(reduced, activation), shape);
}

// The skinny streaming GEMM (ops/matmul_skinny.slang): a row-major B with M in
// [2, 16] streams the weight once per wave instead of staging 128-wide shared
// tiles that a handful of workgroups cannot keep in flight — the tile grid at
// M = 16, N = 1024 is 4 column tiles, and the memory pipe needs ~256 KB of
// loads in flight to run at bandwidth. The k range is split across the grid's z
// dimension (the same chunked views + pairwise fold as the tile kernel's
// split-K) so the wave count scales with K instead of stalling on the columns.
constexpr uint32_t SKINNY_WG = 64;      // must match SKINNY_WG in matmul_skinny.slang
constexpr uint32_t SKINNY_TILE_K = 128; // must match SKINNY_TILE_K in matmul_skinny.slang

at::Tensor dispatch_matmul_skinny_shader(
    const MatmulShape& shape,
    const at::Tensor& b_row_major,
    const at::Tensor& bias_,
    const at::Scalar& alpha,
    const at::Scalar& beta,
    MatmulActivation activation,
    std::function<at::Tensor()> cpu_fallback)
{
    const uint32_t M = shape.M, K = shape.K, N = shape.N;

    DeviceContext* device = get_device_context(shape.self);
    c10::ScalarType result_dtype = matmul_result_type(shape.self, shape.other);
    c10::ScalarType compute_type = matmul_accumulate_dtype(result_dtype);
    const uint32_t vecSize = get_dtype_vec_size(result_dtype);

    uint32_t has_bias = (bias_.defined() && beta.toDouble() != 0.0) ? 1 : 0;

    TORCH_CHECK(
        activation != MatmulActivation::GELU || at::isFloatingType(result_dtype),
        "torchvulkan [ERROR]: gelu is only defined for floating point matmuls, not ", result_dtype
    );
    // the accumulator registers cannot be indexed dynamically on GCN, so M is a
    // compile-time bound — the host must route within the variants it compiled
    TORCH_CHECK(M <= 16, "torchvulkan [ERROR]: the skinny kernel compiled no variant for M = ", M, ".");
    TORCH_CHECK(shape.B == 1, "torchvulkan [ERROR]: the skinny kernel handles a single batch only.");

    // B == 1: the operands flatten to 2D views (batch dimensions of size 1 drop
    // without a copy when the layout allows it), which keeps the 2D fast path in
    // prepare_matmul_operands and its unsqueezed views
    at::Tensor self_2d = shape.self.reshape({(int64_t)M, (int64_t)K});
    at::Tensor other_2d = b_row_major.reshape({(int64_t)K, (int64_t)N});

    MatmulOperands ops = prepare_matmul_operands(self_2d, other_2d, bias_, has_bias, result_dtype, M, K, N, 1, {});
    at::Tensor out = at::empty({1, M, N}, ops.self_b.options());

    if (!fits_matmul_indexing(ops, out)) {
        TORCHVULKAN_FALLBACK("A skinny matmul is too large for 32-bit indexing. Falling back to CPU.");
        return cpu_fallback();
    }

    torchvulkan::Kernel kernel = M <= 4 ? torchvulkan::Kernel::MATMUL_SKINNY_4
        : M <= 8 ? torchvulkan::Kernel::MATMUL_SKINNY_8
        : torchvulkan::Kernel::MATMUL_SKINNY_16;
    if (c10::elementSize(compute_type) * 16 * (int64_t)SKINNY_TILE_K >
        device->properties.limits.maxComputeSharedMemorySize)
    {
        TORCHVULKAN_FALLBACK("The skinny kernel's shared A tile needs more shared memory than the device provides. Falling back to CPU.");
        return cpu_fallback();
    }

    // k-split: enough workgroups in flight to cover DRAM latency. The column
    // grid alone is a few workgroups at these shapes; the fold costs one [M, N]
    // write + read per level, so it is kept at or below the weight read.
    const uint32_t COLS_PER_WG = SKINNY_WG * vecSize;
    uint32_t grid_x = (N + COLS_PER_WG - 1) / COLS_PER_WG;
    static const uint32_t target_waves = [] {
        const char* env = std::getenv("TORCHVULKAN_MM_SKINNY_WAVES");
        return env ? (uint32_t)std::atoi(env) : 160u;
    }();
    const uint64_t elem = c10::elementSize(result_dtype);
    uint64_t weight_bytes = (uint64_t)K * N * elem;
    uint64_t fold_per_level = (uint64_t)2 * M * N * elem;
    uint32_t max_split = fold_per_level ? (uint32_t)std::min<uint64_t>(weight_bytes / fold_per_level, 64u) : 1u;
    uint32_t ideal_split = target_waves ? (target_waves + grid_x - 1) / grid_x : 1u;
    uint32_t split = 1;
    for (uint32_t s = 1; s <= ideal_split && s <= max_split; s *= 2)
    {
        // the chunk must stay a vector multiple (chunk-view alignment) and long
        // enough that the per-chunk staging block is not empty overhead
        if ((K % (s * vecSize)) == 0 && K / s >= 32) split = s;
    }

    static const bool mm_debug = [] {
        const char* env = std::getenv("TORCHVULKAN_MM_DEBUG");
        return env && *env && *env != '0';
    }();
    if (mm_debug) {
        std::fprintf(stderr,
            "[mm-skinny] M=%lld K=%lld N=%lld split=%u grid=%u variant=%s\n",
            (long long)M, (long long)K, (long long)N, split, grid_x * split,
            M <= 4 ? "4" : M <= 8 ? "8" : "16");
    }

    if (split > 1)
    {
        at::Tensor a2 = self_2d;
        at::Tensor b2 = other_2d;
        int64_t ks = K / split;
        at::Tensor a_chunks = a2.as_strided({split, (int64_t)M, ks}, {ks * a2.stride(1), a2.stride(0), a2.stride(1)});
        at::Tensor b_chunks = b2.as_strided({split, ks, (int64_t)N}, {ks * b2.stride(0), b2.stride(0), b2.stride(1)});
        at::Tensor partial = at::empty({(int64_t)split, (int64_t)M, (int64_t)N}, a2.options());

        if (!fits_32bit_indexing({a_chunks, b_chunks, partial})) {
            TORCHVULKAN_FALLBACK("A skinny matmul is too large for 32-bit indexing. Falling back to CPU.");
            return cpu_fallback();
        }

        SpecializationBuilder spd{};
        spd.push(uint32_t(0)) // HAS_BIAS (folds in on the host)
           .push(uint32_t(0)); // ACTIVATION (folds in on the host)
        SpecializationArgs specialization = spd.build();

        auto chunk_strides_of = [](const at::Tensor& t, uint32_t (&strides)[4]) {
            for (int i = 0; i < 3; i++) strides[i] = static_cast<uint32_t>(t.stride(i));
            strides[3] = 0;
        };
        uint32_t strides_a[4], strides_b[4], strides_c[4];
        chunk_strides_of(a_chunks, strides_a);
        chunk_strides_of(b_chunks, strides_b);
        chunk_strides_of(partial, strides_c);

        materialize_cow(partial);
        PushConstantBuilder pcs{};
        pcs.push(get_tensor_address(a_chunks));
        pcs.push(get_tensor_address(b_chunks));
        pcs.push(get_tensor_address(partial));
        pcs.push((uint64_t)0); // no bias in the partials
        pcs.push_array(strides_a);
        pcs.push_array(strides_b);
        pcs.push_array(strides_c);
        uint32_t strides_bias[4] = {0, 0, 0, 0};
        pcs.push_array(strides_bias);
        pcs.push(M);
        pcs.push(N);
        pcs.push(static_cast<uint32_t>(ks));
        pcs.push((uint32_t)0);
        pcs.push_scalar(alpha, compute_type);
        pcs.push_scalar(0, compute_type); // beta folds in on the host

        device->shader_manager->dispatchShader(
            ShaderKey{kernel, result_dtype},
            device->default_subgroup_size,
            specialization,
            pcs.build(),
            /* read = */ {a_chunks, b_chunks},
            /* write = */ {partial},
            grid_x, 1, split
        );

        at::Tensor reduced = fold_split_partials(partial, split);
        return finish_split_result(reduced, has_bias != 0, bias_, beta, activation, shape);
    }

    SpecializationBuilder spd{};
    spd.push(has_bias)
       .push(static_cast<uint32_t>(activation));
    SpecializationArgs specialization = spd.build();

    auto strides_of = [](const at::Tensor& t, uint32_t (&strides)[4]) {
        for (int i = 0; i < 3; i++) strides[i] = static_cast<uint32_t>(t.stride(i));
        strides[3] = 0;
    };
    uint32_t strides_a[4], strides_b[4], strides_c[4];
    uint32_t strides_bias[4] = {0, 0, 0, 0};
    strides_of(ops.self_b, strides_a);
    strides_of(ops.other_b, strides_b);
    strides_of(out, strides_c);
    if (has_bias) strides_of(ops.bias_b, strides_bias);

    std::vector<at::Tensor> readTensors = {ops.self_b, ops.other_b};
    if (has_bias) readTensors.push_back(ops.bias_b);

    materialize_cow(out);
    PushConstantBuilder pcs{};
    pcs.push(get_tensor_address(ops.self_b));
    pcs.push(get_tensor_address(ops.other_b));
    pcs.push(get_tensor_address(out));
    pcs.push(has_bias ? get_tensor_address(ops.bias_b) : (uint64_t)0);
    pcs.push_array(strides_a);
    pcs.push_array(strides_b);
    pcs.push_array(strides_c);
    pcs.push_array(strides_bias);
    pcs.push(M);
    pcs.push(N);
    pcs.push(K);
    pcs.push((uint32_t)0);
    pcs.push_scalar(alpha, compute_type);
    pcs.push_scalar(beta, compute_type);

    device->shader_manager->dispatchShader(
        ShaderKey{kernel, result_dtype},
        device->default_subgroup_size,
        specialization,
        pcs.build(),
        /* read = */ readTensors,
        /* write = */ {out},
        grid_x, 1, 1
    );

    return finish_matmul_output(out, shape);
}

at::Tensor dispatch_matmul_simd_shader(
    const at::Tensor& self_,
    const at::Tensor& other_,
    const at::Tensor& bias_,
    const at::Scalar& alpha,
    const at::Scalar& beta,
    MatmulActivation activation,
    std::function<at::Tensor()> cpu_fallback,
    const at::Tensor& pre = at::Tensor(),
    FusionOpSpan* span = nullptr)
{
    const uint32_t TILE_N = 128;
    const uint32_t TILE_K = 16;
    // Workgroup shape. These are the shader's WG_X_LIT / WG_Y_LIT: [numthreads]
    // takes them as specialization constants, so the shader's register-tile
    // literals must match the values pushed here.
    const uint32_t WG_X = 32;
    const uint32_t WG_Y = 8;
    const uint32_t WG = WG_X * WG_Y;

    uint32_t has_bias = (bias_.defined() && beta.toDouble() != 0.0) ? 1 : 0;
    MatmulShape shape = get_matmul_shape(self_, other_);
    uint32_t M = shape.M, K = shape.K, N = shape.N;
    int64_t B = shape.B;

    DeviceContext* device = get_device_context(self_);
    c10::ScalarType result_dtype = matmul_result_type(shape.self, shape.other);
    if (!is_dtype_supported(device, result_dtype) || WG > device->properties.limits.maxComputeWorkGroupInvocations) {
        TORCHVULKAN_FALLBACK("A ", result_dtype, " matmul can't run on the Vulkan device. Falling back to CPU.");
        return cpu_fallback();
    }

    c10::ScalarType compute_type = matmul_accumulate_dtype(result_dtype);

    TORCH_CHECK(
        activation != MatmulActivation::GELU || at::isFloatingType(result_dtype),
        "torchvulkan [ERROR]: gelu is only defined for floating point matmuls, not ", result_dtype
    );

    // route single-row matmuls to the dedicated GEMV kernel before the tile logic.
    // Not the dual-output gelu epilogue though: the GEMV has no pre-activation
    // store, so that one stays on the tile kernels (its epilogue writes both
    // outputs).
    if (routes_to_gemv(shape, device) && activation != MatmulActivation::GELU_SAVE_PRE) {
        return dispatch_matmul_gemv_shader(self_, other_, bias_, alpha, beta, activation, cpu_fallback);
    }
    // the mixed pair (fp32 activations, 16-bit-storage weight) keeps its raw
    // weight through the tile kernels below: the mixed variants dequantize the
    // weight bits to fp32 in registers. The skinny and cooperative kernels read
    // both operands in one dtype and are skipped for it.
    const bool mixed = shape.mixed_pair && device->support_16bit_storage &&
        is_dtype_supported(device, shape.other.scalar_type());
    if (shape.self.scalar_type() != shape.other.scalar_type() && !mixed) {
        TORCHVULKAN_FALLBACK("A mixed-dtype matmul can only run when the device has 16-bit storage. Falling back to CPU.");
        return cpu_fallback();
    }

    uint32_t max_shared_memory = device->properties.limits.maxComputeSharedMemorySize;
    const uint32_t vecSize = get_dtype_vec_size(result_dtype);
    // The B tile is stored as one extra vector per row of padding: the
    // k-contiguous path transposes into it, so consecutive k land in the same
    // shared row and the pad keeps the per-component stores off the same bank.
    auto shared_bytes = [&](uint32_t tile_m) {
        return c10::elementSize(compute_type) * ((tile_m * (TILE_K + 1)) + (TILE_K * (TILE_N + vecSize)));
    };

    // An nn.Linear weight arrives as an [N, K] tensor whose k axis is the
    // unit-stride one (F.linear hands the matmul its transpose). Every loader
    // that walks B along its row is 2-3x faster on the model's projections —
    // the gather path (B_K_CONTIG) measured 36-54 GB/s against 90-195 GB/s for
    // the row-major one — so the weight is transposed once into a cached [K, N]
    // copy (api/ops/transposed_weight.h) and every later dispatch on the same
    // buffer takes the row-major path. Batches and M = 1 are excluded: the
    // GEMV kernel already streams a k-contiguous weight at 162-225 GB/s.
    static const bool skinny_enabled = [] {
        const char* env = std::getenv("TORCHVULKAN_MM_SKINNY");
        return !env || (*env && *env != '0');
    }();
    if (torchvulkan::weight_transpose_enabled() && shape.B == 1 && shape.M >= 2 &&
        shape.other.dim() == 2 && shape.other.stride(1) != 1 && shape.other.stride(0) == 1 &&
        c10::elementSize(shape.other.scalar_type()) <= 4 &&
        at::isFloatingType(shape.other.scalar_type()))
    {
        if (at::Tensor row_major = torchvulkan::transposed_weight(shape.other, device); row_major.defined())
            shape.other = row_major;
    }

    // The skinny streaming kernel takes M in [2, 16] when B is row-major —
    // either natively or through the cached transpose above. Measured on the
    // RX 580 (amortised, row-major B): the skinny wins up to M = 8 on every
    // shape (N=1024 M=2/4: 63-67 vs 59 GB/s; K=2560 N=1024 M=4: 107 vs 70), for
    // M = 16 only where its column grid fills the device or its chunks run
    // long — K=2560 (83 vs 68 GB/s) and N=65536 (204 vs 182 GB/s) — while at
    // K = 1024 and N <= 3072 the tile's staged tiles keep more weight loads in
    // flight per wave and win (N=3072 M=16: 106 vs 84 GB/s). Everything the
    // skinny can't serve stays on the tile path below, unchanged.
    if (skinny_enabled && !mixed && shape.B == 1 && shape.M >= 2 && shape.M <= 16 &&
        (shape.M <= 8 || K >= 2048 || N >= 8192) &&
        N >= vecSize && K >= 1 &&
        c10::elementSize(result_dtype) <= 4 && at::isFloatingType(result_dtype) &&
        activation != MatmulActivation::GELU_SAVE_PRE && !pre.defined() &&
        device->default_subgroup_size > 0 &&
        device->default_subgroup_size <= SKINNY_WG &&
        SKINNY_WG % device->default_subgroup_size == 0 &&
        SKINNY_WG <= device->properties.limits.maxComputeWorkGroupInvocations &&
        SKINNY_WG <= device->properties.limits.maxComputeWorkGroupSize[0] &&
        c10::elementSize(compute_type) * 16 * (int64_t)SKINNY_TILE_K <=
            device->properties.limits.maxComputeSharedMemorySize &&
        shape.other.stride(-1) == 1 && shape.other.stride(-2) % vecSize == 0 &&
        get_tensor_address(shape.other) % 16 == 0 &&
        shape.self.stride(-1) == 1 && shape.self.stride(-2) % vecSize == 0 &&
        get_tensor_address(shape.self) % 16 == 0)
    {
        return dispatch_matmul_skinny_shader(shape, shape.other, bias_, alpha, beta, activation, cpu_fallback);
    }

    // Row-tile height. The widest tile amortizes the weight read over more rows, so
    // it is the throughput choice — but a tile taller than M multiplies the
    // arithmetic by tile_m / M: at M = 16 the 128-row tile computes 8x the useful
    // work. The narrower variants exist for that case; the widest one that still
    // covers M wins. The row-tile count also feeds the split-K heuristic below, so
    // a narrower tile spreads the same output over more workgroups.
    const bool narrow_tiles = c10::elementSize(result_dtype) < 8;
    uint32_t tile_m = narrow_tiles ? 128 : 64;
    if (M <= 64) tile_m = 64;
    if (narrow_tiles && M <= 32) tile_m = 32;
    if (narrow_tiles && M <= 16) tile_m = 16;
    if (shared_bytes(tile_m) > max_shared_memory) tile_m = 64;
    if (narrow_tiles && shared_bytes(tile_m) > max_shared_memory) tile_m = 32;
    if (narrow_tiles && shared_bytes(tile_m) > max_shared_memory) tile_m = 16;
    // tuning override for experiments (16/32/64/128 force the row-tile height;
    // the 16/32-row variants only exist for the sub-8-byte dtypes)
    {
        static const uint32_t forced_tile_m = [] {
            const char* env = std::getenv("TORCHVULKAN_MM_TILE_M");
            return env ? (uint32_t)std::atoi(env) : 0u;
        }();
        if (forced_tile_m == 16 && narrow_tiles) tile_m = 16;
        else if (forced_tile_m == 32 && narrow_tiles) tile_m = 32;
        else if (forced_tile_m == 64 || forced_tile_m == 128) tile_m = forced_tile_m;
    }
    if (shared_bytes(tile_m) > max_shared_memory) {
        TORCHVULKAN_FALLBACK("a ", result_dtype, " matmul tile needs ", shared_bytes(tile_m),
            " bytes of shared memory but the device provides ", max_shared_memory, ". Falling back to CPU.");
        return cpu_fallback();
    }

    torchvulkan::Kernel kernel = tile_m == 128 ? torchvulkan::Kernel::MATMUL_SIMD_128
        : tile_m == 64 ? torchvulkan::Kernel::MATMUL_SIMD_64
        : tile_m == 32 ? torchvulkan::Kernel::MATMUL_SIMD_32
        : torchvulkan::Kernel::MATMUL_SIMD_16;
    // the mixed variants are separate kernel names (the plain variants' own
    // storage dtypes would collide with the mixed key), and their ShaderKey
    // names the weight dtype first, the fp32 activation in dtype2 — the same
    // convention the mixed GEMV uses
    if (mixed)
    {
        kernel = tile_m == 128 ? torchvulkan::Kernel::MATMUL_SIMD_MIXED_128
            : tile_m == 64 ? torchvulkan::Kernel::MATMUL_SIMD_MIXED_64
            : tile_m == 32 ? torchvulkan::Kernel::MATMUL_SIMD_MIXED_32
            : torchvulkan::Kernel::MATMUL_SIMD_MIXED_16;
    }

    // B's memory layout decides how the tile loader reads it. A row-major B (the
    // contiguous [K, N] of torch.mm) reads straight along its row. An nn.Linear
    // weight is the opposite: w is a contiguous [N, K] and F.linear hands the
    // matmul its transpose, so B's k axis is the unit-stride one and a VEC-wide
    // load along the row gathers elements K apart — 32 bytes of memory traffic per
    // 4 bytes used. B_K_CONTIG switches the loader to a coalesced walk along k
    // with a transposed shared-memory store (the same trick the GEMV kernel uses).
    auto b_k_contiguous = [&](const at::Tensor& b) {
        if (b.stride(-2) != 1 || b.stride(-1) == 1) return false;
        if (K % vecSize != 0 || N % vecSize != 0) return false;
        // a 2-D view's row stride *is* the unit one, so only a batched operand has
        // a separate batch stride to keep a VEC multiple (checking stride(0) on a
        // 2-D view rejected every F.linear weight, which is the whole point here)
        if (b.dim() > 2 && b.stride(0) % vecSize != 0) return false;
        return get_tensor_address(b) % 16 == 0;
    };

    // The wide tile loaders read VEC contiguous elements straight from the tensor
    // address, so they need the row base to stay 16-byte aligned: the base address
    // plus a row stride that is a VEC multiple. The element-wise path only needs a
    // unit column stride (what IS_ALIGNED means), so the wide load is a separate
    // switch — the conv kernels share this shader and read gathered pixels whose
    // rows are not VEC-aligned, so they push 0 and keep the element loader.
    static const uint32_t wide_load_enabled = [] {
        const char* env = std::getenv("TORCHVULKAN_MM_WIDE_LOAD");
        return env ? (uint32_t)std::atoi(env) : 1u;
    }();
    auto wide_ok = [&](const at::Tensor& t) {
        return wide_load_enabled != 0 && t.defined() &&
            get_tensor_address(t) % 16 == 0 &&
            t.stride(-2) % vecSize == 0 &&
            (t.dim() < 3 || t.stride(0) % vecSize == 0);
    };

    // split-K for underfilled grids: when the tile grid amounts to only a few
    // workgroups (small M and/or N against a large K), the k range is split
    // into chunks, one matmul per chunk produces a partial [s, M, N] result and
    // the partials are folded pairwise — the same shape as the coopmat path's
    // split-K. Batches don't split: the batch already fills the grid's z
    // dimension. Partial matmuls run on as_strided chunk views, so no input
    // copy is needed.
    // tuning knob for the split-K heuristic (0 disables splitting)
    static const uint32_t target_grid = [] {
        const char* env = std::getenv("TORCHVULKAN_MM_SPLIT_MAX");
        return env ? (uint32_t)std::atoi(env) : 256;
    }();
    // Workgroups the split heuristic is willing to reach. Vulkan hides the compute
    // unit count (VkPhysicalDeviceLimits has no maxComputeUnits), so this is a
    // per-device estimate: measured on the RX 580 (36 CUs) a 2x split still pays on
    // an 80-workgroup grid (M=256 N=5120: 1650 -> 1261 us) but stops paying once
    // the grid reaches ~128 workgroups (3.5 waves), and every 4x/8x split measured
    // worse than 2x — the extra partials cost more than the added parallelism buys
    // (M=256 N=5120: 2406 us at 4x against 1261 at 2x). Overridable for tuning;
    // being off only shifts which shapes split, never the result.
    static const uint32_t split_fill = [] {
        const char* env = std::getenv("TORCHVULKAN_MM_SPLIT_CUS");
        return env ? (uint32_t)std::atoi(env) : 128u;
    }();
    uint32_t grid = ((M + tile_m - 1) / tile_m) * ((N + TILE_N - 1) / TILE_N) * (uint32_t)B;
    uint32_t split = 1;
    // Split-K only pays when the grid leaves the device idle or quantises badly: a
    // grid under split_fill workgroups does not fill the compute units for the whole
    // k range, and multiplying it by the split factor is the only way to fill them
    // (the k range is the only free axis — the tile grid is already as wide as the
    // output). The split costs one extra [M, N] partial write + read per level, i.e.
    // 2 * s * M * N elements of traffic, so it is skipped when that approaches the
    // weight read it saves — which is what keeps the peak case (M=1024 N=1024, a
    // 16.8 MB fold against a 4 MB weight) unsplit: 671 -> 725 us when split.
    // 2x is the only level considered: it is the measured optimum on every
    // prefill shape where a split pays at all.
    //
    // Two regimes, both measured on the RX 580 (k-contiguous weight, the model's
    // path; without split -> with split):
    //   * a grid of <= 16 workgroups has too few memory streams to saturate DRAM,
    //     so the split buys bandwidth even when the GEMM is DRAM-bound: M=4/16
    //     N=1024 210 -> 100 us. 16 * 2 = 32 still fits one wave of 36 slots, so
    //     the extra workgroups run concurrently instead of adding a wave.
    //   * M >= 64 means 2 * M / 4 >= 32 FLOP per weight byte, i.e. above the
    //     device's peak/bandwidth balance point (~2.27 TF / 155 GB/s = 14.6), so
    //     the GEMM is ALU-bound and the split fills idle CUs: M=128 N=3072
    //     758 -> 546 us, M=256 N=1024 573 -> 284 us.
    // Between the two (M = 4..32 on a grid of 24+) the split only adds a fold and
    // a second wave: M=16 N=3072 355 -> 460 us, M=16 N=5120 525 -> 857 us.
    const uint64_t elem = c10::elementSize(result_dtype);
    uint64_t weight_bytes = (uint64_t)K * N * elem;
    const bool few_streams = grid * 2 <= 32;
    const bool alu_bound = M >= 64;
    if (B == 1 && K >= 512 && split_fill > 0 && target_grid > 0 && grid < split_fill &&
        (few_streams || alu_bound)) {
        constexpr uint32_t s = 2;
        // the split must keep the k chunk a vector multiple and long enough to
        // amortise the extra dispatch
        if ((K % (s * vecSize)) == 0 && (K / s) >= 128 && grid * s <= target_grid &&
            2ULL * s * M * N * elem <= 2 * weight_bytes) {
            split = s;
        }
    }
    // TORCHVULKAN_MM_SPLIT_FORCE pins the split level (a power of two dividing K)
    // to measure the heuristic's choice against its neighbours.
    static const uint32_t forced_split = [] {
        const char* env = std::getenv("TORCHVULKAN_MM_SPLIT_FORCE");
        return env ? (uint32_t)std::atoi(env) : 0u;
    }();
    if (forced_split > 1 && B == 1 && (K % (forced_split * vecSize)) == 0 &&
        (K / forced_split) >= 128) {
        split = forced_split;
    }

    // TORCHVULKAN_MM_DEBUG=1 prints the launch geometry the heuristics picked
    // (M, K, N, tile, split, grid) — the tuning knob for the tile/split choices
    static const bool mm_debug = [] {
        const char* env = std::getenv("TORCHVULKAN_MM_DEBUG");
        return env && *env && *env != '0';
    }();
    if (mm_debug) {
        std::fprintf(stderr,
            "[mm] M=%lld K=%lld N=%lld B=%lld tile_m=%u split=%u grid=%u k_contig=%d wide=%d\n",
            (long long)M, (long long)K, (long long)N, (long long)B, tile_m, split, grid,
            (int)b_k_contiguous(shape.other), (int)wide_load_enabled);
    }

    if (split > 1) {
        at::Tensor a2 = shape.self.reshape({(int64_t)M, (int64_t)K});
        at::Tensor b2 = shape.other.reshape({(int64_t)K, (int64_t)N});
        int64_t ks = K / split;
        at::Tensor a_chunks = a2.as_strided({split, (int64_t)M, ks}, {ks * a2.stride(1), a2.stride(0), a2.stride(1)});
        at::Tensor b_chunks = b2.as_strided({split, ks, (int64_t)N}, {ks * b2.stride(0), b2.stride(0), b2.stride(1)});
        at::Tensor partial = at::empty({(int64_t)split, (int64_t)M, (int64_t)N}, a2.options());

        if (fits_32bit_indexing({a_chunks, b_chunks, partial})) {
            // the kernel's aligned mode only assumes unit col strides; the row
            // and batch strides travel through the push constants, so the
            // strided chunks keep the aligned loads as long as the chunk tails
            // stay vector-multiples (the split loop guarantees it for k, N is
            // checked here). A k-contiguous B (the nn.Linear weight) takes the
            // transposed loader instead of the row-major one.
            bool chunks_b_k_contig = b_k_contiguous(b_chunks);
            uint32_t chunks_aligned = (N % vecSize == 0) &&
                a_chunks.stride(2) == 1 && (b_chunks.stride(2) == 1 || chunks_b_k_contig) ? 1 : 0;
            uint32_t chunks_wide = (chunks_aligned && wide_ok(a_chunks) &&
                (chunks_b_k_contig || wide_ok(b_chunks))) ? 1 : 0;

            SpecializationBuilder spd{};
            spd.push(WG_X)
               .push(WG_Y)
               .push(chunks_aligned)
               .push(uint32_t(0)) // HAS_BIAS
               .push(uint32_t(0)) // ACTIVATION
               .push(chunks_b_k_contig ? 1u : 0u) // B_K_CONTIG
               .push(chunks_wide); // WIDE_LOAD
            SpecializationArgs specialization = spd.build();

            auto chunk_strides_of = [](const at::Tensor& t, uint32_t (&strides)[4]) {
                for (int i = 0; i < 3; i++) strides[i] = static_cast<uint32_t>(t.stride(i));
                strides[3] = 0;
            };
            uint32_t strides_a[4], strides_b[4], strides_c[4];
            chunk_strides_of(a_chunks, strides_a);
            chunk_strides_of(b_chunks, strides_b);
            chunk_strides_of(partial, strides_c);

            materialize_cow(partial);
            PushConstantBuilder pcs{};
            pcs.push(get_tensor_address(a_chunks));
            pcs.push(get_tensor_address(b_chunks));
            pcs.push(get_tensor_address(partial));
            pcs.push((uint64_t)0); // no bias in the partials
            pcs.push_array(strides_a);
            pcs.push_array(strides_b);
            pcs.push_array(strides_c);
            uint32_t strides_bias[4] = {0, 0, 0, 0};
            pcs.push_array(strides_bias);
            pcs.push(M);
            pcs.push(N);
            pcs.push(static_cast<uint32_t>(ks));
            pcs.push((uint32_t)0);
            pcs.push_scalar(alpha, compute_type);
            pcs.push_scalar(0, compute_type); // beta folds in on the host
            pcs.push((uint64_t)0); // no dual-output epilogue in the split path

            device->shader_manager->dispatchShader(
                ShaderKey{kernel, mixed ? shape.other.scalar_type() : result_dtype, mixed ? result_dtype : c10::ScalarType::Undefined},
                device->default_subgroup_size,
                specialization,
                pcs.build(),
                /* read = */ {a_chunks, b_chunks},
                /* write = */ {partial},
                (N + TILE_N - 1) / TILE_N, (M + tile_m - 1) / tile_m, split
            );

            at::Tensor reduced = fold_split_partials(partial, split);
            return finish_split_result(reduced, has_bias != 0, bias_, beta, activation, shape);
        }
    }

    // mixed keeps the weight's own dtype in the operands (to_promoted would
    // copy the 16-bit weight into a wasted fp32 buffer)
    MatmulOperands ops = prepare_matmul_operands(shape.self, shape.other, bias_, has_bias, result_dtype, M, K, N, B, shape.batch_shape,
        mixed ? shape.other.scalar_type() : c10::ScalarType::Undefined);
    at::Tensor out = at::empty({B, M, N}, ops.self_b.options());

    // dual-output gelu epilogue (Б1): `pre` receives the raw GEMM (+bias)
    // result — the addmm's output tensor, which the backward's gelu_backward
    // reads — while `out` receives gelu of it. Both are contiguous {B, M, N},
    // so the pre matrix shares the output's strides (the push constants only
    // carry its address).
    bool save_pre = pre.defined();
    TORCH_CHECK(!save_pre || activation == MatmulActivation::GELU_SAVE_PRE,
        "torchvulkan [ERROR]: a pre-activation buffer requires the gelu epilogue.");
    TORCH_CHECK(!save_pre || (pre.is_contiguous() && pre.numel() == out.numel() && pre.scalar_type() == result_dtype),
        "torchvulkan [ERROR]: the matmul pre-activation buffer must be a contiguous ", result_dtype, " tensor of ", out.sizes(), ".");
    if (save_pre) materialize_cow(pre);

    if (M == 0 || N == 0 || B == 0) return finish_matmul_output(out, shape);
    if (K == 0) {
        at::Tensor result = has_bias ? (ops.bias_b * beta) : out.zero_();
        if (save_pre) pre.copy_(result.reshape(pre.sizes()));
        return finish_matmul_output(apply_matmul_activation(result, activation), shape);
    }
    if (!fits_matmul_indexing(ops, out)) {
        TORCHVULKAN_FALLBACK("A matmul is too large for 32-bit indexing. Falling back to CPU.");
        return cpu_fallback();
    }

    // the k-contiguous B path (see b_k_contiguous above): the F.linear weight
    // arrives as a [N, K] view, so its k axis is the unit-stride one
    bool b_k_contig = b_k_contiguous(ops.other_b);

    uint32_t isBiasAligned = has_bias ? (ops.bias_b.stride(-1) == 1) : 1;
    uint32_t isAligned = (K % vecSize == 0) && (N % vecSize == 0) &&
                         ops.self_b.stride(-1) == 1 && out.stride(-1) == 1 &&
                         (ops.other_b.stride(-1) == 1 || b_k_contig) && isBiasAligned;
    uint32_t wide = (isAligned && wide_ok(ops.self_b) &&
        (b_k_contig || wide_ok(ops.other_b))) ? 1 : 0;

    SpecializationBuilder spd{};
    spd.push(WG_X)
       .push(WG_Y)
       .push(isAligned)
       .push(has_bias)
       .push(static_cast<uint32_t>(activation))
       .push(b_k_contig ? 1u : 0u)
       .push(wide);
    SpecializationArgs specialization = spd.build();

    auto strides_of = [](const at::Tensor& t, uint32_t (&strides)[4]) {
        for (int i = 0; i < 3; i++) strides[i] = static_cast<uint32_t>(t.stride(i));
        strides[3] = 0;
    };
    uint32_t strides_a[4], strides_b[4], strides_c[4];
    uint32_t strides_bias[4] = {0, 0, 0, 0};
    strides_of(ops.self_b, strides_a);
    strides_of(ops.other_b, strides_b);
    strides_of(out, strides_c);
    if (has_bias) strides_of(ops.bias_b, strides_bias);

    std::vector<at::Tensor> readTensors = {ops.self_b, ops.other_b};
    if (has_bias) readTensors.push_back(ops.bias_b);

    // a 1D grid past the limit would be wrapped into rows by dispatchShader, which the tiles don't index for
    TORCH_CHECK((N + TILE_N - 1) / TILE_N <= device->properties.limits.maxComputeWorkGroupCount[0],
        "torchvulkan [ERROR]: matmul with N = ", N, " needs more column tiles than the device allows.");

    // eager fusion (Б1): capture the span of ops this addmm is about to record,
    // so the gelu consumer can cancel and re-dispatch them fused. Only a single
    // un-batched GEMM dispatch is fusable (split-K / multi-chunk batches leave
    // the span empty).
    size_t fusion_mark = span ? device->shader_manager->pendingOpCount() : 0;

    // the batch is the grid's z dimension, so it goes in chunks of the device's limit
    const int64_t max_batch = device->properties.limits.maxComputeWorkGroupCount[2];
    for (int64_t b0 = 0; b0 < B; b0 += max_batch)
    {
        int64_t batch = std::min(max_batch, B - b0);
        materialize_cow(out);
        auto address_at = [&](const at::Tensor& t) { return get_tensor_address(t) + b0 * t.stride(0) * t.element_size(); };

        PushConstantBuilder pcs{};
        pcs.push(address_at(ops.self_b));
        pcs.push(address_at(ops.other_b));
        pcs.push(address_at(out));
        pcs.push(has_bias ? address_at(ops.bias_b) : (uint64_t)0); // the shader only reads the bias when it exists
        pcs.push_array(strides_a);
        pcs.push_array(strides_b);
        pcs.push_array(strides_c);
        pcs.push_array(strides_bias);
        pcs.push(M);
        pcs.push(N);
        pcs.push(K);
        pcs.push((uint32_t)0);
        pcs.push_scalar(alpha, compute_type);
        pcs.push_scalar(beta, compute_type);
        pcs.push(save_pre ? get_output_address(pre) : (uint64_t)0);

        device->shader_manager->dispatchShader(
            ShaderKey{kernel, mixed ? shape.other.scalar_type() : result_dtype, mixed ? result_dtype : c10::ScalarType::Undefined},
            device->default_subgroup_size,
            specialization,
            pcs.build(),
            /* read = */ readTensors,
            /* write = */ save_pre ? std::vector<at::Tensor>{out, pre} : std::vector<at::Tensor>{out},
            (N + TILE_N - 1) / TILE_N, (M + tile_m - 1) / tile_m, static_cast<uint32_t>(batch)
        );
    }

    if (span && !save_pre)
    {
        FusionOpSpan captured = device->shader_manager->capturePendingFrom(fusion_mark);
        // exactly one pending op = the plain single-GEMM dispatch; anything else
        // (split-K folds, batch chunking, casts) stays unfused
        if (captured.count == 1) *span = captured;
    }

    return finish_matmul_output(out, shape);
}

torchvulkan::Kernel coop_kernel_for_block_size(uint32_t block_size)
{
    switch (block_size)
    {
        case 8: return torchvulkan::Kernel::MATMUL_COOP_8;
        case 16: return torchvulkan::Kernel::MATMUL_COOP_16;
        case 32: return torchvulkan::Kernel::MATMUL_COOP_32;
        case 64: return torchvulkan::Kernel::MATMUL_COOP_64;
        default: TORCH_CHECK(false, "torchvulkan [ERROR]: no cooperative-matrix matmul for block size ", block_size, ".");
    }
}

at::Tensor complex_matmul(const at::Tensor& self, const at::Tensor& other, const at::Tensor& bias, const at::Scalar& alpha, const at::Scalar& beta,
                          c10::ScalarType promoted)
{
    at::ScalarType real = c10::toRealValueType(promoted == at::kComplexHalf ? at::kComplexFloat : promoted);
    auto parts_of = [real](const at::Tensor& t) {
        torchvulkan::ComplexParts p = torchvulkan::complex_parts(t);
        return torchvulkan::ComplexParts{p.re.to(real), p.im.to(real)};
    };
    torchvulkan::ComplexParts a = parts_of(self), b = parts_of(other);
    torchvulkan::ComplexParts r{at::sub(at::matmul(a.re, b.re), at::matmul(a.im, b.im)), at::add(at::matmul(a.re, b.im), at::matmul(a.im, b.re))};
    if (alpha.toComplexDouble() != c10::complex<double>(1.0)) r = torchvulkan::complex_mul(r, torchvulkan::complex_scalar_parts(alpha, r.re));
    if (bias.defined() && beta.toComplexDouble() != c10::complex<double>(0.0)) {
        torchvulkan::ComplexParts c = torchvulkan::complex_mul(parts_of(bias), torchvulkan::complex_scalar_parts(beta, r.re));
        r = {at::add(r.re, c.re), at::add(r.im, c.im)};
    }
    return torchvulkan::complex_from(r, promoted);
}

at::Tensor dispatch_matmul_coop_shader(
    const at::Tensor& self_, 
    const at::Tensor& other_,
    const at::Tensor& bias_,
    const at::Scalar& alpha,
    const at::Scalar& beta,
    std::function<at::Tensor()> cpu_fallback)
{
    DeviceContext* device = get_device_context(self_);
    c10::ScalarType promoted_type = matmul_result_type(self_, other_);
    if (at::isComplexType(promoted_type)) return complex_matmul(self_, other_, bias_, alpha, beta, promoted_type);
    if (!is_dtype_supported(device, promoted_type)) {
        TORCHVULKAN_FALLBACK("Vulkan device does not support ", promoted_type, ". Falling back to CPU.");
        return cpu_fallback();
    }

    c10::ScalarType accumulate_type = matmul_accumulate_dtype(promoted_type);
    std::vector<CoopMatConfig> config = device->cache.getCoopMatConfig(promoted_type, promoted_type, accumulate_type, accumulate_type);
    if (config.empty()) return dispatch_matmul_simd_shader(self_, other_, bias_, alpha, beta, MatmulActivation::NONE, cpu_fallback);

    std::vector<uint32_t> available_block_sizes;
    for (CoopMatConfig c : config) 
    {
        if (c.m != c.n || c.m != c.k) continue; // we do not support differing block_m and block_n sizes
        available_block_sizes.push_back(c.m);
    }

    MatmulShape shape = get_matmul_shape(self_, other_);
    uint32_t M = shape.M, K = shape.K, N = shape.N;
    int64_t B = shape.B;

    const CoopMatParams& params = device->cache.getCoopMatParams(promoted_type, available_block_sizes, M, N);
    if (!params.is_valid) return dispatch_matmul_simd_shader(self_, other_, bias_, alpha, beta, MatmulActivation::NONE, cpu_fallback);

    if (bias_.defined()) {
        at::Tensor out = dispatch_matmul_coop_shader(self_, other_, {}, alpha, 0, cpu_fallback);
        if (beta.toDouble() == 0.0) return out;
        return torchvulkan::add_vulkan(out, bias_.to(out.scalar_type()), beta);
    }

    if (M == 0 || N == 0 || B == 0) return finish_matmul_output(at::empty({B, M, N}, self_.options().dtype(promoted_type)), shape);
    if (K == 0) return finish_matmul_output(at::zeros({B, M, N}, self_.options().dtype(promoted_type)), shape);

    const uint32_t tile_m = params.block_size * params.warps_m * params.warp_frags_m;
    const uint32_t tile_n = params.block_size_acc * params.warps_n * params.warp_frags_n;

    const uint32_t target_grid = 512;
    uint32_t grid = ((M + tile_m - 1) / tile_m) * ((N + tile_n - 1) / tile_n) * (uint32_t)B;
    uint32_t split = 1;
    if (promoted_type == accumulate_type && B == 1 && grid < target_grid && K >= 4096) {
        while (
            split * 2 * grid <= target_grid && (K % (split * 2)) == 0 &&
            ((K / (split * 2)) % 64) == 0 && (K / (split * 2)) >= 512
        ) {
            split *= 2;
        }
    }

    // TORCHVULKAN_MM_DEBUG=1 prints the launch geometry the heuristics picked
    // (M, K, N, tile, split, grid) — the tuning knob for the tile/split choices
    static const bool mm_debug = [] {
        const char* env = std::getenv("TORCHVULKAN_MM_DEBUG");
        return env && *env && *env != '0';
    }();
    if (mm_debug) {
        std::fprintf(stderr,
            "[mm-coop] M=%lld K=%lld N=%lld B=%lld tile_m=%u tile_n=%u split=%u grid=%u\n",
            (long long)M, (long long)K, (long long)N, (long long)B, tile_m, tile_n, split, grid);
    }

    if (split > 1) {
        at::Tensor a2 = shape.self.reshape({(int64_t)M, (int64_t)K});
        at::Tensor b2 = shape.other.reshape({(int64_t)K, (int64_t)N});
        int64_t ks = K / split;
        at::Tensor a_chunks = a2.as_strided({split, (int64_t)M, ks}, {ks * a2.stride(1), a2.stride(0), a2.stride(1)});
        at::Tensor b_chunks = b2.as_strided({split, ks, (int64_t)N}, {ks * b2.stride(0), b2.stride(0), b2.stride(1)});

        at::Tensor partial = dispatch_matmul_coop_shader(a_chunks, b_chunks, {}, alpha, 0, cpu_fallback);
        for (int64_t s = split / 2; s >= 1; s /= 2) {
            partial = torchvulkan::add_vulkan(partial.narrow(0, 0, s), partial.narrow(0, s, s), 1);
        }
        return finish_matmul_output(partial, shape);
    }

    MatmulOperands ops = prepare_matmul_operands(shape.self, shape.other, at::Tensor(), false, promoted_type, M, K, N, B, shape.batch_shape);

    uint32_t M_padded = ((M + tile_m - 1) / tile_m) * tile_m;
    uint32_t N_padded = ((N + tile_n - 1) / tile_n) * tile_n;
    at::Tensor out = at::empty({B, M_padded, N_padded}, ops.self_b.options());

    auto coop_loadable = [](const at::Tensor& t) { return t.stride(-1) == 1 || t.stride(-2) == 1; };
    if (!coop_loadable(ops.self_b) || !coop_loadable(ops.other_b) || !fits_32bit_indexing({ops.self_b, ops.other_b, out})) {
        return dispatch_matmul_simd_shader(self_, other_, bias_, alpha, beta, MatmulActivation::NONE, cpu_fallback);
    }

    auto strides_of = [](const at::Tensor& t, uint32_t (&strides)[4]) {
        for (int i = 0; i < 3; i++) strides[i] = static_cast<uint32_t>(t.stride(i));
        strides[3] = 0;
    };
    uint32_t strides_a[4], strides_b[4], strides_out[4];
    uint32_t strides_bias[4] = {0, 0, 0, 0};
    strides_of(ops.self_b, strides_a);
    strides_of(ops.other_b, strides_b);
    strides_of(out, strides_out);

    uint32_t self_transposed = (ops.self_b.stride(-1) != 1 && ops.self_b.stride(-2) == 1) ? 1 : 0;
    uint32_t other_transposed = (ops.other_b.stride(-1) != 1 && ops.other_b.stride(-2) == 1) ? 1 : 0;

    const uint32_t vecSize = get_dtype_vec_size(promoted_type);
    uint32_t a_vec_aligned = (!self_transposed && strides_a[1] % vecSize == 0 && strides_a[0] % vecSize == 0 && params.bk % vecSize == 0) ? 1 : 0;
    uint32_t b_vec_aligned = (!other_transposed && strides_b[1] % vecSize == 0 && strides_b[0] % vecSize == 0) ? 1 : 0;

    SpecializationBuilder spd{};
    spd.push(params.workgroup_size)
       .push(params.subgroup_size)
       .push(params.warps_m)
       .push(params.warps_n)
       .push(params.warp_frags_m)
       .push(params.warp_frags_n)
       .push(params.bk)
       .push(static_cast<uint32_t>(alpha.toDouble() != 1.0))
       .push(uint32_t(0)) // HAS_BETA
       .push(uint32_t(0)) // HAS_BIAS
       .push(self_transposed)
       .push(other_transposed)
       .push(uint32_t(0)) // OUT_TRANSPOSED
       .push(uint32_t(0)) // BIAS_TRANSPOSED
       .push(static_cast<uint32_t>(M % tile_m == 0))
       .push(static_cast<uint32_t>(N % tile_n == 0))
       .push(a_vec_aligned)
       .push(b_vec_aligned)
       .push(params.block_size)
       .push(static_cast<uint32_t>(params.use_shared_memory));
    SpecializationArgs specialization = spd.build();

    TORCH_CHECK(N_padded / tile_n <= device->properties.limits.maxComputeWorkGroupCount[0],
        "torchvulkan [ERROR]: matmul with N = ", N, " needs more column tiles than the device allows.");

    const int64_t max_batch = device->properties.limits.maxComputeWorkGroupCount[2];
    for (int64_t b0 = 0; b0 < B; b0 += max_batch)
    {
        int64_t batch = std::min(max_batch, B - b0);
        materialize_cow(out);
        auto address_at = [&](const at::Tensor& t) { return get_tensor_address(t) + b0 * t.stride(0) * t.element_size(); };

        PushConstantBuilder pcs{};
        pcs.push(address_at(ops.self_b))
           .push(address_at(ops.other_b))
           .push(address_at(out))
           .push((uint64_t)0) // no bias
           .push_array(strides_a)
           .push_array(strides_b)
           .push_array(strides_out)
           .push_array(strides_bias)
           .push(M)
           .push(N)
           .push(K)
           .push((uint32_t)0) // padding
           .push_scalar(alpha, accumulate_type)
           .push_scalar(0, accumulate_type);

        device->shader_manager->dispatchShader(
            ShaderKey{coop_kernel_for_block_size(params.block_size), promoted_type},
            params.subgroup_size,
            specialization,
            pcs.build(),
            /* read = */ {ops.self_b, ops.other_b},
            /* write = */ {out},
            N_padded / tile_n, M_padded / tile_m, static_cast<uint32_t>(batch)
        );
    }

    // torch returns matmul results contiguous, so a padded result is compacted
    if (M_padded != M || N_padded != N) out = out.narrow(1, 0, M).narrow(2, 0, N).contiguous();
    return finish_matmul_output(out, shape);
}

at::Tensor dispatch_matmul_shader(
    const at::Tensor& self,
    const at::Tensor& other,
    const at::Tensor& bias,
    const at::Scalar& alpha,
    const at::Scalar& beta,
    MatmulActivation activation,
    std::function<at::Tensor()> cpu_fallback,
    FusionOpSpan* span = nullptr)
{
    DeviceContext* device = get_device_context(self);

    static const bool mm_debug_route = [] {
        const char* env = std::getenv("TORCHVULKAN_MM_DEBUG");
        return env && *env && *env != '0';
    }();

    // single-row matmuls go to the dedicated GEMV kernel on every device
    MatmulShape shape = get_matmul_shape(self, other);
    if (mm_debug_route) {
        std::fprintf(stderr, "[mm-route] M=%lld K=%lld N=%lld B=%lld dtype=%s coopmat=%d\n",
            (long long)shape.M, (long long)shape.K, (long long)shape.N, (long long)shape.B,
            c10::toString(shape.self.scalar_type()), (int)device->support_coopmat);
    }

    // complex matmuls have no kernel of their own: decompose into four real
    // ones (re = a.re b.re - a.im b.im, im = a.re b.im + a.im b.re) instead of
    // falling back to the CPU. corrcoef/cov on complex64 were the only
    // fallbacks the PyTorch suites still hit.
    if (self.is_complex() || other.is_complex()) {
        TORCH_CHECK(activation == MatmulActivation::NONE, "torchvulkan [ERROR]: fused activation is only supported for real matmuls, not ",
            c10::toString(shape.self.scalar_type()));
        const torchvulkan::ComplexParts a = torchvulkan::complex_parts(self);
        const torchvulkan::ComplexParts b = torchvulkan::complex_parts(other);
        auto real_mm = [&](const at::Tensor& p, const at::Tensor& q) {
            return dispatch_matmul_shader(p, q, {}, 1, 0, MatmulActivation::NONE, cpu_fallback);
        };
        at::Tensor re = at::sub(real_mm(a.re, b.re), real_mm(a.im, b.im));
        at::Tensor im = at::add(real_mm(a.re, b.im), real_mm(a.im, b.re));
        at::Tensor out = at::complex(re, im);
        if (alpha.toComplexDouble() != 1.0) out = at::mul(out, alpha);
        if (bias.defined() && beta.toComplexDouble() != 0.0) out = at::add(out, at::mul(bias, beta));
        return out;
    }
    if (routes_to_gemv(shape, device)) {
        return dispatch_matmul_gemv_shader(self, other, bias, alpha, beta, activation, cpu_fallback);
    }

    // single-column matmuls (torch.mv, or any matmul with N == 1) are GEMVs too,
    // but the single row belongs to the *other* operand: the transposed product
    // C^T = B^T @ A^T is a one-row GEMV whose weight A^T is k-contiguous, so it
    // takes the coalesced aligned GEMV path. The tile kernels only ever see a
    // single output column and walk the weight column-wise, which measured
    // 6.7-10.3 GB/s on the RX 580 against a 224 GB/s peak.
    if (shape.N == 1 && shape.M > 1 && !shape.mixed_pair &&
        at::isFloatingType(matmul_result_type(shape.self, shape.other)) &&
        shape.B <= (int64_t)device->properties.limits.maxComputeWorkGroupCount[2])
    {
        const c10::ScalarType result_type = matmul_result_type(shape.self, shape.other);
        const uint32_t wv = std::min<uint32_t>(16 / c10::elementSize(result_type), 8);
        // both operands contiguous along k is what the aligned GEMV path needs;
        // anything else stays on the tile kernels
        if (shape.self.stride(-1) == 1 && shape.other.stride(-2) == 1 && shape.K % wv == 0) {
            // [batch..., R, 1] -> [batch..., 1, R] as a view: the GEMV only reads
            // the row's column stride, so the transposed operand needs no copy
            // and no extra dispatch
            auto row_view = [](const at::Tensor& t) {
                std::vector<int64_t> sizes = t.sizes().vec();
                std::vector<int64_t> strides = t.strides().vec();
                const size_t n = sizes.size();
                strides[n - 2] = 0;
                strides[n - 1] = t.stride(n - 2);
                sizes[n - 2] = 1;
                sizes[n - 1] = t.size(n - 2);
                return t.as_strided(sizes, strides);
            };
            at::Tensor row = row_view(shape.other);
            at::Tensor weight = shape.self.transpose(-2, -1);
            at::Tensor bias_t;
            if (bias.defined()) bias_t = row_view(bias.expand(shape.out_shape));
            at::Tensor out = dispatch_matmul_gemv_shader(row, weight, bias_t, alpha, beta, activation, cpu_fallback);
            return finish_matmul_output(out.transpose(-2, -1), shape);
        }
    }

    // the cooperative-matrix kernels read both operands in one dtype, so a
    // mixed pair (fp32 activations, 16-bit-storage weight) cannot run there
    if (device->support_coopmat && !shape.mixed_pair) {
        at::Tensor out = dispatch_matmul_coop_shader(self, other, bias, alpha, beta, cpu_fallback);
        return apply_matmul_activation(out, activation);
    }
    return dispatch_matmul_simd_shader(self, other, bias, alpha, beta, activation, cpu_fallback, at::Tensor(), span);
}

// torch.mv / the beta = 0 addmv: out = alpha * (mat @ vec) written straight
// into out through the dedicated GEMV kernel (the definition lives below, in
// namespace torchvulkan, where the aten mv/addmv impls can reach it).
at::Tensor mv_vulkan(const at::Tensor& mat, const at::Tensor& vec)
{
    at::Tensor out = at::empty({mat.size(0)}, mat.options());
    if (torchvulkan::single_column_gemv_into(out, mat, vec, /*alpha=*/1.0)) return out;
    return at::mm(mat, vec.unsqueeze(1)).squeeze(1);
}

at::Tensor& mv_out_vulkan(const at::Tensor& mat, const at::Tensor& vec, at::Tensor& out)
{
    // mv.out computes mat @ vec (no alpha/beta), so the product can land in
    // out directly
    if (torchvulkan::single_column_gemv_into(out, mat, vec, /*alpha=*/1.0)) return out;
    return fill_out(out, at::mm(mat, vec.unsqueeze(1)).squeeze(1));
}

// the CPU's mm / addmm checks (mat1 is "self" in its messages)
void check_matrix_product(const char* name, const at::Tensor& mat1, const at::Tensor& mat2)
{
    TORCH_CHECK(mat1.dim() == 2, name, ": self must be a matrix, got ", mat1.dim(), "-D tensor");
    TORCH_CHECK(mat2.dim() == 2, name, ": mat2 must be a matrix, got ", mat2.dim(), "-D tensor");
    TORCH_CHECK(mat1.size(1) == mat2.size(0), name, ": mat1 and mat2 shapes cannot be multiplied (", mat1.size(0), "x", mat1.size(1), " and ",
        mat2.size(0), "x", mat2.size(1), ")");
}

at::Tensor mm_vulkan(
    const at::Tensor& self,
    const at::Tensor& other)
{
    check_matrix_product("mm", self, other);
    return dispatch_matmul_shader(
        self, other, {}, 1, 0, MatmulActivation::NONE,
        [&]() { return at::mm(self.to(at::kCPU), other.to(at::kCPU)).to(self.device()); }
    );
}

// torch.ops.torchvulkan.linear: nn.Linear's forward without the aten composite
// plumbing. aten::linear is CompositeImplicitAutograd and walks
// linear -> matmul -> reshape -> t -> mm (+ addmm / add_), which costs ~21
// profiler events per call — 83 projections per decode step make that the
// single largest host-side block. This op lands directly on the matmul
// dispatcher: same kernels, ~5 events. Inference only (no autograd kernel);
// the Python patcher falls back to the original nn.Linear when gradients are on.
at::Tensor linear_vulkan(
    const at::Tensor& x,
    const at::Tensor& w,
    const c10::optional<at::Tensor>& bias)
{
    TORCH_CHECK(w.dim() == 2, "torchvulkan [ERROR]: linear weight must be 2D, got ", w.sizes(), ".");
    TORCH_CHECK(x.dim() >= 1, "torchvulkan [ERROR]: linear input must have at least one dimension.");
    TORCH_CHECK(x.size(-1) == w.size(1), "torchvulkan [ERROR]: linear input last dimension (", x.size(-1),
        ") must match the weight's in_features (", w.size(1), ").");
    // mixed inference: fp32 activations with a 16-bit-storage weight - the
    // decode GEMV reads the raw weight bits and computes in float32, so no
    // fp32 weight copy is ever made
    const bool mixed = x.scalar_type() == at::kFloat &&
        (w.scalar_type() == at::kHalf || w.scalar_type() == at::kBFloat16);
    TORCH_CHECK(mixed || x.scalar_type() == w.scalar_type(), "torchvulkan [ERROR]: linear input dtype (", x.scalar_type(),
        ") must match the weight dtype (", w.scalar_type(), ").");
    TORCH_CHECK(x.is_privateuseone() && w.is_privateuseone(),
        "torchvulkan [ERROR]: linear operands must be vulkan tensors.");
    const int64_t in_features = w.size(1);
    const int64_t out_features = w.size(0);
    at::Tensor b;
    if (bias.has_value() && bias->defined())
    {
        b = *bias;
        TORCH_CHECK(mixed || b.scalar_type() == x.scalar_type(), "torchvulkan [ERROR]: linear bias dtype (", b.scalar_type(),
            ") must match the input dtype (", x.scalar_type(), ").");
        TORCH_CHECK(b.numel() == out_features, "torchvulkan [ERROR]: linear bias (", b.sizes(),
            ") must broadcast to the output width (", out_features, ").");
    }
    // addmm semantics: out = beta*bias + alpha*(x2 @ w.T), beta = alpha = 1
    at::Tensor x2 = x.reshape({-1, in_features});
    at::Tensor flat = dispatch_matmul_shader(
        x2, w.t(), b, 1, 1, MatmulActivation::NONE,
        [&]() {
            return at::linear(x.to(at::kCPU), w.to(at::kCPU),
                b.defined() ? c10::optional<at::Tensor>(b.to(at::kCPU)) : c10::nullopt).to(x.device());
        }
    );
    std::vector<int64_t> shape(x.sizes().begin(), x.sizes().end());
    shape.back() = out_features;
    return flat.reshape(shape);
}

at::Tensor bmm_vulkan(
    const at::Tensor& self, 
    const at::Tensor& other)
{
    // the structured meta function's checks
    TORCH_CHECK(self.dim() == 3, "batch1 must be a 3D tensor");
    TORCH_CHECK(other.dim() == 3, "batch2 must be a 3D tensor");
    TORCH_CHECK(self.device() == other.device(), "Expected all tensors to be on the same device, but found at least two devices, ", self.device(),
        " and ", other.device(), "!");
    TORCH_CHECK(self.scalar_type() == other.scalar_type(), "expected scalar type ", self.scalar_type(), " but found ", other.scalar_type());
    TORCH_CHECK(other.size(0) == self.size(0) && other.size(1) == self.size(2), "Expected size for first two dimensions of batch2 tensor to be: [",
        self.size(0), ", ", self.size(2), "] but got: [", other.size(0), ", ", other.size(1), "].");
    return dispatch_matmul_shader(
        self, other, {}, 1, 0, MatmulActivation::NONE,
        [&]() { return at::bmm(self.to(at::kCPU), other.to(at::kCPU)).to(self.device()); }
    );
}

at::Tensor addmm_vulkan(
    const at::Tensor& input,
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    const at::Scalar& beta,
    const at::Scalar& alpha)
{
    for (const at::Tensor* t : {&mat1, &mat2}) {
        TORCH_CHECK(t->device() == input.device(), "Expected all tensors to be on the same device, but found at least two devices, ", input.device(),
            " and ", t->device(), "!");
    }
    check_matrix_product("addmm", mat1, mat2);
    FusionOpSpan span{};
    at::Tensor result = dispatch_matmul_shader(
        mat1, mat2, input, alpha, beta, MatmulActivation::NONE,
        [&]() { return at::addmm(input.to(at::kCPU), mat1.to(at::kCPU), mat2.to(at::kCPU), beta, alpha).to(mat1.device()); },
        &span
    );
    // eager fusion (Б1): if a following gelu consumes `result`, its single
    // pending GEMM op is cancelled and re-dispatched with the dual-output
    // gelu epilogue (api/ops/fusion.cpp)
    if (span.count > 0) torchvulkan::record_addmm_fusion(result, mat1, mat2, input, alpha, beta, span);
    return result;
}

// the fused re-dispatch of a cancelled addmm (see consume_addmm_gelu): the
// dual-output GELU epilogue writes the raw GEMM (+bias) result into `pre` (the
// addmm's already-returned output tensor, the input gelu_backward needs) and
// gelu of it into the returned tensor
at::Tensor addmm_gelu_fused_impl(const at::Tensor& input, const at::Tensor& mat1, const at::Tensor& mat2,
    const at::Scalar& beta, const at::Scalar& alpha, const at::Tensor& pre)
{
    return dispatch_matmul_simd_shader(
        mat1, mat2, input, alpha, beta, MatmulActivation::GELU_SAVE_PRE,
        [&]() { return at::gelu(at::addmm(input.to(at::kCPU), mat1.to(at::kCPU), mat2.to(at::kCPU), beta, alpha)).to(mat1.device()); },
        pre
    );
}

at::Tensor baddbmm_vulkan(
    const at::Tensor& input, 
    const at::Tensor& mat1, 
    const at::Tensor& mat2, 
    const at::Scalar& beta, 
    const at::Scalar& alpha)
{
    TORCH_CHECK(input.scalar_type() == mat1.scalar_type() && mat1.scalar_type() == mat2.scalar_type(), "Input dtypes must be the same, got: input ",
        input.dtype().name(), ", batch1: ", mat1.dtype().name(), ", batch2: ", mat2.dtype().name());
    return dispatch_matmul_shader(
        mat1, mat2, input, alpha, beta, MatmulActivation::NONE,
        [&]() { return at::baddbmm(input.to(at::kCPU), mat1.to(at::kCPU), mat2.to(at::kCPU), beta, alpha).to(mat1.device()); }
    );
}

at::Tensor addmm_activation_vulkan(
    const at::Tensor& input,
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    const at::Scalar& beta,
    const at::Scalar& alpha,
    bool use_gelu)
{
    MatmulActivation activation = use_gelu ? MatmulActivation::GELU : MatmulActivation::RELU;
    return dispatch_matmul_shader(
        mat1, mat2, input, alpha, beta, activation,
        [&]() { return at::_addmm_activation(input.to(at::kCPU), mat1.to(at::kCPU), mat2.to(at::kCPU), beta, alpha, use_gelu).to(mat1.device()); }
    );
}

at::Tensor& bmm_out_vulkan(const at::Tensor& self, const at::Tensor& other, at::Tensor& out)
{
    check_out_device(out, self);
    return fill_out(out, bmm_vulkan(self, other));
}

at::Tensor& addmm_out_vulkan(const at::Tensor& input, const at::Tensor& mat1, const at::Tensor& mat2, const at::Scalar& beta, const at::Scalar& alpha, at::Tensor& out)
{
    return fill_out(out, addmm_vulkan(input, mat1, mat2, beta, alpha));
}

at::Tensor& baddbmm_out_vulkan(const at::Tensor& input, const at::Tensor& mat1, const at::Tensor& mat2, const at::Scalar& beta, const at::Scalar& alpha, at::Tensor& out)
{
    return fill_out(out, baddbmm_vulkan(input, mat1, mat2, beta, alpha));
}

at::Tensor& addmm_activation_out_vulkan(const at::Tensor& input, const at::Tensor& mat1, const at::Tensor& mat2, const at::Scalar& beta, const at::Scalar& alpha, bool use_gelu, at::Tensor& out)
{
    return fill_out(out, addmm_activation_vulkan(input, mat1, mat2, beta, alpha, use_gelu));
}

// torch's _scaled_mm_out_cpu_emulated: float8 operands upcast and scaled (one scale each, or a row of A by a column of B),
// multiplied in float32
at::Tensor& scaled_mm_out_vulkan(const at::Tensor& mat1, const at::Tensor& mat2, const at::Tensor& scale_a, const at::Tensor& scale_b,
    const std::optional<at::Tensor>& bias, const std::optional<at::Tensor>& scale_result, std::optional<at::ScalarType> out_dtype,
    bool /* use_fast_accum */, at::Tensor& out)
{
    TORCH_CHECK_VALUE(!out_dtype || *out_dtype == out.scalar_type(), "out_dtype must match output matrix type");
    TORCH_CHECK(mat1.dim() == 2, "mat1 must be a matrix");
    TORCH_CHECK(mat2.dim() == 2, "mat2 must be a matrix");
    TORCH_CHECK(mat1.size(1) == mat2.size(0), "mat_a and mat_b shapes cannot be multiplied (", mat1.size(0), "x", mat1.size(1), " and ",
        mat2.size(0), "x", mat2.size(1), ")");
    TORCH_CHECK_VALUE(at::isFloat8Type(mat1.scalar_type()) && at::isFloat8Type(mat2.scalar_type()), "mat1 and mat2 must be fp8 types, got: ",
        mat1.scalar_type(), mat2.scalar_type());
    bool tensorwise = scale_a.numel() == 1 && scale_b.numel() == 1;
    bool rowwise = scale_a.dim() == 2 && scale_b.dim() == 2 && scale_a.size(0) == mat1.size(0) && scale_a.size(1) == 1 &&
        scale_b.size(0) == 1 && scale_b.size(1) == mat2.size(1);
    TORCH_CHECK_VALUE(tensorwise || rowwise, "Invalid scaling configuration");
    TORCH_CHECK_VALUE(scale_a.scalar_type() == at::kFloat, "scale_a must have Float elements");
    TORCH_CHECK_VALUE(scale_b.scalar_type() == at::kFloat, "scale_b must have Float elements");
    TORCH_CHECK(!scale_result || (scale_result->numel() == 1 && scale_result->scalar_type() == at::kFloat), "scale_result must be a float scalar");
    TORCH_CHECK(!bias || bias->numel() == mat2.size(1), "Bias must be size ", mat2.size(1), " but got ", bias->numel());

    at::native::resize_output(out, {mat1.size(0), mat2.size(1)});
    at::ScalarType target = out_dtype.value_or(at::kBFloat16);
    at::Tensor a = at::mul(mat1.contiguous().to(at::kFloat), tensorwise ? scale_a.reshape({}) : scale_a);
    at::Tensor b = at::mul(mat2.contiguous().to(at::kFloat), tensorwise ? scale_b.reshape({}) : scale_b);
    at::Tensor product = at::matmul(a, b);
    if (bias) product.add_(*bias);
    if (scale_result && (target == at::kFloat8_e4m3fn || target == at::kFloat8_e5m2)) {
        product = at::mul(product, at::reciprocal(scale_result->reshape({})));
    }
    out.copy_(product.to(out.scalar_type()));
    return out;
}

at::Tensor scaled_mm_vulkan(const at::Tensor& mat1, const at::Tensor& mat2, const at::Tensor& scale_a, const at::Tensor& scale_b,
    const std::optional<at::Tensor>& bias, const std::optional<at::Tensor>& scale_result, std::optional<at::ScalarType> out_dtype,
    bool use_fast_accum)
{
    at::Tensor out = at::empty({0}, mat1.options().dtype(out_dtype.value_or(mat1.scalar_type())));
    return scaled_mm_out_vulkan(mat1, mat2, scale_a, scale_b, bias, scale_result, out_dtype, use_fast_accum, out);
}

} // namespace

namespace torchvulkan {

// torch.mv / the beta = 0 addmv: out = alpha * (mat @ vec) written straight
// into out through the dedicated GEMV kernel. The aten composite runs mm + a
// mul-by-alpha + a copy-back - two extra dispatches per call, which at the
// decode GEMV sizes cost more than the kernel itself. Returns whether the
// GEMV route took the op; the caller runs its composite when it did not.
bool single_column_gemv_into(at::Tensor& out, const at::Tensor& mat, const at::Tensor& vec, const at::Scalar& alpha)
{
    if (!mat.is_privateuseone() || !vec.is_privateuseone() || !out.is_privateuseone()) return false;
    if (mat.dim() != 2 || vec.dim() != 1 || out.dim() != 1) return false;
    const int64_t N = mat.size(0), K = mat.size(1);
    if (vec.size(0) != K || out.size(0) != N || N == 0 || K == 0) return false;
    // the composite promotes mixed dtypes and casts the result; only the
    // same-dtype floating case matches the kernel's operand contract
    if (mat.scalar_type() != vec.scalar_type() || mat.scalar_type() != out.scalar_type() ||
        !at::isFloatingType(mat.scalar_type())) return false;
    DeviceContext* device = get_device_context(mat);
    if (!is_dtype_supported(device, mat.scalar_type())) return false;
    if (device->properties.limits.maxComputeWorkGroupInvocations < 128) return false;
    if (!fits_32bit_indexing({mat, vec, out})) return false;

    // [batch..., R, 1] -> [batch..., 1, R] as a view: the GEMV only reads
    // the row's column stride, so the transposed operand needs no copy and
    // no extra dispatch
    dispatch_matmul_gemv_shader(
        vec.unsqueeze(0), mat.transpose(0, 1), at::Tensor(), alpha,
        /*beta=*/0.0, MatmulActivation::NONE,
        []() -> at::Tensor {
            // every fallback trigger is pre-checked above; the GEMV keeps
            // running on layout 0 for strides no contiguous layout accepts
            TORCH_CHECK(false, "torchvulkan [ERROR]: unreachable single-column GEMV fallback.");
        },
        out, /*finish=*/false);
    return true;
}

at::Tensor addmm_gelu_fused(const at::Tensor& input, const at::Tensor& mat1, const at::Tensor& mat2,
    const at::Scalar& beta, const at::Scalar& alpha, const at::Tensor& pre)
{
    return addmm_gelu_fused_impl(input, mat1, mat2, beta, alpha, pre);
}

// the private-op wrapper of nn.Linear's forward (see linear_vulkan above)
at::Tensor linear(const at::Tensor& x, const at::Tensor& w, const c10::optional<at::Tensor>& bias)
{
    return linear_vulkan(x, w, bias);
}

} // namespace torchvulkan

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    m.impl("mm", &mm_vulkan);
    m.impl("_scaled_mm", &scaled_mm_vulkan);
    m.impl("_scaled_mm.out", &scaled_mm_out_vulkan);
    m.impl("bmm", &bmm_vulkan);
    m.impl("addmm", &addmm_vulkan);
    m.impl("baddbmm", &baddbmm_vulkan);
    m.impl("_addmm_activation", &addmm_activation_vulkan);
    m.impl("mv", &mv_vulkan);
    m.impl("mv.out", &mv_out_vulkan);
    m.impl("bmm.out", &bmm_out_vulkan);
    m.impl("addmm.out", &addmm_out_vulkan);
    m.impl("baddbmm.out", &baddbmm_out_vulkan);
    m.impl("_addmm_activation.out", &addmm_activation_out_vulkan);
}
