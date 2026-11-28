#include <torch/extension.h>
#include "vulkan/memory.h"
#include "vulkan/vulkan_context.h"
#include "vulkan/allocator.h"
#include "api/ops/helpers.h"

// Fused decoder-hotpath kernels: RMSNorm (src/shaders/ops/rms_norm.slang) and
// rotate-half RoPE (src/shaders/ops/rope_half.slang). Each replaces a 9- /
// 4-kernel aten composition that costs ~35 us per shader in dispatch
// (Metal pipeline switch + DAG-wave barrier per kernel on MoltenVK), which
// dominates small-batch LLM decode. Private torch.ops, the analogue of the
// quantized matmul entry points.

namespace {

constexpr uint32_t RMS_WG = 128;   // multiple of both 32- and 64-lane subgroups
constexpr uint32_t ROPE_WG = 256;
constexpr uint32_t RMS_ROPE_WG = 128; // one workgroup per row, hd <= WG
constexpr uint32_t ATTN_L_CAP = 4096; // groupshared score scratch (see attn_decode.slang)

void check_fused_dtype(const at::Tensor& t, const char* name)
{
    TORCH_CHECK(t.is_privateuseone(), "torchvulkan [ERROR]: ", name, " must be a vulkan tensor, got ", t.device(), ".");
    TORCH_CHECK(t.scalar_type() == at::kHalf || t.scalar_type() == at::kBFloat16 || t.scalar_type() == at::kFloat,
        "torchvulkan [ERROR]: ", name, " must be fp16, bf16 or fp32, got ", t.scalar_type(), ".");
}

} // namespace

namespace torchvulkan {

// out = x * rsqrt(mean(x^2, dim=-1) + eps) * w, statistics in fp32,
// output in the dtype of x. x: (..., hidden) contiguous; w: (hidden,) shared
// across rows or (rows, hidden) per-row weights.
at::Tensor rms_norm_fused(const at::Tensor& x, const at::Tensor& w, double eps)
{
    check_fused_dtype(x, "x");
    check_fused_dtype(w, "w");
    TORCH_CHECK(w.scalar_type() == x.scalar_type(), "torchvulkan [ERROR]: rms_norm weight dtype (",
        w.scalar_type(), ") must match the input dtype (", x.scalar_type(), ").");
    TORCH_CHECK(w.dim() == 1 || w.dim() == 2, "torchvulkan [ERROR]: rms_norm weight must be 1D or 2D, got ", w.sizes(), ".");
    const int64_t hidden = x.size(-1);
    TORCH_CHECK(hidden >= 1, "torchvulkan [ERROR]: rms_norm needs a non-empty last dimension.");
    TORCH_CHECK(w.size(-1) == hidden, "torchvulkan [ERROR]: rms_norm weight last dimension (", w.size(-1),
        ") must match the input last dimension (", hidden, ").");

    at::Tensor xc = x.contiguous();
    at::Tensor wc = w.contiguous();
    const int64_t rows = hidden > 0 ? xc.numel() / hidden : 0;
    // ROW_W: per-row weights (rows, hidden) — например, слитые q/k norm-веса
    const bool row_w = w.dim() == 2;
    if (row_w)
    {
        TORCH_CHECK(w.size(0) == rows && w.size(1) == hidden,
            "torchvulkan [ERROR]: 2D rms_norm weight must be (rows, hidden) = (", rows, ", ", hidden,
            "), got ", w.sizes(), ".");
    }
    at::Tensor out = at::empty_like(xc);
    if (rows == 0) return out;

    DeviceContext* device = get_device_context(xc);
    const uint32_t lanes = device->default_subgroup_size;
    const uint32_t wg = (RMS_WG % lanes == 0) ? RMS_WG : lanes;
    const uint32_t waves = wg / lanes; // rows per workgroup
    TORCH_CHECK(waves >= 1 && (rows + waves - 1) / waves <= device->properties.limits.maxComputeWorkGroupCount[0],
        "torchvulkan [ERROR]: rms_norm row count ", rows, " exceeds the device workgroup limit.");

    materialize_cow(xc);
    materialize_cow(wc);

    SpecializationBuilder spd{};
    spd.push(wg);
    spd.push(row_w ? 1u : 0u);
    SpecializationArgs specialization = spd.build();

    PushConstantBuilder pcs{};
    pcs.push(get_tensor_address(xc));
    pcs.push(get_tensor_address(wc));
    pcs.push(get_output_address(out));
    pcs.push(static_cast<uint32_t>(rows));
    pcs.push(static_cast<uint32_t>(hidden));
    pcs.push(static_cast<float>(eps));

    device->shader_manager->dispatchShader(
        ShaderKey{torchvulkan::Kernel::RMS_NORM, xc.scalar_type()},
        device->default_subgroup_size,
        specialization,
        pcs.build(),
        /* read = */ {xc, wc},
        /* write = */ {out},
        (static_cast<uint32_t>(rows) + waves - 1) / waves, 1, 1
    );

    return out;
}

// Train-path fused RMSNorm forward: out = w * round_T(x32*rrms), rrms saved
// (fp32, (rows,)) for rms_norm_train_bwd. Rounding pattern replicates the
// transformers decomposition (Lfm2RMSNorm) so train equivalence holds against
// eager autograd; see rms_norm.slang (rms_norm_train_main).
std::tuple<at::Tensor, at::Tensor> rms_norm_train_fwd(const at::Tensor& x, const at::Tensor& w, double eps)
{
    check_fused_dtype(x, "x");
    check_fused_dtype(w, "w");
    TORCH_CHECK(w.scalar_type() == x.scalar_type(), "torchvulkan [ERROR]: rms_norm_train weight dtype (",
        w.scalar_type(), ") must match the input dtype (", x.scalar_type(), ").");
    TORCH_CHECK(w.dim() == 1, "torchvulkan [ERROR]: rms_norm_train weight must be 1D, got ", w.sizes(), ".");
    const int64_t hidden = x.size(-1);
    TORCH_CHECK(hidden >= 1, "torchvulkan [ERROR]: rms_norm_train needs a non-empty last dimension.");
    TORCH_CHECK(w.numel() == hidden, "torchvulkan [ERROR]: rms_norm_train weight (", w.sizes(),
        ") must match the last dimension (", hidden, ").");

    at::Tensor xc = x.contiguous();
    at::Tensor wc = w.contiguous();
    const int64_t rows = xc.numel() / hidden;
    at::Tensor out = at::empty_like(xc);
    at::Tensor rrms = at::empty({rows}, xc.options().dtype(at::kFloat));
    if (rows == 0) return {out, rrms};

    DeviceContext* device = get_device_context(xc);
    const uint32_t lanes = device->default_subgroup_size;
    const uint32_t wg = (RMS_WG % lanes == 0) ? RMS_WG : lanes;
    const uint32_t waves = wg / lanes; // rows per workgroup
    TORCH_CHECK(waves >= 1 && (rows + waves - 1) / waves <= device->properties.limits.maxComputeWorkGroupCount[0],
        "torchvulkan [ERROR]: rms_norm_train row count ", rows, " exceeds the device workgroup limit.");

    materialize_cow(xc);
    materialize_cow(wc);

    SpecializationBuilder spd{};
    spd.push(wg);
    SpecializationArgs specialization = spd.build();

    PushConstantBuilder pcs{};
    pcs.push(get_tensor_address(xc));
    pcs.push(get_tensor_address(wc));
    pcs.push(get_output_address(rrms));
    pcs.push(get_output_address(out));
    pcs.push(static_cast<uint32_t>(rows));
    pcs.push(static_cast<uint32_t>(hidden));
    pcs.push(static_cast<float>(eps));

    device->shader_manager->dispatchShader(
        ShaderKey{torchvulkan::Kernel::RMS_NORM_TRAIN, xc.scalar_type()},
        device->default_subgroup_size,
        specialization,
        pcs.build(),
        /* read = */ {xc, wc},
        /* write = */ {rrms, out},
        (static_cast<uint32_t>(rows) + waves - 1) / waves, 1, 1
    );

    return {out, rrms};
}

// Train-path fused RMSNorm backward: (grad_x, grad_w) for the forward above,
// one custom kernel (rms_norm_bwd.slang) — grad_x and the per-row weight-grad
// terms dwc, one workgroup of 128 threads per row — plus the ordinary aten
// sum of dwc over the rows for grad_w: the very reduction the eager graph
// runs on the same term tensor, so grad_w matches eager bit-exact (and picks
// up the reduce kernel's split/tree for long row counts). Together with the
// forward: 3-4 dispatches per fwd+bwd instead of ~18.
std::tuple<at::Tensor, at::Tensor> rms_norm_train_bwd(const at::Tensor& grad_out, const at::Tensor& x,
    const at::Tensor& w, const at::Tensor& rrms)
{
    check_fused_dtype(grad_out, "grad_out");
    check_fused_dtype(x, "x");
    check_fused_dtype(w, "w");
    TORCH_CHECK(grad_out.scalar_type() == x.scalar_type() && w.scalar_type() == x.scalar_type(),
        "torchvulkan [ERROR]: rms_norm_train_bwd dtype mismatch: grad_out (", grad_out.scalar_type(),
        "), x (", x.scalar_type(), "), w (", w.scalar_type(), ").");
    TORCH_CHECK(rrms.is_privateuseone() && rrms.scalar_type() == at::kFloat,
        "torchvulkan [ERROR]: rms_norm_train_bwd rrms must be a vulkan fp32 tensor, got ",
        rrms.device(), " ", rrms.scalar_type(), ".");
    TORCH_CHECK(grad_out.sizes() == x.sizes(),
        "torchvulkan [ERROR]: rms_norm_train_bwd grad_out (", grad_out.sizes(), ") must match x (", x.sizes(), ").");
    const int64_t hidden = x.size(-1);
    TORCH_CHECK(hidden >= 1, "torchvulkan [ERROR]: rms_norm_train_bwd needs a non-empty last dimension.");
    TORCH_CHECK(w.numel() == hidden, "torchvulkan [ERROR]: rms_norm_train_bwd weight (", w.sizes(),
        ") must match the last dimension (", hidden, ").");

    at::Tensor gc = grad_out.contiguous();
    at::Tensor xc = x.contiguous();
    at::Tensor wc = w.contiguous();
    at::Tensor rc = rrms.contiguous();
    const int64_t rows = xc.numel() / hidden;
    at::Tensor dx = at::empty_like(xc);
    at::Tensor dw = at::empty_like(wc);
    if (rows == 0) return {dx, dw};
    TORCH_CHECK(rc.numel() == rows, "torchvulkan [ERROR]: rms_norm_train_bwd rrms (", rc.sizes(),
        ") must have one entry per row (", rows, ").");

    DeviceContext* device = get_device_context(xc);
    TORCH_CHECK(rows <= (int64_t)device->properties.limits.maxComputeWorkGroupCount[0],
        "torchvulkan [ERROR]: rms_norm_train_bwd row count ", rows, " exceeds the workgroup count limit.");

    materialize_cow(gc);
    materialize_cow(xc);
    materialize_cow(wc);
    materialize_cow(rc);

    // kernel: grad_x + построчные члены grad_w, один WG (128) на строку
    at::Tensor dwc = at::empty_like(xc);
    {
        SpecializationBuilder spd{}; // WG = 128 задан compile-time в шейдере
        SpecializationArgs specialization = spd.build();

        PushConstantBuilder pcs{};
        pcs.push(get_tensor_address(gc));
        pcs.push(get_tensor_address(xc));
        pcs.push(get_tensor_address(wc));
        pcs.push(get_tensor_address(rc));
        pcs.push(get_output_address(dwc));
        pcs.push(get_output_address(dx));
        pcs.push(static_cast<uint32_t>(rows));
        pcs.push(static_cast<uint32_t>(hidden));

        device->shader_manager->dispatchShader(
            ShaderKey{torchvulkan::Kernel::RMS_NORM_BWD, xc.scalar_type()},
            device->default_subgroup_size,
            specialization,
            pcs.build(),
            /* read = */ {gc, xc, wc, rc},
            /* write = */ {dwc, dx},
            static_cast<uint32_t>(rows), 1, 1
        );
    }

    // grad_w: та же aten-редукция по строкам, что в eager-графе (байт-в-байт);
    // reduce-кернел сам выбирает split/tree для длинного rows
    dw = dwc.reshape({rows, hidden}).sum(0);

    return {dx, dw};
}

// Fused residual-add + RMSNorm with two outputs (decode hotpath): one kernel
// instead of aten add + rms_norm (two dispatches per decoder layer).
//   sum = x1 + x2                                  (residual carried forward)
//   out = sum * rsqrt(mean(sum^2, dim=-1) + eps) * w
// x1/x2: (..., hidden) contiguous fp16/fp32; w: (hidden,). Statistics in fp32.
std::tuple<at::Tensor, at::Tensor> rms_norm_add(const at::Tensor& x1, const at::Tensor& x2,
    const at::Tensor& w, double eps)
{
    check_fused_dtype(x1, "x1");
    check_fused_dtype(x2, "x2");
    check_fused_dtype(w, "w");
    TORCH_CHECK(x1.scalar_type() == x2.scalar_type() && w.scalar_type() == x1.scalar_type(),
        "torchvulkan [ERROR]: rms_norm_add dtype mismatch: x1 (", x1.scalar_type(), "), x2 (",
        x2.scalar_type(), "), w (", w.scalar_type(), ").");
    TORCH_CHECK(x2.sizes() == x1.sizes(),
        "torchvulkan [ERROR]: rms_norm_add x2 (", x2.sizes(), ") must match x1 (", x1.sizes(), ").");
    TORCH_CHECK(w.dim() == 1, "torchvulkan [ERROR]: rms_norm_add weight must be 1D, got ", w.sizes(), ".");
    const int64_t hidden = x1.size(-1);
    TORCH_CHECK(hidden >= 1, "torchvulkan [ERROR]: rms_norm_add needs a non-empty last dimension.");
    TORCH_CHECK(w.numel() == hidden, "torchvulkan [ERROR]: rms_norm_add weight (", w.sizes(),
        ") must match the last dimension (", hidden, ").");

    at::Tensor x1c = x1.contiguous();
    at::Tensor x2c = x2.contiguous();
    at::Tensor wc = w.contiguous();
    const int64_t rows = hidden > 0 ? x1c.numel() / hidden : 0;
    at::Tensor sum = at::empty_like(x1c);
    at::Tensor out = at::empty_like(x1c);
    if (rows == 0) return {sum, out};

    DeviceContext* device = get_device_context(x1c);
    const uint32_t lanes = device->default_subgroup_size;
    const uint32_t wg = (RMS_WG % lanes == 0) ? RMS_WG : lanes;
    const uint32_t waves = wg / lanes; // rows per workgroup
    TORCH_CHECK(waves >= 1 && (rows + waves - 1) / waves <= device->properties.limits.maxComputeWorkGroupCount[0],
        "torchvulkan [ERROR]: rms_norm_add row count ", rows, " exceeds the device workgroup limit.");

    materialize_cow(x1c);
    materialize_cow(x2c);
    materialize_cow(wc);

    SpecializationBuilder spd{};
    spd.push(wg);
    spd.push(0u); // ROW_W unused in the add-entry
    SpecializationArgs specialization = spd.build();

    PushConstantBuilder pcs{};
    pcs.push(get_tensor_address(x1c));
    pcs.push(get_tensor_address(x2c));
    pcs.push(get_tensor_address(wc));
    pcs.push(get_output_address(sum));
    pcs.push(get_output_address(out));
    pcs.push(static_cast<uint32_t>(rows));
    pcs.push(static_cast<uint32_t>(hidden));
    pcs.push(static_cast<float>(eps));

    device->shader_manager->dispatchShader(
        ShaderKey{torchvulkan::Kernel::RMS_NORM_ADD, x1c.scalar_type()},
        device->default_subgroup_size,
        specialization,
        pcs.build(),
        /* read = */ {x1c, x2c, wc},
        /* write = */ {sum, out},
        (static_cast<uint32_t>(rows) + waves - 1) / waves, 1, 1
    );

    return {sum, out};
}

// Fused rotate-half RoPE with precomputed full-size tables: x (..., hd)
// contiguous, cos/sin (hd,) rows of the tables (C = cat(c, c), S = cat(-s, s));
// out[i, j] = x[i, j] * cos[j] + x[i, pair(j)] * sin[j] in fp32 math.
at::Tensor rope_rotate_half(const at::Tensor& x, const at::Tensor& cos_t, const at::Tensor& sin_t)
{
    check_fused_dtype(x, "x");
    check_fused_dtype(cos_t, "cos");
    check_fused_dtype(sin_t, "sin");
    const int64_t hd = x.size(-1);
    TORCH_CHECK(hd >= 2 && hd % 2 == 0, "torchvulkan [ERROR]: rope_rotate_half needs an even last dimension, got ", hd, ".");
    TORCH_CHECK(cos_t.dim() == 1 && sin_t.dim() == 1 && cos_t.numel() == hd && sin_t.numel() == hd,
        "torchvulkan [ERROR]: rope_rotate_half expects cos/sin rows of ", hd, " elements, got ",
        cos_t.sizes(), " and ", sin_t.sizes(), ".");
    TORCH_CHECK(cos_t.scalar_type() == x.scalar_type() && sin_t.scalar_type() == x.scalar_type(),
        "torchvulkan [ERROR]: rope_rotate_half cos/sin dtype must match the input dtype.");

    at::Tensor xc = x.contiguous();
    at::Tensor cc = cos_t.contiguous();
    at::Tensor sc = sin_t.contiguous();
    const int64_t total = xc.numel();
    at::Tensor out = at::empty_like(xc);
    if (total == 0) return out;

    DeviceContext* device = get_device_context(xc);
    materialize_cow(xc);
    materialize_cow(cc);
    materialize_cow(sc);

    SpecializationBuilder spd{};
    spd.push(ROPE_WG);
    SpecializationArgs specialization = spd.build();

    PushConstantBuilder pcs{};
    pcs.push(get_tensor_address(xc));
    pcs.push(get_tensor_address(cc));
    pcs.push(get_tensor_address(sc));
    pcs.push(get_output_address(out));
    pcs.push(static_cast<uint32_t>(total));
    pcs.push(static_cast<uint32_t>(hd));

    device->shader_manager->dispatchShader(
        ShaderKey{torchvulkan::Kernel::ROPE_HALF, xc.scalar_type()},
        device->default_subgroup_size,
        specialization,
        pcs.build(),
        /* read = */ {xc, cc, sc},
        /* write = */ {out},
        (static_cast<uint32_t>(total) + ROPE_WG - 1) / ROPE_WG, 1, 1
    );

    return out;
}

namespace {

// Shared shape/stride plumbing of rope_train_fwd / rope_train_bwd: q
// (B, n_q, T, hd), k (B, n_kv, T, hd) — the attention transposes (1, 2), so
// the last-dim stride is the only one required to be 1 (a non-unit one costs
// one contiguous() copy); cos/sin (B, T, hd) contiguous tables. Returns the
// (possibly copied) tensors and the pushed-shape fields.
struct RopeTrainPlan
{
    at::Tensor a, b, cc, sc;
    int64_t hd, seq, n_q, n_kv, rows_q, rows_k;
};

RopeTrainPlan plan_rope_train(const at::Tensor& a, const at::Tensor& b,
    const at::Tensor& cos_t, const at::Tensor& sin_t)
{
    check_fused_dtype(a, "q");
    check_fused_dtype(b, "k");
    check_fused_dtype(cos_t, "cos");
    check_fused_dtype(sin_t, "sin");
    TORCH_CHECK(a.scalar_type() == b.scalar_type() && cos_t.scalar_type() == a.scalar_type()
            && sin_t.scalar_type() == a.scalar_type(),
        "torchvulkan [ERROR]: rope_train dtype mismatch: q (", a.scalar_type(), "), k (",
        b.scalar_type(), "), cos (", cos_t.scalar_type(), "), sin (", sin_t.scalar_type(), ").");
    TORCH_CHECK(a.dim() == 4 && b.dim() == 4,
        "torchvulkan [ERROR]: rope_train expects 4D q/k (B, heads, T, hd), got ",
        a.sizes(), " and ", b.sizes(), ".");
    const int64_t hd = a.size(3), seq = a.size(2);
    TORCH_CHECK(hd >= 2 && hd % 2 == 0,
        "torchvulkan [ERROR]: rope_train needs an even head_dim, got ", hd, ".");
    TORCH_CHECK(b.size(0) == a.size(0) && b.size(2) == seq && b.size(3) == hd,
        "torchvulkan [ERROR]: rope_train k shape ", b.sizes(), " does not match q ", a.sizes(),
        " (batch, seq, head_dim must be equal).");
    TORCH_CHECK(cos_t.dim() == 3 && sin_t.dim() == 3
            && (cos_t.size(0) == a.size(0) || cos_t.size(0) == 1)
            && cos_t.size(1) == seq && cos_t.size(2) == hd
            && sin_t.sizes() == cos_t.sizes(),
        "torchvulkan [ERROR]: rope_train expects cos/sin (B, T, hd) = (", a.size(0), ", ", seq,
        ", ", hd, ") or (1, T, hd) broadcast, got ", cos_t.sizes(), " and ", sin_t.sizes(), ".");

    RopeTrainPlan p;
    p.hd = hd;
    p.seq = seq;
    p.n_q = a.size(1);
    p.n_kv = b.size(1);
    p.rows_q = a.size(0) * p.n_q * seq;
    p.rows_k = b.size(0) * p.n_kv * seq;
    p.a = a.stride(3) == 1 ? a : a.contiguous();
    p.b = b.stride(3) == 1 ? b : b.contiguous();
    p.cc = cos_t.contiguous();
    p.sc = sin_t.contiguous();
    return p;
}

std::tuple<at::Tensor, at::Tensor> rope_train_dispatch(const at::Tensor& a, const at::Tensor& b,
    const at::Tensor& cos_t, const at::Tensor& sin_t, bool backward)
{
    RopeTrainPlan p = plan_rope_train(a, b, cos_t, sin_t);
    // contiguous outputs: the kernel addresses them linearly over (rows, hd)
    at::Tensor oa = at::empty(p.a.sizes(), p.a.options());
    at::Tensor ob = at::empty(p.b.sizes(), p.b.options());
    const int64_t total = (p.rows_q + p.rows_k) * p.hd;
    if (total == 0) return {oa, ob};

    DeviceContext* device = get_device_context(p.a);
    TORCH_CHECK((total + ROPE_WG - 1) / ROPE_WG <= device->properties.limits.maxComputeWorkGroupCount[0],
        "torchvulkan [ERROR]: rope_train element count ", total, " exceeds the workgroup count limit.");

    materialize_cow(p.a);
    materialize_cow(p.b);
    materialize_cow(p.cc);
    materialize_cow(p.sc);

    SpecializationBuilder spd{};
    spd.push(ROPE_WG);
    SpecializationArgs specialization = spd.build();

    // порядок пушей = порядку полей RopeTrainPushConstants (см. шейдер)
    PushConstantBuilder pcs{};
    pcs.push(get_tensor_address(p.a));
    pcs.push(get_tensor_address(p.b));
    pcs.push(get_tensor_address(p.cc));
    pcs.push(get_tensor_address(p.sc));
    pcs.push(get_output_address(oa));
    pcs.push(get_output_address(ob));
    pcs.push(static_cast<uint32_t>(p.hd));
    pcs.push(static_cast<uint32_t>(p.seq));
    pcs.push(static_cast<uint32_t>(p.n_q));
    pcs.push(static_cast<uint32_t>(p.n_kv));
    pcs.push(static_cast<uint32_t>(p.rows_q));
    pcs.push(static_cast<uint32_t>(p.rows_k));
    pcs.push(static_cast<uint32_t>(p.a.stride(0)));
    pcs.push(static_cast<uint32_t>(p.a.stride(1)));
    pcs.push(static_cast<uint32_t>(p.a.stride(2)));
    pcs.push(static_cast<uint32_t>(p.b.stride(0)));
    pcs.push(static_cast<uint32_t>(p.b.stride(1)));
    pcs.push(static_cast<uint32_t>(p.b.stride(2)));
    // (1, T, hd) таблицы бродкастятся по батчу
    pcs.push(static_cast<uint32_t>(p.cc.size(0) == 1 ? 0 : p.seq));

    device->shader_manager->dispatchShader(
        ShaderKey{backward ? torchvulkan::Kernel::ROPE_TRAIN_BWD : torchvulkan::Kernel::ROPE_TRAIN_FWD,
            p.a.scalar_type()},
        device->default_subgroup_size,
        specialization,
        pcs.build(),
        /* read = */ {p.a, p.b, p.cc, p.sc},
        /* write = */ {oa, ob},
        (static_cast<uint32_t>(total) + ROPE_WG - 1) / ROPE_WG, 1, 1
    );

    return {oa, ob};
}

} // namespace

// Fused train-path rotate-half RoPE, forward: ONE dispatch for both q and k
// (B, n_heads, T, hd) instead of the ~7-kernel eager chain per tensor.
// cos/sin: (B, T, hd) rows of the precomputed tables. Rounding pattern
// replicates the eager fp16 chain (two rounded muls, one rounded add), see
// rope_train.slang. grad wrt cos/sin is not produced (inv_freq buffers,
// requires_grad=False upstream).
std::tuple<at::Tensor, at::Tensor> rope_train_fwd(const at::Tensor& q, const at::Tensor& k,
    const at::Tensor& cos_t, const at::Tensor& sin_t)
{
    return rope_train_dispatch(q, k, cos_t, sin_t, /*backward=*/false);
}

// Backward of rope_train_fwd: rotate-half is a skew-symmetric signed
// permutation (P^T = -P), so grad_x = g*cos - P(g)*sin — the same kernel with
// the sin term's sign flipped, still one dispatch for both tensors.
std::tuple<at::Tensor, at::Tensor> rope_train_bwd(const at::Tensor& grad_q, const at::Tensor& grad_k,
    const at::Tensor& cos_t, const at::Tensor& sin_t)
{
    return rope_train_dispatch(grad_q, grad_k, cos_t, sin_t, /*backward=*/true);
}

// Fused per-row RMSNorm + rotate-half RoPE (decode QK stage): replaces the
// rms_norm -> rope_rotate_half pair with one kernel. x: (rows, hd) contiguous;
// w: (rows, hd) per-row QK-norm weights (attention scale pre-folded into the
// q rows upstream); cos/sin: (hd,) rows of the full tables. One workgroup of
// RMS_ROPE_WG threads per row, hd <= RMS_ROPE_WG.
at::Tensor rms_rope(const at::Tensor& x, const at::Tensor& cos_t, const at::Tensor& sin_t,
    const at::Tensor& w, double eps)
{
    check_fused_dtype(x, "x");
    check_fused_dtype(cos_t, "cos");
    check_fused_dtype(sin_t, "sin");
    check_fused_dtype(w, "w");
    const int64_t hd = x.size(-1);
    const int64_t rows = x.numel() / hd;
    TORCH_CHECK(hd >= 2 && hd % 2 == 0, "torchvulkan [ERROR]: rms_rope needs an even last dimension, got ", hd, ".");
    TORCH_CHECK(hd <= RMS_ROPE_WG, "torchvulkan [ERROR]: rms_rope supports hd <= ", RMS_ROPE_WG, ", got ", hd, ".");
    TORCH_CHECK(cos_t.numel() == hd && sin_t.numel() == hd,
        "torchvulkan [ERROR]: rms_rope expects cos/sin rows of ", hd, " elements, got ",
        cos_t.sizes(), " and ", sin_t.sizes(), ".");
    TORCH_CHECK(cos_t.scalar_type() == x.scalar_type() && sin_t.scalar_type() == x.scalar_type()
        && w.scalar_type() == x.scalar_type(),
        "torchvulkan [ERROR]: rms_rope dtype mismatch.");
    TORCH_CHECK(w.numel() == rows * hd,
        "torchvulkan [ERROR]: rms_rope weight must have ", rows * hd, " elements, got ", w.numel(), ".");

    at::Tensor xc = x.contiguous();
    at::Tensor cc = cos_t.contiguous();
    at::Tensor sc = sin_t.contiguous();
    at::Tensor wc = w.contiguous();
    at::Tensor out = at::empty_like(xc);
    if (rows == 0) return out;

    DeviceContext* device = get_device_context(xc);
    TORCH_CHECK(RMS_ROPE_WG <= device->properties.limits.maxComputeWorkGroupInvocations,
        "torchvulkan [ERROR]: rms_rope workgroup exceeds the device limit.");
    TORCH_CHECK(rows <= (int64_t)device->properties.limits.maxComputeWorkGroupCount[0],
        "torchvulkan [ERROR]: rms_rope row count ", rows, " exceeds the workgroup count limit.");

    materialize_cow(xc);
    materialize_cow(cc);
    materialize_cow(sc);
    materialize_cow(wc);

    SpecializationBuilder spd{}; // WG задан compile-time в шейдере (numthreads(128))
    SpecializationArgs specialization = spd.build();

    PushConstantBuilder pcs{};
    pcs.push(get_tensor_address(xc));
    pcs.push(get_tensor_address(cc));
    pcs.push(get_tensor_address(sc));
    pcs.push(get_tensor_address(wc));
    pcs.push(get_output_address(out));
    pcs.push(static_cast<float>(eps));
    pcs.push(static_cast<uint32_t>(hd));

    device->shader_manager->dispatchShader(
        ShaderKey{torchvulkan::Kernel::RMS_ROPE, xc.scalar_type()},
        device->default_subgroup_size,
        specialization,
        pcs.build(),
        /* read = */ {xc, cc, sc, wc},
        /* write = */ {out},
        static_cast<uint32_t>(rows), 1, 1
    );

    return out;
}

// Fused decode attention (T == 1, GQA): out[n_kv, q_per_kv, hd] =
// softmax(q[h] · K[g, :L] / 1) @ V[g, :L] with the scale already folded into q
// upstream. q: (n_kv, q_per_kv, hd) contiguous; k_cache/v_cache: the full
// (1, n_kv, max_len, hd) fp16 caches, only :cur+1 positions are read.
at::Tensor attn_decode(const at::Tensor& q, const at::Tensor& k_cache, const at::Tensor& v_cache, int64_t cur,
    const c10::optional<at::Tensor>& k_cur, const c10::optional<at::Tensor>& v_cur,
    const c10::optional<at::Tensor>& qkn_w, const c10::optional<at::Tensor>& cos_t,
    const c10::optional<at::Tensor>& sin_t, const c10::optional<double>& eps)
{
    check_fused_dtype(q, "q");
    check_fused_dtype(k_cache, "k_cache");
    check_fused_dtype(v_cache, "v_cache");
    TORCH_CHECK(k_cache.scalar_type() == q.scalar_type() && v_cache.scalar_type() == q.scalar_type(),
        "torchvulkan [ERROR]: attn_decode cache dtype must match q.");
    TORCH_CHECK(k_cache.dim() == 4 && v_cache.dim() == 4 && k_cache.sizes() == v_cache.sizes(),
        "torchvulkan [ERROR]: attn_decode caches must be (1, n_kv, max_len, hd), got ",
        k_cache.sizes(), " and ", v_cache.sizes(), ".");
    const int64_t n_kv = k_cache.size(1);
    const int64_t hd = k_cache.size(3);

    // два режима: (a) q — roped (n_kv, q_per_kv, hd); (b) rms-фуз — q — RAW
    // qk-блок (n_head + n_kv, hd), нормировка и rotate-half в кернеле
    const bool fuse = qkn_w.has_value();
    TORCH_CHECK(fuse == cos_t.has_value() && fuse == sin_t.has_value() && fuse == eps.has_value(),
        "torchvulkan [ERROR]: attn_decode rms fusion requires all of qkn_w/cos/sin/eps (or none).");
    int64_t rows, q_per_kv;
    if (fuse)
    {
        check_fused_dtype(*qkn_w, "qkn_w");
        check_fused_dtype(*cos_t, "cos");
        check_fused_dtype(*sin_t, "sin");
        TORCH_CHECK(q.dim() == 2, "torchvulkan [ERROR]: attn_decode rms fusion expects q as the raw "
            "qk block (n_head + n_kv, hd), got ", q.sizes(), ".");
        const int64_t qk_rows = q.size(0);
        TORCH_CHECK(qk_rows > n_kv && (qk_rows - n_kv) % n_kv == 0,
            "torchvulkan [ERROR]: attn_decode rms fusion qk block must have (q_per_kv + 1) * n_kv rows, got ", qk_rows, ".");
        q_per_kv = (qk_rows - n_kv) / n_kv;
        rows = n_kv * q_per_kv;
        TORCH_CHECK(q.size(1) == hd, "torchvulkan [ERROR]: attn_decode rms fusion qk block hd must be ", hd, ".");
        TORCH_CHECK(qkn_w->numel() == qk_rows * hd && qkn_w->scalar_type() == q.scalar_type(),
            "torchvulkan [ERROR]: attn_decode qkn_w must be (", qk_rows, ", ", hd, ") in the q dtype.");
        TORCH_CHECK(cos_t->numel() == hd && sin_t->numel() == hd
            && cos_t->scalar_type() == q.scalar_type() && sin_t->scalar_type() == q.scalar_type(),
            "torchvulkan [ERROR]: attn_decode cos/sin must be (", hd, ") rows in the q dtype.");
    }
    else
    {
        TORCH_CHECK(q.dim() == 3, "torchvulkan [ERROR]: attn_decode expects q (n_kv, q_per_kv, hd), got ", q.sizes(), ".");
        TORCH_CHECK(q.size(0) == n_kv && q.size(2) == hd,
            "torchvulkan [ERROR]: attn_decode q shape ", q.sizes(), " does not match the cache.");
        q_per_kv = q.size(1);
        rows = n_kv * q_per_kv;
    }
    TORCH_CHECK(cur >= 0 && cur < k_cache.size(2), "torchvulkan [ERROR]: attn_decode cur ", cur,
        " out of the cache range [0, ", k_cache.size(2), ").");
    const int64_t l_len = cur + 1;
    TORCH_CHECK(l_len <= ATTN_L_CAP, "torchvulkan [ERROR]: attn_decode supports at most ", ATTN_L_CAP,
        " cache positions, got ", l_len, ".");
    TORCH_CHECK(hd <= 8 * 32, "torchvulkan [ERROR]: attn_decode supports hd <= 256, got ", hd, ".");

    at::Tensor qc = q.contiguous();
    at::Tensor kc = k_cache.contiguous();
    at::Tensor vc = v_cache.contiguous();
    // k_cur/v_cur — строки (n_kv, hd) текущей позиции: в rms-режиме v_cur читается
    // отсюда (k берётся RAW из qk-блока), иначе читаются обе; вызывающему не нужны
    // copy_ в кэш — текущая позиция пишется в кэш самим кернелом
    at::Tensor kcc, vcc;
    if (k_cur.has_value() && v_cur.has_value())
    {
        TORCH_CHECK(k_cur->scalar_type() == q.scalar_type() && v_cur->scalar_type() == q.scalar_type(),
            "torchvulkan [ERROR]: attn_decode k_cur/v_cur dtype must match q.");
        TORCH_CHECK(k_cur->numel() == n_kv * hd && v_cur->numel() == n_kv * hd,
            "torchvulkan [ERROR]: attn_decode k_cur/v_cur must have ", n_kv * hd, " elements.");
        kcc = k_cur->reshape({n_kv, hd}).contiguous();
        vcc = v_cur->reshape({n_kv, hd}).contiguous();
    }
    at::Tensor wc, cc, sc;
    if (fuse)
    {
        wc = qkn_w->contiguous();
        cc = cos_t->contiguous();
        sc = sin_t->contiguous();
    }
    at::Tensor out = at::empty({n_kv, q_per_kv, hd}, qc.options());
    if (rows == 0 || hd == 0) return out;

    DeviceContext* device = get_device_context(qc);
    // one output dim per thread in phase B; workgroup-wide reductions go
    // through groupshared memory, so the subgroup size doesn't matter
    const uint32_t wg = 128;
    TORCH_CHECK(hd <= wg, "torchvulkan [ERROR]: attn_decode supports hd <= ", wg, ", got ", hd, ".");
    TORCH_CHECK(wg <= device->properties.limits.maxComputeWorkGroupInvocations,
        "torchvulkan [ERROR]: attn_decode workgroup of ", wg, " exceeds the device limit.");

    materialize_cow(qc);
    materialize_cow(kc);
    materialize_cow(vc);

    SpecializationBuilder spd{}; // WG задан compile-time константой в config.py
    SpecializationArgs specialization = spd.build();

    // порядок пушей = порядку полей AttnDecodePushConstants (см. шейдер):
    // 6 указателей, kv_stride/hd/l_len/rows/q_per_kv/rms_flag, 3 указателя, eps
    PushConstantBuilder pcs{};
    pcs.push(get_tensor_address(qc));
    pcs.push(get_tensor_address(kc));
    pcs.push(get_tensor_address(vc));
    pcs.push(get_output_address(out));
    pcs.push(kcc.defined() ? get_tensor_address(kcc) : uint64_t(0));
    pcs.push(vcc.defined() ? get_tensor_address(vcc) : uint64_t(0));
    pcs.push(static_cast<uint32_t>(kc.stride(1))); // elements: max_len * hd
    pcs.push(static_cast<uint32_t>(hd));
    pcs.push(static_cast<uint32_t>(l_len));
    pcs.push(static_cast<uint32_t>(rows));
    pcs.push(static_cast<uint32_t>(q_per_kv));
    pcs.push(fuse ? 1u : 0u);
    pcs.push(wc.defined() ? get_tensor_address(wc) : uint64_t(0));
    pcs.push(cc.defined() ? get_tensor_address(cc) : uint64_t(0));
    pcs.push(sc.defined() ? get_tensor_address(sc) : uint64_t(0));
    pcs.push(static_cast<float>(eps.value_or(0.0)));

    std::vector<at::Tensor> reads = {qc, kc, vc};
    if (kcc.defined()) { reads.push_back(kcc); reads.push_back(vcc); }
    if (wc.defined()) { reads.push_back(wc); reads.push_back(cc); reads.push_back(sc); }
    // кэш пишется (текущая позиция) кернелом при заданных k_cur/v_cur —
    // регистрируем и как запись для корректных зависимостей DAG
    std::vector<at::Tensor> writes = {out};
    if (kcc.defined()) { writes.push_back(kc); writes.push_back(vc); }

    device->shader_manager->dispatchShader(
        ShaderKey{torchvulkan::Kernel::ATTN_DECODE, qc.scalar_type()},
        device->default_subgroup_size,
        specialization,
        pcs.build(),
        /* read = */ reads,
        /* write = */ writes,
        static_cast<uint32_t>(rows), 1, 1
    );

    return out;
}

} // namespace torchvulkan
