#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>
#include "api/ops/helpers.h"

namespace torchvulkan {

// A cached [K, N] copy of an nn.Linear weight (an [N, K] tensor whose k axis is
// the unit-stride one, what F.linear hands the matmul as its transpose). The
// copy is built once per weight buffer by the TRANSPOSE_WEIGHT kernel — a tiled
// transpose that runs at copy bandwidth, against 3.4 GB/s for the strided
// t().contiguous() path — and every later dispatch on the same weight takes the
// row-major loaders (the skinny kernel for M <= 16, the tile kernels' aligned
// path above), which measured 1.6-2.4x faster on the model's projections.
//
// Identity is keyed on the source buffer: data_ptr + dtype + sizes + strides +
// version. While an entry exists it also holds a strong reference to the source
// tensor, so no other tensor can be allocated at that address and a same-key
// lookup is guaranteed to be the same contents; an in-place update bumps the
// version counter and misses. Bounded by TORCHVULKAN_MM_TRANSPOSE_CACHE
// (bytes, default 1 GiB) with LRU eviction; TORCHVULKAN_MM_TRANSPOSE=0
// disables the cache and the skinny route entirely.

inline bool weight_transpose_enabled()
{
    static const bool enabled = [] {
        const char* env = std::getenv("TORCHVULKAN_MM_TRANSPOSE");
        return !env || (*env && *env != '0');
    }();
    return enabled;
}

inline size_t weight_transpose_cache_cap()
{
    static const size_t cap = [] {
        const char* env = std::getenv("TORCHVULKAN_MM_TRANSPOSE_CACHE");
        return env ? (size_t)std::strtoull(env, nullptr, 10) : (size_t)(1 << 30);
    }();
    return cap;
}

namespace detail {

struct TransposedWeightKey
{
    uintptr_t data_ptr;
    c10::ScalarType dtype;
    std::vector<int64_t> sizes;
    std::vector<int64_t> strides;
    int64_t version;
};

struct CachedTransposedWeight
{
    TransposedWeightKey key;
    at::Tensor source;     // pins the buffer: no reuse of its address while cached
    at::Tensor transposed; // the [K, N] row-major copy
    uint64_t stamp;
};

struct TransposedWeightCache
{
    std::mutex mutex;
    std::vector<CachedTransposedWeight> entries;
    size_t bytes = 0;
    uint64_t stamp = 0;
};

inline TransposedWeightCache& weight_cache()
{
    static TransposedWeightCache cache;
    return cache;
}

inline bool same_key(const TransposedWeightKey& a, const TransposedWeightKey& b)
{
    return a.data_ptr == b.data_ptr && a.dtype == b.dtype && a.version == b.version &&
        a.sizes == b.sizes && a.strides == b.strides;
}

inline void dispatch_weight_transpose(const at::Tensor& src, const at::Tensor& dst, DeviceContext* device)
{
    // src [N, K] -> dst [K, N]; the kernel guards every boundary element
    const int64_t N = src.size(0);
    const int64_t K = src.size(1);

    PushConstantBuilder builder{};
    builder.push(get_tensor_address(src));
    builder.push(get_tensor_address(dst));
    builder.push((uint32_t)N);                 // rows
    builder.push((uint32_t)K);                 // cols
    builder.push((uint32_t)src.stride(0));     // src row stride
    builder.push((uint32_t)src.stride(1));     // src col stride
    builder.push((uint32_t)dst.stride(0));     // dst row stride
    builder.push((uint32_t)dst.stride(1));     // dst col stride

    constexpr uint32_t TILE = 64; // must match TRANS_TILE in matmul_skinny.slang
    device->shader_manager->dispatchShader(
        ShaderKey{torchvulkan::Kernel::TRANSPOSE_WEIGHT, src.scalar_type()},
        device->default_subgroup_size,
        SpecializationArgs{}, // no specialization constants in the transpose kernel
        builder.build(),
        /* read = */ {src},
        /* write = */ {dst},
        (uint32_t)((N + TILE - 1) / TILE), (uint32_t)((K + TILE - 1) / TILE), 1
    );
}

} // namespace detail

// Builds (or fetches) the row-major [K, N] copy of a k-contiguous [N, K] weight.
// Returns an empty tensor when the weight is not eligible; the caller stays on
// the original layout then.
inline at::Tensor transposed_weight(const at::Tensor& weight, DeviceContext* device)
{
    if (!weight_transpose_enabled()) return at::Tensor();
    TORCH_CHECK(weight.dim() == 2, "torchvulkan [ERROR]: the transposed-weight cache expects a 2D weight, got ", weight.sizes(), ".");
    // `weight` is the matmul's B: a [K, N] view whose k axis (dim 0) is the
    // unit-stride one — an [N, K] tensor handed over as its transpose. The
    // kernel wants the buffer's own [N, K] orientation (rows = N, cols = K,
    // unit-stride columns), which is this view's transpose — still the same
    // storage, no copy.
    const int64_t K = weight.size(0);
    const int64_t N = weight.size(1);
    if (N == 0 || K == 0) return at::Tensor();

    static const bool debug = [] {
        const char* env = std::getenv("TORCHVULKAN_MM_DEBUG");
        return env && *env && *env != '0';
    }();

    detail::TransposedWeightKey key{
        (uintptr_t)weight.data_ptr(), weight.scalar_type(),
        weight.sizes().vec(), weight.strides().vec(),
        weight.unsafeGetTensorImpl()->version_counter().current_version()};

    auto& cache = detail::weight_cache();
    {
        std::lock_guard<std::mutex> lock(cache.mutex);
        for (auto& entry : cache.entries)
        {
            if (detail::same_key(entry.key, key))
            {
                entry.stamp = ++cache.stamp;
                if (debug) std::fprintf(stderr, "[mm-transpose] hit %lldx%lld %s\n",
                    (long long)K, (long long)N, c10::toString(weight.scalar_type()));
                return entry.transposed;
            }
        }
    }

    // eligible weights only: the transpose kernel's wide loads need the 16-byte
    // alignment, and below ~256 KB the per-call saving never pays for the copy
    if (get_tensor_address(weight) % 16 != 0 ||
        weight.numel() * weight.element_size() < (256 << 10))
    {
        return at::Tensor();
    }

    at::Tensor transposed = at::empty({K, N}, weight.options());
    at::Tensor source = weight.t(); // [N, K], unit stride along k
    detail::dispatch_weight_transpose(source, transposed, device);

    {
        std::lock_guard<std::mutex> lock(cache.mutex);
        cache.stamp++;
        const size_t bytes = (size_t)transposed.numel() * transposed.element_size();
        const size_t cap = weight_transpose_cache_cap(); // 0 = uncapped
        if (cap == 0 || bytes <= cap)
        {
            auto evict_one = [&]() {
                // prefer entries whose source storage only the cache still
                // references (dead temporaries, e.g. a finished test's weight),
                // then the least recently used — a live model weight is held by
                // its module, so it only loses its slot once it is really gone
                auto best = cache.entries.end();
                for (auto it = cache.entries.begin(); it != cache.entries.end(); ++it)
                {
                    const bool dead = it->source.storage().use_count() <= 1;
                    if (best == cache.entries.end()) { best = it; continue; }
                    const bool best_dead = best->source.storage().use_count() <= 1;
                    if (dead != best_dead ? dead : it->stamp < best->stamp) best = it;
                }
                TORCH_CHECK(best != cache.entries.end(), "torchvulkan [ERROR]: the transposed-weight cache tried to evict from an empty cache.");
                cache.bytes -= (size_t)best->transposed.numel() * best->transposed.element_size();
                if (debug) std::fprintf(stderr, "[mm-transpose] evict %lldx%lld\n",
                    (long long)best->key.sizes[1], (long long)best->key.sizes[0]);
                cache.entries.erase(best);
            };
            while (cap > 0 && cache.bytes + bytes > cap && !cache.entries.empty())
            {
                evict_one();
            }
            cache.bytes += bytes;
            cache.entries.push_back(detail::CachedTransposedWeight{key, weight, transposed, cache.stamp});
        }
        if (debug) std::fprintf(stderr, "[mm-transpose] build %lldx%lld %s (%zu entries, %zu bytes cached)\n",
            (long long)K, (long long)N, c10::toString(weight.scalar_type()), cache.entries.size(), cache.bytes);
    }
    return transposed;
}

} // namespace torchvulkan
