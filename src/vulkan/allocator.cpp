#include "allocator.h"
#include "alloc_context.h"
#include "shader.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>

VulkanAllocator globalVulkanAllocator;
REGISTER_ALLOCATOR(c10::DeviceType::PrivateUse1, &globalVulkanAllocator);

namespace {

// host-memory fallback accounting (see allocator.h): cumulative count/bytes of
// buffers allocated in host memory instead of VRAM, plus the warning levels
// already fired (bit per threshold)
std::atomic<uint64_t> g_hostFallbackCount{0};
std::atomic<uint64_t> g_hostFallbackBytes{0};
std::atomic<uint32_t> g_hostFallbackWarned{0};

void recordHostFallback(size_t bytes, const std::string& deviceName)
{
    const uint64_t count = g_hostFallbackCount.fetch_add(1, std::memory_order_relaxed) + 1;
    const uint64_t total = g_hostFallbackBytes.fetch_add(bytes, std::memory_order_relaxed) + bytes;

    // A spill quietly costs up to ~50x on PCIe, so it must not stay silent:
    // warn on the first spill and each time the cumulative total crosses
    // 64 MB / 512 MB / 4 GB — with the running sums in the message. Totals
    // stay queryable via torchvulkan.host_memory_fallback().
    static constexpr uint64_t THRESHOLDS[] = {0, 1ull << 26, 1ull << 29, 1ull << 32};
    for (uint32_t level = 0; level < 4; ++level) {
        if (total < THRESHOLDS[level]) break;
        const uint32_t bit = 1u << level;
        if (g_hostFallbackWarned.load(std::memory_order_relaxed) & bit) continue;
        if (g_hostFallbackWarned.fetch_or(bit) & bit) continue;
        TORCH_WARN("torchvulkan [WARNING]: Vulkan device memory is exhausted, allocating in HOST memory on ", deviceName,
            " (PCIe-slow, up to ~50x slower). Cumulative: ", count, " allocations / ", total,
            " bytes. Query torchvulkan.host_memory_fallback() for the running totals; set "
            "TORCHVULKAN_STRICT_ALLOCATION=1 to raise an out-of-memory error instead.");
    }
}

// The host-memory fallback is a safety valve, not a second memory pool. A
// discrete GPU reaches it over PCIe (up to ~50x slower), and a multi-GB spill
// fills system RAM until the driver cannot build a command submission any
// more: vkQueueSubmit then returns VK_ERROR_DEVICE_LOST (-4) instead of a
// diagnosable out-of-memory. Cap the cumulative spill so VRAM exhaustion
// surfaces as an OutOfMemoryError at the allocation that asked for the memory.
// TORCHVULKAN_HOST_FALLBACK_LIMIT=<bytes> overrides the cap; 0 disables it.
struct HostFallbackConfig
{
    bool configured = false;
    size_t limit = 0; // 0 = unbounded
};

HostFallbackConfig hostFallbackConfig()
{
    static const HostFallbackConfig config = [] {
        HostFallbackConfig parsed;
        const char* env = std::getenv("TORCHVULKAN_HOST_FALLBACK_LIMIT");
        if (env == nullptr || env[0] == '\0') return parsed;
        char* end = nullptr;
        const unsigned long long bytes = std::strtoull(env, &end, 10);
        if (end == env) return parsed;
        parsed.configured = true;
        parsed.limit = static_cast<size_t>(bytes);
        return parsed;
    }();
    return config;
}

size_t hostFallbackLimit(DeviceContext* device)
{
    const HostFallbackConfig config = hostFallbackConfig();
    if (config.configured) return config.limit == 0 ? SIZE_MAX : config.limit;
    // default: a quarter of the VRAM budget, at most 1 GiB
    return std::min<size_t>(device->memoryBudget() / 4, size_t(1) << 30);
}

bool hostFallbackAllowed(DeviceContext* device, size_t size)
{
    const size_t limit = hostFallbackLimit(device);
    return limit == SIZE_MAX || g_hostFallbackBytes.load(std::memory_order_relaxed) + size <= limit;
}

} // namespace

std::pair<uint64_t, uint64_t> hostMemoryFallbackStats()
{
    return {g_hostFallbackCount.load(std::memory_order_relaxed), g_hostFallbackBytes.load(std::memory_order_relaxed)};
}

void resetHostMemoryFallbackStats()
{
    g_hostFallbackCount.store(0, std::memory_order_relaxed);
    g_hostFallbackBytes.store(0, std::memory_order_relaxed);
    g_hostFallbackWarned.store(0, std::memory_order_relaxed);
}

bool VulkanAllocator::initialized()
{
    return VulkanContext::IsInitialized();
}

void VulkanAllocator::emptyCache(c10::MempoolId_t /* mempool_id */)
{
    for (DeviceContext* device : VulkanContext::Instance().devices) device->releaseCachedBuffers(SIZE_MAX, MemoryUsage::DEVICE_ONLY);
}

void VulkanAllocator::recordStream(const c10::DataPtr& /* ptr */, c10::Stream /* stream */) {}

c10::CachingDeviceAllocator::DeviceStats VulkanAllocator::getDeviceStats(c10::DeviceIndex index)
{
    DeviceContext* device = VulkanContext::Instance().GetDeviceContext(index);
    c10::CachingDeviceAllocator::DeviceStats stats;
    auto aggregate = static_cast<size_t>(c10::CachingAllocator::StatType::AGGREGATE);
    for (c10::CachingAllocator::StatArray* stat : {&stats.allocated_bytes, &stats.active_bytes, &stats.requested_bytes}) {
        c10::CachingAllocator::Stat& s = (*stat)[aggregate];
        s.current = static_cast<int64_t>(device->allocated_bytes.load());
        s.peak = static_cast<int64_t>(device->peak_allocated_bytes.load());
        s.allocated = static_cast<int64_t>(device->total_allocated_bytes.load());
        s.freed = static_cast<int64_t>(device->total_freed_bytes.load());
    }
    c10::CachingAllocator::Stat& reserved = stats.reserved_bytes[aggregate];
    reserved.current = static_cast<int64_t>(device->reservedBytes());
    reserved.peak = std::max(reserved.current, static_cast<int64_t>(device->peak_reserved_bytes.load()));
    return stats;
}

void VulkanAllocator::resetAccumulatedStats(c10::DeviceIndex index)
{
    DeviceContext* device = VulkanContext::Instance().GetDeviceContext(index);
    device->total_allocated_bytes.store(0);
    device->total_freed_bytes.store(0);
}

void VulkanAllocator::resetPeakStats(c10::DeviceIndex index)
{
    DeviceContext* device = VulkanContext::Instance().GetDeviceContext(index);
    device->peak_allocated_bytes.store(device->allocated_bytes.load());
    device->peak_reserved_bytes.store(device->reservedBytes());
}

std::pair<size_t, size_t> VulkanAllocator::getMemoryInfo(c10::DeviceIndex index)
{
    DeviceContext* device = VulkanContext::Instance().GetDeviceContext(index);
    return {device->memoryFree(), device->memoryTotal()};
}

c10::DataPtr VulkanAllocator::allocate(size_t nbytes)
{
    c10::Device device(c10::DeviceType::PrivateUse1, VulkanContext::CurrentDevice());
    if (nbytes == 0) return {nullptr, nullptr, &VulkanAllocator::deleter, device};

    // record the request (consuming the shape/dtype hint the tensor factory
    // ops attached) before touching the device, so even a failing request
    // ends up in the thread-local ring the OOM message prints
    torchvulkan::alloc_context::record(nbytes);

    DeviceContext* context = VulkanContext::Instance().CurrentDeviceContext();
    VulkanBuffer* buffer = allocateBuffer(context, nbytes, MemoryUsage::DEVICE_ONLY);
    context->recordAllocation(buffer->size());
    c10::reportMemoryUsageToProfiler(buffer, static_cast<int64_t>(buffer->size()), context->allocated_bytes.load(), context->reservedBytes(), device);
    return {buffer, buffer, &VulkanAllocator::deleter, device};
}

void VulkanAllocator::deleter(void* ptr)
{
    if (ptr == nullptr || VulkanContext::IsInBadFork()) return;
    VulkanBuffer* buffer = static_cast<VulkanBuffer*>(ptr);
    DeviceContext* owner = buffer->owner();
    owner->recordFree(buffer->size());
    c10::reportMemoryUsageToProfiler(buffer, -static_cast<int64_t>(buffer->size()), owner->allocated_bytes.load(), owner->reservedBytes(),
                                     c10::Device(c10::DeviceType::PrivateUse1, owner->index));

    // a buffer that spilled into system RAM is freed, not cached
    if (buffer->deviceLocal()) buffer->owner()->cache.deleteBuffer(buffer);
    else buffer->owner()->shader_manager->destroyAfterFlush(buffer);
}

void VulkanAllocator::copy_data(void* dest, const void* src, std::size_t count) const
{
    copy_device_to_device(dest, /* dest_offset = */ 0, src, /* src_offset = */ 0, count);
}

void VulkanAllocator::copy_host_to_device(void* dest, uint64_t dest_offset, const void* src, std::size_t count) const
{
    if (count == 0) return;
    TORCH_CHECK(src != nullptr, "torchvulkan [ERROR]: Source tensor cannot be null.");
    TORCH_CHECK(dest != nullptr, "torchvulkan [ERROR]: Destination tensor cannot be null.");
    VulkanBuffer* dstBuffer = static_cast<VulkanBuffer*>(dest);
    DeviceContext* device = dstBuffer->owner();

    VulkanBuffer* stagingBuffer = allocateBuffer(device, count, MemoryUsage::HOST_TO_DEVICE);
    std::memcpy(stagingBuffer->data(), src, count);
    stagingBuffer->flush();

    device->shader_manager->dispatchCopy(stagingBuffer, /* srcOffset = */ 0, dstBuffer, dest_offset, count, /* release_after = */ stagingBuffer);
}

void VulkanAllocator::copy_device_to_host(void* dest, const void* src, uint64_t src_offset, std::size_t count) const
{
    if (count == 0) return;
    TORCH_CHECK(src != nullptr, "torchvulkan [ERROR]: Source tensor cannot be null.");
    TORCH_CHECK(dest != nullptr, "torchvulkan [ERROR]: Destination tensor cannot be null.");
    VulkanBuffer* srcBuffer = static_cast<VulkanBuffer*>(const_cast<void*>(src));
    DeviceContext* device = srcBuffer->owner();

    VulkanBuffer* stagingBuffer = allocateBuffer(device, count, MemoryUsage::DEVICE_TO_HOST);
    device->shader_manager->dispatchCopy(srcBuffer, src_offset, stagingBuffer, /* dstOffset = */ 0, count);

    try {
        device->flush();
    } catch (...) {
        device->cache.deleteBuffer(stagingBuffer);
        throw;
    }

    stagingBuffer->invalidate();
    std::memcpy(dest, stagingBuffer->data(), count);
    device->cache.deleteBuffer(stagingBuffer);
}

void VulkanAllocator::copy_device_to_device(void* dest, uint64_t dest_offset, const void* src, uint64_t src_offset, std::size_t count) const
{
    if (count == 0) return;
    TORCH_CHECK(src != nullptr, "torchvulkan [ERROR]: Source tensor cannot be null.");
    TORCH_CHECK(dest != nullptr, "torchvulkan [ERROR]: Destination tensor cannot be null.");
    VulkanBuffer* srcBuffer = static_cast<VulkanBuffer*>(const_cast<void*>(src));
    VulkanBuffer* dstBuffer = static_cast<VulkanBuffer*>(dest);
    DeviceContext* srcDevice = srcBuffer->owner();
    DeviceContext* dstDevice = dstBuffer->owner();

    if (srcDevice == dstDevice)
    {
        dstBuffer->owner()->shader_manager->dispatchCopy(srcBuffer, src_offset, dstBuffer, dest_offset, count);
        return;
    }

    // TODO: upgrade this to VK_EXT_external_memory_host if supported by the device
    VulkanBuffer* download = allocateBuffer(srcDevice, count, MemoryUsage::DEVICE_TO_HOST);
    VulkanBuffer* upload = nullptr;
    try {
        srcDevice->shader_manager->dispatchCopy(srcBuffer, src_offset, download, /* dstOffset = */ 0, count);
        srcDevice->flush();
        download->invalidate();

        upload = allocateBuffer(dstDevice, count, MemoryUsage::HOST_TO_DEVICE);
        std::memcpy(upload->data(), download->data(), count);
        upload->flush();
    } catch (...) {
        srcDevice->cache.deleteBuffer(download);
        throw;
    }
    srcDevice->cache.deleteBuffer(download);

    dstDevice->shader_manager->dispatchCopy(upload, /* srcOffset = */ 0, dstBuffer, dest_offset, count, /* release_after = */ upload);
}

VulkanBuffer* VulkanAllocator::createBuffer(DeviceContext* device, size_t size, MemoryUsage usage)
{
    auto buffer = std::make_unique<VulkanBuffer>(device);
    if (buffer->createBuffer(size, usage) != VK_SUCCESS) return nullptr;
    return buffer.release();
}

VulkanBuffer* VulkanAllocator::allocateBuffer(DeviceContext* device, size_t size, MemoryUsage usage)
{
    if (device->device_lost.load(std::memory_order_relaxed)) device->raiseDeviceLost(VK_ERROR_DEVICE_LOST);

    size = VulkanCache::roundBufferSize(size);
    if (VulkanBuffer* buffer = device->cache.allocateBuffer(size, usage)) return buffer;

    size_t budget = device->memoryBudget();
    size_t used = device->memoryUsage();

    // the budget check counts committed-but-free block space as used (VMA sub-allocates and
    // does not return blocks to the driver), but a request that fits the largest free range
    // inside committed blocks needs no new driver memory: worth one create attempt past it
    bool carvable = usage == MemoryUsage::DEVICE_ONLY && device->committedFreeRange() >= size;
    if (usage != MemoryUsage::DEVICE_ONLY || used + size <= budget || carvable)
    {
        if (VulkanBuffer* buffer = createBuffer(device, size, usage))
        {
            if (usage != MemoryUsage::DEVICE_ONLY || buffer->deviceLocal()) return buffer;
            // VMA preferred device memory but had to serve the host-visible heap
            // because our cache holds the VRAM: free the cache and retry before
            // accepting the PCIe-slow fallback (long recorded chains — the
            // bitonic sort's ping-pong — slow down enough there to trip the
            // driver's compute-queue timeout and lose the device)
            delete buffer;
        }
    }

    if (device->releaseCachedBuffers(size, usage))
    {
        if (VulkanBuffer* buffer = createBuffer(device, size, usage))
        {
            if (usage != MemoryUsage::DEVICE_ONLY || buffer->deviceLocal()) return buffer;
            delete buffer;
        }
    }

    if (usage == MemoryUsage::DEVICE_ONLY)
    {
        // the host-memory fallback is only reached with an empty cache now; the
        // budget/cap checks below apply to it as they did before
        if (!VulkanContext::Instance().strictAllocationEnabled() && hostFallbackAllowed(device, size))
        {
            if (VulkanBuffer* buffer = createBuffer(device, size, usage))
            {
                recordHostFallback(size, device->properties.deviceName);
                return buffer;
            }
        }
    }
    else if (VulkanBuffer* buffer = createBuffer(device, size, usage))
    {
        return buffer;
    }

    // diagnostics for the OutOfMemoryError: the failing request itself is
    // the last entry of the thread-local ring (VulkanAllocator::allocate
    // records it before reaching here), so the message names the shape and
    // dtype of the tensor that exhausted the device
    const char* usage_kind =
        usage == MemoryUsage::HOST_TO_DEVICE ? "host-to-device staging" :
        usage == MemoryUsage::DEVICE_TO_HOST ? "device-to-host staging" : "device buffer";
    const bool strict = VulkanContext::Instance().strictAllocationEnabled();
    const size_t limit = hostFallbackLimit(device);
    const auto [fallback_count, fallback_bytes] = hostMemoryFallbackStats();
    std::string fallback_note;
    if (strict)
        fallback_note = "; TORCHVULKAN_STRICT_ALLOCATION is ON, so no spill was attempted for this request.";
    else if (limit != SIZE_MAX && fallback_bytes + size > limit)
        fallback_note = "; this request was not spilled either — it does not fit the host-memory fallback budget (" +
            torchvulkan::alloc_context::format_bytes(limit) + ", TORCHVULKAN_HOST_FALLBACK_LIMIT).";
    else
        fallback_note = ".";

    TORCH_CHECK_WITH(OutOfMemoryError, false, "torchvulkan [ERROR]: Out of memory on ", device->properties.deviceName,
        ". Tried to allocate ", size, " bytes (", torchvulkan::alloc_context::format_bytes(size), ", ", usage_kind,
        ") with ", device->memoryUsage(), " bytes (", torchvulkan::alloc_context::format_bytes(device->memoryUsage()),
        ") of ", device->memoryBudget(), " bytes (", torchvulkan::alloc_context::format_bytes(device->memoryBudget()),
        ") in use.", torchvulkan::alloc_context::describe(),
        "\nHost-memory fallback so far: ", fallback_count, " allocations / ", fallback_bytes, " bytes (",
        torchvulkan::alloc_context::format_bytes(fallback_bytes),
        ") spilled into system RAM — see torchvulkan.host_memory_fallback()",
        fallback_note
    );
}