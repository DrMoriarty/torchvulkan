#include "device_context.h"
#include "shader.h"
#include "autotuner.h"
#include "alloc_context.h"
#include "allocator.h"

static constexpr double VRAM_USAGE_LIMIT = 0.95;

void DeviceContext::flush()
{
    shader_manager->flush();
}

void DeviceContext::checkSubmitResult(VkResult result, const char* call)
{
    if (result == VK_SUCCESS) return;
    if (result == VK_ERROR_DEVICE_LOST) raiseDeviceLost(result, call);
    TORCH_CHECK(false, "torchvulkan [ERROR]: ", call, " failed with VkResult ", result, " (", vkResultName(result), ").");
}

void DeviceContext::raiseDeviceLost(VkResult result, const char* call)
{
    const bool first = !device_lost.exchange(true);
    const auto [fallback_count, fallback_bytes] = hostMemoryFallbackStats();

    std::string message = "torchvulkan [ERROR]: ";
    if (call != nullptr)
        message += std::string(call) + " failed with VkResult " + std::to_string(result) + " (" + vkResultName(result) +
                   ") on " + properties.deviceName + ".";
    else
        message += "the Vulkan device " + std::string(properties.deviceName) + " is lost (VK_ERROR_DEVICE_LOST) and cannot be used again.";

    message += first
        ? " The driver stopped executing commands on this device: every later submission fails, so the process cannot use the GPU any more."
        : " The device was already lost earlier in this process.";

    if (fallback_bytes > 0)
        message += " A lost device is how a driver reports running out of memory while building a command submission (instead of a "
                   "diagnosable VK_ERROR_OUT_OF_DEVICE_MEMORY); the host-memory fallback had spilled " +
                   std::to_string(fallback_count) + " allocations / " + std::to_string(fallback_bytes) + " bytes (" +
                   torchvulkan::alloc_context::format_bytes(fallback_bytes) +
                   ") into system RAM before this submission — see torchvulkan.host_memory_fallback().";
    else
        message += " A lost device is usually a driver-side GPU hang or a driver out-of-memory while building a command submission.";

    message += " Lower the memory footprint (smaller batch/sequence, activation checkpointing, 16-bit or quantized weights) or set "
               "TORCHVULKAN_STRICT_ALLOCATION=1 to fail at the allocation that exhausts VRAM; restart the process to get a working device back.";
    message += torchvulkan::alloc_context::describe();
    TORCH_CHECK(false, message);
}

size_t DeviceContext::driverBudget()
{
    VmaBudget budgets[VK_MAX_MEMORY_HEAPS];
    vmaGetHeapBudgets(allocator, budgets);
    double limit = support_memory_budget ? VRAM_USAGE_LIMIT : 1.0;
    return static_cast<size_t>(budgets[vram_heap_index].budget * limit);
}

size_t DeviceContext::memoryBudget()
{
    size_t budget = driverBudget();
    size_t held = held_budget.load();
    if (budget < held) return held;
    if (held != 0) held_budget.compare_exchange_strong(held, 0); // the driver has caught up with our last free
    return budget;
}

bool DeviceContext::releaseCachedBuffers(size_t size, MemoryUsage usage)
{
    // no cached buffer is in use once pending work has run
    shader_manager->flush();
    vmaSetCurrentFrameIndex(allocator, 0);
    size_t budget = memoryBudget();
    size_t driver = driverBudget();

    // on unified memory staging buffers share the heap, so once the requested pool is empty free the other one too
    MemoryUsage other = usage == MemoryUsage::DEVICE_ONLY ? MemoryUsage::HOST_TO_DEVICE : MemoryUsage::DEVICE_ONLY;
    bool freed = false;
    while (size > budget || memoryUsage() > budget - size) {
        if (!cache.releaseOldestBuffer(usage) && !cache.releaseOldestBuffer(other)) break; // cache empty
        freed = true;
        // sub-allocated blocks do not shrink the committed usage, but the freed ranges inside
        // them do serve new requests: stop once the released space can hold the request
        if (size <= budget && committedFreeRange() >= size) break;
    }

    if (freed) {
        held_budget.store(driver);
        vmaSetCurrentFrameIndex(allocator, 0);
    }

    return size <= budget && (memoryUsage() <= budget - size || committedFreeRange() >= size);
}

size_t DeviceContext::memoryUsage()
{
    VmaBudget budgets[VK_MAX_MEMORY_HEAPS];
    vmaGetHeapBudgets(allocator, budgets);
    return budgets[vram_heap_index].usage;
}

size_t DeviceContext::memoryTotal()
{
    const VkPhysicalDeviceMemoryProperties* props = nullptr;
    vmaGetMemoryProperties(allocator, &props);
    return props->memoryHeaps[vram_heap_index].size;
}

size_t DeviceContext::memoryFree()
{
    vmaSetCurrentFrameIndex(allocator, 0);
    size_t budget = memoryBudget();
    size_t used = memoryUsage();
    return budget > used ? budget - used : 0;
}

size_t DeviceContext::committedFreeRange()
{
    VmaTotalStatistics stats;
    vmaCalculateStatistics(allocator, &stats);
    return stats.memoryHeap[vram_heap_index].unusedRangeSizeMax;
}

void DeviceContext::recordAllocation(size_t bytes)
{
    size_t now = allocated_bytes.fetch_add(bytes) + bytes;
    total_allocated_bytes.fetch_add(bytes);
    size_t peak = peak_allocated_bytes.load();
    while (now > peak && !peak_allocated_bytes.compare_exchange_weak(peak, now)) {}
    size_t reserved = reservedBytes();
    size_t peak_reserved = peak_reserved_bytes.load();
    while (reserved > peak_reserved && !peak_reserved_bytes.compare_exchange_weak(peak_reserved, reserved)) {}
}

void DeviceContext::recordFree(size_t bytes)
{
    allocated_bytes.fetch_sub(bytes);
    total_freed_bytes.fetch_add(bytes);
}

DeviceContext::~DeviceContext()
{
    delete tuner;
    tuner = nullptr;
    delete shader_manager;
    shader_manager = nullptr;

    cache.clear();

    if (commandPool != VK_NULL_HANDLE) device_table.vkDestroyCommandPool(device, commandPool, nullptr);
    if (allocator != VK_NULL_HANDLE) vmaDestroyAllocator(allocator);
    if (device != VK_NULL_HANDLE) device_table.vkDestroyDevice(device, nullptr);
}
