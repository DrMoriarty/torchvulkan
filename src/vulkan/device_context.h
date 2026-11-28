#pragma once
#include <ATen/core/Generator.h>
#include <c10/core/Device.h>
#include <volk.h>

#include <atomic>

#include "vk_mem_alloc.h"
#include "cache.h"

class VulkanShaderManager;
class Autotuner;

struct DeviceContext {
    c10::DeviceIndex index = -1;
    VkDevice device = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkQueue computeQueue = VK_NULL_HANDLE;
    uint32_t computeQueueFamily = UINT32_MAX;
    VkCommandPool commandPool = VK_NULL_HANDLE;
    VmaAllocator allocator = VK_NULL_HANDLE;
    uint32_t vram_heap_index = 0;
    VolkDeviceTable device_table{};
    VkPhysicalDeviceProperties properties{};
    VkDriverId driver_id = static_cast<VkDriverId>(0);
    VulkanShaderManager* shader_manager = nullptr;
    Autotuner* tuner = nullptr;
    VulkanCache cache;
    at::Generator generator;
    bool valid = true;
    // set when the driver reported VK_ERROR_DEVICE_LOST: a lost device cannot
    // execute anything else in this process, so later submissions fail fast
    // with a diagnosable error instead of reaching the driver again
    std::atomic<bool> device_lost{false};

    bool support_float64 = false;
    bool support_int64 = false;
    bool support_float32 = false;
    bool support_int32 = false;
    bool support_float16 = false;
    bool support_bfloat16 = false;
    bool support_int16 = false;
    bool support_int8 = false;
    // VK_KHR_16bit_storage: 16-bit values may be loaded from and stored to
    // buffers (and pushed as constants) without any 16-bit arithmetic. On such
    // devices fp16/bf16 tensors live as raw bit patterns computed in float32 -
    // the storage dtypes of core/dtype.slang - while `support_float16` /
    // `support_bfloat16` mean the SPIR-V-native 16-bit float kernels.
    bool support_16bit_storage = false;
    bool support_16bit_push = false;

    bool support_coopmat = false;
    bool support_bfloat16_coopmat = false;
    bool support_subgroup_control = false;
    bool support_subgroup_extended_types = false;
    bool support_subgroup_arithmetic = false;
    bool support_pipeline_statistics = false;
    bool support_memory_budget = false;
    uint32_t min_subgroup_size = 0;
    uint32_t max_subgroup_size = 0;
    uint32_t default_subgroup_size = 0;
    uint32_t max_workgroup_subgroups = 0;

    std::atomic<size_t> allocated_bytes{0};
    std::atomic<size_t> peak_allocated_bytes{0};
    std::atomic<size_t> total_allocated_bytes{0};
    std::atomic<size_t> total_freed_bytes{0};
    std::atomic<size_t> peak_reserved_bytes{0};

    DeviceContext() { cache.setOwner(this); }
    DeviceContext(const DeviceContext&) = delete;
    DeviceContext& operator=(const DeviceContext&) = delete;
    ~DeviceContext();

    size_t memoryBudget();
    size_t memoryUsage();
    size_t memoryTotal();
    size_t memoryFree();
    // the largest free range inside committed blocks: a request that fits can be carved
    // out of memory the process already holds, without new driver memory
    size_t committedFreeRange();
    bool releaseCachedBuffers(size_t size, MemoryUsage usage);
    size_t reservedBytes() { return allocated_bytes.load() + cache.cachedDeviceBytes(); }
    void recordAllocation(size_t bytes);
    void recordFree(size_t bytes);
    void flush();

    // a failed vkQueueSubmit/vkWaitForFences: throws a diagnosable error naming
    // the VkResult; VK_ERROR_DEVICE_LOST also marks the device unusable
    void checkSubmitResult(VkResult result, const char* call);
    // throws the "device lost" error and marks this device; `call` is the
    // failing API call, or nullptr when the device was already lost earlier
    [[noreturn]] void raiseDeviceLost(VkResult result, const char* call = nullptr);

private:
    std::atomic<size_t> held_budget{0};
    size_t driverBudget();
};