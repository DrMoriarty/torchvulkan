#include <torch/extension.h>
#include <torch/csrc/Generator.h>
#include "vulkan/vulkan_context.h"
#include "vulkan/memory.h"
#include "vulkan/allocator.h"
#include "vulkan/alloc_context.h"
#include "vulkan/generator.h"
#include "vulkan/shader.h"
#include "api/ops/fusion.h"
#include "api/ops/helpers.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "torchvulkan backend";

    m.def("is_available", []() -> bool {
        try {
            return VulkanContext::Instance().getDeviceCount() > 0;
        } catch (...) {
            return false;
        }
    });

    m.def("device_count", []() -> int64_t {
        try {
            return static_cast<int64_t>(VulkanContext::Instance().getDeviceCount());
        } catch (...) {
            return 0;
        }
    });

    m.def("current_device", []() -> int64_t {
        return static_cast<int64_t>(VulkanContext::CurrentDevice());
    });

    m.def("synchronize", [](int64_t device_index) {
        VulkanContext::Instance().GetDeviceContext(static_cast<c10::DeviceIndex>(device_index))->flush();
    }, py::call_guard<py::gil_scoped_release>());

    m.def("_default_generator", [](int64_t device_index) {
        return py::reinterpret_steal<py::object>(THPGenerator_initDefaultGenerator(VulkanGeneratorImpl::default_generator(device_index)));
    });

    m.def("_manual_seed", [](int64_t device_index, uint64_t seed) {
        VulkanGeneratorImpl::manual_seed(static_cast<c10::DeviceIndex>(device_index), seed);
    });

    m.def("_manual_seed_all", [](uint64_t seed) {
        VulkanGeneratorImpl::manual_seed_all(seed);
    });

    m.def("_is_in_bad_fork", []() -> bool {
        return VulkanContext::IsInBadFork();
    });

    m.def("empty_cache", []() {
        for (DeviceContext* device : VulkanContext::Instance().devices) device->releaseCachedBuffers(SIZE_MAX, MemoryUsage::DEVICE_ONLY);
    }, py::call_guard<py::gil_scoped_release>());

    m.def("_fusion_stats", []() -> std::tuple<uint64_t, uint64_t> {
        return torchvulkan::fusion_stats();
    });

    m.def("_save_pipeline_caches", []() {
        if (!VulkanContext::IsInitialized() || VulkanContext::IsInBadFork()) return;
        for (DeviceContext* device : VulkanContext::Instance().devices) device->cache.savePipelineCache();
    });

    m.def("_amp_supported_dtypes", [](int64_t device_index) {
        DeviceContext* device = VulkanContext::Instance().GetDeviceContext(static_cast<c10::DeviceIndex>(device_index));
        std::vector<py::object> dtypes;
        // the 16-bit float dtypes run either the native fp16/bf16 kernels or
        // the storage ones (16-bit storage, float32 compute) — autocast may
        // emit them when either path exists
        if (is_dtype_supported(device, at::kHalf)) dtypes.push_back(py::reinterpret_borrow<py::object>(reinterpret_cast<PyObject*>(torch::getTHPDtype(at::kHalf))));
        if (is_dtype_supported(device, at::kBFloat16)) dtypes.push_back(py::reinterpret_borrow<py::object>(reinterpret_cast<PyObject*>(torch::getTHPDtype(at::kBFloat16))));
        return dtypes;
    });

    m.def("_memory_usage", [](int64_t device_index) -> uint64_t {
        return VulkanContext::Instance().GetDeviceContext(static_cast<c10::DeviceIndex>(device_index))->memoryUsage();
    });

    m.def("_memory_reserved", [](int64_t device_index) -> uint64_t {
        return VulkanContext::Instance().GetDeviceContext(static_cast<c10::DeviceIndex>(device_index))->reservedBytes();
    });

    m.def("_mem_get_info", [](int64_t device_index) -> std::pair<uint64_t, uint64_t> {
        DeviceContext* device = VulkanContext::Instance().GetDeviceContext(static_cast<c10::DeviceIndex>(device_index));
        return {device->memoryFree(), device->memoryTotal()};
    });

    m.def("_memory_allocated", [](int64_t device_index) -> uint64_t {
        return VulkanContext::Instance().GetDeviceContext(static_cast<c10::DeviceIndex>(device_index))->allocated_bytes.load();
    });

    m.def("_max_memory_allocated", [](int64_t device_index) -> uint64_t {
        return VulkanContext::Instance().GetDeviceContext(static_cast<c10::DeviceIndex>(device_index))->peak_allocated_bytes.load();
    });

    m.def("_reset_peak_memory_stats", [](int64_t device_index) {
        DeviceContext* device = VulkanContext::Instance().GetDeviceContext(static_cast<c10::DeviceIndex>(device_index));
        device->peak_allocated_bytes.store(device->allocated_bytes.load());
    });

    // host-memory fallback of the allocator (allocator.cpp): cumulative count
    // and byte volume of buffers allocated in host memory instead of VRAM
    m.def("_host_memory_fallback_stats", []() -> std::pair<uint64_t, uint64_t> {
        return hostMemoryFallbackStats();
    });

    m.def("_reset_host_memory_fallback_stats", []() {
        resetHostMemoryFallbackStats();
    });

    // thread-local ring of the last large allocation requests (vulkan/alloc_context.h):
    // what the OutOfMemoryError message prints, queryable before it fires
    m.def("alloc_context", []() {
        std::vector<py::dict> out;
        for (const auto& record : torchvulkan::alloc_context::snapshot())
        {
            py::dict entry;
            entry["bytes"] = py::int_(record.nbytes);
            entry["shape"] = record.shape;
            entry["dtype"] = record.dtype;
            entry["op"] = record.op;
            out.push_back(std::move(entry));
        }
        return out;
    });

    m.def("clear_alloc_context", []() {
        torchvulkan::alloc_context::clear();
    });

    m.def("_record_storage_slice_deleter", [](const at::Tensor& slice) {
        storage_slice_deleter() = slice.storage().data_ptr().get_deleter();
    });

    m.def("_is_initialized", []() -> bool {
        return VulkanContext::IsInitialized();
    });

    m.def("_lazy_init", []() {
        VulkanContext::Instance();
    });

    m.def("_device_properties", [](int64_t device_index) {
        DeviceContext* device = VulkanContext::Instance().GetDeviceContext(static_cast<c10::DeviceIndex>(device_index));
        const VkPhysicalDeviceProperties& props = device->properties;
        py::dict info;
        info["name"] = std::string(props.deviceName);
        info["total_memory"] = device->memoryTotal();
        info["vendor_id"] = props.vendorID;
        info["device_id"] = props.deviceID;
        info["api_version"] = std::to_string(VK_API_VERSION_MAJOR(props.apiVersion)) + "." + std::to_string(VK_API_VERSION_MINOR(props.apiVersion)) + "." + std::to_string(VK_API_VERSION_PATCH(props.apiVersion));
        info["driver_version"] = props.driverVersion;
        info["subgroup_size"] = device->default_subgroup_size;
        info["has_fp64"] = device->support_float64;
        info["has_int64"] = device->support_int64;
        info["has_fp16"] = device->support_float16;
        info["has_bf16"] = device->support_bfloat16;
        // VK_KHR_16bit_storage: fp16/bf16 tensors run as raw patterns with
        // float32 compute even when the 16-bit arithmetic above is missing
        info["has_16bit_storage"] = device->support_16bit_storage;
        info["has_int16"] = device->support_int16;
        info["has_int8"] = device->support_int8;
        return info;
    });

    m.def("_validation_error_count", []() -> uint64_t {
        return VulkanContext::ValidationErrorCount();
    });
}
