#pragma once
#include <volk.h>
#include <ATen/ATen.h>

#include "generated/shader_kernels.h"
#include "builders.h"
#include "dispatch.h"

#include <array>
#include <atomic>
#include <cstdlib>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct DeviceContext;
class VulkanBuffer;

// largest power of two under the maximum vulkan workgroup size of 65535 (must match indexing.slang)
constexpr uint32_t GROUP_ROW = 32768;

struct ShaderKey {
    torchvulkan::Kernel kernel;
    c10::ScalarType dtype;
    c10::ScalarType dtype2 = c10::ScalarType::Undefined;
};

struct ShaderSubmitInfo {
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
};

struct SpecializationKeyHash {
    using is_transparent = void;
    size_t operator()(std::string_view key) const { return std::hash<std::string_view>{}(key); }
};

struct MemoryRange {
    uint64_t base_addr;
    size_t byte_offset;
    size_t byte_size;
};

enum OpType {
    COMPUTE,
    COPY
};

struct OpInfo {
    OpType type = OpType::COMPUTE;

    // eager fusion (see api/ops/fusion.cpp): a cancelled op stays in the vector
    // but is skipped at submit time — its work was absorbed into a fused kernel
    bool cancelled = false;

    // compute
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    std::array<uint8_t, MAX_PUSH_CONSTANT_BYTES> pushConstantData{};
    size_t pushConstantSize = 0;
    uint32_t groupX = 1, groupY = 1, groupZ = 1;

    // copy
    VkBuffer srcBuffer = VK_NULL_HANDLE;
    VkBuffer dstBuffer = VK_NULL_HANDLE;
    VkBufferCopy region{};

    std::vector<MemoryRange> inputs;
    std::vector<MemoryRange> outputs;
};

class VulkanShaderManager
{
public:
    explicit VulkanShaderManager(DeviceContext* device);
    ~VulkanShaderManager();

    void dispatchShader(
        ShaderKey key,
        uint32_t subgroupSize,
        const SpecializationArgs& specConstants,
        const PushConstants& pushConstants,
        at::TensorList readTensors,
        at::TensorList writeTensors,
        uint32_t groupX, uint32_t groupY, uint32_t groupZ
    );

    void dispatchCopy(
        VulkanBuffer* src, uint64_t srcOffset,
        VulkanBuffer* dst, uint64_t dstOffset,
        size_t count,
        VulkanBuffer* release_after = nullptr
    );

    double getTimestamp(
        ShaderKey key,
        uint32_t subgroupSize,
        const SpecializationArgs& specConstants,
        const PushConstants& pushConstants,
        at::TensorList readTensors,
        at::TensorList writeTensors,
        uint32_t groupX, uint32_t groupY, uint32_t groupZ,
        uint32_t runs = TIMESTAMP_RUNS
    );

    // like getTimestamp, but measured without flushing the batched queue: the
    // timed submit lands at the end of the queue behind the pending ops, so
    // the measurement costs one fence wait instead of a full sync roundtrip.
    // Diagnostic-only: the timed op may run before pending writes to its own
    // inputs, so the values it reads are not guaranteed.
    double timeShader(
        ShaderKey key,
        uint32_t subgroupSize,
        const SpecializationArgs& specConstants,
        const PushConstants& pushConstants,
        at::TensorList readTensors,
        at::TensorList writeTensors,
        uint32_t groupX, uint32_t groupY, uint32_t groupZ,
        uint32_t runs
    );

    // the timestamp body shared by getTimestamp (flushed) and timeShader
    // (unflushed): builds the op, records `runs` dispatches between two
    // timestamps and returns the amortized milliseconds-per-run
    double measureRuns(
        ShaderKey key,
        uint32_t subgroupSize,
        const SpecializationArgs& specConstants,
        const PushConstants& pushConstants,
        at::TensorList readTensors,
        at::TensorList writeTensors,
        uint32_t groupX, uint32_t groupY, uint32_t groupZ,
        uint32_t runs);


    bool supportsTimestamps() const { return timestampValidBits > 0; }
    uint32_t resolveBinary(ShaderKey key) const;

    void flush();
    void destroyAfterFlush(VulkanBuffer* buffer);

    // eager fusion hooks (api/ops/fusion.cpp): producers capture the span of
    // pending ops they recorded, consumers cancel them before a fused re-dispatch
    struct OpSpan
    {
        size_t mark = 0;                     // index of the first recorded op
        size_t count = 0;                    // ops recorded (0 = already flushed / nothing)
        const void* first = nullptr;         // OpInfo identity of the first recorded op
        const void* last = nullptr;          // ... and of the last one
    };
    OpSpan capturePendingFrom(size_t mark);
    bool cancelPendingOps(const OpSpan& span);
    size_t pendingOpCount();

private:
    DeviceContext* device = nullptr;
    DAGDispatcher dispatcher;

    std::mutex record_mutex_;
    std::vector<std::unique_ptr<OpInfo>> operations;
    std::vector<VulkanBuffer*> release_after_flush;
    std::vector<VulkanBuffer*> destroy_after_flush;

    // In-flight submissions: submit() queues without waiting, so the host keeps
    // recording while the GPU runs — the ring only bounds how far the host may
    // run ahead. Everything a submission still uses (its command buffer, fence,
    // staging buffers and metadata region) stays alive until its fence signals.
    struct InFlight
    {
        SubmittedWork work;
        std::vector<VulkanBuffer*> release;
        std::vector<VulkanBuffer*> destroy;
    };
    static constexpr size_t MAX_IN_FLIGHT = 8;
    std::deque<InFlight> in_flight;
    void retire(InFlight& flight);
    void waitForInFlight();

    static const uint64_t METADATA_BUFFER_SIZE = 1024 * 1024; // 1MB
    std::unique_ptr<VulkanBuffer> metadata_buffer;
    uint64_t metadata_offset = 0;

    static constexpr size_t MIN_PENDING_BYTES_FLUSH_THRESHOLD = 256ull << 20;
    // traffic (bytes touched by the recorded ops) a single submission may
    // accumulate before it is submitted; 1 GiB is about 9 ms of full-bandwidth
    // work — far below the job timeout, and a decode step's weight reads
    // (~0.5-1 GiB) still land in one submission
    static size_t trafficFlushLimit()
    {
        static const size_t value = [] {
            if (const char* env = std::getenv("TORCHVULKAN_MAX_PENDING_BYTES")) {
                char* end = nullptr;
                unsigned long long parsed = std::strtoull(env, &end, 10);
                if (end != env && parsed > 0) return static_cast<size_t>(parsed);
            }
            return static_cast<size_t>(1) << 30;
        }();
        return value;
    }
    // batch limit for the lazy submit queue; overridable for latency-sensitive
    // decode workloads that want one submit per forward pass
    static size_t maxPendingOps()
    {
        static const size_t value = [] {
            if (const char* env = std::getenv("TORCHVULKAN_MAX_PENDING_OPS")) {
                char* end = nullptr;
                unsigned long long parsed = std::strtoull(env, &end, 10);
                if (end != env && parsed > 0) return static_cast<size_t>(parsed);
            }
            return static_cast<size_t>(512);
        }();
        return value;
    }
    std::unordered_set<uint64_t> pending_buffers;
    size_t pending_bytes = 0;
    // buffer bytes touched by the recorded ops since the last submit (reads
    // and writes both count, so re-reading a cached weight every op adds up):
    // the GPU runs a submission's ops as ONE job, and a job outlasting the
    // driver's job timeout (about 2 s on RADV/amdgpu) is soft-recovered
    // mid-flight — the context is lost for the rest of the process. Traffic
    // bounds a submission's run time from below at full bandwidth, and the
    // kernels here are bandwidth- or matmul-bound, so capping the recorded
    // traffic keeps every command buffer a few tens of milliseconds long.
    size_t pending_traffic = 0;

    static constexpr uint32_t TIMESTAMP_RUNS = 3;
    VkQueryPool timestampPool = VK_NULL_HANDLE;
    uint32_t timestampValidBits = 0;

    OpInfo* buildComputeOp(
        ShaderKey key,
        uint32_t subgroupSize,
        const SpecializationArgs& specConstants,
        const PushConstants& pushConstants,
        at::TensorList readTensors,
        at::TensorList writeTensors,
        uint32_t groupX, uint32_t groupY, uint32_t groupZ
    );
    void submit();
    uint64_t registerMetadata(const Metadata& metadata);
    void trackPending(const MemoryRange& range);
    void flushIfPending();

    std::mutex cache_mutex_;
    std::vector<int32_t> binaryIndex;
    std::vector<std::unordered_map<uint32_t, std::unordered_map<std::string, ShaderSubmitInfo, SpecializationKeyHash, std::equal_to<>>>> shaderCache;
    std::vector<VkShaderModule> shaderModuleCache;
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;

    ShaderSubmitInfo allocateShader(uint32_t binary, uint32_t subgroupSize, const SpecializationArgs& spec);
    VkShaderModule allocateShaderModule(uint32_t binary);
    
    VkPipeline createPipeline(uint32_t binary, uint32_t subgroupSize, const SpecializationArgs& spec);
    void displayPipelineStatistics(VkPipeline pipeline);
    void clearCache();
};