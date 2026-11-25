#pragma once
#include <volk.h>
#include <memory>
#include <vector>

struct DeviceContext;
struct OpInfo;

// one submitted command buffer and the fence that signals its completion
struct SubmittedWork
{
    VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
};

class DAGDispatcher
{
public:
    explicit DAGDispatcher(DeviceContext* device) : device(device) {}

    // records the batch into one command buffer and queues it; the caller owns the
    // returned work and must waitFor() it before the resources it holds are reused
    SubmittedWork dispatch(const std::vector<std::unique_ptr<OpInfo>>& operations);

    // blocks until the submission completed and returns its command buffer and fence to the pools
    void waitFor(SubmittedWork& work);

private:
    DeviceContext* device = nullptr;

    void recordOp(VkCommandBuffer cmd, const OpInfo* op);
    void recordCompute(VkCommandBuffer cmd, const OpInfo* op);
    void recordCopy(VkCommandBuffer cmd, const OpInfo* op);
    void recordBarrier(VkCommandBuffer cmd);
    void recordHostBarrier(VkCommandBuffer cmd);
};
