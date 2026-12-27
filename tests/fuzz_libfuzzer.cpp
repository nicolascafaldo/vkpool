#include "vkpool/dispatch_router.hpp"
#include "vkpool/memory_allocator.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    if (size < 8) return 0;

    // 1. Fuzz PlacementPlanner from fuzzer byte stream
    const uint32_t dev_count = 1 + (data[0] % 4);
    const uint64_t vram_mb = 16ULL + (data[1] % 64ULL);
    const float watermark = 0.50f + 0.45f * static_cast<float>(data[2] % 100) / 100.0f;
    const auto policy = static_cast<vkpool_placement_policy_t>(data[3] % 3);
    const bool host_overflow = (data[4] & 1) != 0;

    std::vector<vkpool::PlacementPlanner::DeviceBudget> budgets(dev_count);
    for (uint32_t d = 0; d < dev_count; ++d) {
        budgets[d].device_index = d;
        budgets[d].total_vram_bytes = vram_mb * 1024ULL * 1024ULL;
        budgets[d].max_allocation_bytes = budgets[d].total_vram_bytes / 2;
    }

    vkpool::PlacementPlanner planner(
        budgets, policy, watermark, host_overflow, 64ULL * 1024ULL * 1024ULL
    );

    struct Live { int32_t dev; size_t sz; };
    std::vector<Live> live;
    std::vector<vkpool::DispatchOperand> ops;

    size_t pos = 5;
    while (pos + 4 <= size) {
        const uint8_t tag = data[pos++];
        uint32_t val = 0;
        std::memcpy(&val, data + pos, 3);
        pos += 3;

        if ((tag & 3) == 0) {
            const size_t sz = (static_cast<size_t>(val) % (16ULL * 1024ULL * 1024ULL)) + 1;
            const auto hint = static_cast<vkpool_buffer_hint_t>((tag >> 2) % 4);
            const int32_t dev = planner.plan_and_reserve(sz, hint);
            if (dev >= -1) live.push_back(Live{ dev, sz });
        } else if ((tag & 3) == 1 && !live.empty()) {
            const size_t idx = val % live.size();
            planner.release(live[idx].dev, live[idx].sz);
            live[idx] = live.back();
            live.pop_back();
        } else {
            vkpool::DispatchOperand op{};
            op.buffer_id = ops.size() + 1;
            op.home_device = static_cast<int32_t>(tag % 6) - 2;
            op.size_bytes = val;
            op.hint = static_cast<vkpool_buffer_hint_t>((tag >> 2) % 4);
            op.is_written = (tag & 0x10) != 0;
            op.is_pinned_weight = (tag & 0x20) != 0;
            ops.push_back(op);
            if (ops.size() >= 16) {
                (void)vkpool::DispatchRouter::plan_dispatch(dev_count, ops);
                ops.clear();
            }
        }
    }

    if (!ops.empty()) {
        (void)vkpool::DispatchRouter::plan_dispatch(dev_count, ops);
    }
    for (const auto& a : live) {
        planner.release(a.dev, a.sz);
    }
    return 0;
}
