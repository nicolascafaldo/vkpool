#include "vkpool/dispatch_router.hpp"
#include "vkpool/memory_allocator.hpp"
#include "vkpool/net_transport.hpp"
#include "vkpool/sparse_buffer.hpp"
#include "vkpool/tiered_prefetcher.hpp"
#include "vkpool/vkpool.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

#define FUZZ_CHECK(cond)                                                              \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::cerr << "FUZZ CHECK FAILED at " << __FILE__ << ":" << __LINE__       \
                      << ": " #cond "\n";                                             \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

namespace {

std::vector<uint32_t> load_spirv(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    FUZZ_CHECK(f.is_open());
    const size_t size = static_cast<size_t>(f.tellg());
    FUZZ_CHECK(size > 0 && (size % 4 == 0));
    f.seekg(0, std::ios::beg);
    std::vector<uint32_t> words(size / 4);
    f.read(reinterpret_cast<char*>(words.data()), static_cast<std::streamsize>(size));
    return words;
}

void fuzz_placement_planner(std::mt19937_64& rng) {
    const vkpool_placement_policy_t policies[3] = {
        VKPOOL_PLACE_SEQUENTIAL_WATERMARK,
        VKPOOL_PLACE_LEAST_USED,
        VKPOOL_PLACE_ROUND_ROBIN
    };
    const vkpool_buffer_hint_t hints[4] = {
        VKPOOL_HINT_AUTO,
        VKPOOL_HINT_WEIGHT_PINNED,
        VKPOOL_HINT_ACTIVATION,
        VKPOOL_HINT_KV_CACHE
    };

    for (int trial = 0; trial < 30; ++trial) {
        const uint32_t dev_count = 1 + static_cast<uint32_t>(rng() % 4);
        const uint64_t vram_per_dev = (16ULL + (rng() % 64ULL)) * 1024ULL * 1024ULL;
        const uint64_t host_limit = (rng() % 2 == 0) ? (32ULL * 1024ULL * 1024ULL) : 0ULL;
        const float watermark = 0.50f + 0.45f * static_cast<float>(rng() % 100) / 100.0f;

        std::vector<vkpool::PlacementPlanner::DeviceBudget> budgets(dev_count);
        for (uint32_t d = 0; d < dev_count; ++d) {
            budgets[d].device_index = d;
            budgets[d].total_vram_bytes = vram_per_dev;
            budgets[d].max_allocation_bytes = vram_per_dev / 2;
        }

        vkpool::PlacementPlanner planner(
            budgets, policies[trial % 3], watermark, (rng() % 2) == 0, host_limit
        );

        struct LiveAlloc { int32_t dev; size_t sz; };
        std::vector<LiveAlloc> live;

        for (int step = 0; step < 200; ++step) {
            if (live.empty() || (rng() % 3) != 0) {
                size_t sz = 0;
                switch (rng() % 6) {
                    case 0: sz = 0; break;
                    case 1: sz = 1; break;
                    case 2: sz = 4096 + (rng() % (4ULL * 1024ULL * 1024ULL)); break;
                    case 3: sz = vram_per_dev / 2 + 1; break;
                    case 4: sz = std::numeric_limits<size_t>::max(); break;
                    default: sz = 64 + (rng() % (1024ULL * 1024ULL)); break;
                }
                const int32_t res = planner.plan_and_reserve(sz, hints[rng() % 4]);
                FUZZ_CHECK(res >= -2 && res < static_cast<int32_t>(dev_count));
                if (sz == 0) {
                    FUZZ_CHECK(res == -2);
                } else if (res >= -1) {
                    live.push_back(LiveAlloc{ res, sz });
                }
            } else {
                const size_t idx = rng() % live.size();
                planner.release(live[idx].dev, live[idx].sz);
                live[idx] = live.back();
                live.pop_back();
            }

            for (uint32_t d = 0; d < dev_count; ++d) {
                FUZZ_CHECK(planner.used_vram(d) <= vram_per_dev);
            }
        }

        for (const auto& a : live) {
            planner.release(a.dev, a.sz);
        }
        FUZZ_CHECK(planner.total_used_vram() == 0);
        FUZZ_CHECK(planner.host_overflow_used() == 0);
    }

    // Exact max_allocation_bytes boundary check (kills > vs >= mutant)
    std::vector<vkpool::PlacementPlanner::DeviceBudget> exact_b(1);
    exact_b[0].device_index = 0;
    exact_b[0].total_vram_bytes = 64ULL * 1024ULL * 1024ULL;
    exact_b[0].max_allocation_bytes = 32ULL * 1024ULL * 1024ULL;
    vkpool::PlacementPlanner exact_p(exact_b, VKPOOL_PLACE_SEQUENTIAL_WATERMARK, 0.90f, false, 0);
    FUZZ_CHECK(exact_p.plan_and_reserve(32ULL * 1024ULL * 1024ULL, VKPOOL_HINT_WEIGHT_PINNED) == 0);
    exact_p.release(0, 32ULL * 1024ULL * 1024ULL);
}

void fuzz_dispatch_router(std::mt19937_64& rng) {
    // 10x weight gravity check: 2 MiB pinned weight on GPU 0 beats 8 MiB activation on GPU 1
    {
        std::vector<vkpool::DispatchOperand> gops(2);
        gops[0].buffer_id = 1;
        gops[0].home_device = 0;
        gops[0].size_bytes = 2ULL * 1024ULL * 1024ULL;
        gops[0].hint = VKPOOL_HINT_WEIGHT_PINNED;
        gops[0].is_pinned_weight = true;

        gops[1].buffer_id = 2;
        gops[1].home_device = 1;
        gops[1].size_bytes = 8ULL * 1024ULL * 1024ULL;
        gops[1].hint = VKPOOL_HINT_ACTIVATION;
        gops[1].is_pinned_weight = false;

        const auto gplan = vkpool::DispatchRouter::plan_dispatch(2, gops);
        FUZZ_CHECK(gplan.target_device == 0);
    }

    const vkpool_buffer_hint_t hints[4] = {
        VKPOOL_HINT_AUTO,
        VKPOOL_HINT_WEIGHT_PINNED,
        VKPOOL_HINT_ACTIVATION,
        VKPOOL_HINT_KV_CACHE
    };

    for (int iter = 0; iter < 5000; ++iter) {
        const uint32_t dev_count = static_cast<uint32_t>(rng() % 6); // includes 0!
        const size_t op_count = static_cast<size_t>(rng() % 24);
        std::vector<vkpool::DispatchOperand> ops(op_count);
        for (size_t i = 0; i < op_count; ++i) {
            ops[i].buffer_id = i + 1;
            ops[i].home_device = static_cast<int32_t>(rng() % 8) - 2; // -2..5
            ops[i].size_bytes = static_cast<size_t>(rng() % (64ULL * 1024ULL * 1024ULL));
            ops[i].hint = hints[rng() % 4];
            ops[i].is_written = (rng() % 2) != 0;
            ops[i].is_pinned_weight = (rng() % 3) == 0;
        }

        const auto plan = vkpool::DispatchRouter::plan_dispatch(dev_count, ops);
        if (dev_count > 0) {
            FUZZ_CHECK(plan.target_device < dev_count);
        } else {
            FUZZ_CHECK(plan.target_device == 0);
        }
        if (plan.is_purely_local) {
            FUZZ_CHECK(plan.operands_to_stage_in.empty());
            FUZZ_CHECK(plan.estimated_transfer_bytes == 0);
        }
    }
}

void fuzz_pool_engine_vulkan(std::mt19937_64& rng, const std::vector<uint32_t>& spirv) {
    setenv("VKPOOL_VRAM_BUDGET_MB", "16", 1);

    vkpool_config_t cfg{};
    vkpool_config_default(&cfg);
    cfg.placement_policy = VKPOOL_PLACE_SEQUENTIAL_WATERMARK;
    cfg.gpu_watermark = 0.75f;
    cfg.simulate_multi_gpu_count = 2;

    vkpool_context_t ctx = nullptr;
    FUZZ_CHECK(vkpool_create(&cfg, &ctx) == VKPOOL_OK);

    struct LiveBuf { vkpool_buffer_id_t id; size_t size; };
    std::vector<LiveBuf> live;
    std::vector<uint8_t> host_scratch(256 * 1024, 0xA5);
    bool in_batch = false;

    for (int step = 0; step < 300; ++step) {
        const uint32_t action = static_cast<uint32_t>(rng() % 7);
        if (action == 0 || live.size() < 4) {
            const size_t sz = 64 + (rng() % (256 * 1024));
            const vkpool_buffer_hint_t hint = static_cast<vkpool_buffer_hint_t>(rng() % 4);
            vkpool_buffer_id_t id = 0;
            if (vkpool_buffer_alloc(ctx, sz, hint, &id) == VKPOOL_OK) {
                live.push_back(LiveBuf{ id, sz });
            }
        } else if (action == 1 && !live.empty()) {
            const size_t idx = rng() % live.size();
            FUZZ_CHECK(vkpool_buffer_free(ctx, live[idx].id) == VKPOOL_OK);
            // Double-free must cleanly return NOT_FOUND
            FUZZ_CHECK(vkpool_buffer_free(ctx, live[idx].id) == VKPOOL_ERR_NOT_FOUND);
            live[idx] = live.back();
            live.pop_back();
        } else if (action == 2 && !live.empty()) {
            const auto& b = live[rng() % live.size()];
            const size_t off = (rng() % 4 == 0) ? b.size : (rng() % b.size);
            const size_t len = 1 + (rng() % 4096);
            vkpool_result_t r = vkpool_buffer_upload(ctx, b.id, host_scratch.data(), len, off);
            if (off + len <= b.size) {
                FUZZ_CHECK(r == VKPOOL_OK);
            } else {
                FUZZ_CHECK(r == VKPOOL_ERR_INVALID_ARG);
            }
        } else if (action == 3 && !live.empty()) {
            const auto& b = live[rng() % live.size()];
            const size_t off = rng() % b.size;
            const size_t len = std::min<size_t>(b.size - off, 4096);
            FUZZ_CHECK(vkpool_buffer_download(ctx, b.id, host_scratch.data(), len, off) == VKPOOL_OK);
        } else if (action == 4 && live.size() >= 2) {
            const auto& s = live[rng() % live.size()];
            const auto& d = live[rng() % live.size()];
            const size_t len = std::min<size_t>({ s.size, d.size, 4096 });
            FUZZ_CHECK(vkpool_buffer_copy(ctx, s.id, 0, d.id, 0, len) == VKPOOL_OK);
        } else if (action == 5 && live.size() >= 3) {
            if (!in_batch && (rng() % 2 == 0)) {
                FUZZ_CHECK(vkpool_begin_batch(ctx) == VKPOOL_OK);
                in_batch = true;
            }
            vkpool_buffer_id_t bufs[3] = {
                live[rng() % live.size()].id,
                live[rng() % live.size()].id,
                live[rng() % live.size()].id
            };
            const size_t min_sz = std::min({ live[0].size, 4096UL });
            struct { uint32_t count; float bias; } pc{ static_cast<uint32_t>(min_sz / sizeof(float)), 1.0f };
            const int written[3] = { 0, 0, 1 };
            (void)vkpool_dispatch_spirv(
                ctx, spirv.data(), spirv.size() * sizeof(uint32_t), "main",
                bufs, written, 3, &pc, sizeof(pc), 1, 1, 1
            );
        } else if (action == 6 && in_batch) {
            FUZZ_CHECK(vkpool_end_batch(ctx) == VKPOOL_OK);
            in_batch = false;
        }
    }

    if (in_batch) FUZZ_CHECK(vkpool_end_batch(ctx) == VKPOOL_OK);
    for (const auto& b : live) {
        FUZZ_CHECK(vkpool_buffer_free(ctx, b.id) == VKPOOL_OK);
    }
    vkpool_destroy(ctx);
}

void fuzz_net_transport_protocol(std::mt19937_64& rng) {
    setenv("VKPOOL_VRAM_BUDGET_MB", "16", 1);

    vkpool_config_t cfg{};
    vkpool_config_default(&cfg);
    cfg.simulate_multi_gpu_count = 2;

    vkpool_context_t ctx = nullptr;
    FUZZ_CHECK(vkpool_create(&cfg, &ctx) == VKPOOL_OK);

    vkpool::NetPoolServer server(ctx);
    FUZZ_CHECK(server.start("127.0.0.1", 0));
    const uint16_t port = server.bound_port();

    // Send 80 mutated/malformed binary frames to test parser resilience
    for (int i = 0; i < 80; ++i) {
        int fd = socket(AF_INET, SOCK_STREAM, 0);
        FUZZ_CHECK(fd >= 0);
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
        if (connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
            struct FrameHdr { uint32_t magic; uint32_t opcode; uint64_t len; } hdr{};
            hdr.magic = (i % 5 == 0) ? 0xDEADBEEFu : 0x4C504B56u; // invalid or 'VKPL'
            hdr.opcode = static_cast<uint32_t>(rng() % 12);
            hdr.len = (i % 7 == 0) ? (1024ULL * 1024ULL * 1024ULL) : (rng() % 128);

            send(fd, &hdr, sizeof(hdr), MSG_NOSIGNAL);
            if (hdr.magic == 0x4C504B56u && hdr.len <= 128 && hdr.len > 0) {
                std::vector<uint8_t> junk(static_cast<size_t>(hdr.len));
                for (auto& b : junk) b = static_cast<uint8_t>(rng() & 0xFF);
                // Truncate half the time
                const size_t to_send = (i % 2 == 0) ? junk.size() : junk.size() / 2;
                if (to_send > 0) send(fd, junk.data(), to_send, MSG_NOSIGNAL);
            }
        }
        close(fd);
    }

    // Verify server is still healthy and serves a valid client after all malformed frames
    vkpool::NetPoolClient client;
    FUZZ_CHECK(client.connect_to("127.0.0.1", port));
    uint32_t dc = 0;
    uint64_t vram = 0;
    FUZZ_CHECK(client.ping(&dc, &vram));
    FUZZ_CHECK(dc == 2);
    vkpool_buffer_id_t remote_id = 0;
    FUZZ_CHECK(client.alloc_buffer(4096, VKPOOL_HINT_ACTIVATION, &remote_id) == VKPOOL_OK);
    FUZZ_CHECK(client.free_buffer(remote_id) == VKPOOL_OK);
    client.disconnect();

    server.stop();
    vkpool_destroy(ctx);
}

} // namespace

int main() {
    std::mt19937_64 rng(0x564B504F4F4C4655ULL); // deterministic seed
    const auto spirv = load_spirv(VKPOOL_TEST_SPV_PATH);

    fuzz_placement_planner(rng);
    std::cout << "[PASS] fuzz_placement_planner (6,000 randomized alloc/free ops)\n";

    fuzz_dispatch_router(rng);
    std::cout << "[PASS] fuzz_dispatch_router (5,000 randomized routing plans)\n";

    fuzz_pool_engine_vulkan(rng, spirv);
    std::cout << "[PASS] fuzz_pool_engine_vulkan (300 randomized Vulkan/batch/slab ops)\n";

    fuzz_net_transport_protocol(rng);
    std::cout << "[PASS] fuzz_net_transport_protocol (80 malformed TCP frames + recovery)\n";

    return 0;
}
