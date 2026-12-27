#!/usr/bin/env python3
"""
Mutation testing harness for vkpool.
Applies targeted single-point mutations to core modules, rebuilds, runs CTest,
restores the original source, and reports the mutation score.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = ROOT / "build"

# (relative_file, unique_substring, mutated_substring, description)
MUTANTS = [
    # PlacementPlanner (memory_allocator.cpp)
    (
        "src/core/memory_allocator.cpp",
        "if (budgets_.empty() || size_bytes == 0) {",
        "if (budgets_.empty()) {",
        "PlacementPlanner: allow size_bytes == 0",
    ),
    (
        "src/core/memory_allocator.cpp",
        "if (b.max_allocation_bytes > 0 && size_bytes > b.max_allocation_bytes) {",
        "if (b.max_allocation_bytes > 0 && size_bytes >= b.max_allocation_bytes) {",
        "PlacementPlanner: boundary > to >= on max_allocation_bytes",
    ),
    (
        "src/core/memory_allocator.cpp",
        "    // Pass 2b: even for weights, if all GPUs hit watermark, use remaining hard headroom before spilling to RAM\n    if (chosen < 0) {",
        "    // Pass 2b: even for weights, if all GPUs hit watermark, use remaining hard headroom before spilling to RAM\n    if (false) {",
        "PlacementPlanner: skip Pass 2b hard-headroom fallback before host spill",
    ),
    (
        "src/core/memory_allocator.cpp",
        "used = (used >= size_bytes) ? (used - size_bytes) : 0;",
        "used = (used > size_bytes) ? (used - size_bytes) : 0;",
        "PlacementPlanner: release boundary >= to >",
    ),
    # DispatchRouter (dispatch_router.cpp)
    (
        "src/core/dispatch_router.cpp",
        "weight *= 10ULL;",
        "weight *= 1ULL;",
        "DispatchRouter: remove 10x weight gravity multiplier",
    ),
    (
        "src/core/dispatch_router.cpp",
        "if (scores[d] > best_score) {",
        "if (scores[d] < best_score) {",
        "DispatchRouter: invert best_score comparison",
    ),
    (
        "src/core/dispatch_router.cpp",
        "if (op.home_device != static_cast<int32_t>(best_dev)) {",
        "if (op.home_device == static_cast<int32_t>(best_dev)) {",
        "DispatchRouter: invert stage-in locality check",
    ),
    # NetTransport (net_transport.cpp)
    (
        "src/core/net_transport.cpp",
        "if (hdr.magic != kFrameMagic || hdr.payload_len > 512ULL * 1024ULL * 1024ULL) return false;",
        "if (hdr.magic == kFrameMagic || hdr.payload_len > 512ULL * 1024ULL * 1024ULL) return false;",
        "NetTransport: invert frame magic check",
    ),
    (
        "src/core/net_transport.cpp",
        "sz <= kMaxDownloadBytes) {",
        "true) {",
        "NetTransport: remove kMaxDownloadBytes DoS cap",
    ),
    # PoolEngine (pool_engine.cpp)
    (
        "src/core/pool_engine.cpp",
        "if (cur_dev != target && !is_write_only) {",
        "if (cur_dev == target && !is_write_only) {",
        "PoolEngine: invert stage-in residency check",
    ),
    (
        "src/core/pool_engine.cpp",
        "if (ops[i].is_written) {",
        "if (!ops[i].is_written) {",
        "PoolEngine: invert lazy write-back dirty tracking",
    ),
    (
        "src/core/pool_engine.cpp",
        "if (batch_dispatch_count_ > 0) {",
        "if (false) {",
        "PoolEngine: omit intra-batch compute pipeline barrier",
    ),
    # TensorParallelEngine (tensor_parallel.cpp)
    (
        "src/core/tensor_parallel.cpp",
        "        if (op == AllReduceOp::Mean && n > 1) {\n"
        "            const float inv = 1.0f / static_cast<float>(n);\n"
        "            for (size_t k = 0; k < float_count; ++k) {\n"
        "                dst[k] *= inv;\n"
        "            }\n"
        "        }\n"
        "        for (size_t s = 1; s < n; ++s) {\n"
        "            std::memcpy(exec_slots_[tensor.device_indices[s]].reduce_mapped, dst, bytes);",
        "        if (op == AllReduceOp::Mean && n > 999) {\n"
        "            const float inv = 1.0f / static_cast<float>(n);\n"
        "            for (size_t k = 0; k < float_count; ++k) {\n"
        "                dst[k] *= inv;\n"
        "            }\n"
        "        }\n"
        "        for (size_t s = 1; s < n; ++s) {\n"
        "            std::memcpy(exec_slots_[tensor.device_indices[s]].reduce_mapped, dst, bytes);",
        "TensorParallel: skip Mean scaling",
    ),
    (
        "src/core/tensor_parallel.cpp",
        "            const float* __restrict__ src = static_cast<const float*>(exec_slots_[tensor.device_indices[s]].reduce_mapped);\n"
        "            if (op == AllReduceOp::Max) {\n"
        "                for (size_t k = 0; k < float_count; ++k) {\n"
        "                    dst[k] = std::max(dst[k], src[k]);\n"
        "                }\n"
        "            } else {\n"
        "                for (size_t k = 0; k < float_count; ++k) {\n"
        "                    dst[k] += src[k];\n"
        "                }\n"
        "            }",
        "            const float* __restrict__ src = static_cast<const float*>(exec_slots_[tensor.device_indices[s]].reduce_mapped);\n"
        "            if (op == AllReduceOp::Max) {\n"
        "                for (size_t k = 0; k < float_count; ++k) {\n"
        "                    dst[k] = std::min(dst[k], src[k]);\n"
        "                }\n"
        "            } else {\n"
        "                for (size_t k = 0; k < float_count; ++k) {\n"
        "                    dst[k] += src[k];\n"
        "                }\n"
        "            }",
        "TensorParallel: Max all-reduce mutated to Min",
    ),
    (
        "src/core/tensor_parallel.cpp",
        "            const float* __restrict__ src = static_cast<const float*>(exec_slots_[tensor.device_indices[s]].reduce_mapped);\n"
        "            if (op == AllReduceOp::Max) {\n"
        "                for (size_t k = 0; k < float_count; ++k) {\n"
        "                    dst[k] = std::max(dst[k], src[k]);\n"
        "                }\n"
        "            } else {\n"
        "                for (size_t k = 0; k < float_count; ++k) {\n"
        "                    dst[k] += src[k];\n"
        "                }\n"
        "            }",
        "            const float* __restrict__ src = static_cast<const float*>(exec_slots_[tensor.device_indices[s]].reduce_mapped);\n"
        "            if (op == AllReduceOp::Max) {\n"
        "                for (size_t k = 0; k < float_count; ++k) {\n"
        "                    dst[k] = std::max(dst[k], src[k]);\n"
        "                }\n"
        "            } else {\n"
        "                for (size_t k = 0; k < float_count; ++k) {\n"
        "                    dst[k] -= src[k];\n"
        "                }\n"
        "            }",
        "TensorParallel: Sum all-reduce mutated to Sub",
    ),
    # Dynamic Host RAM OOM Guard (memory_allocator.cpp)
    (
        "src/core/memory_allocator.cpp",
        "allowed = (size_bytes <= safe_avail);",
        "allowed = true;",
        "PlacementPlanner: bypass /proc/meminfo dynamic safe_avail OOM guard",
    ),
    (
        "src/core/memory_allocator.cpp",
        "const uint64_t safe_avail = (mem_avail > reserve) ? (mem_avail - reserve) : 0;",
        "const uint64_t safe_avail = mem_avail;",
        "PlacementPlanner: drop OS reserve from safe_avail",
    ),
    # SparseVirtualBuffer (sparse_buffer.cpp)
    (
        "src/core/sparse_buffer.cpp",
        "if (!ctx_ || !src || dst_offset + size_bytes > total_bytes_) return VKPOOL_ERR_INVALID_ARG;",
        "if (!ctx_ || !src) return VKPOOL_ERR_INVALID_ARG;",
        "SparseVirtualBuffer: remove upload bounds check",
    ),
    (
        "src/core/sparse_buffer.cpp",
        "if (!ctx_ || !dst || src_offset + size_bytes > total_bytes_) return VKPOOL_ERR_INVALID_ARG;",
        "if (!ctx_ || !dst) return VKPOOL_ERR_INVALID_ARG;",
        "SparseVirtualBuffer: remove download bounds check",
    ),
    (
        "src/core/sparse_buffer.cpp",
        "const size_t page_idx = cur_dst / page_bytes_;",
        "const size_t page_idx = 0;",
        "SparseVirtualBuffer: always write to page 0",
    ),
    # TieredPrefetcher (tiered_prefetcher.cpp)
    (
        "src/core/tiered_prefetcher.cpp",
        "while (vram_used_ + needed_bytes > vram_budget_ && !lru_order_.empty()) {",
        "while (false && !lru_order_.empty()) {",
        "TieredPrefetcher: disable LRU eviction when over budget",
    ),
    (
        "src/core/tiered_prefetcher.cpp",
        "    if (pinned) {\n        // Pinned experts are immediately loaded and locked in VRAM\n        return ensure_loaded_locked(expert_id, lock, false);\n    }",
        "    if (false) {\n        // Pinned experts are immediately loaded and locked in VRAM\n        return ensure_loaded_locked(expert_id, lock, false);\n    }",
        "TieredPrefetcher: skip immediate VRAM load for pinned experts",
    ),
    # PipelineScheduler (pipeline_scheduler.cpp)
    (
        "src/core/pipeline_scheduler.cpp",
        "if (!ok) {\n                    failed.store(true, std::memory_order_relaxed);\n                }",
        "if (false) {\n                    failed.store(true, std::memory_order_relaxed);\n                }",
        "PipelineScheduler: ignore stage failure",
    ),
    # Vulkan Layer: BDA, Per-App Profiles, Telemetry (vk_layer_vkpool.cpp)
    (
        "src/layer/vk_layer_vkpool.cpp",
        "    if (is_device_local && dstate->planner && has_secondaries && !force_gpu0_bda) {",
        "    if (is_device_local && dstate->planner && has_secondaries && force_gpu0_bda) {",
        "Layer: invert BDA GPU-0 pinning check",
    ),
    (
        "src/layer/vk_layer_vkpool.cpp",
        "            if (!matches_app_list({pattern}, comm, exe_path, exe_base, cmdline_joined)) continue;",
        "            continue;",
        "Layer: skip all per-app profile matches",
    ),
    (
        "src/layer/vk_layer_vkpool.cpp",
        "    if (!dstate->pid_telemetry_path.empty()) {\n        std::remove(dstate->pid_telemetry_path.c_str());\n    }",
        "    if (false && !dstate->pid_telemetry_path.empty()) {\n        std::remove(dstate->pid_telemetry_path.c_str());\n    }",
        "Layer: leak PID telemetry file on DestroyDevice",
    ),
    (
        "src/layer/vk_layer_vkpool.cpp",
        "        dstate->pid_telemetry_path = pids_dir + \"/pid_\" + std::to_string(static_cast<long long>(getpid())) + \".json\";",
        "        dstate->pid_telemetry_path.clear();",
        "Layer: disable PID telemetry file creation",
    ),
]


def run_cmd(cmd):
    return subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def main():
    killed = 0
    survived = 0
    invalid = 0

    for idx, (rel_path, target, replacement, desc) in enumerate(MUTANTS, 1):
        fpath = ROOT / rel_path
        original = fpath.read_text()
        if original.count(target) != 1:
            print(f"[{idx:02d}] SKIP   {desc} (pattern count={original.count(target)})")
            invalid += 1
            continue

        try:
            fpath.write_text(original.replace(target, replacement, 1))
            build = run_cmd(["cmake", "--build", str(BUILD_DIR), "-j"])
            if build.returncode != 0:
                print(f"[{idx:02d}] COMPILE_ERR {desc}")
                invalid += 1
                continue

            test = run_cmd(["ctest", "--test-dir", str(BUILD_DIR), "--timeout", "20", "--output-on-failure"])
            if test.returncode != 0:
                print(f"[{idx:02d}] KILLED   {desc}")
                killed += 1
            else:
                print(f"[{idx:02d}] SURVIVED {desc}")
                survived += 1
        finally:
            fpath.write_text(original)

    # Restore clean build
    run_cmd(["cmake", "--build", str(BUILD_DIR), "-j"])

    total_valid = killed + survived
    score = (100.0 * killed / total_valid) if total_valid > 0 else 0.0
    print(f"\nMutation Summary: {killed}/{total_valid} killed ({score:.1f}% mutation score), "
          f"{survived} survived, {invalid} invalid/skipped")
    return 0 if survived == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
