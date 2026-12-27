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
        "if (chosen < 0 && hint != VKPOOL_HINT_WEIGHT_PINNED) {",
        "if (chosen < 0 && hint == VKPOOL_HINT_WEIGHT_PINNED) {",
        "PlacementPlanner: invert weight-pinned overflow check",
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
