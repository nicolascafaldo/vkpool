# vkpool — Application-Agnostic Multi-GPU Unified VRAM Pool for Linux Vulkan

`vkpool` pools multiple discrete Linux Vulkan GPUs into **one virtual `VkPhysicalDevice` with combined VRAM**. It ships as a transparent Khronos Vulkan implicit layer (`VK_LAYER_VKPOOL_unified_vram`) backed by a standalone C++20 / C99-ABI engine (`libvkpool_core.so`). Unmodified Vulkan compute workloads (LLM inference, scientific compute, rendering) see a single large GPU—with zero app-specific logic and no changes to the application.

> **Interactive Architecture Guide:** Open [`docs/architecture.html`](docs/architecture.html) in any browser for an in-depth walkthrough with flowcharts, decision trees, memory-tier diagrams, and a full component map.

> **Status:** Experimental. Primarily tested on Linux with Mesa/RADV (plus Lavapipe simulation in CI); works with any Vulkan driver exposing the required extensions.

---

## Architecture at a Glance

Naive multi-GPU wrappers bounce large buffers across PCIe on every dispatch and collapse to bus bandwidth. `vkpool` preserves native GPU throughput through five core mechanisms:

1. **Sequential Watermark Placement (`PlacementPlanner`)** — Fills GPU 0 up to a configurable watermark (default `0.90`), then spills subsequent allocations to GPU 1..N-1. Sequential allocations (such as transformer layers) stay contiguous per card so activations cross PCIe only at card boundaries.
2. **Weight-Pinned Compute Routing (`DispatchRouter`)** — Large weight buffers stay pinned on their home GPU and never migrate. Compute dispatches execute on whichever GPU owns the highest weighted byte residency (pinned weights carry a 10× gravity multiplier); only small activation/KV buffers are staged across GPUs.
3. **Pipelined Staging Rings & `dma-buf` P2P (`TransferEngine`)** — Pre-allocated, persistently mapped host staging rings with dedicated per-ring `VkCommandPool`s overlap `GPU A → RAM` and `RAM → GPU B`, using direct `VK_EXT_external_memory_dma_buf` peer-to-peer where supported.
4. **Zero-Overhead Single-GPU Fast Path & Lock-Free Dispatch Cache** — Epoch-validated thread-local dispatch lookups eliminate global mutex contention on every Vulkan call. While no secondary GPU allocations exist, command recording and queue submission bypass layer tracking completely and forward directly to the driver.
5. **Safety Guards** — Per-GPU watermark headroom, thermal-aware routing, cross-process VRAM accounting (`$XDG_RUNTIME_DIR/vkpool/pids/`), and a host-RAM overflow guard bounded by Linux `MemAvailable` minus an OS reserve.

### Memory & Safety Notes
- **`bufferDeviceAddress` (BDA) allocations:** Kept on GPU 0 because device addresses are only valid on the owning GPU. BDA allocations are reserved in `PlacementPlanner` so non-BDA buffers accurately spill to secondary GPUs, and overflow cleanly to system RAM (true non-`DEVICE_LOCAL` host memory, avoiding small BAR/ReBAR heaps) or return `VK_ERROR_OUT_OF_DEVICE_MEMORY`.
- **No forced overcommit:** `vkpool` never forces allocations past driver-reported VRAM or safe host RAM budgets.

---

## Components

| Artifact | Purpose |
| --- | --- |
| `libvkpool_core.so` + `include/vkpool/vkpool.h` | Standalone C++20 / C99-ABI multi-GPU pool engine (usable from C/C++, Rust, Python, Node, etc.) |
| `libVkLayer_vkpool.so` + `VkLayer_vkpool.json` | Transparent Khronos Vulkan implicit layer presenting N GPUs as 1 unified `VkPhysicalDevice` with summed VRAM and `VK_EXT_memory_budget` |
| `vkpool-cli` | CLI for `info`, `bench`, `bench-toks`, `run -- <app>`, `daemon`, and config management |
| `src/gui/vkpool_gui.py` | Optional Python/Tkinter control center for live status, config, and logs |
| `systemd/vkpool.service` | Optional user systemd service managing the background daemon and implicit layer symlink |
| `docs/architecture.html` | Self-contained interactive HTML technical guide with flowcharts and component trees |

---

## Build & Test

Requires a C++20 compiler (`g++`/`clang++`), CMake ≥ 3.20, and Vulkan development headers (`vulkan-headers` + `vulkan-loader`).

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Single-GPU or CPU-only (Lavapipe) machines can simulate multiple GPUs for testing with `VKPOOL_SIMULATE_MULTI_GPU=2`.

---

## Install (User-Level, Linux)

```bash
git clone https://github.com/nicolascafaldo/vkpool.git
cd vkpool
./install.sh              # pass --skip-dnf to skip package installation
```

Everything installs under your home directory (`~/.local/lib`, `~/.local/bin`, `~/.local/share/vkpool`, `~/.config/vkpool`). Only the optional dependency install step uses `sudo dnf`.

---

## Usage

```bash
vkpool-cli info                          # inspect physical GPUs & pooled view
vkpool-cli bench 64                      # cross-GPU transfer bandwidth benchmark
vkpool-cli bench-toks 32                 # multi-GPU All-Reduce token-gen sync benchmark
vkpool-cli run -- vulkaninfo --summary   # run any unmodified Vulkan app through the pool
```

Once installed, the implicit layer autoloads for Vulkan applications according to `~/.config/vkpool/config.json`. Disable it for any single command with `VKPOOL_DISABLE=1`.

### Configuration (`~/.config/vkpool/config.json`)
- `enabled`: master switch (`true`/`false`).
- `mode`: `"denylist"` (attach to every Vulkan app except those listed) or `"allowlist"` (attach only to listed apps).
- Matching is by executable name/argv token; no application-specific logic is built into `vkpool`.
- Logs: `~/.local/state/vkpool/vkpool.log`
- Live telemetry: `$XDG_RUNTIME_DIR/vkpool/status.json`

### Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `VKPOOL_DISABLE` | unset | Set to `1` to bypass the implicit layer for a process |
| `VKPOOL_WATERMARK` | `0.90` | Fraction of each GPU's VRAM filled before spilling to the next GPU |
| `VKPOOL_STAGING_MB` | `32` | Pinned host staging ring chunk size in MiB |
| `VKPOOL_RING_DEPTH` | `4` | Pipelined transfer ring depth (`2..8`) |
| `VKPOOL_DMABUF_P2P` | `1` | Enable `VK_EXT_external_memory_dma_buf` direct P2P when supported |
| `VKPOOL_HOST_OVERFLOW` | `1` | Spill to system RAM when combined VRAM is exhausted |
| `VKPOOL_HOST_GUARD` | `1` | Refuse large host allocations that would exhaust `MemAvailable` |
| `VKPOOL_HOST_RESERVE_MB` | `max(512, 10% RAM)` | Host RAM kept free for the OS |
| `VKPOOL_MEMORY_PRIORITY` | `1` | Use `VK_EXT_memory_priority` for large allocations when supported |
| `VKPOOL_SIMULATE_MULTI_GPU` | `0` | Simulate `N` GPUs on single-GPU/Lavapipe hosts (dev/CI) |

### Note for LLM Runtimes
Because `vkpool` exposes all pooled GPUs as one unified `Vulkan0` device, point your runtime at that single device and remove manual multi-GPU split flags (such as `--device Vulkan0,Vulkan1`, `-ts`, or `-mg`).

---

## License & Third-Party Notices

- `vkpool` is licensed under the **MIT License** — see [`LICENSE`](LICENSE).
- Third-party component licenses and trademarks (Khronos Vulkan Headers/Loader under Apache-2.0/MIT, Mesa/RADV under MIT, optional build-time shader compilers, and Python/Tkinter) are documented in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
- *Vulkan and the Vulkan logo are registered trademarks of the Khronos Group Inc.*
