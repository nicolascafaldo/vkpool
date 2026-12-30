# vkpool — Multi-GPU Unified VRAM Pooling for Linux Vulkan

`vkpool` pools several discrete Vulkan GPUs on Linux into **one virtual GPU with the combined VRAM**. It ships as a Vulkan implicit layer (`VK_LAYER_VKPOOL_unified_vram`) plus a standalone C++20 / C-ABI library. Unmodified Vulkan compute apps (LLM inference, etc.) see a single large device, with no app-specific code and no changes to the app.

Primarily tested on Mesa/RADV; it should work with any Vulkan driver that exposes the needed extensions. A host-RAM overflow tier is available when VRAM runs out.

> **Status:** experimental. Test with your own workloads before relying on it.

## How It Preserves Performance

Naive multi-GPU wrappers move data across PCIe on every dispatch. `vkpool` avoids that:

1. **Sequential watermark placement** — fills GPU 0 up to a configurable watermark (default `0.90`), then spills to the next GPU. Sequentially allocated model layers stay contiguous, so activations cross PCIe about once per forward pass.
2. **Weight-pinned dispatch routing** — large buffers stay on their home GPU. Compute runs where the most weight bytes live; only small activation/KV buffers are staged across GPUs.
3. **Pipelined staging + dma-buf P2P** — overlapped pinned-RAM staging rings on dedicated transfer queues, with direct dma-buf peer-to-peer where the kernel/driver supports it.
4. **Safety guards** — per-GPU watermark headroom, thermal-aware routing, a host-RAM guard (never allocates past available RAM), and cross-process VRAM accounting.

> Allocations that use `bufferDeviceAddress` are kept on the primary GPU, because device addresses are only valid on the owning device. If it does not fit, the layer returns a standard Vulkan out-of-memory error or uses the host-overflow tier. It does not hang or overcommit.

## Components

| Artifact | Purpose |
| --- | --- |
| `libvkpool_core.so` + `include/vkpool/vkpool.h` | Multi-GPU pool engine usable from C/C++ and other languages via the C ABI |
| `libVkLayer_vkpool.so` + manifest | Vulkan implicit layer presenting N GPUs as 1 `VkPhysicalDevice` with summed VRAM and `VK_EXT_memory_budget` |
| `vkpool-cli` | `info`, `bench`, `run -- <app>`, `daemon`, config helpers |
| `src/gui/vkpool_gui.py` | Optional Tk GUI for settings and status |
| `systemd/vkpool.service` | Optional user service that installs/loads the layer and config |

## Build & Test

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Machines with a single GPU can simulate several with `VKPOOL_SIMULATE_MULTI_GPU=2`.

## Install (Fedora/RHEL, user-level)

```bash
git clone https://github.com/nicolascafaldo/vkpool && cd vkpool
./install.sh              # use --skip-dnf to skip the package-install step
```

Everything installs under your home directory (`~/.local/...`, `~/.config/vkpool`) except the optional dependency step, which uses `sudo dnf`.

## Usage

```bash
vkpool-cli info                       # list physical GPUs and pooled view
vkpool-cli bench 64                   # cross-GPU staging benchmark
vkpool-cli run -- vulkaninfo --summary
vkpool-cli run -- <any-vulkan-app> [args]
```

Once installed, the layer autoloads as an implicit layer. Disable it for one process with `VKPOOL_DISABLE=1`.

### Config

`~/.config/vkpool/config.json` controls the layer and apps it applies to:

- `mode`: `denylist` (attach to every app except those listed) or `allowlist` (attach only to listed apps).
- Matching is by executable name, so no app-specific logic is built in.

Logs: `~/.local/state/vkpool/vkpool.log`. Live status: `$XDG_RUNTIME_DIR/vkpool/status.json`.

### Environment Controls

| Variable | Default | Description |
| --- | --- | --- |
| `VKPOOL_DISABLE` | unset | Set to `1` to disable the layer |
| `VKPOOL_WATERMARK` | `0.90` | Fraction of each GPU's VRAM filled before spilling to the next |
| `VKPOOL_STAGING_MB` | `32` | Pinned host staging ring chunk size (MiB) |
| `VKPOOL_RING_DEPTH` | `4` | Pipelined transfer ring depth (`2..8`) |
| `VKPOOL_DMABUF_P2P` | `1` | Use dma-buf P2P fast path when supported |
| `VKPOOL_HOST_OVERFLOW` | `1` | Spill to host RAM if VRAM is full |
| `VKPOOL_HOST_GUARD` | `1` | Refuse host allocations that would exhaust free RAM |
| `VKPOOL_MEMORY_PRIORITY` | `1` | Use `VK_EXT_memory_priority` when available |
| `VKPOOL_SIMULATE_MULTI_GPU` | `0` | Simulate `N` GPUs on single-GPU/llvmpipe hosts (dev/CI) |

## Notes for LLM runtimes

Since the pool appears as one device, point your runtime at that single device and drop manual multi-device split flags (for example `--device`, `-ts`, `-mg` in llama.cpp).

## License

See the repository for license details.
