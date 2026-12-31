# Third-Party Notices and Licensing

`vkpool` itself is licensed under the **MIT License** (see [LICENSE](LICENSE)),
aligned with the licensing conventions of the Mesa 3D Graphics Library.

`vkpool` does not vendor third-party source code in this repository, but builds
against and interoperates with the following external components and headers.
Their respective licenses and notices apply when building, linking, or
distributing binaries.

---

## 1. Khronos Vulkan Headers & Vulkan Loader
- **Components used:** `<vulkan/vulkan.h>`, `<vulkan/vk_layer.h>`, `libvulkan.so`
- **Copyright:** Copyright (c) The Khronos Group Inc., Valve Corporation, LunarG, Inc.
- **License:** Apache License 2.0 (Vulkan-Headers are dual-licensed under Apache-2.0 OR MIT; Vulkan-Loader is Apache-2.0)
- **Source:** https://github.com/KhronosGroup/Vulkan-Headers and https://github.com/KhronosGroup/Vulkan-Loader
- **Trademark:** Vulkan and the Vulkan logo are registered trademarks of the Khronos Group Inc.

## 2. Mesa 3D Graphics Library (RADV / Lavapipe)
- **Components interfaced at runtime:** Linux Vulkan ICD drivers (e.g. Mesa RADV, Lavapipe)
- **License:** MIT License (core Mesa / RADV; individual Mesa components may carry additional permissive notices)
- **Source:** https://docs.mesa3d.org/license.html

## 3. Optional Build-Time Shader Compilers (Tests / Benchmarks Only)
- **glslang (`glslangValidator`)** — Khronos Group / contributors; BSD-3-Clause / Apache-2.0 (https://github.com/KhronosGroup/glslang)
- **shaderc (`glslc`)** — Google LLC; Apache-2.0 (https://github.com/google/shaderc)
- These tools are only invoked at build time when compiling optional test/benchmark GLSL compute shaders into SPIR-V; neither is linked into `libvkpool_core.so` or `libVkLayer_vkpool.so`.

## 4. Optional GUI Runtime
- **Python 3 & Tkinter** (`src/gui/vkpool_gui.py`) — Python Software Foundation License Version 2 (PSF-2.0) and Tcl/Tk License (BSD-style).

## 5. Standard System Libraries
- C/C++ standard runtime libraries (`glibc`, `libstdc++`, `pthreads`, `libdl`) and Linux userspace kernel ABI (`dma-buf`, `sysfs`, `/proc/meminfo`) are dynamically linked/accessed from the host OS and are not bundled with `vkpool`.
