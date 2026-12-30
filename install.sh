#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PREFIX="${HOME}/.local"
BIN_DIR="${PREFIX}/bin"
LIBEXEC_DIR="${PREFIX}/libexec"
LIB_DIR="${PREFIX}/lib"
SHARE_DIR="${PREFIX}/share/vkpool"
LAYER_DIR="${PREFIX}/share/vulkan/implicit_layer.d"
CFG_DIR="${XDG_CONFIG_HOME:-${HOME}/.config}/vkpool"
STATE_DIR="${XDG_STATE_HOME:-${HOME}/.local/state}/vkpool"
SYSTEMD_USER_DIR="${XDG_CONFIG_HOME:-${HOME}/.config}/systemd/user"
DESKTOP_DIR="${PREFIX}/share/applications"

SKIP_DNF=0
UNINSTALL=0
for arg in "$@"; do
    case "$arg" in
        --skip-dnf) SKIP_DNF=1 ;;
        --uninstall) UNINSTALL=1 ;;
        -h|--help)
            echo "Usage: $0 [--skip-dnf] [--uninstall]"
            exit 0
            ;;
        *)
            echo "Unknown option: $arg" >&2
            exit 1
            ;;
    esac
done

if [[ "$UNINSTALL" -eq 1 ]]; then
    echo "Uninstalling vkpool from ${PREFIX}..."
    systemctl --user disable --now vkpool.service 2>/dev/null || true
    rm -f "${SYSTEMD_USER_DIR}/vkpool.service"
    systemctl --user daemon-reload 2>/dev/null || true
    rm -f "${LAYER_DIR}/VkLayer_vkpool.json"
    rm -f "${BIN_DIR}/vkpool-cli" "${BIN_DIR}/vkpool-gui" "${LIBEXEC_DIR}/vkpool-cli"
    rm -f "${LIB_DIR}/libvkpool_core.so"* "${LIB_DIR}/libVkLayer_vkpool.so"
    rm -rf "${SHARE_DIR}"
    rm -f "${DESKTOP_DIR}/vkpool-gui.desktop"
    echo "vkpool uninstalled cleanly (config preserved in ${CFG_DIR})."
    exit 0
fi

if [[ "$SKIP_DNF" -eq 0 ]]; then
    if command -v dnf >/dev/null 2>&1; then
        echo "[1/5] Installing Fedora/RHEL dependencies via dnf..."
        DNF_PKGS=(
            gcc-c++ cmake git
            vulkan-loader-devel vulkan-headers vulkan-tools
            glslang python3 python3-tkinter
        )
        if ! rpm -q mesa-vulkan-drivers >/dev/null 2>&1 &&
           ! rpm -q mesa-vulkan-drivers-freeworld >/dev/null 2>&1; then
            DNF_PKGS+=(mesa-vulkan-drivers)
        fi
        sudo dnf install -y "${DNF_PKGS[@]}"
    else
        echo "Warning: dnf not found; skipping package installation (use --skip-dnf to silence)." >&2
    fi
fi

echo "[2/5] Building vkpool (Release)..."
cmake -S "${REPO_DIR}" -B "${REPO_DIR}/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "${REPO_DIR}/build" -j

echo "[3/5] Installing binaries, libraries, GUI, and Vulkan layer to ${PREFIX}..."
mkdir -p "${BIN_DIR}" "${LIBEXEC_DIR}" "${LIB_DIR}" "${SHARE_DIR}" "${LAYER_DIR}" \
         "${CFG_DIR}" "${STATE_DIR}" "${SYSTEMD_USER_DIR}" "${DESKTOP_DIR}"

cp -a "${REPO_DIR}/build/libvkpool_core.so"* "${LIB_DIR}/"
cp -f "${REPO_DIR}/build/libVkLayer_vkpool.so" "${LIB_DIR}/"
cp -f "${REPO_DIR}/build/vkpool-cli" "${LIBEXEC_DIR}/vkpool-cli"
chmod +x "${LIBEXEC_DIR}/vkpool-cli"

cat > "${BIN_DIR}/vkpool-cli" <<EOF
#!/usr/bin/env bash
export LD_LIBRARY_PATH="${LIB_DIR}\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
exec "${LIBEXEC_DIR}/vkpool-cli" "\$@"
EOF
chmod +x "${BIN_DIR}/vkpool-cli"

cp -f "${REPO_DIR}/src/gui/vkpool_gui.py" "${BIN_DIR}/vkpool-gui"
chmod +x "${BIN_DIR}/vkpool-gui"

sed "s|\"library_path\": \".*\"|\"library_path\": \"${LIB_DIR}/libVkLayer_vkpool.so\"|" \
    "${REPO_DIR}/build/VkLayer_vkpool.json" > "${SHARE_DIR}/VkLayer_vkpool.json"

cat > "${DESKTOP_DIR}/vkpool-gui.desktop" <<EOF
[Desktop Entry]
Name=vkpool Control Center
Comment=Manage vkpool Multi-GPU Vulkan Layer, Apps, Flags & Logs
Exec=${BIN_DIR}/vkpool-gui
Terminal=false
Type=Application
Categories=System;Settings;
EOF

if [[ ! -f "${CFG_DIR}/config.json" ]]; then
    cat > "${CFG_DIR}/config.json" <<EOF
{
  "enabled": true,
  "mode": "denylist",
  "allowlist": ["llama-server", "llama-cli", "ollama", "vkfft", "blender"],
  "denylist": ["firefox", "chromium", "chrome", "gnome-shell", "kwin_wayland", "plasmashell", "steam"],
  "watermark": 0.9,
  "host_overflow": true,
  "memory_priority": true,
  "dmabuf_p2p": true,
  "simulate_multi_gpu": 0,
  "cache_dir": "",
  "serve_enabled": false,
  "serve_port": 4577,
  "log_enabled": true,
  "log_file": "${STATE_DIR}/vkpool.log"
}
EOF
fi

echo "[4/5] Installing consolidated systemd user service (vkpool.service)..."
cp -f "${REPO_DIR}/systemd/vkpool.service" "${SYSTEMD_USER_DIR}/vkpool.service"
systemctl --user daemon-reload 2>/dev/null || true
if systemctl --user is-active --quiet vkpool.service 2>/dev/null; then
    echo "Restarting running vkpool.service to apply updated layer & daemon..."
    systemctl --user restart vkpool.service || true
fi

echo "[5/5] Checking PATH..."
if [[ ":${PATH}:" != *":${BIN_DIR}:"* ]]; then
    PATH_LINE='export PATH="$HOME/.local/bin:$PATH"'
    for rc in "${HOME}/.bashrc" "${HOME}/.zshrc"; do
        if [[ -f "$rc" ]] && ! grep -qF '.local/bin' "$rc"; then
            echo "" >> "$rc"
            echo "# Added by vkpool installer" >> "$rc"
            echo "${PATH_LINE}" >> "$rc"
        fi
    done
    echo "Added ${BIN_DIR} to shell rc. Run 'export PATH=\"\$HOME/.local/bin:\$PATH\"' in current shell."
fi

echo ""
echo "vkpool installed successfully!"
echo "  - Start & enable daemon + implicit Vulkan layer:  systemctl --user enable --now vkpool.service"
echo "  - Stop daemon + disable implicit Vulkan layer:    systemctl --user stop vkpool.service"
echo "  - Launch GUI Control Center:                      vkpool-gui"
echo "  - Check pooled GPUs via CLI:                      vkpool-cli info"
