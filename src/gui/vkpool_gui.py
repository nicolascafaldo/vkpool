#!/usr/bin/env python3
"""vkpool-gui — Control Center for the vkpool Multi-GPU Vulkan Pool & Layer."""

import json
import os
import shutil
import subprocess
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk

CONFIG_DIR = Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config")) / "vkpool"
CONFIG_PATH = Path(os.environ.get("VKPOOL_CONFIG") or (CONFIG_DIR / "config.json"))
STATE_DIR = Path(os.environ.get("XDG_STATE_HOME") or (Path.home() / ".local" / "state")) / "vkpool"
DEFAULT_LOG_PATH = STATE_DIR / "vkpool.log"
IMPLICIT_LAYER_LINK = (
    Path.home() / ".local" / "share" / "vulkan" / "implicit_layer.d" / "VkLayer_vkpool.json"
)
LAYER_MANIFEST_SRC = Path.home() / ".local" / "share" / "vkpool" / "VkLayer_vkpool.json"

DEFAULT_CONFIG = {
    "enabled": True,
    "mode": "denylist",
    "allowlist": ["llama-server", "llama-cli", "ollama", "vkfft", "blender"],
    "denylist": ["firefox", "chromium", "chrome", "gnome-shell", "kwin_wayland", "plasmashell", "steam"],
    "watermark": 0.90,
    "host_overflow": True,
    "memory_priority": True,
    "dmabuf_p2p": True,
    "simulate_multi_gpu": 0,
    "cache_dir": "",
    "serve_enabled": False,
    "serve_port": 4577,
    "log_enabled": True,
    "log_file": str(DEFAULT_LOG_PATH),
}


def load_config() -> dict:
    cfg = dict(DEFAULT_CONFIG)
    if CONFIG_PATH.exists():
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                cfg.update(data)
        except Exception:
            pass
    return cfg


def save_config(cfg: dict) -> None:
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")


def run_cmd(args: list[str], timeout: float = 5.0) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            args,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
        )
        return proc.returncode, proc.stdout.strip()
    except FileNotFoundError:
        return 127, f"Command not found: {args[0]}"
    except Exception as exc:
        return 1, str(exc)


class VkPoolGui(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("vkpool — Multi-GPU Vulkan Control Center")
        self.geometry("860x640")
        self.minsize(740, 540)

        self.cfg = load_config()
        self._apply_theme()
        self._build_ui()
        self.refresh_status()
        self.refresh_logs()

    def _apply_theme(self) -> None:
        self.configure(bg="#181a20")
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        bg = "#181a20"
        card = "#222630"
        fg = "#e6e9ef"
        accent = "#4f8cff"
        style.configure(".", background=bg, foreground=fg, fieldbackground=card)
        style.configure("TFrame", background=bg)
        style.configure("Card.TFrame", background=card)
        style.configure("TLabel", background=bg, foreground=fg, font=("Sans", 10))
        style.configure("Title.TLabel", background=bg, foreground=fg, font=("Sans", 14, "bold"))
        style.configure("Card.TLabel", background=card, foreground=fg, font=("Sans", 10))
        style.configure("TButton", background="#2d3340", foreground=fg, padding=6)
        style.map("TButton", background=[("active", accent)])
        style.configure("TNotebook", background=bg, borderwidth=0)
        style.configure("TNotebook.Tab", background=card, foreground=fg, padding=(12, 6))
        style.map("TNotebook.Tab", background=[("selected", accent)], foreground=[("selected", "#ffffff")])
        style.configure("TCheckbutton", background=bg, foreground=fg)
        style.configure("TRadiobutton", background=bg, foreground=fg)

    def _build_ui(self) -> None:
        hdr = ttk.Frame(self, padding=(14, 10))
        hdr.pack(fill=tk.X)
        ttk.Label(hdr, text="vkpool Control Center", style="Title.TLabel").pack(side=tk.LEFT)
        self.status_badge = ttk.Label(hdr, text="Checking service...", font=("Sans", 10, "bold"))
        self.status_badge.pack(side=tk.RIGHT)

        self.nb = ttk.Notebook(self)
        self.nb.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 12))

        self.tab_overview = ttk.Frame(self.nb, padding=12)
        self.tab_apps = ttk.Frame(self.nb, padding=12)
        self.tab_settings = ttk.Frame(self.nb, padding=12)
        self.tab_logs = ttk.Frame(self.nb, padding=12)

        self.nb.add(self.tab_overview, text="Service & GPUs")
        self.nb.add(self.tab_apps, text="App Rules")
        self.nb.add(self.tab_settings, text="Flags & Settings")
        self.nb.add(self.tab_logs, text="Logs")

        self._build_overview_tab()
        self._build_apps_tab()
        self._build_settings_tab()
        self._build_logs_tab()

    # ------------------------------------------------------------------
    # Tab 1: Overview & Systemd Service
    # ------------------------------------------------------------------
    def _build_overview_tab(self) -> None:
        ctrl = ttk.Frame(self.tab_overview)
        ctrl.pack(fill=tk.X, pady=(0, 10))

        ttk.Button(ctrl, text="Start Service", command=lambda: self._svc_action("start")).pack(side=tk.LEFT, padx=3)
        ttk.Button(ctrl, text="Stop Service", command=lambda: self._svc_action("stop")).pack(side=tk.LEFT, padx=3)
        ttk.Button(ctrl, text="Restart", command=lambda: self._svc_action("restart")).pack(side=tk.LEFT, padx=3)
        ttk.Button(ctrl, text="Enable Autostart", command=lambda: self._svc_action("enable")).pack(side=tk.LEFT, padx=3)
        ttk.Button(ctrl, text="Disable Autostart", command=lambda: self._svc_action("disable")).pack(side=tk.LEFT, padx=3)
        ttk.Button(ctrl, text="Refresh", command=self.refresh_status).pack(side=tk.RIGHT, padx=3)

        self.layer_status_lbl = ttk.Label(self.tab_overview, text="")
        self.layer_status_lbl.pack(anchor=tk.W, pady=(2, 4))

        self.telemetry_lbl = ttk.Label(self.tab_overview, text="Live Telemetry: waiting for vkpoold status.json...")
        self.telemetry_lbl.pack(anchor=tk.W, pady=(0, 8))

        ttk.Label(self.tab_overview, text="Detected Vulkan Pool Devices (vkpool-cli info) & Active Processes:").pack(anchor=tk.W)
        self.gpu_info_box = scrolledtext.ScrolledText(
            self.tab_overview, height=18, bg="#111318", fg="#dce1ea", font=("Monospace", 10)
        )
        self.gpu_info_box.pack(fill=tk.BOTH, expand=True, pady=(6, 0))

    def _svc_action(self, action: str) -> None:
        rc, out = run_cmd(["systemctl", "--user", action, "vkpool.service"])
        if rc != 0:
            messagebox.showwarning("systemctl", f"systemctl --user {action} vkpool.service:\n{out}")
        self.refresh_status()

    @staticmethod
    def _resolve_status_path() -> Path:
        xr = os.environ.get("XDG_RUNTIME_DIR", "").strip()
        if xr:
            return Path(xr) / "vkpool" / "status.json"
        return Path.home() / ".local" / "state" / "vkpool" / "status.json"

    def refresh_status(self) -> None:
        _, active = run_cmd(["systemctl", "--user", "is-active", "vkpool.service"])
        _, enabled = run_cmd(["systemctl", "--user", "is-enabled", "vkpool.service"])
        layer_linked = IMPLICIT_LAYER_LINK.exists()
        self.status_badge.configure(
            text=f"Service: {active or 'unknown'} | Boot: {enabled or 'unknown'}"
        )
        self.layer_status_lbl.configure(
            text=(
                f"Implicit Vulkan Layer: {'ACTIVE' if layer_linked else 'INACTIVE'} "
                f"({IMPLICIT_LAYER_LINK})  |  Config: {CONFIG_PATH}"
            )
        )

        status_data: dict = {}
        spath = self._resolve_status_path()
        if spath.exists():
            try:
                status_data = json.loads(spath.read_text(encoding="utf-8"))
            except Exception:
                status_data = {}

        if status_data:
            vram_mb = status_data.get("total_vram_used", 0) / (1024.0 * 1024.0)
            host_mb = status_data.get("total_host_overflow_used", 0) / (1024.0 * 1024.0)
            temps = status_data.get("gpu_temps_c", [])
            temps_str = ", ".join(f"{t}C" for t in temps) if temps else "n/a"
            self.telemetry_lbl.configure(
                text=(
                    f"Live Telemetry: Active PIDs: {status_data.get('active_count', 0)}  |  "
                    f"VRAM Used: {vram_mb:.1f} MiB  |  Host Overflow: {host_mb:.1f} MiB  |  "
                    f"Dispatches: {status_data.get('total_dispatches', 0)}  |  "
                    f"Cross-GPU Xfers: {status_data.get('cross_gpu_transfers', 0)}  |  Temps: {temps_str}"
                )
            )
        else:
            self.telemetry_lbl.configure(text="Live Telemetry: no active status.json (start vkpool.service)")

        cli = shutil.which("vkpool-cli") or str(Path.home() / ".local" / "bin" / "vkpool-cli")
        _, info_out = run_cmd([cli, "info"])
        pids = status_data.get("active_pids", []) if status_data else []
        pid_lines = ""
        if pids:
            pid_lines = "\n--- Active vkpool Processes ---\n"
            for p in pids:
                pv = p.get("vram_used", 0) / (1024.0 * 1024.0)
                ph = p.get("host_overflow_used", 0) / (1024.0 * 1024.0)
                pid_lines += (
                    f"PID {p.get('pid')} ({p.get('app', 'unknown')}): "
                    f"VRAM={pv:.1f} MiB, HostOverflow={ph:.1f} MiB, "
                    f"Dispatches={p.get('dispatches', 0)}, Xfers={p.get('cross_gpu_transfers', 0)}\n"
                )

        self.gpu_info_box.configure(state=tk.NORMAL)
        self.gpu_info_box.delete("1.0", tk.END)
        self.gpu_info_box.insert(tk.END, info_out + "\n" + pid_lines)
        self.gpu_info_box.configure(state=tk.DISABLED)

    # ------------------------------------------------------------------
    # Tab 2: Per-App Allowlist / Denylist
    # ------------------------------------------------------------------
    def _build_apps_tab(self) -> None:
        mode_frame = ttk.Frame(self.tab_apps)
        mode_frame.pack(fill=tk.X, pady=(0, 10))
        ttk.Label(mode_frame, text="Filter Mode:").pack(side=tk.LEFT, padx=(0, 8))

        self.mode_var = tk.StringVar(value=str(self.cfg.get("mode", "denylist")))
        for val, label in [
            ("all", "All Apps"),
            ("denylist", "All Except Denylist"),
            ("allowlist", "Only Allowlist"),
            ("disabled", "Bypass All (Disabled)"),
        ]:
            ttk.Radiobutton(mode_frame, text=label, value=val, variable=self.mode_var).pack(
                side=tk.LEFT, padx=6
            )

        lists_frame = ttk.Frame(self.tab_apps)
        lists_frame.pack(fill=tk.BOTH, expand=True)

        # Allowlist column
        allow_col = ttk.Frame(lists_frame)
        allow_col.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 6))
        ttk.Label(allow_col, text="Allowlist (Apps that SHOULD use vkpool):").pack(anchor=tk.W)
        self.allow_lb = tk.Listbox(allow_col, bg="#111318", fg="#dce1ea", selectmode=tk.SINGLE)
        self.allow_lb.pack(fill=tk.BOTH, expand=True, pady=4)
        for item in self.cfg.get("allowlist", []):
            self.allow_lb.insert(tk.END, item)
        ab = ttk.Frame(allow_col)
        ab.pack(fill=tk.X)
        self.allow_entry = ttk.Entry(ab)
        self.allow_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        ttk.Button(ab, text="Add", command=lambda: self._add_app(self.allow_lb, self.allow_entry)).pack(side=tk.LEFT)
        ttk.Button(ab, text="Browse", command=lambda: self._browse_app(self.allow_lb)).pack(side=tk.LEFT, padx=2)
        ttk.Button(ab, text="Remove", command=lambda: self._remove_app(self.allow_lb)).pack(side=tk.LEFT)

        # Denylist column
        deny_col = ttk.Frame(lists_frame)
        deny_col.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(6, 0))
        ttk.Label(deny_col, text="Denylist (Apps that should NOT use vkpool):").pack(anchor=tk.W)
        self.deny_lb = tk.Listbox(deny_col, bg="#111318", fg="#dce1ea", selectmode=tk.SINGLE)
        self.deny_lb.pack(fill=tk.BOTH, expand=True, pady=4)
        for item in self.cfg.get("denylist", []):
            self.deny_lb.insert(tk.END, item)
        db = ttk.Frame(deny_col)
        db.pack(fill=tk.X)
        self.deny_entry = ttk.Entry(db)
        self.deny_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        ttk.Button(db, text="Add", command=lambda: self._add_app(self.deny_lb, self.deny_entry)).pack(side=tk.LEFT)
        ttk.Button(db, text="Browse", command=lambda: self._browse_app(self.deny_lb)).pack(side=tk.LEFT, padx=2)
        ttk.Button(db, text="Remove", command=lambda: self._remove_app(self.deny_lb)).pack(side=tk.LEFT)

        foot = ttk.Frame(self.tab_apps)
        foot.pack(fill=tk.X, pady=(10, 0))
        ttk.Button(foot, text="Per-App Profiles...", command=self._open_profiles_dialog).pack(side=tk.LEFT)
        ttk.Button(foot, text="Save & Apply Rules", command=self.save_and_reload).pack(side=tk.RIGHT)

    def _open_profiles_dialog(self) -> None:
        profiles = self.cfg.setdefault("profiles", {})
        win = tk.Toplevel(self)
        win.title("Per-App Profiles")
        win.geometry("620x420")
        win.configure(bg="#181a20")

        body = ttk.Frame(win, padding=10)
        body.pack(fill=tk.BOTH, expand=True)

        left = ttk.Frame(body)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=False, padx=(0, 8))
        ttk.Label(left, text="App Patterns:").pack(anchor=tk.W)
        lb = tk.Listbox(left, width=22, bg="#111318", fg="#dce1ea", selectmode=tk.SINGLE)
        lb.pack(fill=tk.BOTH, expand=True, pady=4)
        for k in profiles:
            lb.insert(tk.END, k)

        right = ttk.Frame(body)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        pat_var = tk.StringVar()
        wm_var = tk.StringVar(value="0.90")
        res_var = tk.StringVar(value="2048")
        ho_var = tk.BooleanVar(value=True)
        env_var = tk.StringVar()

        ttk.Label(right, text="Pattern (glob, e.g. *blender*):").pack(anchor=tk.W)
        ttk.Entry(right, textvariable=pat_var).pack(fill=tk.X, pady=(2, 6))
        ttk.Label(right, text="VRAM Watermark (0.50 - 0.98):").pack(anchor=tk.W)
        ttk.Entry(right, textvariable=wm_var).pack(fill=tk.X, pady=(2, 6))
        ttk.Label(right, text="Host RAM Reserve (MiB):").pack(anchor=tk.W)
        ttk.Entry(right, textvariable=res_var).pack(fill=tk.X, pady=(2, 6))
        ttk.Checkbutton(right, text="Enable Host Overflow", variable=ho_var).pack(anchor=tk.W, pady=(2, 6))
        ttk.Label(right, text="Extra Env (KEY=VAL, comma-separated):").pack(anchor=tk.W)
        ttk.Entry(right, textvariable=env_var).pack(fill=tk.X, pady=(2, 8))

        def on_select(_evt=None) -> None:
            sel = lb.curselection()
            if not sel:
                return
            k = lb.get(sel[0])
            p = profiles.get(k, {})
            pat_var.set(k)
            wm_var.set(str(p.get("watermark", "0.90")))
            res_var.set(str(p.get("host_reserve_mb", "2048")))
            ho_var.set(bool(p.get("host_overflow", True)))
            env_map = p.get("env", {}) if isinstance(p.get("env"), dict) else {}
            env_var.set(", ".join(f"{ek}={ev}" for ek, ev in env_map.items()))

        lb.bind("<<ListboxSelect>>", on_select)

        def save_prof() -> None:
            pat = pat_var.get().strip()
            if not pat:
                messagebox.showerror("Invalid Profile", "Pattern cannot be empty.", parent=win)
                return
            env_map: dict[str, str] = {}
            for pair in env_var.get().split(","):
                pair = pair.strip()
                if "=" in pair:
                    ek, ev = pair.split("=", 1)
                    if ek.strip():
                        env_map[ek.strip()] = ev.strip()
            try:
                wm_val = float(wm_var.get().strip() or "0.90")
                res_val = int(res_var.get().strip() or "2048")
            except ValueError:
                messagebox.showerror("Invalid Profile", "Watermark must be float and Reserve must be int.", parent=win)
                return
            profiles[pat] = {
                "watermark": wm_val,
                "host_reserve_mb": res_val,
                "host_overflow": bool(ho_var.get()),
                "env": env_map,
            }
            if pat not in lb.get(0, tk.END):
                lb.insert(tk.END, pat)

        def del_prof() -> None:
            sel = lb.curselection()
            if not sel:
                return
            k = lb.get(sel[0])
            profiles.pop(k, None)
            lb.delete(sel[0])

        btns = ttk.Frame(right)
        btns.pack(fill=tk.X, pady=(6, 0))
        ttk.Button(btns, text="Save Profile", command=save_prof).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(btns, text="Delete", command=del_prof).pack(side=tk.LEFT)
        ttk.Button(btns, text="Close", command=win.destroy).pack(side=tk.RIGHT)

    def _add_app(self, lb: tk.Listbox, entry: ttk.Entry) -> None:
        val = entry.get().strip()
        if val:
            existing = lb.get(0, tk.END)
            if val not in existing:
                lb.insert(tk.END, val)
            entry.delete(0, tk.END)

    def _browse_app(self, lb: tk.Listbox) -> None:
        path = filedialog.askopenfilename(title="Select Executable")
        if path:
            existing = lb.get(0, tk.END)
            if path not in existing:
                lb.insert(tk.END, path)

    def _remove_app(self, lb: tk.Listbox) -> None:
        sel = lb.curselection()
        if sel:
            lb.delete(sel[0])

    # ------------------------------------------------------------------
    # Tab 3: Flags & Settings
    # ------------------------------------------------------------------
    def _build_settings_tab(self) -> None:
        self.enabled_var = tk.BooleanVar(value=bool(self.cfg.get("enabled", True)))
        self.host_overflow_var = tk.BooleanVar(value=bool(self.cfg.get("host_overflow", True)))
        self.mem_prio_var = tk.BooleanVar(value=bool(self.cfg.get("memory_priority", True)))
        self.dmabuf_var = tk.BooleanVar(value=bool(self.cfg.get("dmabuf_p2p", True)))
        self.serve_en_var = tk.BooleanVar(value=bool(self.cfg.get("serve_enabled", False)))
        self.log_en_var = tk.BooleanVar(value=bool(self.cfg.get("log_enabled", True)))

        self.watermark_var = tk.DoubleVar(value=float(self.cfg.get("watermark", 0.90)))
        self.sim_gpus_var = tk.StringVar(value=str(self.cfg.get("simulate_multi_gpu", 0)))
        self.serve_port_var = tk.StringVar(value=str(self.cfg.get("serve_port", 4577)))
        self.cache_dir_var = tk.StringVar(value=str(self.cfg.get("cache_dir", "")))
        self.log_file_var = tk.StringVar(value=str(self.cfg.get("log_file", str(DEFAULT_LOG_PATH))))

        grid = ttk.Frame(self.tab_settings)
        grid.pack(fill=tk.BOTH, expand=True)

        ttk.Checkbutton(grid, text="Global Layer Enabled (config.enabled)", variable=self.enabled_var).grid(
            row=0, column=0, columnspan=2, sticky=tk.W, pady=4
        )
        ttk.Checkbutton(
            grid, text="Transparent Host-RAM Overflow (VKPOOL_HOST_OVERFLOW)", variable=self.host_overflow_var
        ).grid(row=1, column=0, columnspan=2, sticky=tk.W, pady=4)
        ttk.Checkbutton(
            grid, text="AMDGPU/TTM Memory Priority (VKPOOL_MEMORY_PRIORITY)", variable=self.mem_prio_var
        ).grid(row=2, column=0, columnspan=2, sticky=tk.W, pady=4)
        ttk.Checkbutton(
            grid, text="DMA-BUF P2P Direct Transfers (VKPOOL_DMABUF_P2P)", variable=self.dmabuf_var
        ).grid(row=3, column=0, columnspan=2, sticky=tk.W, pady=4)
        ttk.Checkbutton(
            grid, text="Enable Layer & Daemon Logging", variable=self.log_en_var
        ).grid(row=4, column=0, columnspan=2, sticky=tk.W, pady=4)

        ttk.Label(grid, text="Per-GPU VRAM Watermark (VKPOOL_WATERMARK):").grid(row=5, column=0, sticky=tk.W, pady=6)
        wm_row = ttk.Frame(grid)
        wm_row.grid(row=5, column=1, sticky=tk.EW, pady=6)
        self.wm_lbl = ttk.Label(wm_row, text=f"{self.watermark_var.get():.2f}")
        self.wm_lbl.pack(side=tk.RIGHT, padx=(8, 0))
        ttk.Scale(
            wm_row,
            from_=0.50,
            to=0.98,
            variable=self.watermark_var,
            command=lambda v: self.wm_lbl.configure(text=f"{float(v):.2f}"),
        ).pack(side=tk.LEFT, fill=tk.X, expand=True)

        ttk.Label(grid, text="Simulate Multi-GPU Count (0 = real GPUs):").grid(row=6, column=0, sticky=tk.W, pady=4)
        ttk.Entry(grid, textvariable=self.sim_gpus_var, width=10).grid(row=6, column=1, sticky=tk.W, pady=4)

        ttk.Checkbutton(
            grid, text="Expose Local GPU Pool Over TCP in Daemon (serve)", variable=self.serve_en_var
        ).grid(row=7, column=0, sticky=tk.W, pady=6)
        ttk.Entry(grid, textvariable=self.serve_port_var, width=10).grid(row=7, column=1, sticky=tk.W, pady=6)

        ttk.Label(grid, text="Pipeline Cache Dir (optional):").grid(row=8, column=0, sticky=tk.W, pady=4)
        ttk.Entry(grid, textvariable=self.cache_dir_var, width=42).grid(row=8, column=1, sticky=tk.EW, pady=4)

        ttk.Label(grid, text="Log File Path:").grid(row=9, column=0, sticky=tk.W, pady=4)
        ttk.Entry(grid, textvariable=self.log_file_var, width=42).grid(row=9, column=1, sticky=tk.EW, pady=4)

        grid.columnconfigure(1, weight=1)

        foot = ttk.Frame(self.tab_settings)
        foot.pack(fill=tk.X, pady=(12, 0))
        ttk.Button(foot, text="Save Settings & Reload Daemon", command=self.save_and_reload).pack(side=tk.RIGHT)

    def save_and_reload(self) -> None:
        try:
            sim_gpus = int(self.sim_gpus_var.get().strip() or "0")
            serve_port = int(self.serve_port_var.get().strip() or "4577")
        except ValueError:
            messagebox.showerror("Invalid Input", "Simulate GPU count and TCP port must be integers.")
            return

        self.cfg["enabled"] = bool(self.enabled_var.get())
        self.cfg["mode"] = self.mode_var.get()
        self.cfg["allowlist"] = list(self.allow_lb.get(0, tk.END))
        self.cfg["denylist"] = list(self.deny_lb.get(0, tk.END))
        self.cfg["watermark"] = round(float(self.watermark_var.get()), 2)
        self.cfg["host_overflow"] = bool(self.host_overflow_var.get())
        self.cfg["memory_priority"] = bool(self.mem_prio_var.get())
        self.cfg["dmabuf_p2p"] = bool(self.dmabuf_var.get())
        self.cfg["simulate_multi_gpu"] = max(0, sim_gpus)
        self.cfg["serve_enabled"] = bool(self.serve_en_var.get())
        self.cfg["serve_port"] = max(1, min(65535, serve_port))
        self.cfg["cache_dir"] = self.cache_dir_var.get().strip()
        self.cfg["log_enabled"] = bool(self.log_en_var.get())
        self.cfg["log_file"] = self.log_file_var.get().strip() or str(DEFAULT_LOG_PATH)

        save_config(self.cfg)
        run_cmd(["systemctl", "--user", "reload", "vkpool.service"])
        self.refresh_status()
        self.refresh_logs()
        messagebox.showinfo("Saved", f"Saved configuration to {CONFIG_PATH}")

    # ------------------------------------------------------------------
    # Tab 4: Logs
    # ------------------------------------------------------------------
    def _build_logs_tab(self) -> None:
        top = ttk.Frame(self.tab_logs)
        top.pack(fill=tk.X, pady=(0, 6))
        ttk.Button(top, text="Refresh Logs", command=self.refresh_logs).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(top, text="Clear Log File", command=self._clear_logs).pack(side=tk.LEFT, padx=4)
        self.auto_log_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            top, text="Auto-refresh (2s)", variable=self.auto_log_var, command=self._schedule_log_poll
        ).pack(side=tk.RIGHT)

        self.log_box = scrolledtext.ScrolledText(
            self.tab_logs, height=22, bg="#111318", fg="#dce1ea", font=("Monospace", 9)
        )
        self.log_box.pack(fill=tk.BOTH, expand=True)

    def _schedule_log_poll(self) -> None:
        if self.auto_log_var.get():
            self.refresh_logs()
            self.after(2000, self._schedule_log_poll)

    def _clear_logs(self) -> None:
        lp = Path(self.cfg.get("log_file") or DEFAULT_LOG_PATH)
        try:
            lp.parent.mkdir(parents=True, exist_ok=True)
            lp.write_text("", encoding="utf-8")
        except Exception as exc:
            messagebox.showerror("Error", str(exc))
        self.refresh_logs()

    def refresh_logs(self) -> None:
        lp = Path(self.cfg.get("log_file") or DEFAULT_LOG_PATH)
        chunks = []
        if lp.exists():
            try:
                lines = lp.read_text(encoding="utf-8", errors="replace").splitlines()[-200:]
                chunks.append(f"=== {lp} ===\n" + "\n".join(lines))
            except Exception as exc:
                chunks.append(f"Error reading {lp}: {exc}")
        else:
            chunks.append(f"No log file yet at {lp}.")

        rc, jout = run_cmd(["journalctl", "--user", "-u", "vkpool.service", "-n", "40", "--no-pager"])
        if rc == 0 and jout:
            chunks.append("\n=== journalctl --user -u vkpool.service ===\n" + jout)

        self.log_box.configure(state=tk.NORMAL)
        self.log_box.delete("1.0", tk.END)
        self.log_box.insert(tk.END, "\n".join(chunks) + "\n")
        self.log_box.see(tk.END)
        self.log_box.configure(state=tk.DISABLED)


def main() -> int:
    app = VkPoolGui()
    app.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
