#include "vkpool/device_manager.hpp"
#include "vkpool/net_transport.hpp"
#include "vkpool/tensor_parallel.hpp"
#include "vkpool/transfer_engine.hpp"
#include "vkpool/vkpool.h"

#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

volatile std::sig_atomic_t g_serve_stop = 0;
volatile std::sig_atomic_t g_serve_reload = 0;
void handle_sig(int) { g_serve_stop = 1; }
void handle_sighup(int) { g_serve_reload = 1; }

void print_usage() {
    std::cout
        << "vkpool-cli — Linux Vulkan Multi-GPU Unified VRAM Pool\n"
        << "Usage:\n"
        << "  vkpool-cli info                     Show pooled Vulkan GPUs & combined VRAM\n"
        << "  vkpool-cli bench [size_mb]          Benchmark cross-GPU staging bandwidth (default 64 MiB)\n"
        << "  vkpool-cli bench-toks [layers]      Benchmark simulated tok/s (pipeline vs tensor-parallel All-Reduce)\n"
        << "  vkpool-cli serve [port]             Expose local Vulkan GPU pool over TCP (default 4577)\n"
        << "  vkpool-cli daemon                   Run consolidated vkpool service (reads config.json, SIGHUP reload)\n"
        << "  vkpool-cli run -- <cmd> [args...]   Run any Vulkan app with VK_LAYER_VKPOOL_unified_vram\n"
        << "\nEnvironment Variables:\n"
        << "  VKPOOL_WATERMARK=0.90               Per-GPU fill watermark before spilling to next card\n"
        << "  VKPOOL_STAGING_MB=32                Pinned host-RAM staging ring chunk size in MiB\n"
        << "  VKPOOL_RING_DEPTH=4                 Pipelined staging ring depth (2..8)\n"
        << "  VKPOOL_DMABUF_P2P=1                 Enable dma-buf P2P fast path when supported\n"
        << "  VKPOOL_SIMULATE_MULTI_GPU=N         Simulate N GPUs on a single-GPU host for testing\n";
}

double to_gib(uint64_t bytes) {
    return static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0);
}

int cmd_info() {
    vkpool_config_t cfg{};
    vkpool_config_default(&cfg);

    vkpool_context_t ctx = nullptr;
    vkpool_result_t res = vkpool_create(&cfg, &ctx);
    if (res != VKPOOL_OK) {
        std::cerr << "vkpool_create failed (code " << res << ")\n";
        return 1;
    }

    const uint32_t count = vkpool_get_device_count(ctx);
    vkpool_telemetry_t tel{};
    vkpool_get_telemetry(ctx, &tel);

    std::cout << "vkpool Unified VRAM Pool\n";
    std::cout << "  Pooled GPUs:   " << count << "\n";
    std::cout << "  Combined VRAM: " << to_gib(tel.total_vram_bytes) << " GiB ("
              << tel.total_vram_bytes << " bytes)\n\n";

    for (uint32_t i = 0; i < count; ++i) {
        vkpool_device_info_t info{};
        if (vkpool_get_device_info(ctx, i, &info) == VKPOOL_OK) {
            std::cout << "  [GPU " << i << "] " << info.name
                      << (info.is_simulated_slice ? " (simulated slice)" : "") << "\n"
                      << "    Vendor/Device: 0x" << std::hex << info.vendor_id
                      << ":0x" << info.device_id << std::dec << "\n"
                      << "    VRAM:          " << to_gib(info.vram_total_bytes) << " GiB\n"
                      << "    Max Alloc:     " << to_gib(info.max_allocation_bytes) << " GiB\n"
                      << "    dma-buf P2P:   " << (info.supports_dmabuf_p2p ? "yes" : "no (host-RAM staging)") << "\n"
                      << "    Timeline Sem:  " << (info.supports_timeline_semaphore ? "yes" : "no") << "\n";
        }
    }

    vkpool_destroy(ctx);
    return 0;
}

int cmd_bench(size_t size_mb) {
    vkpool_config_t cfg{};
    vkpool_config_default(&cfg);
    cfg.placement_policy = VKPOOL_PLACE_ROUND_ROBIN;

    vkpool_context_t ctx = nullptr;
    vkpool_result_t res = vkpool_create(&cfg, &ctx);
    if (res != VKPOOL_OK) {
        std::cerr << "vkpool_create failed (code " << res << ")\n";
        return 1;
    }

    const uint32_t count = vkpool_get_device_count(ctx);
    if (count < 2) {
        std::cout << "Only " << count << " GPU detected. Set VKPOOL_SIMULATE_MULTI_GPU=2 to benchmark simulated slices.\n";
        vkpool_destroy(ctx);
        return 0;
    }

    const size_t bytes = size_mb * 1024ULL * 1024ULL;
    vkpool_buffer_id_t buf0 = 0, buf1 = 0;
    if (vkpool_buffer_alloc(ctx, bytes, VKPOOL_HINT_ACTIVATION, &buf0) != VKPOOL_OK ||
        vkpool_buffer_alloc(ctx, bytes, VKPOOL_HINT_ACTIVATION, &buf1) != VKPOOL_OK) {
        std::cerr << "Failed to allocate " << size_mb << " MiB benchmark buffers\n";
        vkpool_destroy(ctx);
        return 1;
    }

    std::vector<uint8_t> pattern(bytes, 0xA5);
    vkpool_buffer_upload(ctx, buf0, pattern.data(), bytes, 0);

    const int iters = 5;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        if (vkpool_buffer_copy(ctx, buf0, 0, buf1, 0, bytes) != VKPOOL_OK) {
            std::cerr << "Cross-GPU copy failed\n";
            vkpool_destroy(ctx);
            return 1;
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double secs = std::chrono::duration<double>(t1 - t0).count();
    const double total_gb = (static_cast<double>(bytes) * iters) / (1024.0 * 1024.0 * 1024.0);

    std::cout << "Cross-GPU Transfer Benchmark (GPU " << vkpool_buffer_home_device(ctx, buf0)
              << " -> GPU " << vkpool_buffer_home_device(ctx, buf1) << ")\n"
              << "  Payload:    " << size_mb << " MiB x " << iters << " iterations\n"
              << "  Elapsed:    " << (secs * 1000.0) << " ms\n"
              << "  Bandwidth:  " << (total_gb / secs) << " GiB/s\n";

    vkpool_buffer_free(ctx, buf0);
    vkpool_buffer_free(ctx, buf1);
    vkpool_destroy(ctx);
    return 0;
}

int cmd_run(int argc, char** argv) {
    int cmd_start = 2;
    if (cmd_start < argc && std::strcmp(argv[cmd_start], "--") == 0) {
        ++cmd_start;
    }
    if (cmd_start >= argc) {
        std::cerr << "Missing command after 'run --'\n";
        return 1;
    }

    // Locate VkLayer_vkpool.json next to vkpool-cli executable
    std::error_code ec;
    auto exe_path = std::filesystem::read_symlink("/proc/self/exe", ec);
    std::string layer_dir = ec ? "." : exe_path.parent_path().string();

    const char* existing_path = std::getenv("VK_LAYER_PATH");
    std::string new_layer_path = layer_dir;
    if (existing_path && *existing_path) {
        new_layer_path += ":";
        new_layer_path += existing_path;
    }
    setenv("VK_LAYER_PATH", new_layer_path.c_str(), 1);

    const char* existing_layers = std::getenv("VK_INSTANCE_LAYERS");
    std::string new_layers = "VK_LAYER_VKPOOL_unified_vram";
    if (existing_layers && *existing_layers) {
        new_layers += ":";
        new_layers += existing_layers;
    }
    setenv("VK_INSTANCE_LAYERS", new_layers.c_str(), 1);
    setenv("VKPOOL_ENABLE", "1", 1);

    std::vector<char*> child_argv;
    for (int i = cmd_start; i < argc; ++i) {
        child_argv.push_back(argv[i]);
    }
    child_argv.push_back(nullptr);

    execvp(child_argv[0], child_argv.data());
    std::perror("execvp");
    return 127;
}

int cmd_serve(uint16_t port) {
    vkpool_config_t cfg{};
    vkpool_config_default(&cfg);

    vkpool_context_t ctx = nullptr;
    vkpool_result_t res = vkpool_create(&cfg, &ctx);
    if (res != VKPOOL_OK) {
        std::cerr << "vkpool_create failed (code " << res << ")\n";
        return 1;
    }

    vkpool::NetPoolServer server(ctx);
    if (!server.start("0.0.0.0", port)) {
        std::cerr << "Failed to bind vkpool TCP server on port " << port << "\n";
        vkpool_destroy(ctx);
        return 1;
    }

    std::signal(SIGINT, handle_sig);
    std::signal(SIGTERM, handle_sig);
    std::cout << "vkpool-cli serving " << vkpool_get_device_count(ctx)
              << " GPU(s) on 0.0.0.0:" << server.bound_port() << " (Ctrl+C to stop)\n";

    while (!g_serve_stop) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    server.stop();
    vkpool_destroy(ctx);
    return 0;
}

static std::string resolve_cfg_path() {
    if (const char* env_cfg = std::getenv("VKPOOL_CONFIG"); env_cfg && env_cfg[0] != '\0') {
        return env_cfg;
    }
    if (const char* xdg = std::getenv("XDG_CONFIG_HOME"); xdg && xdg[0] != '\0') {
        return std::string(xdg) + "/vkpool/config.json";
    }
    if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
        return std::string(home) + "/.config/vkpool/config.json";
    }
    return "/etc/vkpool/config.json";
}

static std::string resolve_log_path() {
    if (const char* xdg = std::getenv("XDG_STATE_HOME"); xdg && xdg[0] != '\0') {
        return std::string(xdg) + "/vkpool/vkpool.log";
    }
    if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
        return std::string(home) + "/.local/state/vkpool/vkpool.log";
    }
    return "/tmp/vkpool.log";
}

static std::string read_json_scalar(const std::string& json, const std::string& key) {
    int brace_depth = 0;
    int bracket_depth = 0;
    size_t i = 0;
    const size_t n = json.size();
    size_t pos = std::string::npos;
    while (i < n) {
        const char c = json[i];
        if (c == '"') {
            ++i;
            std::string decoded;
            while (i < n) {
                if (json[i] == '\\' && i + 1 < n) {
                    decoded.push_back(json[i + 1]);
                    i += 2;
                    continue;
                }
                if (json[i] == '"') {
                    ++i;
                    break;
                }
                decoded.push_back(json[i]);
                ++i;
            }
            if (brace_depth == 1 && bracket_depth == 0) {
                size_t k = i;
                while (k < n && (json[k] == ' ' || json[k] == '\t' || json[k] == '\n' || json[k] == '\r')) ++k;
                if (k < n && json[k] == ':' && decoded == key) {
                    ++k;
                    while (k < n && (json[k] == ' ' || json[k] == '\t' || json[k] == '\n' || json[k] == '\r')) ++k;
                    pos = k;
                    break;
                }
            }
            continue;
        }
        if (c == '{') ++brace_depth;
        else if (c == '}') --brace_depth;
        else if (c == '[') ++bracket_depth;
        else if (c == ']') --bracket_depth;
        ++i;
    }
    if (pos == std::string::npos || pos >= json.size()) return "";
    if (json[pos] == '"') {
        std::string out;
        size_t j = pos + 1;
        while (j < json.size()) {
            if (json[j] == '\\' && j + 1 < json.size()) {
                out.push_back(json[j + 1]);
                j += 2;
                continue;
            }
            if (json[j] == '"') break;
            out.push_back(json[j]);
            ++j;
        }
        return out;
    }
    size_t end = pos;
    while (end < json.size() && json[end] != ',' && json[end] != '}' && json[end] != '\n' && json[end] != '\r') {
        ++end;
    }
    std::string val = json.substr(pos, end - pos);
    while (!val.empty() && (val.back() == ' ' || val.back() == '\t')) val.pop_back();
    return val;
}

static void append_daemon_log(const std::string& log_path, const std::string& msg) {
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(log_path).parent_path(), ec);
    std::ofstream out(log_path, std::ios::app);
    if (out.is_open()) {
        std::time_t now = std::time(nullptr);
        std::tm tm_now{};
        localtime_r(&now, &tm_now);
        char tbuf[32]{};
        std::strftime(tbuf, sizeof(tbuf), "%Y-%m-%dT%H:%M:%S", &tm_now);
        out << "[" << tbuf << "] [vkpoold] " << msg << "\n";
    }
    std::cout << "[vkpoold] " << msg << std::endl;
}

int cmd_daemon() {
    std::signal(SIGINT, handle_sig);
    std::signal(SIGTERM, handle_sig);
    std::signal(SIGHUP, handle_sighup);

    const std::string cfg_path = resolve_cfg_path();
    std::string log_path = resolve_log_path();
    append_daemon_log(log_path, "Daemon starting (config=" + cfg_path + ")");

    vkpool_context_t ctx = nullptr;
    std::unique_ptr<vkpool::NetPoolServer> server;
    bool cur_serve = false;
    uint16_t cur_port = 0;

    auto apply_cfg = [&]() {
        bool serve_en = false;
        uint16_t port = 4577;
        bool layer_en = true;
        std::string mode = "all";
        std::ifstream f(cfg_path);
        if (f.is_open()) {
            std::string json((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            if (read_json_scalar(json, "enabled") == "false") layer_en = false;
            if (auto m = read_json_scalar(json, "mode"); !m.empty()) mode = m;
            if (read_json_scalar(json, "serve_enabled") == "true") serve_en = true;
            if (auto p = read_json_scalar(json, "serve_port"); !p.empty()) {
                uint32_t parsed = static_cast<uint32_t>(std::strtoul(p.c_str(), nullptr, 10));
                if (parsed > 0 && parsed <= 65535) port = static_cast<uint16_t>(parsed);
            }
            if (auto lp = read_json_scalar(json, "log_file"); !lp.empty()) log_path = lp;
        }
        append_daemon_log(
            log_path,
            std::string("Config loaded: layer=") + (layer_en ? "on" : "off") +
                " mode=" + mode + " tcp_serve=" + (serve_en ? "on" : "off") +
                " port=" + std::to_string(port)
        );

        if (serve_en != cur_serve || (serve_en && port != cur_port)) {
            if (server) {
                server->stop();
                server.reset();
            }
            if (ctx) {
                vkpool_destroy(ctx);
                ctx = nullptr;
            }
            if (serve_en) {
                vkpool_config_t cfg{};
                vkpool_config_default(&cfg);
                if (vkpool_create(&cfg, &ctx) == VKPOOL_OK) {
                    server = std::make_unique<vkpool::NetPoolServer>(ctx);
                    if (server->start("0.0.0.0", port)) {
                        append_daemon_log(
                            log_path,
                            "TCP GPU pool server listening on 0.0.0.0:" +
                                std::to_string(server->bound_port()) +
                                " (" + std::to_string(vkpool_get_device_count(ctx)) + " GPUs)"
                        );
                    } else {
                        append_daemon_log(log_path, "ERROR: Failed to bind TCP port " + std::to_string(port));
                        server.reset();
                        vkpool_destroy(ctx);
                        ctx = nullptr;
                    }
                } else {
                    append_daemon_log(log_path, "ERROR: vkpool_create failed for TCP server");
                }
            }
            cur_serve = serve_en;
            cur_port = port;
        }
    };

    auto resolve_state_dir = []() -> std::string {
        if (const char* xr = std::getenv("XDG_RUNTIME_DIR"); xr && *xr) {
            return std::string(xr) + "/vkpool";
        }
        if (const char* home = std::getenv("HOME"); home && *home) {
            return std::string(home) + "/.local/state/vkpool";
        }
        return "/tmp/vkpool";
    };

    auto publish_status = [&]() {
        namespace fs = std::filesystem;
        const std::string state_dir = resolve_state_dir();
        const std::string pids_dir = state_dir + "/pids";
        std::error_code ec;
        fs::create_directories(pids_dir, ec);

        uint64_t total_vram = 0;
        uint64_t total_host = 0;
        uint64_t total_disp = 0;
        uint64_t total_xfer = 0;
        std::vector<std::string> pid_objs;

        for (const auto& entry : fs::directory_iterator(pids_dir, ec)) {
            if (!entry.is_regular_file()) continue;
            const std::string fname = entry.path().filename().string();
            if (fname.rfind("pid_", 0) != 0 || fname.size() <= 9 || fname.substr(fname.size() - 5) != ".json") {
                continue;
            }
            const long p = std::strtol(fname.c_str() + 4, nullptr, 10);
            if (p <= 0) continue;
            if (kill(static_cast<pid_t>(p), 0) != 0 && errno == ESRCH) {
                fs::remove(entry.path(), ec);
                continue;
            }
            std::ifstream pf(entry.path());
            if (!pf.is_open()) continue;
            std::string body((std::istreambuf_iterator<char>(pf)), std::istreambuf_iterator<char>());
            while (!body.empty() && (body.back() == '\n' || body.back() == '\r' || body.back() == ' ')) {
                body.pop_back();
            }
            if (body.empty()) continue;
            pid_objs.push_back(body);
            auto u64 = [&](const char* k) -> uint64_t {
                std::string s = read_json_scalar(body, k);
                return s.empty() ? 0ULL : static_cast<uint64_t>(std::strtoull(s.c_str(), nullptr, 10));
            };
            total_vram += u64("vram_used");
            total_host += u64("host_overflow_used");
            total_disp += u64("dispatches");
            total_xfer += u64("cross_gpu_transfers");
        }

        std::vector<int> temps;
        for (int card = 0; card < 8; ++card) {
            fs::path hw("/sys/class/drm/card" + std::to_string(card) + "/device/hwmon");
            if (!fs::exists(hw, ec)) continue;
            int t_c = -1;
            for (const auto& hent : fs::directory_iterator(hw, ec)) {
                fs::path tp = hent.path() / "temp1_input";
                std::ifstream tf(tp);
                long milli = 0;
                if (tf.is_open() && (tf >> milli) && milli > 0) {
                    t_c = static_cast<int>(milli / 1000L);
                    break;
                }
            }
            if (t_c >= 0) temps.push_back(t_c);
        }

        const std::string tmp_path = state_dir + "/status.json.tmp";
        const std::string out_path = state_dir + "/status.json";
        std::ofstream sf(tmp_path, std::ios::trunc);
        if (!sf.is_open()) return;
        sf << "{\n"
           << "  \"ts\": " << static_cast<long long>(std::time(nullptr)) << ",\n"
           << "  \"active_count\": " << pid_objs.size() << ",\n"
           << "  \"total_vram_used\": " << total_vram << ",\n"
           << "  \"total_host_overflow_used\": " << total_host << ",\n"
           << "  \"total_dispatches\": " << total_disp << ",\n"
           << "  \"cross_gpu_transfers\": " << total_xfer << ",\n"
           << "  \"gpu_temps_c\": [";
        for (size_t i = 0; i < temps.size(); ++i) {
            if (i > 0) sf << ", ";
            sf << temps[i];
        }
        sf << "],\n"
           << "  \"active_pids\": [";
        for (size_t i = 0; i < pid_objs.size(); ++i) {
            if (i > 0) sf << ", ";
            sf << pid_objs[i];
        }
        sf << "]\n}\n";
        sf.close();
        fs::rename(tmp_path, out_path, ec);
    };

    apply_cfg();
    publish_status();
    int tick = 0;
    while (!g_serve_stop) {
        if (g_serve_reload) {
            g_serve_reload = 0;
            apply_cfg();
        }
        if (++tick >= 7) {
            tick = 0;
            publish_status();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
    }

    if (server) {
        server->stop();
        server.reset();
    }
    if (ctx) {
        vkpool_destroy(ctx);
        ctx = nullptr;
    }
    append_daemon_log(log_path, "Daemon stopped cleanly");
    return 0;
}

int cmd_bench_toks(uint32_t layers) {
    vkpool::DeviceManager dm;
    const uint32_t sim = std::getenv("VKPOOL_SIMULATE_MULTI_GPU")
        ? static_cast<uint32_t>(std::strtoul(std::getenv("VKPOOL_SIMULATE_MULTI_GPU"), nullptr, 10))
        : 0u;
    if (dm.initialize(VK_NULL_HANDLE, sim, true) != VK_SUCCESS || dm.device_count() < 2) {
        std::cout << "Need >= 2 GPUs (or set VKPOOL_SIMULATE_MULTI_GPU=2) for bench-toks.\n";
        return 0;
    }

    vkpool::TransferEngine xfer;
    if (xfer.initialize(&dm, 1024 * 1024, 4, true) != VK_SUCCESS) {
        std::cerr << "TransferEngine init failed\n";
        return 1;
    }
    vkpool::TensorParallelEngine tp(&dm, &xfer);

    // Typical 4096-dim hidden state (16 KiB fp32) per layer
    constexpr size_t HIDDEN_FLOATS = 4096;
    constexpr size_t HIDDEN_BYTES = HIDDEN_FLOATS * sizeof(float);
    vkpool::ShardedTensor hidden{};
    if (tp.alloc_sharded(HIDDEN_BYTES, &hidden) != VKPOOL_OK) {
        std::cerr << "alloc_sharded failed\n";
        return 1;
    }
    std::vector<float> init_vec(HIDDEN_FLOATS, 1.0f);
    tp.broadcast_to_shards(hidden, init_vec.data(), HIDDEN_BYTES);

    // Warmup
    tp.all_reduce_f32(hidden, HIDDEN_FLOATS, vkpool::AllReduceOp::Sum);

    // Measure 5 simulated tokens x `layers` All-Reduces
    constexpr int TOKENS = 5;
    const auto t0 = std::chrono::steady_clock::now();
    for (int tok = 0; tok < TOKENS; ++tok) {
        for (uint32_t l = 0; l < layers; ++l) {
            tp.all_reduce_f32(hidden, HIDDEN_FLOATS, vkpool::AllReduceOp::Sum);
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double ms_per_tok = ms / TOKENS;

    std::cout << "vkpool Token-Generation All-Reduce Benchmark (" << dm.device_count() << " GPUs, "
              << layers << " layers, 16 KiB hidden state)\n"
              << "  All-Reduce Sync: " << ms_per_tok << " ms/token ("
              << (1000.0 / ms_per_tok) << " max sync-ceiling tok/s)\n"
              << "  Per-Layer Sync:  " << (ms_per_tok / layers) * 1000.0 << " us\n";

    tp.free_sharded(&hidden);
    xfer.shutdown();
    dm.shutdown();
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 0;
    }
    std::string sub = argv[1];
    if (sub == "info") return cmd_info();
    if (sub == "bench") {
        size_t mb = (argc >= 3) ? static_cast<size_t>(std::strtoull(argv[2], nullptr, 10)) : 64;
        if (mb == 0) mb = 64;
        return cmd_bench(mb);
    }
    if (sub == "bench-toks") {
        uint32_t layers = (argc >= 3) ? static_cast<uint32_t>(std::strtoul(argv[2], nullptr, 10)) : 32;
        if (layers == 0) layers = 32;
        return cmd_bench_toks(layers);
    }
    if (sub == "serve") {
        uint16_t port = (argc >= 3) ? static_cast<uint16_t>(std::strtoul(argv[2], nullptr, 10)) : 4577;
        if (port == 0) port = 4577;
        return cmd_serve(port);
    }
    if (sub == "daemon") return cmd_daemon();
    if (sub == "run") return cmd_run(argc, argv);

    print_usage();
    return 1;
}
