// kvsim: reads a trace on stdin or --trace FILE, prints one JSON object.
#include <cstdio>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <numeric>

#include "simulator.h"

using namespace kvsim;

int main(int argc, char** argv) try {
    SimConfig c;
    double gpu_gb = 40, dram_gb = 256, ssd_gb = 2000, ssd_write_gbps = 5;
    std::string trace_file;

    auto num = [](double& d) { return [&d](const std::string& v) { d = std::stod(v); }; };
    const std::map<std::string, std::function<void(const std::string&)>> flags{
        {"--trace", [&](const std::string& v) { trace_file = v; }},
        {"--policy", [&](const std::string& v) { c.cache.policy = v; }},
        {"--gpu-gb", num(gpu_gb)},
        {"--dram-gb", num(dram_gb)},
        {"--ssd-gb", num(ssd_gb)},
        {"--dram-gbps", num(c.dram_gbps)},
        {"--ssd-gbps", num(c.ssd_gbps)},
        {"--ssd-write-gbps", num(ssd_write_gbps)},
        {"--ssd-latency-us", [&](const std::string& v) { c.ssd_latency = std::stod(v) * 1e-6; }},
        {"--ssd-min-uses", [&](const std::string& v) { c.cache.ssd_min_uses = std::stoll(v); }},
        {"--kv-kib-per-token", [&](const std::string& v) { c.kv_bytes_per_token = std::stod(v) * 1024; }},
        {"--block-tokens", [&](const std::string& v) { c.block_tokens = std::stoll(v); }},
        {"--prefill", num(c.prefill_tokens_per_s)},
        {"--time-scale", num(c.time_scale)},
        {"--load", [&](const std::string& v) {
             if (v != "always" && v != "auto") throw std::invalid_argument("--load always|auto");
             c.recompute_if_faster = v == "auto";
         }},
    };
    for (int i = 1; i < argc; i += 2) {
        auto f = flags.find(argv[i]);
        if (f == flags.end() || i + 1 >= argc) {
            std::cerr << "usage: kvsim [--flag value ...] < trace\nflags:";
            for (auto& [name, _] : flags) std::cerr << ' ' << name;
            std::cerr << '\n';
            return 2;
        }
        f->second(argv[i + 1]);
    }

    const double block = c.kv_bytes_per_token * static_cast<double>(c.block_tokens);
    if (block <= 0 || c.prefill_tokens_per_s <= 0 || c.dram_gbps <= 0 || c.ssd_gbps <= 0 ||
        ssd_write_gbps <= 0 || gpu_gb < 0 || dram_gb < 0 || ssd_gb < 0)
        throw std::invalid_argument("sizes and speeds must be positive");
    c.cache.capacity = {static_cast<int64_t>(gpu_gb * 1e9 / block),
                        static_cast<int64_t>(dram_gb * 1e9 / block),
                        static_cast<int64_t>(ssd_gb * 1e9 / block)};
    c.cache.ssd_write_seconds = block / (ssd_write_gbps * 1e9);

    std::vector<Request> trace;
    if (trace_file.empty()) {
        trace = read_trace(std::cin);
    } else {
        std::ifstream in(trace_file);
        if (!in) throw std::runtime_error("cannot open " + trace_file);
        trace = read_trace(in);
    }
    if (trace.empty()) throw std::runtime_error("empty trace");

    const Result r = Simulator(c).run(trace);
    const auto n = static_cast<double>(r.requests);
    const auto blocks = static_cast<double>(r.blocks);
    printf("{\"requests\": %lld, \"blocks\": %lld, "
           "\"hit_gpu\": %.6f, \"hit_dram\": %.6f, \"hit_ssd\": %.6f, \"recomputed_hits\": %.6f, "
           "\"ttft_mean\": %.6f, \"ttft_p50\": %.6f, \"ttft_p99\": %.6f, "
           "\"queue_mean\": %.6f, \"load_mean\": %.6f, \"compute_mean\": %.6f, "
           "\"utilization\": %.6f, \"dram_written_gb\": %.3f, \"ssd_written_gb\": %.3f, "
           "\"ssd_read_gb\": %.3f, \"ssd_filtered\": %lld, \"ssd_skipped\": %lld}\n",
           static_cast<long long>(r.requests), static_cast<long long>(r.blocks),
           r.loaded[GPU] / blocks, r.loaded[DRAM] / blocks, r.loaded[SSD] / blocks,
           r.recomputed_hits / blocks,
           std::accumulate(r.ttft.begin(), r.ttft.end(), 0.0) / n,
           percentile(r.ttft, 0.5), percentile(r.ttft, 0.99),
           r.queue_s / n, r.load_s / n, r.compute_s / n,
           (r.load_s + r.compute_s) / r.makespan_s,
           r.cache.dram_writes * block / 1e9, r.cache.ssd_writes * block / 1e9,
           r.loaded[SSD] * block / 1e9,
           static_cast<long long>(r.cache.ssd_filtered), static_cast<long long>(r.cache.ssd_skipped));
    return 0;
} catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
}
