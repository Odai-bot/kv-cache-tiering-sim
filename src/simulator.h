// Replays a request trace on one prefill server and measures time to first token (TTFT).
#pragma once
#include <cmath>
#include <istream>
#include <limits>
#include <sstream>

#include "tiered_cache.h"

namespace kvsim {

struct Request {
    double arrival = 0;  // seconds
    int64_t tokens = 0;
    std::vector<BlockId> blocks;
};

struct SimConfig {
    CacheConfig cache;
    int64_t block_tokens = 512;
    double kv_bytes_per_token = 128 * 1024;
    double prefill_tokens_per_s = 52000;
    double dram_gbps = 50, dram_latency = 10e-6;  // DRAM -> GPU, GB/s and seconds
    double ssd_gbps = 7, ssd_latency = 100e-6;    // SSD -> GPU
    double time_scale = 1;                        // stretch arrival times
    bool recompute_if_faster = false;             // "auto" loading, see choose_prefix()
};

struct Result {
    int64_t requests = 0, blocks = 0;
    std::array<int64_t, 3> loaded{};   // blocks served from each tier
    int64_t recomputed_hits = 0;       // cached, but computing them again was faster
    double queue_s = 0, load_s = 0, compute_s = 0, makespan_s = 0;
    std::vector<double> ttft;
    CacheStats cache;
};

// Input line: arrival_seconds input_tokens block_id block_id ...
inline std::vector<Request> read_trace(std::istream& in) {
    std::vector<Request> out;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::istringstream ss(line);
        Request r;
        if (!(ss >> r.arrival >> r.tokens)) throw std::runtime_error("bad trace line: " + line);
        for (BlockId b; ss >> b;) r.blocks.push_back(b);
        if (!ss.eof() || r.blocks.empty() || r.tokens <= 0 ||
            (!out.empty() && r.arrival < out.back().arrival))
            throw std::runtime_error("bad trace line: " + line);
        out.push_back(std::move(r));
    }
    return out;
}

class Simulator {
public:
    explicit Simulator(const SimConfig& cfg) : cfg_(cfg) {}

    double block_bytes() const { return cfg_.kv_bytes_per_token * cfg_.block_tokens; }

    // Seconds to bring the given number of blocks from DRAM and SSD to the GPU.
    double load_time(int64_t dram_blocks, int64_t ssd_blocks) const {
        double t = 0;
        if (dram_blocks) t += cfg_.dram_latency + dram_blocks * block_bytes() / (cfg_.dram_gbps * 1e9);
        if (ssd_blocks) t += cfg_.ssd_latency + ssd_blocks * block_bytes() / (cfg_.ssd_gbps * 1e9);
        return t;
    }

    double compute_time(int64_t tokens) const { return tokens / cfg_.prefill_tokens_per_s; }

    // How many of the cached prefix blocks to load. Always: all of them.
    // Auto: try every cut point and keep the cheapest "load the start + compute the rest".
    size_t choose_prefix(const std::vector<Tier>& hit, int64_t tokens) const {
        if (!cfg_.recompute_if_faster) return hit.size();
        int64_t dram = 0, ssd = 0;
        size_t best = 0;
        double best_t = compute_time(tokens);
        for (size_t k = 1; k <= hit.size(); ++k) {
            dram += hit[k - 1] == DRAM;
            ssd += hit[k - 1] == SSD;
            const double t = load_time(dram, ssd) +
                             compute_time(tokens - static_cast<int64_t>(k) * cfg_.block_tokens);
            if (t <= best_t) {
                best_t = t;
                best = k;
            }
        }
        return best;
    }

    Result run(const std::vector<Request>& trace) const {
        TieredCache cache(cfg_.cache);
        const auto next = next_uses(trace);
        Result res;
        double server_free = 0;
        for (size_t r = 0; r < trace.size(); ++r) {
            const Request& q = trace[r];
            const double arrival = q.arrival * cfg_.time_scale;
            const double start = std::max(arrival, server_free);

            auto hit = cache.match_prefix(q.blocks);
            // The last block is always computed: its output gives the first new token.
            hit.resize(std::min(hit.size(), q.blocks.size() - 1));
            const size_t k = choose_prefix(hit, q.tokens);
            std::array<int64_t, 3> from{};
            for (size_t i = 0; i < k; ++i) from[hit[i]]++;

            const double load = load_time(from[DRAM], from[SSD]);
            const double compute =
                compute_time(q.tokens - static_cast<int64_t>(k) * cfg_.block_tokens);
            server_free = start + load + compute;
            cache.commit(q.blocks, next[r], server_free);

            res.requests++;
            res.blocks += static_cast<int64_t>(q.blocks.size());
            for (int t = 0; t < 3; ++t) res.loaded[t] += from[t];
            res.recomputed_hits += static_cast<int64_t>(hit.size() - k);
            res.queue_s += start - arrival;
            res.load_s += load;
            res.compute_s += compute;
            res.ttft.push_back(server_free - arrival);
        }
        res.makespan_s = server_free;
        res.cache = cache.stats();
        return res;
    }

private:
    // For each block of each request: which later request uses it next?
    static std::vector<std::vector<int64_t>> next_uses(const std::vector<Request>& trace) {
        std::vector<std::vector<int64_t>> out(trace.size());
        std::unordered_map<BlockId, int64_t> seen;
        for (size_t r = trace.size(); r-- > 0;) {
            for (BlockId b : trace[r].blocks) {
                auto it = seen.find(b);
                out[r].push_back(it == seen.end() ? std::numeric_limits<int64_t>::max() : it->second);
            }
            for (BlockId b : trace[r].blocks) seen[b] = static_cast<int64_t>(r);
        }
        return out;
    }

    SimConfig cfg_;
};

// q in [0, 1], nearest-rank percentile.
inline double percentile(std::vector<double> v, double q) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    const auto rank = static_cast<size_t>(std::ceil(q * static_cast<double>(v.size())));
    return v[rank == 0 ? 0 : rank - 1];
}

}  // namespace kvsim
