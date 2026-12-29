#include <iostream>
#include <random>

#include "simulator.h"

using namespace kvsim;

static int checks = 0, failures = 0;
#define CHECK(cond) \
    do { \
        ++checks; \
        if (!(cond)) { ++failures; std::cerr << __FILE__ << ':' << __LINE__ << ": " #cond "\n"; } \
    } while (0)
#define NEAR(a, b) CHECK(std::abs((a) - (b)) < 1e-9)

static CacheConfig caps(int64_t g, int64_t d, int64_t s, const std::string& policy = "lru") {
    CacheConfig c;
    c.capacity = {g, d, s};
    c.policy = policy;
    return c;
}
static void use(TieredCache& c, const std::vector<BlockId>& ids, int64_t next = 0) {
    c.commit(ids, std::vector<int64_t>(ids.size(), next), 0);
}

static void policies_pick_the_right_victim() {
    auto victim = [](const std::string& name) {
        auto p = make_policy(name);
        // Block 1: used 3 times. Block 2: oldest use. Block 3: needed furthest away.
        p->insert(1, {1, 5});
        p->insert(2, {2, 6});
        p->insert(3, {1, 9});
        p->touch(1, {3, 5});
        return p->victim();
    };
    CHECK(victim("fifo") == 1);
    CHECK(victim("lru") == 2);
    CHECK(victim("lfu") == 3);
    CHECK(victim("oracle") == 3);
    bool threw = false;
    try { make_policy("magic"); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
}

static void blocks_move_between_tiers() {
    TieredCache c(caps(1, 1, 1));
    use(c, {1}); use(c, {2}); use(c, {3});
    CHECK(c.find(3) == GPU); CHECK(c.find(2) == DRAM); CHECK(c.find(1) == SSD);
    use(c, {1});  // promoted from SSD, the others move down
    CHECK(c.find(1) == GPU); CHECK(c.find(3) == DRAM); CHECK(c.find(2) == SSD);
    use(c, {4});  // block 2 falls off the end
    CHECK(c.find(2) == NONE);
    CHECK(c.total_blocks() == 3);
}

static void a_missing_tier_is_skipped() {
    TieredCache c(caps(1, 0, 1));
    use(c, {1}); use(c, {2});
    CHECK(c.find(1) == SSD);
    TieredCache none(caps(0, 0, 0));
    use(none, {1});
    CHECK(none.total_blocks() == 0);
}

static void prefix_stops_at_the_first_miss() {
    TieredCache c(caps(8, 0, 0));
    use(c, {1, 2, 4});
    CHECK(c.match_prefix({1, 2, 3, 4}).size() == 2);
    CHECK(c.match_prefix({9, 1, 2}).empty());
}

static void the_end_of_a_prompt_is_evicted_first() {
    TieredCache c(caps(4, 0, 0));
    use(c, {1, 2, 3, 4});
    use(c, {5});
    CHECK(c.find(4) == NONE); CHECK(c.find(1) == GPU);
    use(c, {1, 2, 6, 7});  // prefix already cached: it must survive its own request
    CHECK(c.match_prefix({1, 2, 6, 7}).size() == 4);
    TieredCache small(caps(2, 0, 0));
    use(small, {1, 2, 3, 4});  // longer than the cache: keep the beginning
    CHECK(small.match_prefix({1, 2, 3, 4}).size() == 2);
}

static void ssd_write_filter_and_backlog() {
    auto cfg = caps(1, 0, 10);
    cfg.ssd_min_uses = 2;
    TieredCache c(cfg);
    use(c, {1}); use(c, {2});
    CHECK(c.find(1) == NONE); CHECK(c.stats().ssd_filtered == 1);
    use(c, {2}); use(c, {3});
    CHECK(c.find(2) == SSD);

    auto slow = caps(1, 0, 10);
    slow.ssd_write_seconds = 1.0;
    slow.ssd_max_backlog = 1.5;
    TieredCache s(slow);
    for (BlockId b = 1; b <= 6; ++b) use(s, {b});  // all at time 0
    CHECK(s.stats().ssd_writes == 2); CHECK(s.stats().ssd_skipped == 3);
}

static SimConfig easy() {  // 1 block = 100 tokens = 1 GB
    SimConfig s;
    s.cache = caps(10, 10, 10);
    s.block_tokens = 100;
    s.kv_bytes_per_token = 1e7;
    s.prefill_tokens_per_s = 100;  // 1 s per block
    s.dram_gbps = 10; s.dram_latency = 0;
    s.ssd_gbps = 2; s.ssd_latency = 0.25;
    return s;
}

static void ttft_matches_hand_calculation() {
    // Request A: 3 blocks computed, 3 s. Request B arrives at 1 s: waits 2 s,
    // two blocks are on the GPU, one is computed, 1 s.
    const auto r = Simulator(easy()).run({{0, 300, {1, 2, 3}}, {1, 300, {1, 2, 4}}});
    NEAR(r.ttft[0], 3.0);
    NEAR(r.ttft[1], 3.0);
    NEAR(r.queue_s, 2.0);
    CHECK(r.loaded[GPU] == 2);
    // A fully cached prompt still computes its last block.
    const auto same = Simulator(easy()).run({{0, 200, {1, 2}}, {9, 200, {1, 2}}});
    NEAR(same.ttft[1], 1.0);
}

static void loading_from_lower_tiers_costs_time() {
    auto s = easy();
    NEAR(Simulator(s).load_time(2, 0), 0.2);
    NEAR(Simulator(s).load_time(0, 2), 1.25);
    NEAR(Simulator(s).load_time(0, 0), 0.0);
    s.cache.capacity = {2, 10, 0};
    const auto r = Simulator(s).run({{0, 200, {1, 2}}, {5, 200, {3, 4}}, {10, 200, {1, 2}}});
    CHECK(r.loaded[DRAM] == 1);
    NEAR(r.ttft[2], 1.1);
}

static void auto_mode_never_loads_when_computing_is_faster() {
    auto s = easy();
    s.ssd_gbps = 0.5;  // 2 s to load a block, 1 s to compute it
    const std::vector<Tier> hit{GPU, DRAM, SSD, SSD};
    CHECK(Simulator(s).choose_prefix(hit, 500) == 4);
    s.recompute_if_faster = true;
    CHECK(Simulator(s).choose_prefix(hit, 500) == 2);
    s.ssd_gbps = 10;
    CHECK(Simulator(s).choose_prefix(hit, 500) == 4);
}

static void random_runs_keep_the_invariants() {
    std::mt19937 rng(7);
    for (const char* policy : {"lru", "fifo", "lfu", "oracle"})
        for (int round = 0; round < 25; ++round) {
            const int64_t g = 1 + rng() % 12, d = rng() % 12, s = rng() % 20;
            TieredCache c(caps(g, d, s, policy));
            for (int step = 0; step < 60; ++step) {
                std::vector<BlockId> ids;
                const BlockId base = 100 * (rng() % 6);
                for (int64_t i = 0, n = 1 + rng() % 10; i < n; ++i) ids.push_back(base + i);
                use(c, ids, rng() % 1000);
                CHECK(static_cast<int64_t>(c.size(GPU)) <= g);
                CHECK(static_cast<int64_t>(c.size(DRAM)) <= d);
                CHECK(static_cast<int64_t>(c.size(SSD)) <= s);
                // every block is in exactly one tier
                CHECK(c.size(GPU) + c.size(DRAM) + c.size(SSD) == c.total_blocks());
            }
        }
}

static void bad_traces_are_rejected() {
    for (const char* text : {"x 1 2\n", "0 10\n", "0 0 1\n", "5 10 1\n4 10 1\n", "0 10 1 z\n"}) {
        std::istringstream in(text);
        bool threw = false;
        try { read_trace(in); } catch (const std::runtime_error&) { threw = true; }
        CHECK(threw);
    }
    std::istringstream ok("0 10 1 2\n\n1.5 20 3\n");
    CHECK(read_trace(ok).size() == 2);
}

static void percentile_is_nearest_rank() {
    NEAR(percentile({4, 1, 3, 2}, 0.5), 2);
    NEAR(percentile({4, 1, 3, 2}, 0.99), 4);
    NEAR(percentile({}, 0.5), 0);
}

int main() {
    policies_pick_the_right_victim();
    blocks_move_between_tiers();
    a_missing_tier_is_skipped();
    prefix_stops_at_the_first_miss();
    the_end_of_a_prompt_is_evicted_first();
    ssd_write_filter_and_backlog();
    ttft_matches_hand_calculation();
    loading_from_lower_tiers_costs_time();
    auto_mode_never_loads_when_computing_is_faster();
    random_runs_keep_the_invariants();
    bad_traces_are_rejected();
    percentile_is_nearest_rank();
    std::cout << checks << " checks, " << failures << " failures\n";
    return failures != 0;
}
