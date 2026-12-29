// Three-level KV cache: GPU memory -> host DRAM -> SSD.
// A block lives in exactly one tier. A hit in a lower tier promotes the block to the GPU;
// a full tier demotes its victim one level down, and the SSD drops its victim.
#pragma once
#include <algorithm>
#include <array>
#include <vector>

#include "policy.h"

namespace kvsim {

enum Tier { GPU = 0, DRAM = 1, SSD = 2, NONE = 3 };

struct CacheConfig {
    std::array<int64_t, 3> capacity{};  // in blocks, 0 disables the tier
    std::string policy = "lru";
    int64_t ssd_min_uses = 1;           // write to SSD only blocks used at least this often
    double ssd_write_seconds = 0;       // time to write one block, 0 = instant
    double ssd_max_backlog = 1.0;       // seconds of queued writes before new ones are skipped
};

struct CacheStats {
    int64_t dram_writes = 0;
    int64_t ssd_writes = 0;
    int64_t ssd_filtered = 0;  // not written: used too few times
    int64_t ssd_skipped = 0;   // not written: SSD write queue was full
};

class TieredCache {
public:
    explicit TieredCache(const CacheConfig& cfg) : cfg_(cfg) {
        for (auto& p : policy_) p = make_policy(cfg.policy);
    }

    Tier find(BlockId id) const {
        auto it = blocks_.find(id);
        return it == blocks_.end() ? NONE : it->second.tier;
    }

    // Tiers of the cached prefix. Block i depends on all blocks before it, so the
    // first miss ends the usable part even if later blocks are still cached.
    std::vector<Tier> match_prefix(const std::vector<BlockId>& ids) const {
        std::vector<Tier> hit;
        for (BlockId id : ids) {
            Tier t = find(id);
            if (t == NONE) break;
            hit.push_back(t);
        }
        return hit;
    }

    // Record that a request used these blocks, and bring them all to the GPU.
    void commit(const std::vector<BlockId>& ids, const std::vector<int64_t>& next_use, double now) {
        // A prompt larger than the GPU cache keeps only its beginning.
        const auto n = static_cast<int64_t>(std::min<size_t>(ids.size(), cfg_.capacity[GPU]));

        // Protect what is already on the GPU before anything new pushes it out.
        for (int64_t i = n - 1; i >= 0; --i) {
            auto it = blocks_.find(ids[i]);
            if (it == blocks_.end()) continue;
            it->second.info.uses++;
            it->second.info.next_use = next_use[i];
            if (it->second.tier == GPU) policy_[GPU]->touch(ids[i], it->second.info);
        }
        for (int64_t i = n - 1; i >= 0; --i) {
            auto it = blocks_.find(ids[i]);
            if (it != blocks_.end() && it->second.tier == GPU) continue;
            BlockInfo info{1, next_use[i]};
            if (it != blocks_.end()) {
                info = it->second.info;
                policy_[it->second.tier]->remove(ids[i]);
                blocks_.erase(it);
            }
            place(ids[i], info, GPU, now);
        }
        // Last to first, so that the start of the prompt is the most recent block.
        // The start is shared by more requests, and without it the rest is useless.
        for (int64_t i = n - 1; i >= 0; --i) {
            auto it = blocks_.find(ids[i]);
            if (it != blocks_.end() && it->second.tier == GPU)
                policy_[GPU]->touch(ids[i], it->second.info);
        }
    }

    size_t size(Tier t) const { return policy_[t]->size(); }
    size_t total_blocks() const { return blocks_.size(); }
    const CacheStats& stats() const { return stats_; }

private:
    struct Entry {
        Tier tier;
        BlockInfo info;
    };

    // Put a block that is in no tier into tier t, pushing victims down.
    void place(BlockId id, const BlockInfo& info, int t, double now) {
        if (t > SSD) return;  // fell off the last tier
        if (cfg_.capacity[t] == 0) return place(id, info, t + 1, now);
        if (t == SSD && !admit_to_ssd(info, now)) return;
        if (t == DRAM) stats_.dram_writes++;

        while (static_cast<int64_t>(policy_[t]->size()) >= cfg_.capacity[t]) {
            BlockId out = policy_[t]->victim();
            BlockInfo out_info = blocks_.at(out).info;
            policy_[t]->remove(out);
            blocks_.erase(out);
            place(out, out_info, t + 1, now);
        }
        policy_[t]->insert(id, info);
        blocks_[id] = Entry{static_cast<Tier>(t), info};
    }

    bool admit_to_ssd(const BlockInfo& info, double now) {
        if (info.uses < cfg_.ssd_min_uses) {
            stats_.ssd_filtered++;
            return false;
        }
        const double start = std::max(now, ssd_busy_until_);
        if (start - now > cfg_.ssd_max_backlog) {
            stats_.ssd_skipped++;
            return false;
        }
        ssd_busy_until_ = start + cfg_.ssd_write_seconds;
        stats_.ssd_writes++;
        return true;
    }

    CacheConfig cfg_;
    std::array<std::unique_ptr<Policy>, 3> policy_;
    std::unordered_map<BlockId, Entry> blocks_;
    double ssd_busy_until_ = 0;
    CacheStats stats_;
};

}  // namespace kvsim
