// Eviction policies: which block leaves a full tier first?
#pragma once
#include <cstdint>
#include <list>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>

namespace kvsim {

using BlockId = int64_t;

// What a policy may look at when it ranks a block.
struct BlockInfo {
    int64_t uses = 0;      // how many requests used this block so far
    int64_t next_use = 0;  // index of the next request that needs it (oracle only)
};

class Policy {
public:
    virtual ~Policy() = default;
    virtual void insert(BlockId id, const BlockInfo& info) = 0;
    virtual void touch(BlockId id, const BlockInfo& info) = 0;  // block used again
    virtual void remove(BlockId id) = 0;
    virtual BlockId victim() const = 0;  // next block to evict; tier must not be empty
    virtual size_t size() const = 0;
};

// Doubly linked list + hash map: every operation is O(1).
// Front of the list = most recent, back = victim. FIFO is the same list without touch().
class ListPolicy : public Policy {
public:
    explicit ListPolicy(bool move_on_touch) : move_on_touch_(move_on_touch) {}
    void insert(BlockId id, const BlockInfo&) override {
        order_.push_front(id);
        where_[id] = order_.begin();
    }
    void touch(BlockId id, const BlockInfo&) override {
        if (move_on_touch_) order_.splice(order_.begin(), order_, where_.at(id));
    }
    void remove(BlockId id) override {
        auto it = where_.find(id);
        order_.erase(it->second);
        where_.erase(it);
    }
    BlockId victim() const override { return order_.back(); }
    size_t size() const override { return where_.size(); }

private:
    bool move_on_touch_;
    std::list<BlockId> order_;
    std::unordered_map<BlockId, std::list<BlockId>::iterator> where_;
};

// Balanced tree ordered by a score: O(log n). The lowest score is the victim.
//   LFU:    score = number of uses, older block first on a tie
//   Oracle: score = -next_use, so the block needed furthest in the future goes first.
//           It reads the future of the trace, so it is a reference line, not a real policy.
class RankedPolicy : public Policy {
public:
    explicit RankedPolicy(bool oracle) : oracle_(oracle) {}
    void insert(BlockId id, const BlockInfo& info) override {
        Key key{oracle_ ? -info.next_use : info.uses, ++clock_, id};
        rank_.insert(key);
        key_of_[id] = key;
    }
    void touch(BlockId id, const BlockInfo& info) override {
        remove(id);
        insert(id, info);
    }
    void remove(BlockId id) override {
        auto it = key_of_.find(id);
        rank_.erase(it->second);
        key_of_.erase(it);
    }
    BlockId victim() const override { return std::get<2>(*rank_.begin()); }
    size_t size() const override { return rank_.size(); }

private:
    using Key = std::tuple<int64_t, int64_t, BlockId>;  // score, age, id
    bool oracle_;
    int64_t clock_ = 0;
    std::set<Key> rank_;
    std::unordered_map<BlockId, Key> key_of_;
};

inline std::unique_ptr<Policy> make_policy(const std::string& name) {
    if (name == "lru") return std::make_unique<ListPolicy>(true);
    if (name == "fifo") return std::make_unique<ListPolicy>(false);
    if (name == "lfu") return std::make_unique<RankedPolicy>(false);
    if (name == "oracle") return std::make_unique<RankedPolicy>(true);
    throw std::invalid_argument("unknown policy: " + name);
}

}  // namespace kvsim
