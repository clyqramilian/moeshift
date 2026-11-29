#pragma once

// Host RAM tier for expert spans on discrete GPUs (docs/les/hip-expert-slots.md).
//
// A fixed pool of equally sized entries, keyed by (expert file, file offset). Every expert
// read lands in an entry. The VRAM slot policy stays in llama-moe-slot.cpp; this only
// decides which spans remain in host memory.
//
// Replacement mirrors the demand LRFU score of les_protected_cache: every decode access
// adds one vote, and votes lose half their weight every 32 decode steps (advance()).
// The entry with the lowest score is evicted; ties go to the least recently used.
// Prompt processing accesses vote 0: they never raise a score, and a span they insert has
// score 0, so the next miss reuses it before any entry that decode has used.
//
// The score is kept lazily: an entry stores its score at its last access, and
//   log2(score) + last_step / half_life
// orders entries the same way as their current scores at any later step, so the
// eviction order is a sorted set that only changes on access.

#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <mutex>
#include <set>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <vector>

struct les_host_tier_key {
    uint32_t file   = 0;
    uint64_t offset = 0;

    bool operator==(const les_host_tier_key & other) const {
        return file == other.file && offset == other.offset;
    }
};

struct les_host_tier_key_hash {
    size_t operator()(const les_host_tier_key & key) const {
        return std::hash<uint64_t>()(key.offset * 1315423911u + key.file);
    }
};

class les_host_tier {
public:
    static constexpr double kHalfLife = 32.0; // decode steps, as in les_protected_cache

    struct ref {
        uint8_t * data  = nullptr; // entry base
        size_t    lead  = 0;       // bytes before the span (set by publish)
        int32_t   index = -1;
        bool      hit   = false;   // true: span is loaded; false: caller must load and publish
    };

    les_host_tier() = default;
    les_host_tier(const les_host_tier &) = delete;
    les_host_tier & operator=(const les_host_tier &) = delete;

    void init(uint8_t * base, size_t entry_bytes, size_t n_entries) {
        if (!base || entry_bytes == 0 || n_entries == 0) {
            throw std::invalid_argument("les_host_tier requires a nonempty pool");
        }
        std::lock_guard<std::mutex> lock(mutex);
        this->base = base;
        this->entry_bytes = entry_bytes;
        entries.assign(n_entries, entry{});
        order.clear();
        map.clear();
        step = sequence = 0;
        for (size_t i = 0; i < n_entries; ++i) {
            reorder((int32_t) i);
        }
    }

    size_t capacity() const { return entries.size(); }
    size_t entry_size() const { return entry_bytes; }

    // Starts a decode step: existing votes decay by 2^(-1/32).
    void advance() {
        std::lock_guard<std::mutex> lock(mutex);
        step++;
    }

    // Returns a referenced entry and adds `vote` to its score: 1 for a decode access, 0 for
    // prompt processing; prewarm passes its rank score. Waits while another thread loads the
    // same key. `counted = false` keeps the access out of hits() and misses() (prewarm).
    ref acquire(const les_host_tier_key & key, double vote = 1.0, bool counted = true) {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            const auto found = map.find(key);
            if (found == map.end()) {
                break;
            }
            entry & e = entries[(size_t) found->second];
            if (e.state == state_loaded) {
                e.refs++;
                if (vote > 0) {
                    touch(found->second, vote); // a 0 vote leaves the score and the order alone
                }
                n_hits += counted;
                return { slot_data(found->second), e.lead, found->second, true };
            }
            // Loading by another thread: wait for publish or abandon, then look again.
            cv.wait(lock);
        }
        int32_t victim = -1;
        for (const auto & item : order) {
            if (entries[(size_t) std::get<2>(item)].refs == 0) {
                victim = std::get<2>(item);
                break;
            }
        }
        if (victim < 0) {
            throw std::runtime_error("MoE RAM tier has no unreferenced entry; increase LLAMA_MOE_RAM_CACHE_MIB");
        }
        entry & e = entries[(size_t) victim];
        if (e.state != state_free) {
            map.erase(e.key);
            n_evictions++;
        }
        e.key = key;
        e.state = state_loading;
        e.lead = 0;
        e.refs = 1;
        e.score = 0;
        map[key] = victim;
        touch(victim, vote);
        n_misses += counted;
        return { slot_data(victim), 0, victim, false };
    }

    ref acquire(const les_host_tier_key & key, bool counted) = delete; // pass a vote first

    // Marks a loaded entry; `lead` is the span's offset inside the entry.
    void publish(int32_t index, size_t lead) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            entry & e = checked(index);
            if (e.state != state_loading) {
                throw std::logic_error("les_host_tier: publish of an entry that is not loading");
            }
            e.state = state_loaded;
            e.lead = lead;
        }
        cv.notify_all();
    }

    // Drops a failed load and its reference; waiting threads retry as misses.
    void abandon(int32_t index) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            entry & e = checked(index);
            if (e.state != state_loading || e.refs == 0) {
                throw std::logic_error("les_host_tier: abandon of an entry that is not loading");
            }
            map.erase(e.key);
            e.state = state_free;
            e.refs--;
            forget(index);
        }
        cv.notify_all();
    }

    void release(int32_t index) {
        std::lock_guard<std::mutex> lock(mutex);
        entry & e = checked(index);
        if (e.refs == 0) {
            throw std::logic_error("les_host_tier: release without a reference");
        }
        e.refs--;
    }

    // Forgets every unreferenced entry (e.g. after the expert files change).
    void clear() {
        std::lock_guard<std::mutex> lock(mutex);
        for (size_t i = 0; i < entries.size(); ++i) {
            entry & e = entries[i];
            if (e.refs == 0 && e.state != state_free) {
                map.erase(e.key);
                e.state = state_free;
                forget((int32_t) i);
            }
        }
    }

    // Current score of a held key (decayed to the current step), or -1 when it is not held.
    double score(const les_host_tier_key & key) const {
        std::lock_guard<std::mutex> lock(mutex);
        const auto found = map.find(key);
        if (found == map.end()) {
            return -1;
        }
        const entry & e = entries[(size_t) found->second];
        return decayed(e);
    }

    // Entries that are referenced or loading (0 when no caller holds one).
    size_t referenced() const {
        std::lock_guard<std::mutex> lock(mutex);
        size_t n = 0;
        for (const entry & e : entries) n += e.refs > 0 || e.state == state_loading;
        return n;
    }

    uint64_t hits() const      { std::lock_guard<std::mutex> lock(mutex); return n_hits; }
    uint64_t misses() const    { std::lock_guard<std::mutex> lock(mutex); return n_misses; }
    uint64_t evictions() const { std::lock_guard<std::mutex> lock(mutex); return n_evictions; }

private:
    enum entry_state : uint8_t { state_free, state_loading, state_loaded };
    // (priority, access sequence, index): lowest first is the next victim.
    using order_key = std::tuple<double, uint64_t, int32_t>;

    struct entry {
        les_host_tier_key key;
        entry_state state = state_free;
        uint32_t refs = 0;
        size_t lead = 0;
        double score = 0;      // votes at `last`
        uint64_t last = 0;     // step of the last access
        order_key position{};  // current element of `order`
    };

    uint8_t * slot_data(int32_t index) const { return base + (size_t) index * entry_bytes; }

    entry & checked(int32_t index) {
        if (index < 0 || (size_t) index >= entries.size()) {
            throw std::out_of_range("les_host_tier: invalid entry");
        }
        return entries[(size_t) index];
    }

    double decayed(const entry & e) const {
        return e.score * std::exp2(-double(step - e.last) / kHalfLife);
    }

    // Re-sorts an entry after its score or recency changed.
    void reorder(int32_t index) {
        entry & e = entries[(size_t) index];
        order.erase(e.position);
        const double priority = e.state == state_free ? -std::numeric_limits<double>::infinity()
            : e.score > 0 ? std::log2(e.score) + double(e.last) / kHalfLife : std::numeric_limits<double>::lowest();
        e.position = { priority, ++sequence, index };
        order.insert(e.position);
    }

    void touch(int32_t index, double vote) {
        entry & e = entries[(size_t) index];
        e.score = decayed(e) + vote;
        e.last = step;
        reorder(index);
    }

    // A free entry is reused first.
    void forget(int32_t index) {
        entry & e = entries[(size_t) index];
        e.score = 0;
        reorder(index);
    }

    mutable std::mutex mutex;
    std::condition_variable cv;
    uint8_t * base = nullptr;
    size_t entry_bytes = 0;
    std::vector<entry> entries;
    std::set<order_key> order;
    std::unordered_map<les_host_tier_key, int32_t, les_host_tier_key_hash> map;
    uint64_t step = 0;
    uint64_t sequence = 0;
    uint64_t n_hits = 0;
    uint64_t n_misses = 0;
    uint64_t n_evictions = 0;
};
