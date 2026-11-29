#pragma once

// Host RAM tier for expert spans on discrete GPUs (docs/les/hip-expert-slots.md).
//
// A fixed pool of equally sized entries, keyed by (expert file, file offset), with
// plain LRU replacement. Every expert upload passes through an entry, so the pool is
// both the staging area and the RAM middle tier. The VRAM slot policy stays in
// llama-moe-slot.cpp; this only decides which spans remain in host memory.

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <mutex>
#include <stdexcept>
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
        lru.clear();
        map.clear();
        for (size_t i = 0; i < n_entries; ++i) {
            entries[i].pos = lru.insert(lru.end(), (int32_t) i);
        }
    }

    size_t capacity() const { return entries.size(); }
    size_t entry_size() const { return entry_bytes; }

    // Returns a referenced entry. Waits while another thread loads the same key.
    // `counted = false` keeps the access out of hits() and misses() (prewarm).
    ref acquire(const les_host_tier_key & key, bool counted = true) {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            const auto found = map.find(key);
            if (found == map.end()) {
                break;
            }
            entry & e = entries[(size_t) found->second];
            if (e.state == state_loaded) {
                e.refs++;
                touch(found->second);
                n_hits += counted;
                return { slot_data(found->second), e.lead, found->second, true };
            }
            // Loading by another thread: wait for publish or abandon, then look again.
            cv.wait(lock);
        }
        int32_t victim = -1;
        for (int32_t index : lru) {
            if (entries[(size_t) index].refs == 0) {
                victim = index;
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
        map[key] = victim;
        touch(victim);
        n_misses += counted;
        return { slot_data(victim), 0, victim, false };
    }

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
            lru.splice(lru.begin(), lru, e.pos);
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
            }
        }
    }

    uint64_t hits() const      { std::lock_guard<std::mutex> lock(mutex); return n_hits; }
    uint64_t misses() const    { std::lock_guard<std::mutex> lock(mutex); return n_misses; }
    uint64_t evictions() const { std::lock_guard<std::mutex> lock(mutex); return n_evictions; }

private:
    enum entry_state : uint8_t { state_free, state_loading, state_loaded };

    struct entry {
        les_host_tier_key key;
        entry_state state = state_free;
        uint32_t refs = 0;
        size_t lead = 0;
        std::list<int32_t>::iterator pos;
    };

    uint8_t * slot_data(int32_t index) const { return base + (size_t) index * entry_bytes; }

    entry & checked(int32_t index) {
        if (index < 0 || (size_t) index >= entries.size()) {
            throw std::out_of_range("les_host_tier: invalid entry");
        }
        return entries[(size_t) index];
    }

    // Most recently used at the back; eviction scans from the front.
    void touch(int32_t index) {
        lru.splice(lru.end(), lru, entries[(size_t) index].pos);
    }

    mutable std::mutex mutex;
    std::condition_variable cv;
    uint8_t * base = nullptr;
    size_t entry_bytes = 0;
    std::vector<entry> entries;
    std::list<int32_t> lru;
    std::unordered_map<les_host_tier_key, int32_t, les_host_tier_key_hash> map;
    uint64_t n_hits = 0;
    uint64_t n_misses = 0;
    uint64_t n_evictions = 0;
};
