#pragma once
// GPU-visible expert-to-slot table of one decode window (docs/les/gpu-slot-lookup.md).
//
// The GPU reads `table` once per decode step, right after the router, and computes the experts it
// finds there in the RESIDENT phase without waiting for the CPU. The CPU changes the table only in
// the slot op of the same layer, i.e. after the GPU read it, and the change becomes visible to the
// next step through the readiness signal the MISSING phase waits for. Two rules keep every visible
// entry valid while the GPU may read it:
//   1. Only the slot op of the layer publishes or unpublishes entries (sync/retire).
//   2. The prefetch worker never evicts a pinned expert: a published one or one requested in the
//      current step. `retire` unpublishes a few old entries so that the worker still has slots.
#include "llama-moe-protected-cache.h"

#include <cstdint>
#include <stdexcept>
#include <vector>

struct les_gpu_lookup {
    int32_t * table = nullptr;       // GPU-visible, one entry per expert, -1 = not visible
    std::vector<int32_t> published;  // CPU mirror of table
    std::vector<uint8_t> pins;       // experts the prefetch worker must not evict
    uint64_t retired = 0;

    bool enabled() const { return table != nullptr; }

    void attach(int32_t * gpu_table, int n_expert) {
        table = gpu_table;
        published.assign(n_expert, -1);
        pins.assign(n_expert, 0);
        clear();
    }

    // Only while no GPU work may read the table, or from the slot op of an earlier layer of the
    // same graph: later layers read it after that layer's readiness signal.
    void clear() {
        if (!enabled()) return;
        for (size_t e = 0; e < published.size(); ++e) {
            published[e] = -1;
            table[e] = -1;
            pins[e] = 0;
        }
    }

    void set(int32_t expert, int32_t slot) {
        if (published[expert] == slot) return;
        published[expert] = slot;
        table[expert] = slot;
    }

    // An eviction outside the slot op (prewarm); never by the prefetch worker, see pins.
    void unpublish(int32_t expert) {
        if (!enabled() || expert < 0) return;
        set(expert, -1);
        pins[expert] = 0;
    }

    // What the GPU saw for each selected expert. Call before the slot op changes the table.
    std::vector<int32_t> seen(const std::vector<int32_t> & experts) const {
        std::vector<int32_t> out(experts.size());
        for (size_t i = 0; i < experts.size(); ++i) out[i] = published[experts[i]];
        return out;
    }

    // Slot ids for the MISSING phase: positive where the RESIDENT phase already computed the
    // expert (the kernel skips it), negative (-slot - 1) for everything else, including experts
    // that the CPU found resident but the GPU did not see.
    std::vector<int32_t> missing_ids(const std::vector<int32_t> & slots, const std::vector<int32_t> & seen) {
        std::vector<int32_t> out(slots.size());
        for (size_t i = 0; i < slots.size(); ++i) {
            if (seen[i] >= 0) {
                if (seen[i] != slots[i])
                    throw std::runtime_error("GPU slot lookup used a slot the cache no longer maps to that expert");
                out[i] = slots[i];
            } else {
                out[i] = -slots[i] - 1;
            }
        }
        return out;
    }

    // Publish the CPU map: experts being read in this step become visible to the next step only,
    // because the next lookup runs after this layer's readiness signal.
    void sync(const std::vector<int32_t> & expert_to_slot) {
        for (size_t e = 0; e < published.size(); ++e) set(int32_t(e), expert_to_slot[e] >= 0 ? expert_to_slot[e] : -1);
    }

    // Leave at least `want` evictable, unpinned slots in [lo, hi) for the prefetch worker by
    // unpublishing the oldest published experts that are not requested. With a protected cache
    // the worker evicts from the recent group, so landings are counted and taken there.
    void retire(int want, int lo, int hi, const std::vector<int32_t> & ids, const std::vector<uint64_t> & ages,
                const std::vector<uint8_t> & requested, const std::vector<uint8_t> & predicted,
                const les_protected_cache * cache) {
        auto landing = [&](int i) {
            const int32_t e = ids[i];
            if (cache && cache->group[i] != 1) return false;
            return e == -1 ? !cache : e >= 0 && !requested[e] && published[e] < 0;
        };
        int have = 0;
        for (int i = lo; i < hi; ++i) have += landing(i) ? 1 : 0;
        std::vector<uint8_t> mask;
        while (have < want) {
            if (mask.empty()) {
                mask.assign(published.size(), 0);
                for (size_t e = 0; e < mask.size(); ++e) mask[e] = requested[e] || published[e] < 0;
            }
            int victim = -1;
            if (cache) {
                victim = cache->victim(1, ids, ages, mask, predicted);
            } else {
                for (int pass = 0; pass < 2 && victim < 0; ++pass) {
                    for (int i = lo; i < hi; ++i) {
                        const int32_t e = ids[i];
                        if (e < 0 || mask[e] || (!pass && !predicted.empty() && predicted[e])) continue;
                        if (victim < 0 || ages[i] < ages[victim]) victim = i;
                    }
                }
            }
            if (victim < 0) break;
            set(ids[victim], -1);
            mask[ids[victim]] = 1;
            ++retired;
            ++have;
        }
    }

    void finish_step(const std::vector<uint8_t> & requested) {
        for (size_t e = 0; e < pins.size(); ++e) pins[e] = published[e] >= 0 || requested[e];
    }
};
