// Simulates one decode window with the GPU slot lookup (docs/les/gpu-slot-lookup.md): a GPU that
// reads the table after the router, the slot op that runs afterwards, and a prefetch worker that
// claims and publishes slots at any point in between. Checks that no slot the GPU may read is
// claimed by the worker, that published entries always map to the expert in the slot, and that the
// MISSING-phase ids cover exactly the experts the RESIDENT phase skipped.
#include "../src/llama-moe-gpu-lookup.h"

#include <cassert>
#include <algorithm>
#include <cstdio>
#include <random>
#include <set>

namespace {

struct window {
    les_protected_cache cache;
    bool use_cache;
    std::vector<int32_t> ids, e2s, gpu_table;
    std::vector<uint64_t> ages;
    uint64_t age = 0;
    les_gpu_lookup lookup;

    window(int recent, int width, int experts, bool protected_cache) : use_cache(protected_cache) {
        if (use_cache) cache.configure(recent, width, experts);
        ids.assign(width, -1);
        e2s.assign(experts, -1);
        ages.assign(width, 0);
        gpu_table.assign(experts, 1234);
        lookup.attach(gpu_table.data(), experts);
    }

    void check_published() const {
        for (size_t e = 0; e < e2s.size(); ++e) {
            assert(gpu_table[e] == lookup.published[e]);
            if (gpu_table[e] >= 0) assert(ids[gpu_table[e]] == int32_t(e));
        }
    }

    int lru_victim(const std::vector<uint8_t> & excluded) const {
        int best = -1;
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] == -1) return int(i);
            if (ids[i] < 0 || excluded[ids[i]]) continue;
            if (best < 0 || ages[i] < ages[best]) best = int(i);
        }
        return best;
    }

    // claim_slot_in_window for the prefetch worker
    int claim(int expert) {
        if (e2s[expert] >= 0) return -1;
        int slot = use_cache ? cache.miss(ids, ages, lookup.pins, {}) : lru_victim(lookup.pins);
        if (slot < 0) return -1;
        const int evicted = ids[slot];
        if (evicted >= 0) {
            assert(lookup.published[evicted] < 0);
            e2s[evicted] = -1;
        }
        ids[slot] = -2;
        return slot;
    }

    // publish_slot_in_window
    void publish(int expert, int slot) {
        if (e2s[expert] >= 0) {
            ids[slot] = -1;
            return;
        }
        ids[slot] = expert;
        e2s[expert] = slot;
        ages[slot] = ++age;
    }
};

struct pending_claim { int expert, slot; };

void run(bool protected_cache, uint32_t seed) {
    const int experts = 64, recent = 8, width = protected_cache ? 16 : 12, used = 4, reads = 2;
    window w(recent, width, experts, protected_cache);
    std::mt19937 random(seed);
    std::vector<pending_claim> claims;
    std::set<int> gpu_slots;   // slots the GPU may read in the current step
    uint64_t landed = 0, hits = 0, soft = 0, total = 0;

    auto worker_step = [&]() {
        if (!claims.empty() && random() % 2) {
            const auto c = claims.back();
            claims.pop_back();
            w.publish(c.expert, c.slot);
        }
        if (claims.size() < size_t(reads) && random() % 3 == 0) {
            const int expert = int(random() % 24);
            const int slot = w.claim(expert);
            if (slot >= 0) {
                assert(!gpu_slots.count(slot));
                claims.push_back({expert, slot});
                ++landed;
            }
        }
        w.check_published();
    };

    for (int step = 0; step < 20000; ++step) {
        // Skewed routing so that the cache and the protected tier matter.
        std::set<int> chosen;
        while ((int) chosen.size() < used) chosen.insert(int(random() % (random() % 4 ? 20 : experts)));
        std::vector<int32_t> experts_sel(chosen.begin(), chosen.end());
        std::shuffle(experts_sel.begin(), experts_sel.end(), random);

        for (int i = int(random() % 3); i > 0; --i) worker_step();

        // GPU: router, then lookup; the RESIDENT phase reads these slots from now on.
        gpu_slots.clear();
        std::vector<int32_t> gpu_ids(experts_sel.size());
        for (size_t i = 0; i < experts_sel.size(); ++i) {
            gpu_ids[i] = w.gpu_table[experts_sel[i]];
            if (gpu_ids[i] >= 0) {
                assert(w.ids[gpu_ids[i]] == experts_sel[i]);
                gpu_slots.insert(gpu_ids[i]);
            }
        }

        for (int i = int(random() % 3); i > 0; --i) worker_step();

        // Slot op (process) for this layer.
        const auto seen = w.lookup.seen(experts_sel);
        assert(seen == gpu_ids);
        std::vector<uint8_t> requested(experts, 0), predicted(experts, 0);
        for (int e : experts_sel) requested[e] = 1;
        for (int i = 0; i < 3; ++i) predicted[random() % 24] = 1;
        if (protected_cache) w.cache.begin_step(requested);
        std::vector<int32_t> slots(experts_sel.size());
        for (size_t i = 0; i < experts_sel.size(); ++i) {
            const int e = experts_sel[i];
            int slot = w.e2s[e];
            if (slot >= 0) {
                if (protected_cache) w.cache.hit(slot, w.ids, w.ages, requested, predicted);
                ++hits;
                soft += seen[i] < 0 ? 1 : 0;
            } else {
                slot = protected_cache ? w.cache.miss(w.ids, w.ages, requested, predicted) : w.lru_victim(requested);
                assert(slot >= 0 && !gpu_slots.count(slot));
                if (w.ids[slot] >= 0) w.e2s[w.ids[slot]] = -1;
                w.ids[slot] = e;
                w.e2s[e] = slot;
            }
            slots[i] = slot;
        }
        for (int32_t slot : slots) w.ages[slot] = ++w.age;
        const auto missing = w.lookup.missing_ids(slots, seen);
        for (size_t i = 0; i < slots.size(); ++i) {
            ++total;
            if (seen[i] >= 0) {
                assert(missing[i] == slots[i]);
            } else {
                assert(missing[i] == -slots[i] - 1);
            }
        }
        w.lookup.sync(w.e2s);
        w.lookup.retire(reads, 0, width, w.ids, w.ages, requested, predicted, protected_cache ? &w.cache : nullptr);
        w.lookup.finish_step(requested);
        w.check_published();
        // The MISSING phase reads every slot of this step until the next lookup.
        for (int32_t slot : slots) gpu_slots.insert(slot);
        for (int e : experts_sel) assert(w.lookup.pins[e]);

        for (int i = int(random() % 3); i > 0; --i) worker_step();
    }
    std::printf("protected=%d seed=%u: lookups=%llu cpu_hits=%llu soft_misses=%llu prefetch_claims=%llu retired=%llu\n",
        protected_cache, seed, (unsigned long long) total, (unsigned long long) hits, (unsigned long long) soft,
        (unsigned long long) landed, (unsigned long long) w.lookup.retired);
    // The worker must still be able to land prefetches, and most CPU hits must reach the GPU.
    assert(landed > 1000);
    assert(soft * 2 < hits);
}

void test_missing_ids_rejects_stale_slot() {
    std::vector<int32_t> table(4, -1);
    les_gpu_lookup lookup;
    lookup.attach(table.data(), 4);
    bool thrown = false;
    try {
        lookup.missing_ids({2}, {1});
    } catch (const std::runtime_error &) {
        thrown = true;
    }
    assert(thrown);
    assert(lookup.missing_ids({2, 3}, {2, -1}) == std::vector<int32_t>({2, -4}));
}

} // namespace

int main() {
    test_missing_ids_rejects_stale_slot();
    for (uint32_t seed : {1u, 2u, 3u}) {
        run(true, seed);
        run(false, seed);
    }
    std::printf("ok\n");
    return 0;
}
