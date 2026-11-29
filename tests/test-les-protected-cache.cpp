#include "../src/llama-moe-protected-cache.h"
#include <cmath>
#include <iostream>
#include <random>
#include <set>

static void test_capacity(int protected_slots) {
    les_protected_cache cache;
    cache.configure(15, 15 + protected_slots, 512);
    std::vector<int32_t> ids(15 + protected_slots, -1), slots(512, -1);
    std::vector<uint64_t> ages(15 + protected_slots, 0);
    std::mt19937 random(42);
    uint64_t age = 0;
    auto install = [&](int expert, const std::vector<uint8_t> & requested) {
        int slot = slots[expert];
        if (slot >= 0) {
            cache.hit(slot, ids, ages, requested, {});
        } else {
            slot = cache.miss(ids, ages, requested, {});
            assert(slot >= 0);
            assert(ids[slot] != -2);
            assert(ids[slot] < 0 || requested.empty() || !requested[ids[slot]]);
            if (ids[slot] >= 0) slots[ids[slot]] = -1;
            ids[slot] = expert;
            slots[expert] = slot;
        }
        ages[slot] = ++age;
        return slot;
    };
    for (int step = 0; step < 3000; ++step) {
        std::set<int> used;
        while (used.size() < 10) used.insert(random() % 100);
        std::vector<uint8_t> requested(512, 0);
        for (int expert : used) requested[expert] = 1;
        cache.begin_step(requested);
        for (int expert : used) install(expert, requested);
        for (int expert : used) assert(slots[expert] >= 0 && ids[slots[expert]] == expert);

        // A speculative writer owns this slot until publication or cancellation.
        const int pending = install(100 + random() % 400, {});
        slots[ids[pending]] = -1;
        ids[pending] = -2;
        install(511, {});
        assert(ids[pending] == -2);
        ids[pending] = -1;
        cache.reconcile(ids);
        assert(cache.count(1) <= 15 && cache.count(2) <= protected_slots);
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] >= 0) assert(slots[ids[i]] == int(i));
            else assert(!cache.group[i]);
        }
        if (step % 257 == 0) {
            std::fill(ids.begin(), ids.end(), -1);
            std::fill(slots.begin(), slots.end(), -1);
            cache.reset(ids);
            assert(!cache.count(1) && !cache.count(2) && cache.steps == 0);
        }
    }
    cache.frequency[0] = 8;
    cache.steps = 128;
    for (int i = 0; i < 32; ++i) cache.begin_step(std::vector<uint8_t>(512, 0));
    assert(std::abs(cache.frequency[0] - 4) < 0.0001f && cache.steps == 160);
}

static void test_demand_lrfu() {
    les_protected_cache cache;
    cache.configure(2, 4, 6);
    std::vector<int32_t> ids = {0, 1, 2, 3};
    std::vector<uint64_t> ages = {1, 2, 3, 4};
    cache.group = {1, 1, 2, 2};
    std::vector<uint8_t> requested = {1, 0, 1, 0, 1, 0};
    cache.begin_step(requested);
    const auto scores = cache.frequency;
    assert((scores == std::vector<float>{1, 0, 1, 0, 1, 0}));
    cache.hit(0, ids, ages, requested, {}); // Recent hit.
    cache.hit(2, ids, ages, requested, {}); // Protected hit.
    assert(cache.miss(ids, ages, requested, {}) == -1); // Both recent slots are pinned.
    assert(cache.frequency == scores); // Count the entire router set once, before allocation.
    for (int i = 0; i < 200; ++i) {
        const int prefetched = cache.miss(ids, ages, {}, {});
        assert(prefetched >= 0);
        ids[prefetched] = -2;
        assert(cache.frequency == scores); // Unconsumed and cancelled prefetches earn no credit.
        ids[prefetched] = -1;
    }

    ids = {0, 1, 2, 3};
    cache.reset(ids);
    cache.group = {1, 1, 2, 2};
    requested = {0, 0, 1, 0, 0, 0};
    for (int i = 0; i < 256; ++i) cache.begin_step(requested);
    assert(cache.frequency[2] > 40);
    requested = {1, 0, 0, 0, 0, 0};
    for (int i = 0; i < 33; ++i) cache.begin_step(requested);
    assert(cache.frequency[0] > cache.frequency[2]); // New routing phase overtakes the old hot expert.
    cache.frequency[3] = cache.frequency[2] + 1;
    assert(cache.miss(ids, ages, {}, {}) == 2); // Admit the recent hot expert over stale history.

    cache.group = {1, 1, 2, 2};
    std::vector<uint8_t> predicted = {0, 0, 1, 0, 0, 0};
    assert(cache.victim(2, ids, ages, {}, predicted) == 3);
    requested = {0, 0, 1, 1, 0, 0};
    assert(cache.victim(2, ids, ages, requested, predicted) == -1);
    ids = {-2, -1, -1, -1};
    cache.reset(ids);
    assert(cache.count(1) == 1 && cache.count(2) == 0 && cache.steps == 0);
    for (float f : cache.frequency) assert(f == 0);
}

// LLAMA_MOE_PREWARM fills a window outside miss(); without adopt() those slots belong to no group
// and the remaining slots run out once the current token pins them.
static void test_prewarm_adopt() {
    les_protected_cache cache;
    cache.configure(15, 21, 32);
    std::vector<int32_t> ids(21, -1), slots(32, -1);
    std::vector<uint64_t> ages(21, 0);
    uint64_t age = 0;
    for (int rank = 0; rank < 18; ++rank) { // window minus the 3 prefetch slots, hottest first
        const int slot = 17 - rank;          // slot order must not matter, only publication order
        ids[slot] = rank;
        slots[rank] = slot;
        ages[slot] = ++age;
    }
    cache.reset(std::vector<int32_t>(21, -1));
    cache.adopt(ids, ages);
    assert(cache.count(2) == 6 && cache.count(1) == 12);
    for (int rank = 0; rank < 18; ++rank) assert(cache.group[slots[rank]] == (rank < 6 ? 2 : 1));
    assert(cache.frequency[0] == 1 && cache.frequency[17] > 0 && cache.frequency[17] < cache.frequency[16]);
    cache.adopt(ids, ages); // idempotent
    assert(cache.count(2) == 6 && cache.count(1) == 12);

    std::mt19937 random(7);
    for (int step = 0; step < 500; ++step) {
        std::set<int> used;
        while (used.size() < 4) used.insert(random() % 32);
        std::vector<uint8_t> requested(32, 0);
        for (int expert : used) requested[expert] = 1;
        cache.begin_step(requested);
        for (int expert : used) {
            int slot = slots[expert];
            if (slot >= 0) {
                cache.hit(slot, ids, ages, requested, {});
            } else {
                slot = cache.miss(ids, ages, requested, {});
                assert(slot >= 0);
                if (ids[slot] >= 0) slots[ids[slot]] = -1;
                ids[slot] = expert;
                slots[expert] = slot;
            }
            ages[slot] = ++age;
        }
        assert(cache.count(1) <= 15 && cache.count(2) <= 6);
        for (size_t i = 0; i < ids.size(); ++i) assert((ids[i] >= 0) == (cache.group[i] != 0));
    }
}

// LLAMA_MOE_VRAM_EXPERT_MIB: parsing and the protected-slot fit used by the tensor loader.
static void test_vram_budget() {
    assert(les_parse_vram_expert_mib(nullptr) == 0);
    assert(les_parse_vram_expert_mib("") == 0);
    assert(les_parse_vram_expert_mib("0") == 0);
    assert(les_parse_vram_expert_mib("10240") == 10240);
    assert(les_parse_vram_expert_mib("1048576") == 1048576);
    for (const char * invalid : {"-1", "+1", " 1", "1x", "1.5", "1048577", "999999999999999999999999"}) {
        bool rejected = false;
        try { (void) les_parse_vram_expert_mib(invalid); }
        catch (const std::invalid_argument &) { rejected = true; }
        assert(rejected);
    }
    const auto check = [](size_t budget, int maximum, const auto & bytes_for) {
        const les_budget_fit fit = les_fit_protected_slots(budget, maximum, bytes_for);
        int expected = -1;
        for (int slots = 0; slots <= maximum; ++slots) if (bytes_for(slots) <= budget) expected = slots;
        assert(fit.below_minimum == (expected < 0));
        assert(fit.slots == std::max(expected, 0));
        assert(fit.bytes == bytes_for(fit.slots));
        assert(fit.at_maximum == (expected == maximum));
        return fit;
    };
    // Qwen3.6 UD Q6_K XL: 40 layers, 113.8852 MB per protected slot across layers, 256-slot prefill bank.
    const size_t qwen_expert = 2847130;
    const auto qwen = [&](int slots) { return 256 * qwen_expert + 40 * size_t(15 + slots) * qwen_expert; };
    const int qwen_max = 256 - 15; // min(prefill bank, experts, 1024) - 15
    les_budget_fit fit = check(size_t(10240) << 20, qwen_max, qwen);
    assert(fit.slots == 72 && qwen(72) <= size_t(10240) << 20 && qwen(73) > size_t(10240) << 20);
    fit = check(size_t(1) << 20, qwen_max, qwen);
    assert(fit.below_minimum && fit.slots == 0);
    fit = check(size_t(1) << 40, qwen_max, qwen);
    assert(fit.at_maximum && fit.slots == 241 && 15 + fit.slots == 256);
    // Inkling 2 Mini: 12 blocks visited once, 12 visited three times sharing a window capped at 128.
    const size_t inkling_expert = 4810752;
    const auto inkling = [&](int slots) {
        size_t width = 0;
        for (int block = 0; block < 12; ++block) width += 15 + slots;
        for (int block = 0; block < 12; ++block) width += std::min(128, 3 * (15 + slots));
        return (128 + width) * inkling_expert;
    };
    for (size_t mib = 0; mib <= 16384; mib += 97) check(mib << 20, 113, inkling);
    for (size_t mib = 0; mib <= 40960; mib += 211) check(mib << 20, qwen_max, qwen);
    // A plateau (every window at its cap) keeps the largest count, which adds no memory.
    fit = check(size_t(1) << 40, 113, inkling);
    assert(fit.at_maximum && fit.bytes == inkling(113));
}

int main() {
    assert(les_parse_protected_slots(nullptr, 497) == 24);
    assert(les_parse_protected_slots("0", 497) == 0);
    assert(les_parse_protected_slots("497", 497) == 497);
    for (const char * invalid : {"", "-1", "+1", "1x", "498", "999999999999999999999999"}) {
        bool rejected = false;
        try { (void) les_parse_protected_slots(invalid, 497); }
        catch (const std::invalid_argument &) { rejected = true; }
        assert(rejected);
    }
    for (int slots : {1, 23, 32, 64}) test_capacity(slots);
    test_demand_lrfu();
    test_prewarm_adopt();
    test_vram_budget();
    std::cout << "Protected cache invariants passed at 1, 23, 32 and 64 slots; demand LRFU accounting and phase change passed; "
                 "prewarm adoption passed; VRAM budget fit passed\n";
}
