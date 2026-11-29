// Reference replay for tools/moe/test-cache-sim.py: the decode-window slot logic of
// llama_moe_slot_runtime::process() and claim/publish_slot_in_window() (src/llama-moe-slot.cpp),
// transcribed without I/O, on top of the real les_protected_cache. Prefetch jobs land before
// their layer runs. Writes one outcome byte per router id to stdout (0 recent hit, 1 protected
// hit, 2 miss, +4 prefetched and unused) and "reads=N" to stderr.
//
//   c++ -std=c++17 -O1 -I src tools/moe/cache_sim_reference.cpp -o cache_sim_reference
//   cache_sim_reference TRACE RECENT WIDTH DEPTH READ_N
#include "llama-moe-protected-cache.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>

constexpr int32_t kSlotFree = -1, kSlotPending = -2;

struct layer_state {
    std::vector<int32_t> slot_to_expert, expert_to_slot;
    std::vector<uint64_t> slot_age;
    std::vector<uint8_t> prefetched;
    uint64_t age = 0;
    les_protected_cache protected_cache;
};

int main(int argc, char ** argv) {
    if (argc != 6) {
        std::cerr << "usage: cache_sim_reference TRACE RECENT WIDTH DEPTH READ_N\n";
        return 2;
    }
    std::ifstream in(argv[1], std::ios::binary);
    const std::vector<uint8_t> data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (data.size() < 32 || std::memcmp(data.data(), "MOETRACE", 8)) return 2;
    uint16_t fields[10];
    std::memcpy(fields, data.data() + 8, sizeof(fields));
    const int n_layers = fields[1], n_expert = fields[2];
    const int recent = std::atoi(argv[2]), width = std::atoi(argv[3]);
    const int depth = std::atoi(argv[4]), read_n = std::atoi(argv[5]);

    std::vector<layer_state> layers(n_layers);
    for (auto & st : layers) {
        st.slot_to_expert.assign(width, kSlotFree);
        st.expert_to_slot.assign(n_expert, kSlotFree);
        st.slot_age.assign(width, 0);
        st.prefetched.assign(width, 0);
        if (recent > 0 && width > recent) st.protected_cache.configure(recent, width, n_expert);
    }
    std::vector<std::vector<int32_t>> predicted(n_layers);
    const std::vector<uint8_t> no_pins;
    uint64_t reads = 0;

    auto clear_layer_cache = [](layer_state & st) {
        for (auto & e : st.slot_to_expert) if (e != kSlotPending) e = kSlotFree;
        std::fill(st.expert_to_slot.begin(), st.expert_to_slot.end(), kSlotFree);
        st.protected_cache.reset(st.slot_to_expert);
    };
    auto claim = [&](layer_state & st, int32_t expert) -> int32_t {
        if (st.expert_to_slot[expert] >= 0) return -1;
        int32_t slot = -1;
        if (st.protected_cache.enabled()) {
            slot = st.protected_cache.miss(st.slot_to_expert, st.slot_age, no_pins, {});
            if (slot < 0) return -1;
        }
        for (int32_t cand = 0; slot < 0 && cand < width; ++cand)
            if (st.slot_to_expert[cand] == kSlotFree) slot = cand;
        if (slot < 0) {
            uint64_t oldest = UINT64_MAX;
            for (int32_t cand = 0; cand < width; ++cand) {
                if (st.slot_to_expert[cand] == kSlotPending) continue;
                if (st.slot_age[cand] < oldest) { oldest = st.slot_age[cand]; slot = cand; }
            }
        }
        if (slot < 0) return -1;
        const int32_t evicted = st.slot_to_expert[slot];
        if (evicted >= 0) st.expert_to_slot[evicted] = kSlotFree;
        st.slot_to_expert[slot] = kSlotPending;
        return slot;
    };
    auto publish = [](layer_state & st, int32_t expert, int32_t slot) {
        if (st.expert_to_slot[expert] >= 0) { st.slot_to_expert[slot] = kSlotFree; return; }
        st.slot_to_expert[slot] = expert;
        st.expert_to_slot[expert] = slot;
        st.slot_age[slot] = ++st.age;
        st.prefetched[slot] = 1;
    };

    size_t pos = 32;
    while (pos < data.size()) {
        if (data[pos] == 'R') {
            for (auto & st : layers) clear_layer_cache(st);
            ++pos;
            continue;
        }
        if (data[pos] != 'L' || pos + 5 > data.size()) return 3;
        const int n = data[pos + 1], n_pred = data[pos + 2];
        uint16_t layer = 0;
        std::memcpy(&layer, &data[pos + 3], 2);
        std::vector<int32_t> experts(n), pred;
        for (int i = 0; i < n; ++i) {
            uint16_t id;
            std::memcpy(&id, &data[pos + 5 + 2 * i], 2);
            experts[i] = id;
        }
        for (int i = 0; i < n_pred && i < depth; ++i) {
            uint16_t id;
            std::memcpy(&id, &data[pos + 5 + 3 * n + 2 * i], 2);
            if (id != 0xFFFF) pred.push_back(id);
        }
        pos += 5 + 3 * n + 2 * n_pred;
        auto & state = layers[layer];

        // process(), window mode, one row.
        std::vector<int32_t> slots(n);
        std::vector<uint8_t> requested(n_expert, 0), outcome(n, 2);
        for (int32_t e : experts) requested[e] = 1;
        std::vector<uint8_t> keep;
        if (!predicted[layer].empty()) {
            keep.assign(n_expert, 0);
            for (int32_t e : predicted[layer]) keep[e] = 1;
            predicted[layer].clear();
        }
        if (state.protected_cache.enabled()) state.protected_cache.begin_step(requested);
        for (int i = 0; i < n; ++i) {
            const int32_t expert = experts[i];
            if (state.expert_to_slot[expert] >= 0) {
                const int32_t resident = state.expert_to_slot[expert];
                outcome[i] = uint8_t((state.protected_cache.enabled() && state.protected_cache.group[resident] == 2 ? 1 : 0) |
                                     (state.prefetched[resident] ? 4 : 0));
                if (state.protected_cache.enabled())
                    state.protected_cache.hit(resident, state.slot_to_expert, state.slot_age, requested, keep);
                slots[i] = resident;
                continue;
            }
            int32_t slot = -1;
            if (state.protected_cache.enabled()) {
                slot = state.protected_cache.miss(state.slot_to_expert, state.slot_age, requested, keep);
                if (slot < 0) { std::cerr << "no unpinned recent slot\n"; return 4; }
            }
            for (int32_t cand = 0; slot < 0 && cand < width; ++cand)
                if (state.slot_to_expert[cand] == kSlotFree) slot = cand;
            for (int pass = 0; pass < 2 && slot < 0; ++pass) {
                uint64_t oldest = UINT64_MAX;
                for (int32_t cand = 0; cand < width; ++cand) {
                    const int32_t resident = state.slot_to_expert[cand];
                    if (resident == kSlotPending) continue;
                    if (pass == 0 && !keep.empty() && keep[resident]) continue;
                    if (!requested[resident] && state.slot_age[cand] < oldest) { oldest = state.slot_age[cand]; slot = cand; }
                }
            }
            if (slot < 0) { std::cerr << "window too small\n"; return 4; }
            const int32_t evicted = state.slot_to_expert[slot];
            if (evicted >= 0) state.expert_to_slot[evicted] = kSlotFree;
            state.slot_age[slot] = ++state.age;
            slots[i] = slot;
            state.slot_to_expert[slot] = expert;
            state.expert_to_slot[expert] = slot;
        }
        if (layer + 1 < n_layers && !pred.empty()) {
            predicted[layer + 1] = pred;
            auto & tgt = layers[layer + 1];
            std::vector<int32_t> job;
            std::vector<uint8_t> seen(n_expert, 0);
            for (int32_t e : pred) {
                if ((int) job.size() >= read_n) break;
                if (tgt.expert_to_slot[e] >= 0 || seen[e]) continue;
                seen[e] = 1;
                job.push_back(e);
            }
            std::vector<int32_t> claimed;
            for (int32_t e : job) claimed.push_back(claim(tgt, e));
            for (size_t k = 0; k < job.size(); ++k) {
                if (claimed[k] < 0) continue;
                ++reads;
                publish(tgt, job[k], claimed[k]);
            }
        }
        for (int i = 0; i < n; ++i) {
            state.slot_age[slots[i]] = ++state.age;
            state.prefetched[slots[i]] = 0;
        }
        std::fwrite(outcome.data(), 1, outcome.size(), stdout);
    }
    std::cerr << "reads=" << reads << "\n";
    return 0;
}
