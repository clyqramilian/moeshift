#pragma once
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <queue>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

inline int les_parse_protected_slots(const char * value, int maximum) {
    if (!value) return 24;
    if (!*value || *value < '0' || *value > '9')
        throw std::invalid_argument("LLAMA_MOE_PROTECTED_SLOTS must be a nonnegative integer");
    char * end = nullptr;
    const long slots = std::strtol(value, &end, 10);
    if (*end || slots > maximum)
        throw std::invalid_argument("LLAMA_MOE_PROTECTED_SLOTS exceeds the supported per-layer capacity " + std::to_string(maximum));
    return int(slots);
}

inline int les_protected_slots(int maximum) {
    const int slots = les_parse_protected_slots(std::getenv("LLAMA_MOE_PROTECTED_SLOTS"), maximum);
    if (slots > maximum)
        throw std::invalid_argument("default protected cache exceeds the per-layer capacity " + std::to_string(maximum));
    return slots;
}

// LLAMA_MOE_VRAM_EXPERT_MIB: expert slot budget in MiB for device-memory slots; 0 or unset = off.
inline size_t les_parse_vram_expert_mib(const char * value) {
    if (!value || !*value) return 0;
    char * end = nullptr;
    const unsigned long long mib = *value >= '0' && *value <= '9' ? std::strtoull(value, &end, 10) : 0;
    if (!end || *end || mib > (1ULL << 20))
        throw std::invalid_argument("LLAMA_MOE_VRAM_EXPERT_MIB must be an integer in 0..1048576");
    return size_t(mib);
}

// On/off keys of the device-slot path: unset, empty or "0" = off, "1" = on.
inline bool les_parse_switch(const char * value, const char * name) {
    if (!value || !*value || (value[0] == '0' && !value[1])) return false;
    if (value[0] == '1' && !value[1]) return true;
    throw std::invalid_argument(std::string(name) + " must be 0 or 1");
}

struct les_budget_fit {
    int slots = 0;              // protected slots per layer or shared window
    size_t bytes = 0;           // expert slot bytes at that count
    bool at_maximum = false;    // the budget allows more than the per-layer limit
    bool below_minimum = false; // even 0 protected slots exceed the budget
};

// Largest protected-slot count in [0, maximum] whose expert slot bytes fit `budget`.
// `bytes_for(slots)` must not decrease as `slots` grows.
template <typename F>
les_budget_fit les_fit_protected_slots(size_t budget, int maximum, const F & bytes_for) {
    les_budget_fit fit;
    maximum = std::max(0, maximum);
    fit.bytes = bytes_for(0);
    if (fit.bytes > budget) {
        fit.below_minimum = true;
        return fit;
    }
    int lo = 0, hi = maximum;
    while (lo < hi) {
        const int mid = lo + (hi - lo + 1) / 2;
        if (bytes_for(mid) <= budget) lo = mid;
        else hi = mid - 1;
    }
    fit.slots = lo;
    fit.bytes = bytes_for(lo);
    fit.at_maximum = lo == maximum;
    return fit;
}

// LLAMA_MOE_VRAM_LAYER_SPLIT: one unit per decode window (a layer, or the visits of an Inkling
// block that share a window). gain[k] is the expected share of decode lookups that the window's
// k-th protected slot turns into hits, from a usage profile; it must not increase with k.
struct les_split_unit {
    std::vector<double> gain; // missing entries count as 0
    double cost = 1;          // nominal bytes of one more slot; ranks gain per byte
    int minimum = 0;
    int maximum = 0;
};

// Protected slots per unit for a VRAM budget: starts every unit at its minimum, then repeatedly
// adds one slot to the unit whose next slot has the highest gain per byte (ties: the unit with
// fewer slots, then the lower index) while `bytes_for(slots)` stays within `budget`. A unit whose
// next slot does not fit takes no more. With equal costs this maximises the summed gain; with
// unequal costs it is within one slot's gain of the maximum. `bytes_for` must not decrease when
// a count grows. Returns an empty vector when the minimum does not fit.
template <typename F>
std::vector<int> les_split_protected_slots(const std::vector<les_split_unit> & units, size_t budget,
                                           const F & bytes_for) {
    std::vector<int> slots(units.size());
    for (size_t u = 0; u < units.size(); ++u) slots[u] = std::max(0, units[u].minimum);
    if (bytes_for(slots) > budget) return {};
    const auto gain = [&](size_t u) {
        const int k = slots[u];
        return size_t(k) < units[u].gain.size() ? units[u].gain[size_t(k)] : 0.0;
    };
    // (gain per byte, -slots, -unit): the largest is the next candidate.
    using candidate = std::tuple<double, int, int>;
    std::priority_queue<candidate> queue;
    const auto push = [&](size_t u) {
        if (slots[u] < units[u].maximum) queue.emplace(gain(u) / std::max(units[u].cost, 1e-12), -slots[u], -int(u));
    };
    for (size_t u = 0; u < units.size(); ++u) push(u);
    while (!queue.empty()) {
        const size_t u = size_t(-std::get<2>(queue.top()));
        queue.pop();
        ++slots[u];
        if (bytes_for(slots) > budget) {
            --slots[u];
            continue;
        }
        push(u);
    }
    return slots;
}

// A decode window's unit from its usage profile, as a static estimate: a window of w slots holds
// the profile's w most used experts. `ranked`: use counts of the window's experts, most used first;
// `uses`: all its routed uses (the uses missing from `ranked` are spread evenly over the other
// experts; with an empty `ranked` every expert gets uses / n_expert); `total_uses`: the uses of all
// windows, so gains are shares of all decode lookups. The window has `recent` slots before the
// protected ones and holds at most `cap` experts. Adds the share of the recent slots to `base_hits`.
inline les_split_unit les_split_unit_from_profile(const std::vector<uint64_t> & ranked, double uses,
                                                  double total_uses, int n_expert, int recent, int cap,
                                                  int minimum, int maximum, double cost, double & base_hits) {
    double listed = 0;
    for (uint64_t count : ranked) listed += double(count);
    const double rest = ranked.size() < size_t(n_expert) && uses > listed
        ? (uses - listed) / double(size_t(n_expert) - ranked.size()) : 0.0;
    const auto share = [&](int rank) {
        if (rank >= cap || rank >= n_expert || total_uses <= 0) return 0.0;
        return (size_t(rank) < ranked.size() ? double(ranked[size_t(rank)]) : rest) / total_uses;
    };
    for (int rank = 0; rank < recent; ++rank) base_hits += share(rank);
    les_split_unit unit;
    unit.minimum = minimum;
    unit.maximum = std::max(minimum, maximum);
    unit.cost = cost;
    for (int k = 0; k < unit.maximum; ++k) unit.gain.push_back(std::min(share(recent + k), k ? unit.gain.back() : 1.0));
    return unit;
}

// Summed gain of `slots` protected slots per unit.
inline double les_split_gain(const std::vector<les_split_unit> & units, const std::vector<int> & slots) {
    double total = 0;
    for (size_t u = 0; u < units.size() && u < slots.size(); ++u) {
        for (int k = 0; k < slots[u] && size_t(k) < units[u].gain.size(); ++k) total += units[u].gain[size_t(k)];
    }
    return total;
}

// Logical ownership changes; expert bytes and tensor addresses never move.
struct les_protected_cache {
    int recent_limit = 0;
    std::vector<uint8_t> group; // 0 free, 1 recent, 2 protected
    std::vector<float> frequency;
    uint64_t steps = 0, protected_hits = 0, admissions = 0;

    bool enabled() const { return recent_limit != 0; }
    void configure(int recent, int width, int experts) {
        assert(recent > 0 && width > recent);
        recent_limit = recent;
        group.assign(width, 0);
        frequency.assign(experts, 0);
    }
    void reset(const std::vector<int32_t> & ids) {
        for (size_t i = 0; i < group.size(); ++i) group[i] = ids[i] == -2 ? 1 : 0;
        std::fill(frequency.begin(), frequency.end(), 0);
        steps = protected_hits = admissions = 0;
    }
    void begin_step(const std::vector<uint8_t> & requested) {
        assert(requested.size() == frequency.size());
        // shortcut: fixed 32-token half-life, calibrate with routing traces if workload performance requires it.
        constexpr float decay = 0.9785720621f; // 2^(-1/32)
        for (size_t e = 0; e < frequency.size(); ++e)
            frequency[e] = decay * frequency[e] + (requested[e] ? 1.0f : 0.0f);
        ++steps;
    }
    void reconcile(const std::vector<int32_t> & ids) {
        for (size_t i = 0; i < group.size(); ++i) if (ids[i] == -1) group[i] = 0;
    }
    // Admits slots filled without miss() (LLAMA_MOE_PREWARM), which would otherwise belong to no
    // group: never evicted, while the few remaining slots cycle until all are pinned. They were
    // published in preference order, so ages rise with rank: the best fill the protected group,
    // the rest the recent group. Each starts with a frequency from its rank, 1 for the best down
    // to 1/n, below one routed use, so the profile breaks ties until actual demand takes over.
    void adopt(const std::vector<int32_t> & ids, const std::vector<uint64_t> & ages) {
        reconcile(ids);
        std::vector<int> slots;
        for (size_t i = 0; i < group.size(); ++i) if (ids[i] >= 0 && !group[i]) slots.push_back(int(i));
        std::sort(slots.begin(), slots.end(), [&](int a, int b) { return ages[a] < ages[b]; });
        const int protected_limit = int(group.size()) - recent_limit;
        for (size_t rank = 0; rank < slots.size(); ++rank) {
            const int slot = slots[rank];
            group[slot] = count(2) < protected_limit ? 2 : 1;
            float & f = frequency[ids[slot]];
            f = std::max(f, float(slots.size() - rank) / float(slots.size()));
        }
    }
    int count(uint8_t which) const { return std::count(group.begin(), group.end(), which); }
    int victim(uint8_t which, const std::vector<int32_t> & ids,
               const std::vector<uint64_t> & ages, const std::vector<uint8_t> & requested,
               const std::vector<uint8_t> & predicted) const {
        for (int pass = 0; pass < 2; ++pass) {
            int best = -1;
            for (size_t i = 0; i < group.size(); ++i) {
                const int e = ids[i];
                if (group[i] != which || e < 0 ||
                    (!requested.empty() && requested[e]) ||
                    (!pass && !predicted.empty() && predicted[e])) continue;
                if (best < 0 || (which == 2 && frequency[e] < frequency[ids[best]]) ||
                    ((which != 2 || frequency[e] == frequency[ids[best]]) && ages[i] < ages[best])) best = int(i);
            }
            if (best >= 0) return best;
        }
        return -1;
    }
    void hit(int slot, const std::vector<int32_t> & ids,
             const std::vector<uint64_t> & ages, const std::vector<uint8_t> & requested,
             const std::vector<uint8_t> & predicted) {
        reconcile(ids);
        if (group[slot] != 2) return;
        ++protected_hits;
        if (count(1) >= recent_limit) {
            const int old = victim(1, ids, ages, requested, predicted);
            if (old < 0) return; // All recent slots are pinned by current work.
            group[old] = 2;
        }
        group[slot] = 1;
    }
    int miss(const std::vector<int32_t> & ids,
             const std::vector<uint64_t> & ages, const std::vector<uint8_t> & requested,
             const std::vector<uint8_t> & predicted) {
        reconcile(ids);
        int free = -1;
        for (size_t i = 0; i < group.size(); ++i) if (ids[i] == -1) { free = int(i); break; }
        if (count(1) < recent_limit && free >= 0) { group[free] = 1; return free; }
        const int old = victim(1, ids, ages, requested, predicted);
        if (old < 0) return -1;
        if (free >= 0) {
            group[old] = 2; group[free] = 1; ++admissions;
            return free;
        }
        const int cold = victim(2, ids, ages, requested, predicted);
        if (cold >= 0 && frequency[ids[old]] >= frequency[ids[cold]]) {
            group[old] = 2; group[cold] = 1; ++admissions;
            return cold;
        }
        return old;
    }
};
