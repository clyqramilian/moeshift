// Device-slot expert loading (docs/les/hip-expert-slots.md) on the CPU backend:
// the slot map (les_protected_cache), the RAM tier and the uploader must place exactly
// the bytes a direct read of the expert file returns.

#include "../src/llama-moe-expert-upload.h"
#include "../src/llama-moe-host-tier.h"
#include "../src/llama-moe-protected-cache.h"

#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <map>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

static void test_tier_policy() {
    std::vector<uint8_t> memory(3 * 16);
    les_host_tier tier;
    tier.init(memory.data(), 16, 3);

    auto load = [&](uint64_t offset) {
        auto ref = tier.acquire({ 0, offset });
        if (!ref.hit) {
            ref.data[0] = (uint8_t) offset;
            tier.publish(ref.index, 0);
        }
        tier.release(ref.index);
        return ref;
    };
    assert(!load(1).hit && !load(2).hit && !load(3).hit);
    assert(load(1).hit);                              // 1 becomes most recent
    assert(!load(4).hit);                             // evicts 2, the least recent
    assert(load(1).hit && load(3).hit && load(4).hit);
    assert(!load(2).hit);
    assert(tier.evictions() == 2);

    // The same offset in another file is another key.
    auto other = tier.acquire({ 1, 1 });
    assert(!other.hit);
    tier.publish(other.index, 0);
    tier.release(other.index);

    // Referenced entries are never evicted; a full pool reports it.
    auto a = tier.acquire({ 2, 1 }); tier.publish(a.index, 0);
    auto b = tier.acquire({ 2, 2 }); tier.publish(b.index, 0);
    auto c = tier.acquire({ 2, 3 }); tier.publish(c.index, 0);
    bool threw = false;
    try {
        tier.acquire({ 2, 4 });
    } catch (const std::runtime_error &) {
        threw = true;
    }
    assert(threw);
    tier.release(a.index); tier.release(b.index); tier.release(c.index);

    // An abandoned load is forgotten; the next request loads again.
    auto failed = tier.acquire({ 3, 7 });
    assert(!failed.hit);
    tier.abandon(failed.index);
    auto retry = tier.acquire({ 3, 7 });
    assert(!retry.hit);
    tier.publish(retry.index, 5);
    tier.release(retry.index);
    auto again = tier.acquire({ 3, 7 });
    assert(again.hit && again.lead == 5);
    tier.release(again.index);
}

static void test_tier_concurrent_load() {
    std::vector<uint8_t> memory(8 * 16);
    les_host_tier tier;
    tier.init(memory.data(), 16, 8);
    std::atomic<int> loads{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t) {
        threads.emplace_back([&]() {
            auto ref = tier.acquire({ 0, 42 });
            if (!ref.hit) {
                loads++;
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                ref.data[0] = 42;
                tier.publish(ref.index, 0);
            }
            assert(ref.data[0] == 42);
            tier.release(ref.index);
        });
    }
    for (auto & t : threads) t.join();
    assert(loads == 1);
}

// Frequency + recency (demand LRFU) replacement, prompt-processing accesses at the cold end.
static void test_tier_scores() {
    const auto access = [](les_host_tier & tier, uint64_t key, double vote) {
        auto ref = tier.acquire({ 0, key }, vote);
        if (!ref.hit) tier.publish(ref.index, 0);
        tier.release(ref.index);
        return ref.hit;
    };
    const auto held = [](les_host_tier & tier, uint64_t key) { return tier.score({ 0, key }) >= 0; };
    std::vector<uint8_t> memory(4 * 16);
    {
        les_host_tier tier;
        tier.init(memory.data(), 16, 2);
        access(tier, 1, 1); access(tier, 1, 1); access(tier, 1, 1);
        for (int i = 0; i < 32; ++i) tier.advance();
        assert(std::fabs(tier.score({ 0, 1 }) - 1.5) < 1e-9);      // half-life of 32 steps
        for (int i = 0; i < 10; ++i) tier.advance();
        access(tier, 2, 1);                                         // 1 is older but used more
        assert(!access(tier, 3, 1) && held(tier, 1) && !held(tier, 2));
        for (int i = 0; i < 100; ++i) tier.advance();               // 1 decays below a new vote
        access(tier, 3, 1);
        assert(!access(tier, 4, 1) && !held(tier, 1) && held(tier, 3) && held(tier, 4));
    }
    {
        // Prompt processing (vote 0) neither raises scores nor displaces more than one decode entry.
        les_host_tier tier;
        tier.init(memory.data(), 16, 4);
        for (uint64_t key : { 1, 2, 3 }) access(tier, key, 1);
        access(tier, 3, 1);
        tier.advance();
        assert(!access(tier, 100, 0));                              // fills the free entry
        for (uint64_t key = 101; key < 140; ++key) assert(!access(tier, key, 0));
        assert(held(tier, 1) && held(tier, 2) && held(tier, 3) && held(tier, 139));
        const double before = tier.score({ 0, 2 });
        assert(access(tier, 2, 0) && tier.score({ 0, 2 }) == before);
        assert(!access(tier, 200, 1));                              // the cold prefill entry goes first
        assert(!held(tier, 139) && held(tier, 1) && held(tier, 2) && held(tier, 3));
        assert(!access(tier, 201, 0));                              // full of decode entries: evicts the lowest
        assert(!held(tier, 1) && held(tier, 3));
    }
    {
        // The lazy order matches the decayed scores, checked against a direct computation.
        std::vector<uint8_t> pool(16 * 16);
        les_host_tier tier;
        tier.init(pool.data(), 16, 16);
        std::map<uint64_t, std::pair<double, uint64_t>> model; // key -> (score, last step)
        std::mt19937 random(5);
        uint64_t step = 0;
        for (int op = 0; op < 4000; ++op) {
            if (random() % 4 == 0) { tier.advance(); ++step; }
            const uint64_t key = random() % 40;
            const double vote = random() % 5 == 0 ? 0.0 : 1.0;
            const auto now = [&](const std::pair<double, uint64_t> & e) {
                return e.first * std::exp2(-double(step - e.second) / les_host_tier::kHalfLife);
            };
            double lowest = INFINITY;
            if (!model.count(key) && model.size() == 16) {
                for (const auto & item : model) lowest = std::min(lowest, now(item.second));
            }
            const bool hit = access(tier, key, vote);
            assert(hit == (model.count(key) == 1));
            if (!hit && model.size() == 16) {
                uint64_t evicted = UINT64_MAX;
                for (const auto & item : model) if (!held(tier, item.first)) evicted = item.first;
                assert(evicted != UINT64_MAX && now(model[evicted]) <= lowest + 1e-9);
                model.erase(evicted);
            }
            const double base = model.count(key) ? now(model[key]) : 0.0;
            model[key] = { base + vote, step };
            assert(std::fabs(tier.score({ 0, key }) - model[key].first) < 1e-9);
        }
    }
}

struct synthetic_experts {
    static constexpr int    n_expert = 24;
    static constexpr size_t base     = 4096 + 17;          // unaligned on purpose
    static const size_t     family_bytes[3];
    size_t stride = 0;
    std::filesystem::path path;
    std::vector<uint8_t> file;
    std::mutex mutex;
    FILE * fp = nullptr;
    std::atomic<int> reads{0};

    synthetic_experts() {
        stride = family_bytes[0] + family_bytes[1] + family_bytes[2] + 13;
        file.resize(base + n_expert * stride);
        std::mt19937 random(7);
        for (auto & byte : file) byte = (uint8_t) random();
        path = std::filesystem::temp_directory_path() / "test-les-expert-upload.bin";
        FILE * out = std::fopen(path.string().c_str(), "wb");
        assert(out);
        assert(std::fwrite(file.data(), 1, file.size(), out) == file.size());
        std::fclose(out);
        fp = std::fopen(path.string().c_str(), "rb");
        assert(fp);
    }
    ~synthetic_experts() {
        std::fclose(fp);
        std::filesystem::remove(path);
    }
    size_t family_offset(int f) const {
        size_t offset = 0;
        for (int i = 0; i < f; ++i) offset += family_bytes[i];
        return offset;
    }
    size_t span() const { return family_offset(3); }
    // Reads like an unbuffered handle: the 4 KiB-aligned superset, cut short at the end of the file.
    size_t read(uint64_t offset, uint8_t * dst, size_t n, size_t capacity) {
        std::lock_guard<std::mutex> lock(mutex);
        reads++;
        const uint64_t begin = offset / 4096 * 4096;
        const size_t length = (size_t) ((offset + n + 4095) / 4096 * 4096 - begin);
        assert(length <= capacity);
        const size_t got = (size_t) std::min<uint64_t>(length, file.size() - begin);
        if (std::fseek(fp, (long) begin, SEEK_SET) != 0 || std::fread(dst, 1, got, fp) != got ||
            got < offset - begin + n) {
            throw std::runtime_error("synthetic read failed");
        }
        return (size_t) (offset - begin);
    }
};
const size_t synthetic_experts::family_bytes[3] = { 1000, 1536, 777 };

static void test_slot_map_upload() {
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    assert(cpu);
    ggml_backend_t backend = ggml_backend_dev_init(cpu, nullptr);
    assert(backend);

    synthetic_experts experts;
    constexpr int n_slots = 15 + 6;  // recent + protected, as in a decode window
    ggml_init_params params = { 3 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);
    les_upload_family families[3];
    for (int f = 0; f < 3; ++f) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, (int64_t) synthetic_experts::family_bytes[f], n_slots);
        families[f] = { t, experts.family_offset(f), synthetic_experts::family_bytes[f] };
    }
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert(buffer);
    assert(!les_expert_uploader::required(families[0].tensor)); // CPU slots are written in place normally

    // Small tier: forces hits and evictions while the slot map runs.
    les_expert_uploader uploader(cpu, experts.span(), 0, 9, 2);
    assert(uploader.entries() == 9);
    assert(uploader.staging_entries() == 2 && uploader.staging_bytes() >= 2 * experts.span());

    les_protected_cache policy;
    policy.configure(15, n_slots, synthetic_experts::n_expert);
    std::vector<int32_t> slot_to_expert(n_slots, -1), expert_to_slot(synthetic_experts::n_expert, -1);
    std::vector<uint64_t> ages(n_slots, 0);
    uint64_t age = 0;
    std::mt19937 random(11);
    std::uniform_int_distribution<int> pick(0, synthetic_experts::n_expert - 1);

    auto install = [&](int32_t expert, int32_t slot) {
        const uint64_t offset = synthetic_experts::base + (uint64_t) expert * experts.stride;
        uploader.install(0, offset, experts.span(), families, 3, slot,
            [&](uint8_t * entry, size_t capacity) {
                assert(capacity >= experts.span() + les_expert_uploader::kAlign);
                assert((uintptr_t) entry % les_expert_uploader::kAlign == 0); // unbuffered reads land here
                return experts.read(offset, entry, experts.span(), capacity);
            });
    };
    auto check = [&](int32_t expert, int32_t slot) {
        for (int f = 0; f < 3; ++f) {
            std::vector<uint8_t> got(families[f].bytes);
            ggml_backend_tensor_get(families[f].tensor, got.data(), (size_t) slot * families[f].bytes, got.size());
            const uint8_t * want = experts.file.data() + synthetic_experts::base +
                                   (size_t) expert * experts.stride + families[f].span_offset;
            if (std::memcmp(got.data(), want, got.size()) != 0) {
                std::cerr << "mismatch expert " << expert << " slot " << slot << " family " << f << "\n";
                std::abort();
            }
        }
    };

    int installs = 0;
    for (int step = 0; step < 400; ++step) {
        std::vector<uint8_t> requested(synthetic_experts::n_expert, 0);
        std::vector<int32_t> routed;
        while ((int) routed.size() < 4) {
            const int e = pick(random) % (step % 3 == 0 ? synthetic_experts::n_expert : 10);
            if (!requested[e]) { requested[e] = 1; routed.push_back(e); }
        }
        policy.begin_step(requested);
        for (int32_t expert : routed) {
            int32_t slot = expert_to_slot[expert];
            if (slot >= 0) {
                policy.hit(slot, slot_to_expert, ages, requested, {});
            } else {
                slot = policy.miss(slot_to_expert, ages, requested, {});
                assert(slot >= 0);
                if (slot_to_expert[slot] >= 0) expert_to_slot[slot_to_expert[slot]] = -1;
                slot_to_expert[slot] = expert;
                expert_to_slot[expert] = slot;
                install(expert, slot);
                installs++;
            }
            ages[slot] = ++age;
        }
        for (int32_t expert : routed) check(expert, expert_to_slot[expert]);
    }
    // Every resident expert is still intact after all evictions.
    for (int32_t slot = 0; slot < n_slots; ++slot) {
        if (slot_to_expert[slot] >= 0) check(slot_to_expert[slot], slot);
    }
    assert(installs > 0);
    assert(uploader.tier_hits() > 0 && uploader.tier_misses() > 0);
    assert((int) uploader.tier_misses() == experts.reads.load());
    assert((uint64_t) installs == uploader.tier_hits() + uploader.tier_misses());
    std::cout << "slot map + RAM tier: " << installs << " installs, " << uploader.tier_hits() << " tier hits, "
              << uploader.tier_misses() << " reads\n";

    // Concurrent installs (demand + prefetch threads) into distinct slots, overlapping experts;
    // four threads share two staging buffers.
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t]() {
            for (int i = 0; i < 50; ++i) {
                const int32_t slot = t * 5 + (i % 5);
                install((t * 7 + i) % synthetic_experts::n_expert, slot);
            }
        });
    }
    for (auto & thread : threads) thread.join();
    for (int t = 0; t < 4; ++t) {
        for (int i = 45; i < 50; ++i) check((t * 7 + i) % synthetic_experts::n_expert, t * 5 + (i % 5));
    }

    // A failed read propagates and leaves the tier usable.
    bool threw = false;
    try {
        uploader.install(0, 999999, experts.span(), families, 3, 0,
            [](uint8_t *, size_t) -> size_t { throw std::runtime_error("read failed"); });
    } catch (const std::runtime_error &) {
        threw = true;
    }
    assert(threw);
    install(3, 0);
    check(3, 0);

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

// Prewarm beyond the VRAM windows: load into the RAM tier without an upload or hit/miss accounting.
static void test_preload() {
    {
        std::vector<uint8_t> memory(2 * 16);
        les_host_tier tier;
        tier.init(memory.data(), 16, 2);
        auto ref = tier.acquire({ 0, 1 }, 1.0, false);
        assert(!ref.hit);
        tier.publish(ref.index, 0);
        tier.release(ref.index);
        ref = tier.acquire({ 0, 1 }, 1.0, false);
        assert(ref.hit);
        tier.release(ref.index);
        assert(tier.hits() == 0 && tier.misses() == 0);
        ref = tier.acquire({ 0, 1 });
        assert(ref.hit && tier.hits() == 1);
        tier.release(ref.index);
    }

    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_t backend = ggml_backend_dev_init(cpu, nullptr);
    assert(backend);
    synthetic_experts experts;
    ggml_init_params params = { 3 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);
    les_upload_family families[3];
    for (int f = 0; f < 3; ++f) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, (int64_t) synthetic_experts::family_bytes[f], 4);
        families[f] = { t, experts.family_offset(f), synthetic_experts::family_bytes[f] };
    }
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert(buffer);

    les_expert_uploader uploader(cpu, experts.span(), 0, 6, 1);
    auto offset_of = [&](int32_t expert) { return synthetic_experts::base + (uint64_t) expert * experts.stride; };
    auto reader = [&](uint64_t offset) {
        return [&experts, offset](uint8_t * entry, size_t capacity) {
            return experts.read(offset, entry, experts.span(), capacity);
        };
    };
    auto preload = [&](int32_t expert) {
        return uploader.preload(0, offset_of(expert), experts.span(), reader(offset_of(expert)));
    };
    auto install = [&](int32_t expert, int32_t slot) {
        return uploader.install(0, offset_of(expert), experts.span(), families, 3, slot, reader(offset_of(expert)));
    };
    auto check = [&](int32_t expert, int32_t slot) {
        for (int f = 0; f < 3; ++f) {
            std::vector<uint8_t> got(families[f].bytes);
            ggml_backend_tensor_get(families[f].tensor, got.data(), (size_t) slot * families[f].bytes, got.size());
            assert(std::memcmp(got.data(), experts.file.data() + offset_of(expert) + families[f].span_offset,
                               got.size()) == 0);
        }
    };

    // Prewarm rank scores: expert 0 is the best ranked (1), expert 5 the worst (1/6).
    for (int32_t expert = 0; expert < 6; ++expert) {
        assert(uploader.preload(0, offset_of(expert), experts.span(), reader(offset_of(expert)), (6.0 - expert) / 6));
    }
    assert(std::fabs(uploader.tier_score(0, offset_of(5)) - 1.0 / 6) < 1e-12);
    assert(!preload(3));                                        // already held: no read, score + 1
    assert(experts.reads == 6 && uploader.uploaded_bytes() == 0);
    assert(uploader.tier_hits() == 0 && uploader.tier_misses() == 0);

    assert(!install(2, 0));                                     // a tier hit: no read
    check(2, 0);
    assert(experts.reads == 6 && uploader.tier_hits() == 1);
    assert(install(10, 1));                                     // evicts expert 5, the lowest score
    check(10, 1);
    assert(!install(0, 2) && !install(4, 3));                   // best-ranked ids survived
    check(0, 2);
    check(4, 3);
    assert(install(5, 0) && experts.reads == 8);
    check(5, 0);

    // A failed read propagates and leaves the tier usable; invalid spans are rejected.
    bool threw = false;
    try {
        uploader.preload(0, 999999, experts.span(), [](uint8_t *, size_t) -> size_t { throw std::runtime_error("read failed"); });
    } catch (const std::runtime_error &) {
        threw = true;
    }
    assert(threw);
    assert(preload(11));
    for (size_t span : { size_t(0), uploader.entry_bytes() }) {
        threw = false;
        try {
            uploader.preload(0, 0, span, reader(0));
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        assert(threw);
    }
    std::cout << "RAM tier preload: " << experts.reads.load() << " reads, " << uploader.tier_hits() << " tier hits\n";

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

// LLAMA_MOE_UPLOAD_PIPELINE: batches keep copies in flight per caller; slots are complete after finish().
// The CPU backend copies synchronously and has no events, so this checks the staging pool, the batch
// bookkeeping, the tier references and the bytes, not device-side overlap.
static void test_pipelined_upload() {
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_t backend = ggml_backend_dev_init(cpu, nullptr);
    assert(backend);
    synthetic_experts experts;
    constexpr int n_threads = 6, slots_per_thread = 8, n_slots = n_threads * slots_per_thread;
    ggml_init_params params = { 3 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);
    les_upload_family families[3];
    for (int f = 0; f < 3; ++f) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, (int64_t) synthetic_experts::family_bytes[f], n_slots);
        families[f] = { t, experts.family_offset(f), synthetic_experts::family_bytes[f] };
    }
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert(buffer);
    auto offset_of = [&](int32_t expert) { return synthetic_experts::base + (uint64_t) expert * experts.stride; };
    auto reader = [&](int32_t expert) {
        return [&experts, expert, offset = offset_of(expert)](uint8_t * entry, size_t capacity) {
            return experts.read(offset, entry, experts.span(), capacity);
        };
    };
    auto check = [&](int32_t expert, int32_t slot) {
        for (int f = 0; f < 3; ++f) {
            std::vector<uint8_t> got(families[f].bytes);
            ggml_backend_tensor_get(families[f].tensor, got.data(), (size_t) slot * families[f].bytes, got.size());
            if (std::memcmp(got.data(), experts.file.data() + offset_of(expert) + families[f].span_offset, got.size()) != 0) {
                std::cerr << "pipelined mismatch expert " << expert << " slot " << slot << " family " << f << "\n";
                std::abort();
            }
        }
    };

    bool threw = false;
    try { les_expert_uploader bad(cpu, experts.span(), 0, 9, 2, 1); } catch (const std::invalid_argument &) { threw = true; }
    assert(threw);                                              // depth 1 would be no pipeline

    {
        // Deterministic reuse: a full batch (depth 2) and an empty pool both recycle the batch's oldest buffer.
        les_expert_uploader small(cpu, experts.span(), 0, 9, 2, 2);
        les_expert_uploader::batch a(small), b(small);
        small.install(0, offset_of(0), experts.span(), families, 3, 0, reader(0), 1.0, &a);
        small.install(0, offset_of(1), experts.span(), families, 3, 1, reader(1), 1.0, &a);
        assert(small.staging_available() == 0);
        small.install(0, offset_of(2), experts.span(), families, 3, 2, reader(2), 1.0, &a); // depth reached
        a.finish();
        assert(small.staging_available() == 2);
        small.install(0, offset_of(3), experts.span(), families, 3, 3, reader(3), 1.0, &a);
        small.install(0, offset_of(4), experts.span(), families, 3, 4, reader(4), 1.0, &b);
        small.install(0, offset_of(5), experts.span(), families, 3, 5, reader(5), 1.0, &a); // pool empty
        assert(small.staging_available() == 0);
        a.finish();
        b.finish();
        assert(small.staging_available() == 2 && small.tier_referenced() == 0);
        for (int32_t e = 0; e < 6; ++e) check(e, e);
        experts.reads = 0;
    }

    // Fewer staging buffers (5) than threads x depth (12): batches wait for the pool or reuse their own oldest.
    les_expert_uploader uploader(cpu, experts.span(), 0, 9, 5, 2);
    assert(uploader.pipeline_depth() == 2 && !uploader.pipeline_events()); // the CPU device has no events
    std::atomic<int> installs{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < n_threads; ++t) {
        threads.emplace_back([&, t]() {
            std::mt19937 random(100 + t);
            for (int round = 0; round < 6; ++round) {
                std::vector<int32_t> last(slots_per_thread, -1);
                {
                    les_expert_uploader::batch batch(uploader);
                    for (int i = 0; i < 20; ++i) {
                        const int32_t slot = t * slots_per_thread + int(random() % slots_per_thread);
                        const int32_t expert = int32_t(random() % synthetic_experts::n_expert);
                        uploader.install(0, offset_of(expert), experts.span(), families, 3, slot, reader(expert), 1.0, &batch);
                        last[slot - t * slots_per_thread] = expert;
                        installs++;
                    }
                    if (round % 2) batch.finish();              // explicit finish, then the destructor's no-op
                }
                for (int i = 0; i < slots_per_thread; ++i) if (last[i] >= 0) check(last[i], t * slots_per_thread + i);
            }
        });
    }
    for (auto & thread : threads) thread.join();
    assert(uploader.staging_available() == uploader.staging_entries() && uploader.tier_referenced() == 0);
    assert((uint64_t) installs.load() == uploader.tier_hits() + uploader.tier_misses());
    assert((int) uploader.tier_misses() == experts.reads.load());
    assert(uploader.uploaded_bytes() == (uint64_t) installs.load() * experts.span());

    // A failed read in the middle of a batch: the earlier and later installs complete, nothing stays
    // referenced or taken, and the failed span loads on the next request.
    {
        les_expert_uploader::batch batch(uploader);
        for (int32_t slot = 0; slot < 3; ++slot) {
            uploader.install(0, offset_of(slot), experts.span(), families, 3, slot, reader(slot), 1.0, &batch);
        }
        threw = false;
        try {
            uploader.install(1, offset_of(20), experts.span(), families, 3, 3, // file 1: not in the tier yet
                [](uint8_t *, size_t) -> size_t { throw std::runtime_error("read failed"); }, 1.0, &batch);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        assert(threw && uploader.tier_referenced() == 0);
        for (int32_t slot = 4; slot < 6; ++slot) {
            uploader.install(0, offset_of(slot), experts.span(), families, 3, slot, reader(slot), 1.0, &batch);
        }
        batch.finish();
        for (int32_t slot : { 0, 1, 2, 4, 5 }) check(slot, slot);
        assert(uploader.staging_available() == uploader.staging_entries() && uploader.tier_referenced() == 0);
        const int reads = experts.reads.load();
        assert(uploader.install(1, offset_of(20), experts.span(), families, 3, 3, reader(20), 1.0, &batch));
        assert(experts.reads == reads + 1);
    }
    check(20, 3);
    assert(uploader.staging_available() == uploader.staging_entries());

    // A batch belongs to one uploader; without a pipeline depth a batch installs synchronously.
    les_expert_uploader plain(cpu, experts.span(), 0, 6, 1);
    {
        les_expert_uploader::batch other(uploader);
        threw = false;
        try {
            plain.install(0, offset_of(1), experts.span(), families, 3, 7, reader(1), 1.0, &other);
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        assert(threw);
        les_expert_uploader::batch own(plain);
        plain.install(0, offset_of(2), experts.span(), families, 3, 7, reader(2), 1.0, &own);
        check(2, 7);                                            // complete before finish()
        assert(plain.staging_available() == 1 && plain.tier_referenced() == 0);
    }
    std::cout << "pipelined uploads: " << installs.load() << " installs from " << n_threads << " threads, "
              << uploader.tier_hits() << " tier hits, " << uploader.tier_misses() << " reads\n";

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

int main() {
    ggml_backend_load_all();
    test_tier_policy();
    test_tier_concurrent_load();
    test_tier_scores();
    test_slot_map_upload();
    test_preload();
    test_pipelined_upload();
    std::cout << "test-les-expert-upload: OK\n";
    return 0;
}
