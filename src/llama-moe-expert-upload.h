#pragma once

// Expert uploads into slot tensors that the CPU cannot write directly (VRAM on HIP/CUDA).
// See docs/les/hip-expert-slots.md. Metal slots are host-visible and never use this.
//
// The RAM tier is ordinary pageable memory, so it can be large. Each upload copies the span from
// its tier entry into a small pinned staging buffer and sends that to the device on the copy
// stream. By default every install waits for its copy. With a pipeline depth (LLAMA_MOE_UPLOAD_PIPELINE)
// a caller's installs go through a `batch`: each staging buffer carries an event, the next install's
// read and staging copy run while the previous copy is on the bus, and the caller waits once.

#include "ggml-backend.h"
#include "llama-moe-host-tier.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <vector>

// Test only: LLAMA_MOE_DEBUG_FORCE_UPLOAD=1 treats host-memory slots (CPU backend) as device slots,
// so the uploader, RAM tier, staging pool and VRAM budget run without a GPU (tests/test-moeshift-e2e.py).
// Like LLAMA_MOE_SKIP_READ it is a diagnostic, not a tuning key: the router does not pass it to
// workers and Metal builds ignore it.
bool les_debug_force_upload();

struct les_upload_family {
    ggml_tensor * tensor = nullptr; // slot tensor (may be a view of a shared base)
    size_t span_offset   = 0;       // offset of this family inside the packed expert span
    size_t bytes         = 0;       // bytes per expert (= slot stride of the tensor)
};

class les_expert_uploader {
public:
    // Sector size assumed for unbuffered reads; entries leave room for an aligned superset.
    static constexpr size_t kAlign = 4096;

    // Reads one span into `entry` (capacity `entry_bytes`) and returns the span's offset in it.
    using read_fn = std::function<size_t(uint8_t * entry, size_t entry_bytes)>;

    // True when the CPU cannot write `tensor` in place and uploads are required (or forced for tests).
    static bool required(const ggml_tensor * tensor);

    // `max_span`: largest packed expert span. `ram_bytes`: requested tier size (pageable); raised
    // to `min_entries` entries when smaller. `staging_entries`: pinned upload buffers, one per
    // concurrent uploader (`pipeline_depth` per batch); more callers wait for a free one.
    // `pipeline_depth`: 0 = every install waits for its copy; >= 2 = a batch keeps up to that many
    // copies in flight.
    les_expert_uploader(ggml_backend_dev_t dev, size_t max_span, size_t ram_bytes, size_t min_entries,
                        size_t staging_entries, int pipeline_depth = 0);
    ~les_expert_uploader();

    les_expert_uploader(const les_expert_uploader &) = delete;
    les_expert_uploader & operator=(const les_expert_uploader &) = delete;

    // One caller's pipelined installs; one batch per thread. An install through a batch returns once
    // its copy is queued; finish() (or the destructor) waits for all of them and returns the staging
    // buffers. The slots are complete only after finish(). Without a pipeline depth installs through
    // a batch wait for their copy, as without one.
    class batch {
    public:
        explicit batch(les_expert_uploader & owner) : owner(owner) {}
        ~batch() { finish(); }
        batch(const batch &) = delete;
        batch & operator=(const batch &) = delete;
        void finish();
        const les_expert_uploader & uploader() const { return owner; }
    private:
        friend class les_expert_uploader;
        les_expert_uploader & owner;
        std::vector<int> in_flight; // staging buffers with queued copies, oldest first
    };

    // Places the expert span (`file`, `offset`, `span` bytes) into `slot` of every family.
    // Reads it with `read` unless the RAM tier holds it. Returns true when it was read.
    // `vote` is the tier score it adds: 1 in decode, 0 in prompt processing (see les_host_tier).
    // Without `pipeline` the upload has completed when this returns; with it, after pipeline->finish().
    // Thread-safe.
    bool install(uint32_t file, uint64_t offset, size_t span,
                 const les_upload_family * families, int n_families, int32_t slot,
                 const read_fn & read, double vote = 1.0, batch * pipeline = nullptr);

    // Loads the span into the RAM tier without uploading it (prewarm beyond the VRAM windows)
    // and adds `score` to its tier score. Returns true when it was read, false when the tier
    // already held it. Not counted in tier_hits() or tier_misses(). Thread-safe.
    bool preload(uint32_t file, uint64_t offset, size_t span, const read_fn & read, double score = 1.0);

    // Starts a decode step for the tier's score decay.
    void advance_step() { tier.advance(); }

    ggml_backend_dev_t device() const { return dev; }
    size_t entries() const { return tier.capacity(); }
    size_t entry_bytes() const { return tier.entry_size(); }
    size_t pool_bytes() const { return tier.capacity() * tier.entry_size(); }
    size_t staging_entries() const { return n_staging; }
    size_t staging_bytes() const { return n_staging * staging_stride; }
    bool pinned() const { return staging_pinned; } // staging; the tier itself is pageable
    int pipeline_depth() const { return depth; }
    bool pipeline_events() const { return !events.empty(); } // false: a wait synchronizes the copy stream
    size_t staging_available() {
        std::lock_guard<std::mutex> lock(staging_mutex);
        return staging_free.size();
    }
    size_t tier_referenced() const { return tier.referenced(); }
    uint64_t tier_hits() const { return tier.hits(); }
    uint64_t tier_misses() const { return tier.misses(); }
    double tier_score(uint32_t file, uint64_t offset) const { return tier.score({ file, offset }); }
    uint64_t uploaded_bytes() const { return n_uploaded.load(std::memory_order_relaxed); }

private:
    les_host_tier::ref load(uint32_t file, uint64_t offset, size_t span, const read_fn & read, double vote,
                            bool counted);
    void upload(const uint8_t * span, size_t span_bytes, const les_upload_family * families, int n_families,
                int32_t slot);
    void enqueue(int stage, const les_upload_family * families, int n_families, int32_t slot);
    void wait_copy(int stage);
    int take_staging(bool wait);
    void give_staging(int stage);

    ggml_backend_dev_t dev = nullptr;
    ggml_backend_t copy = nullptr;              // second backend instance: its own stream on HIP/CUDA
    uint8_t * bulk = nullptr;                   // tier memory, pageable, kAlign-aligned
    ggml_backend_buffer_t staging = nullptr;    // pinned upload buffers (pageable if pinning fails)
    size_t n_staging = 0;
    size_t staging_stride = 0;
    bool staging_pinned = false;
    int depth = 0;
    std::vector<uint8_t *> staging_data;
    std::vector<ggml_backend_event_t> events;   // one per staging buffer when pipelined and supported
    std::vector<int> staging_free;
    std::mutex staging_mutex;
    std::condition_variable staging_cv;
    les_host_tier tier;
    std::mutex copy_mutex;
    std::atomic<uint64_t> n_uploaded{0};
};
