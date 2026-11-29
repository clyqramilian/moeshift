#pragma once

// Expert uploads into slot tensors that the CPU cannot write directly (VRAM on HIP/CUDA).
// See docs/les/hip-expert-slots.md. Metal slots are host-visible and never use this.

#include "ggml-backend.h"
#include "llama-moe-host-tier.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>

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

    // True when the CPU cannot write `tensor` in place and uploads are required.
    static bool required(const ggml_tensor * tensor);

    // `max_span`: largest packed expert span. `ram_bytes`: requested tier size; raised to
    // `min_entries` entries when smaller.
    les_expert_uploader(ggml_backend_dev_t dev, size_t max_span, size_t ram_bytes, size_t min_entries);
    ~les_expert_uploader();

    les_expert_uploader(const les_expert_uploader &) = delete;
    les_expert_uploader & operator=(const les_expert_uploader &) = delete;

    // Places the expert span (`file`, `offset`, `span` bytes) into `slot` of every family.
    // Reads it with `read` unless the RAM tier holds it. Returns true when it was read.
    // The upload has completed when this returns. Thread-safe.
    bool install(uint32_t file, uint64_t offset, size_t span,
                 const les_upload_family * families, int n_families, int32_t slot,
                 const read_fn & read);

    // Loads the span into the RAM tier without uploading it (prewarm beyond the VRAM windows).
    // Returns true when it was read, false when the tier already held it. The access is not
    // counted in tier_hits() or tier_misses(); it becomes the most recently used entry. Thread-safe.
    bool preload(uint32_t file, uint64_t offset, size_t span, const read_fn & read);

    ggml_backend_dev_t device() const { return dev; }
    size_t entries() const { return tier.capacity(); }
    size_t entry_bytes() const { return tier.entry_size(); }
    size_t pool_bytes() const { return tier.capacity() * tier.entry_size(); }
    bool pinned() const { return host_pinned; }
    uint64_t tier_hits() const { return tier.hits(); }
    uint64_t tier_misses() const { return tier.misses(); }
    uint64_t uploaded_bytes() const { return n_uploaded.load(std::memory_order_relaxed); }

private:
    les_host_tier::ref load(uint32_t file, uint64_t offset, size_t span, const read_fn & read, bool counted);
    void upload(const uint8_t * span, const les_upload_family * families, int n_families, int32_t slot);

    ggml_backend_dev_t dev = nullptr;
    ggml_backend_t copy = nullptr;            // second backend instance: its own stream on HIP/CUDA
    ggml_backend_buffer_t pool = nullptr;     // tier memory
    bool host_pinned = false;
    les_host_tier tier;
    std::mutex copy_mutex;
    std::atomic<uint64_t> n_uploaded{0};
};
