#include "llama-moe-expert-upload.h"
#include "llama-pio.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

static size_t les_align_up(size_t value, size_t align) {
    return (value + align - 1) / align * align;
}

bool les_debug_force_upload() {
#ifdef GGML_USE_METAL
    return false;
#else
    static const bool force = [] {
        const char * value = std::getenv("LLAMA_MOE_DEBUG_FORCE_UPLOAD");
        return value && *value && *value != '0';
    }();
    return force;
#endif
}

bool les_expert_uploader::required(const ggml_tensor * tensor) {
    const ggml_backend_buffer_t buffer = tensor && tensor->view_src ? tensor->view_src->buffer
                                                                    : (tensor ? tensor->buffer : nullptr);
    return buffer != nullptr && (!ggml_backend_buffer_is_host(buffer) || les_debug_force_upload());
}

les_expert_uploader::les_expert_uploader(ggml_backend_dev_t dev, size_t max_span, size_t ram_bytes,
                                         size_t min_entries, size_t staging_entries) : dev(dev) {
    if (!dev || max_span == 0 || min_entries == 0 || staging_entries == 0) {
        throw std::invalid_argument("les_expert_uploader: invalid device or span");
    }
    // Room for an aligned superset of the span when reads bypass the OS cache.
    const size_t entry_bytes = les_align_up(max_span, kAlign) + kAlign;
    const size_t n_entries = std::max(min_entries, ram_bytes / entry_bytes);

    copy = ggml_backend_dev_init(dev, nullptr);
    if (!copy) {
        throw std::runtime_error(std::string("MoE expert upload: cannot create a copy backend on ") +
                                 ggml_backend_dev_name(dev));
    }

    // Pinning many GiB starves the rest of the system, so only the staging buffers are pinned.
    bulk = (uint8_t *) llama_pio_alloc(n_entries * entry_bytes, kAlign);
    if (!bulk) {
        ggml_backend_free(copy);
        throw std::runtime_error("MoE RAM tier: failed to allocate " +
                                 std::to_string((n_entries * entry_bytes) >> 20) + " MiB");
    }
    n_staging = staging_entries;
    staging_stride = les_align_up(max_span, kAlign);
    ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
    ggml_backend_buffer_type_t buft = host_buft ? host_buft : ggml_backend_cpu_buffer_type();
    staging = ggml_backend_buft_alloc_buffer(buft, n_staging * staging_stride + kAlign);
    if (!staging) {
        llama_pio_free(bulk);
        ggml_backend_free(copy);
        throw std::runtime_error("MoE RAM tier: failed to allocate the upload staging buffers");
    }
    // The CUDA/HIP host buffer type falls back to pageable CPU memory when pinning fails.
    staging_pinned = host_buft != nullptr && ggml_backend_buffer_get_type(staging) == host_buft;
    uint8_t * base = (uint8_t *) les_align_up((size_t) ggml_backend_buffer_get_base(staging), kAlign);
    for (size_t i = 0; i < n_staging; ++i) {
        staging_free.push_back(base + i * staging_stride);
    }
    tier.init(bulk, entry_bytes, n_entries);
}

les_expert_uploader::~les_expert_uploader() {
    if (copy) {
        ggml_backend_synchronize(copy);
        ggml_backend_free(copy);
    }
    if (staging) {
        ggml_backend_buffer_free(staging);
    }
    llama_pio_free(bulk);
}

void les_expert_uploader::upload(const uint8_t * span, size_t span_bytes, const les_upload_family * families,
                                 int n_families, int32_t slot) {
    uint8_t * stage = nullptr;
    {
        std::unique_lock<std::mutex> lock(staging_mutex);
        staging_cv.wait(lock, [&] { return !staging_free.empty(); });
        stage = staging_free.back();
        staging_free.pop_back();
    }
    // Callers copy into their own staging buffers in parallel; the device copies are serialized.
    std::memcpy(stage, span, span_bytes);
    try {
        std::lock_guard<std::mutex> lock(copy_mutex);
        size_t bytes = 0;
        for (int i = 0; i < n_families; ++i) {
            const les_upload_family & family = families[i];
            ggml_backend_tensor_set_async(copy, family.tensor, stage + family.span_offset,
                                          (size_t) slot * family.bytes, family.bytes);
            bytes += family.bytes;
        }
        // Completed before the caller publishes the slot or returns slot IDs to the graph.
        ggml_backend_synchronize(copy);
        n_uploaded.fetch_add(bytes, std::memory_order_relaxed);
    } catch (...) {
        std::lock_guard<std::mutex> lock(staging_mutex);
        staging_free.push_back(stage);
        staging_cv.notify_one();
        throw;
    }
    std::lock_guard<std::mutex> lock(staging_mutex);
    staging_free.push_back(stage);
    staging_cv.notify_one();
}

// Returns a referenced tier entry that holds the span, reading it on a miss.
les_host_tier::ref les_expert_uploader::load(uint32_t file, uint64_t offset, size_t span, const read_fn & read,
                                             double vote, bool counted) {
    les_host_tier::ref entry = tier.acquire({ file, offset }, vote, counted);
    if (!entry.hit) {
        try {
            entry.lead = read(entry.data, tier.entry_size());
            if (entry.lead + span > tier.entry_size()) {
                throw std::runtime_error("MoE expert read exceeded its RAM tier entry");
            }
        } catch (...) {
            tier.abandon(entry.index);
            throw;
        }
        tier.publish(entry.index, entry.lead);
    }
    return entry;
}

bool les_expert_uploader::install(uint32_t file, uint64_t offset, size_t span,
                                  const les_upload_family * families, int n_families, int32_t slot,
                                  const read_fn & read, double vote) {
    if (n_families <= 0 || slot < 0 || span + kAlign > tier.entry_size()) {
        throw std::invalid_argument("les_expert_uploader: invalid install request");
    }
    for (int i = 0; i < n_families; ++i) {
        const les_upload_family & family = families[i];
        if (!family.tensor || family.span_offset + family.bytes > span) {
            throw std::invalid_argument("les_expert_uploader: family outside the expert span");
        }
    }
    const les_host_tier::ref entry = load(file, offset, span, read, vote, true);
    try {
        upload(entry.data + entry.lead, span, families, n_families, slot);
    } catch (...) {
        tier.release(entry.index);
        throw;
    }
    tier.release(entry.index);
    return !entry.hit;
}

bool les_expert_uploader::preload(uint32_t file, uint64_t offset, size_t span, const read_fn & read,
                                  double score) {
    if (span == 0 || span + kAlign > tier.entry_size()) {
        throw std::invalid_argument("les_expert_uploader: invalid preload request");
    }
    const les_host_tier::ref entry = load(file, offset, span, read, score, false);
    tier.release(entry.index);
    return !entry.hit;
}
