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
                                         size_t min_entries, size_t staging_entries, int pipeline_depth)
    : dev(dev), depth(pipeline_depth) {
    if (!dev || max_span == 0 || min_entries == 0 || staging_entries == 0 || pipeline_depth == 1 ||
            pipeline_depth < 0) {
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
        staging_data.push_back(base + i * staging_stride);
        staging_free.push_back((int) i);
    }
    // Pipelined uploads wait for one staging buffer's copy through its event. Without events (the CPU
    // backend, or a build without them) a wait synchronizes the whole copy stream instead.
    for (size_t i = 0; depth > 0 && i < n_staging; ++i) {
        ggml_backend_event_t event = ggml_backend_event_new(dev);
        if (!event) {
            for (ggml_backend_event_t e : events) ggml_backend_event_free(e);
            events.clear();
            break;
        }
        events.push_back(event);
    }
    tier.init(bulk, entry_bytes, n_entries);
}

les_expert_uploader::~les_expert_uploader() {
    if (copy) {
        ggml_backend_synchronize(copy);
        ggml_backend_free(copy);
    }
    for (ggml_backend_event_t event : events) {
        ggml_backend_event_free(event);
    }
    if (staging) {
        ggml_backend_buffer_free(staging);
    }
    llama_pio_free(bulk);
}

int les_expert_uploader::take_staging(bool wait) {
    std::unique_lock<std::mutex> lock(staging_mutex);
    if (wait) {
        staging_cv.wait(lock, [&] { return !staging_free.empty(); });
    } else if (staging_free.empty()) {
        return -1;
    }
    const int stage = staging_free.back();
    staging_free.pop_back();
    return stage;
}

void les_expert_uploader::give_staging(int stage) {
    std::lock_guard<std::mutex> lock(staging_mutex);
    staging_free.push_back(stage);
    staging_cv.notify_one();
}

// Queues the device copies of one staging buffer and, when pipelined, records its event.
void les_expert_uploader::enqueue(int stage, const les_upload_family * families, int n_families, int32_t slot) {
    const uint8_t * data = staging_data[(size_t) stage];
    std::lock_guard<std::mutex> lock(copy_mutex);
    size_t bytes = 0;
    for (int i = 0; i < n_families; ++i) {
        const les_upload_family & family = families[i];
        ggml_backend_tensor_set_async(copy, family.tensor, data + family.span_offset,
                                      (size_t) slot * family.bytes, family.bytes);
        bytes += family.bytes;
    }
    if (!events.empty()) {
        ggml_backend_event_record(events[(size_t) stage], copy);
    }
    n_uploaded.fetch_add(bytes, std::memory_order_relaxed);
}

// Waits until the copies queued from `stage` (and everything queued before them) are done.
void les_expert_uploader::wait_copy(int stage) {
    if (!events.empty()) {
        ggml_backend_event_synchronize(events[(size_t) stage]);
    } else {
        ggml_backend_synchronize(copy);
    }
}

void les_expert_uploader::upload(const uint8_t * span, size_t span_bytes, const les_upload_family * families,
                                 int n_families, int32_t slot) {
    const int stage = take_staging(true);
    // Callers copy into their own staging buffers in parallel; the device copies are serialized.
    std::memcpy(staging_data[(size_t) stage], span, span_bytes);
    try {
        std::lock_guard<std::mutex> lock(copy_mutex);
        size_t bytes = 0;
        for (int i = 0; i < n_families; ++i) {
            const les_upload_family & family = families[i];
            ggml_backend_tensor_set_async(copy, family.tensor, staging_data[(size_t) stage] + family.span_offset,
                                          (size_t) slot * family.bytes, family.bytes);
            bytes += family.bytes;
        }
        // Completed before the caller publishes the slot or returns slot IDs to the graph.
        ggml_backend_synchronize(copy);
        n_uploaded.fetch_add(bytes, std::memory_order_relaxed);
    } catch (...) {
        give_staging(stage);
        throw;
    }
    give_staging(stage);
}

void les_expert_uploader::batch::finish() {
    if (in_flight.empty()) {
        return;
    }
    // One stream: the newest copy completes after the older ones.
    owner.wait_copy(in_flight.back());
    for (int stage : in_flight) {
        owner.give_staging(stage);
    }
    in_flight.clear();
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
                                  const read_fn & read, double vote, batch * pipeline) {
    if (n_families <= 0 || slot < 0 || span + kAlign > tier.entry_size()) {
        throw std::invalid_argument("les_expert_uploader: invalid install request");
    }
    for (int i = 0; i < n_families; ++i) {
        const les_upload_family & family = families[i];
        if (!family.tensor || family.span_offset + family.bytes > span) {
            throw std::invalid_argument("les_expert_uploader: family outside the expert span");
        }
    }
    if (pipeline && &pipeline->owner != this) {
        throw std::invalid_argument("les_expert_uploader: batch of another uploader");
    }
    // The read (on a tier miss) runs while this batch's earlier copies are on the bus.
    const les_host_tier::ref entry = load(file, offset, span, read, vote, true);
    if (pipeline && depth > 0) {
        int stage = -1;
        try {
            // A free buffer, else this batch's oldest once its copy is done. A batch waits for the
            // pool only while it holds no buffer, so batches never wait for each other's buffers.
            if (pipeline->in_flight.size() < (size_t) depth) {
                stage = take_staging(pipeline->in_flight.empty());
            }
            if (stage < 0) {
                stage = pipeline->in_flight.front();
                pipeline->in_flight.erase(pipeline->in_flight.begin());
                wait_copy(stage);
            }
            std::memcpy(staging_data[(size_t) stage], entry.data + entry.lead, span);
        } catch (...) {
            if (stage >= 0) give_staging(stage);
            tier.release(entry.index);
            throw;
        }
        // The staging buffer holds the span now: the tier entry is free before the copy completes.
        tier.release(entry.index);
        try {
            enqueue(stage, families, n_families, slot);
        } catch (...) {
            // Part of the span may be queued: let it finish before the buffer is reused.
            ggml_backend_synchronize(copy);
            give_staging(stage);
            throw;
        }
        pipeline->in_flight.push_back(stage);
        return !entry.hit;
    }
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
