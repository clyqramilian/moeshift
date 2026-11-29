#import "ggml-metal-context.h"

#import "ggml-impl.h"
#import "ggml-backend-impl.h"

#import "ggml-metal-impl.h"
#import "ggml-metal-common.h"
#import "ggml-metal-ops.h"

#import <Foundation/Foundation.h>

#import <Metal/Metal.h>

#include "bridge.h"

#include <time.h>

#undef MIN
#undef MAX
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))

// max number of MTLCommandBuffer used to submit a graph for processing
#define GGML_METAL_MAX_COMMAND_BUFFERS 8

struct ggml_metal_command_buffer {
    id<MTLCommandBuffer> obj;
};

struct ggml_metal {
    char name[128];

    ggml_metal_device_t  dev;
    ggml_metal_library_t lib;

    ggml_metal_event_t ev_cpy; // for async copies

    dispatch_queue_t d_queue;

    // additional, inference-time compiled pipelines
    ggml_metal_pipelines_t pipelines_ext;

    bool use_fusion;
    bool use_concurrency;
    bool use_graph_optimize;

    int debug_graph;
    int debug_fusion;

    // how many times a given op was fused
    uint64_t fuse_cnt[GGML_OP_COUNT];

    // capture state
    int capture_compute;
    bool capture_started;

    id<MTLCaptureScope> capture_scope;

    // command buffer state
    int n_cb;           // number of extra threads used to submit the command buffers
    int n_nodes_0;      // number of nodes submitted by the main thread
    int n_nodes_1;      // remaining number of nodes submitted by the n_cb threads
    int n_nodes_per_cb;

    struct ggml_cgraph * gf;

    // the callback given to the thread pool
    void (^encode_async)(size_t ith);

    // n_cb command buffers + 1 used by the main thread
    struct ggml_metal_command_buffer cmd_bufs[GGML_METAL_MAX_COMMAND_BUFFERS + 1];

    // extra command buffers for things like getting, setting and copying tensors
    NSMutableArray * cmd_bufs_ext;

    // the last command buffer queued into the Metal queue with operations relevant to the current Metal backend
    id<MTLCommandBuffer> cmd_buf_last;

    // abort ggml_metal_graph_compute if callback returns true
    ggml_abort_callback abort_callback;
    void *              abort_callback_data;

    // error state - set when a command buffer fails during synchronize
    // once set, graph_compute will return GGML_STATUS_FAILED until the backend is recreated
    bool has_error;

    // MoEShift decode handoff (experimental, docs/les/decode-handoff.md); events are created on first use
    id<MTLSharedEvent> handoff_done; // GPU -> CPU: the work queued before a handoff host split completed
    id<MTLSharedEvent> handoff_gate; // CPU -> GPU: the inputs of the gated prefix have been written
    uint64_t handoff_done_value;
    uint64_t handoff_gate_value;
    struct ggml_cgraph * handoff_gf; // non-NULL while a gated prefix waits; its remaining nodes are not submitted
    int handoff_n_prefix;

    // MoEShift GPU slot lookup (experimental, docs/les/gpu-slot-lookup.md); created on first use
    id<MTLSharedEvent> host_event; // GPU -> host thread: the graph reached host op number `value`
    uint64_t host_value;
    dispatch_queue_t host_queue;   // serial: runs the host ops of a graph in graph order
    int host_cancel;               // set by synchronize after the GPU finished (atomic access)
    int host_failed;               // a host op never got its GPU signal (atomic access)
};

ggml_metal_t ggml_metal_init(ggml_metal_device_t dev) {
    GGML_LOG_INFO("%s: allocating\n", __func__);

#if TARGET_OS_OSX && !GGML_METAL_NDEBUG
    // Show all the Metal device instances in the system
    NSArray * devices = MTLCopyAllDevices();
    for (id<MTLDevice> device in devices) {
        GGML_LOG_INFO("%s: found device: %s\n", __func__, [[device name] UTF8String]);
    }
    [devices release]; // since it was created by a *Copy* C method
#endif

    // init context
    ggml_metal_t res = calloc(1, sizeof(struct ggml_metal));

    id<MTLDevice> device = ggml_metal_device_get_obj(dev);

    GGML_LOG_INFO("%s: picking default device: %s\n", __func__, [[device name] UTF8String]);

    // TODO: would it be better to have one queue for the backend and one queue for the device?
    //       the graph encoders and async ops would use the backend queue while the sync ops would use the device queue?
    //res->queue = [device newCommandQueue]; [TAG_QUEUE_PER_BACKEND]
    id<MTLCommandQueue> queue = ggml_metal_device_get_queue(dev);
    if (queue == nil) {
        GGML_LOG_ERROR("%s: error: failed to create command queue\n", __func__);
        return NULL;
    }

    res->dev = dev;
    res->lib = ggml_metal_device_get_library(dev);
    if (res->lib == NULL) {
        GGML_LOG_WARN("%s: the device does not have a precompiled Metal library - this is unexpected\n", __func__);
        GGML_LOG_WARN("%s: will try to compile it on the fly\n", __func__);

        res->lib = ggml_metal_library_init(dev);
        if (res->lib == NULL) {
            GGML_LOG_ERROR("%s: error: failed to initialize the Metal library\n", __func__);

            free(res);

            return NULL;
        }
    }

    res->ev_cpy = ggml_metal_device_event_init(dev);

    const struct ggml_metal_device_props * props_dev = ggml_metal_device_get_props(dev);

    snprintf(res->name, sizeof(res->name), "%s", props_dev->name);

    res->d_queue = dispatch_queue_create("ggml-metal", DISPATCH_QUEUE_CONCURRENT);

    res->use_fusion      = getenv("GGML_METAL_FUSION_DISABLE") == nil;
    res->use_concurrency = getenv("GGML_METAL_CONCURRENCY_DISABLE") == nil;

    {
        const char * val = getenv("GGML_METAL_GRAPH_DEBUG");
        res->debug_graph = val ? atoi(val) : 0;
    }

    {
        const char * val = getenv("GGML_METAL_FUSION_DEBUG");
        res->debug_fusion = val ? atoi(val) : 0;
    }

    res->use_graph_optimize = true;

    if (getenv("GGML_METAL_GRAPH_OPTIMIZE_DISABLE") != NULL) {
        res->use_graph_optimize = false;
    }

    memset(res->fuse_cnt, 0, sizeof(res->fuse_cnt));

    GGML_LOG_INFO("%s: use fusion         = %s\n", __func__, res->use_fusion         ? "true" : "false");
    GGML_LOG_INFO("%s: use concurrency    = %s\n", __func__, res->use_concurrency    ? "true" : "false");
    GGML_LOG_INFO("%s: use graph optimize = %s\n", __func__, res->use_graph_optimize ? "true" : "false");

    res->capture_compute = 0;
    res->capture_started = false;
    res->capture_scope = nil;

    {
        const char * val = getenv("GGML_METAL_CAPTURE_COMPUTE");
        if (val) {
            res->capture_compute = atoi(val);
        }
    }

    res->has_error = false;

    res->gf = nil;
    res->encode_async = nil;
    for (int i = 0; i < GGML_METAL_MAX_COMMAND_BUFFERS; ++i) {
        res->cmd_bufs[i].obj = nil;
    }

    res->cmd_bufs_ext = [[NSMutableArray alloc] init];

    res->cmd_buf_last = nil;

    res->handoff_done = nil;
    res->handoff_gate = nil;
    res->handoff_done_value = 0;
    res->handoff_gate_value = 0;
    res->handoff_gf = NULL;
    res->handoff_n_prefix = 0;

    res->host_event = nil;
    res->host_value = 0;
    res->host_queue = NULL;
    res->host_cancel = 0;
    res->host_failed = 0;

    res->pipelines_ext = ggml_metal_pipelines_init();

    return res;
}

void ggml_metal_free(ggml_metal_t ctx) {
    GGML_LOG_INFO("%s: deallocating\n", __func__);

    for (int i = 0; i < GGML_METAL_MAX_COMMAND_BUFFERS; ++i) {
        if (ctx->cmd_bufs[i].obj) {
            [ctx->cmd_bufs[i].obj release];
        }
    }

    for (int i = 0; i < (int) ctx->cmd_bufs_ext.count; ++i) {
        if (ctx->cmd_bufs_ext[i]) {
            [ctx->cmd_bufs_ext[i] release];
        }
    }

    [ctx->cmd_bufs_ext removeAllObjects];
    [ctx->cmd_bufs_ext release];

    if (ctx->pipelines_ext) {
        ggml_metal_pipelines_free(ctx->pipelines_ext);
        ctx->pipelines_ext = nil;
    }

    if (ctx->debug_fusion > 0) {
        GGML_LOG_DEBUG("%s: fusion stats:\n", __func__);
        for (int i = 0; i < GGML_OP_COUNT; i++) {
            if (ctx->fuse_cnt[i] == 0) {
                continue;
            }

            // note: cannot use ggml_log here
            GGML_LOG_DEBUG("%s: - %s: %" PRIu64 "\n", __func__, ggml_op_name((enum ggml_op) i), ctx->fuse_cnt[i]);
        }
    }

    Block_release(ctx->encode_async);

    //[ctx->queue release]; // [TAG_QUEUE_PER_BACKEND]

    dispatch_release(ctx->d_queue);

    ggml_metal_device_event_free(ctx->dev, ctx->ev_cpy);

    [ctx->handoff_done release];
    [ctx->handoff_gate release];

    if (ctx->host_queue) {
        __atomic_store_n(&ctx->host_cancel, 1, __ATOMIC_RELEASE);
        dispatch_sync(ctx->host_queue, ^{});
        dispatch_release(ctx->host_queue);
    }
    [ctx->host_event release];

    free(ctx);
}

const char * ggml_metal_get_name(ggml_metal_t ctx) {
    return ctx->name;
}

void ggml_metal_synchronize(ggml_metal_t ctx) {
    // a gated prefix starts only after ggml_metal_handoff_finish, so this wait could never return
    if (ctx->handoff_gf) {
        GGML_ABORT("%s: called while a decode handoff gate is pending\n", __func__);
    }

    // wait for any backend operations to finish
    if (ctx->cmd_buf_last) {
        [ctx->cmd_buf_last waitUntilCompleted];
        ctx->cmd_buf_last = nil;
    }

    // GPU slot lookup: the host ops of the last graph may still be finishing (their epilogue runs after
    // the readiness signal). A host op still waiting for its GPU signal now never gets it.
    if (ctx->host_queue) {
        __atomic_store_n(&ctx->host_cancel, 1, __ATOMIC_RELEASE);
        dispatch_sync(ctx->host_queue, ^{});
        __atomic_store_n(&ctx->host_cancel, 0, __ATOMIC_RELEASE);
        if (__atomic_exchange_n(&ctx->host_failed, 0, __ATOMIC_ACQ_REL)) {
            GGML_LOG_ERROR("%s: error: the GPU did not reach a slot lookup host op\n", __func__);
            ctx->has_error = true;
        }
    }

    // check status of all command buffers
    {
        const int n_cb = ctx->n_cb;

        for (int cb_idx = 0; cb_idx <= n_cb; ++cb_idx) {
            id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[cb_idx].obj;
            if (!cmd_buf) {
                continue;
            }

            MTLCommandBufferStatus status = [cmd_buf status];
            if (status != MTLCommandBufferStatusCompleted) {
                GGML_LOG_ERROR("%s: error: command buffer %d failed with status %d\n", __func__, cb_idx, (int) status);
                if (status == MTLCommandBufferStatusError) {
                    GGML_LOG_ERROR("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                }
                ctx->has_error = true;
                return;
            }
        }
    }

    // release any completed extra command buffers
    if (ctx->cmd_bufs_ext.count > 0) {
        for (size_t i = 0; i < ctx->cmd_bufs_ext.count; ++i) {
            id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs_ext[i];

            MTLCommandBufferStatus status = [cmd_buf status];
            if (status != MTLCommandBufferStatusCompleted) {
                GGML_LOG_ERROR("%s: error: command buffer %d failed with status %d\n", __func__, (int) i, (int) status);
                if (status == MTLCommandBufferStatusError) {
                    GGML_LOG_ERROR("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                }

                // release this and all remaining command buffers before returning
                for (size_t j = i; j < ctx->cmd_bufs_ext.count; ++j) {
                    [ctx->cmd_bufs_ext[j] release];
                }
                [ctx->cmd_bufs_ext removeAllObjects];

                ctx->has_error = true;
                return;
            }

            [cmd_buf release];
        }

        [ctx->cmd_bufs_ext removeAllObjects];
    }
}

static struct ggml_metal_buffer_id ggml_metal_get_buffer_id(const struct ggml_tensor * t) {
    if (!t) {
        return (struct ggml_metal_buffer_id) { nil, 0 };
    }

    ggml_backend_buffer_t buffer = t->view_src ? t->view_src->buffer : t->buffer;

    return ggml_metal_buffer_get_id(buffer->context, t);
}

void ggml_metal_set_tensor_async(ggml_metal_t ctx, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    @autoreleasepool {
        // wrap the source data into a Metal buffer
        id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
        id<MTLBuffer> buf_src = [device newBufferWithBytes:data
                                                    length:size
                                                   options:MTLResourceStorageModeShared];

        GGML_ASSERT(buf_src);

        struct ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(tensor);
        if (bid_dst.metal == nil) {
            GGML_ABORT("%s: failed to find buffer for tensor '%s'\n", __func__, tensor->name);
        }

        bid_dst.offs += offset;

        // queue the copy operation into the queue of the Metal context
        // this will be queued at the end, after any currently ongoing GPU operations
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
        id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

        [encoder copyFromBuffer:buf_src
                   sourceOffset:0
                       toBuffer:bid_dst.metal
              destinationOffset:bid_dst.offs
                           size:size];

        [encoder endEncoding];
        [cmd_buf commit];
        [buf_src release];

        // do not wait here for completion
        //[cmd_buf waitUntilCompleted];

        // instead, remember a reference to the command buffer and wait for it later if needed
        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

void ggml_metal_get_tensor_async(ggml_metal_t ctx, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    @autoreleasepool {
        id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
        id<MTLBuffer> buf_dst = [device newBufferWithBytesNoCopy:data
                                                          length:size
                                                         options:MTLResourceStorageModeShared
                                                     deallocator:nil];

        GGML_ASSERT(buf_dst);

        struct ggml_metal_buffer_id bid_src = ggml_metal_get_buffer_id(tensor);
        if (bid_src.metal == nil) {
            GGML_ABORT("%s: failed to find buffer for tensor '%s'\n", __func__, tensor->name);
        }

        bid_src.offs += offset;

        // queue the copy operation into the queue of the Metal context
        // this will be queued at the end, after any currently ongoing GPU operations
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
        id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

        [encoder copyFromBuffer:bid_src.metal
                   sourceOffset:bid_src.offs
                       toBuffer:buf_dst
              destinationOffset:0
                           size:size];

        [encoder endEncoding];
        [cmd_buf commit];
        [buf_dst release];

        // do not wait here for completion
        //[cmd_buf waitUntilCompleted];

        // instead, remember a reference to the command buffer and wait for it later if needed
        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

bool ggml_metal_cpy_tensor_async(ggml_metal_t ctx_src, ggml_metal_t ctx_dst, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    @autoreleasepool {
        struct ggml_metal_buffer_id bid_src = ggml_metal_get_buffer_id(src);
        struct ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(dst);

        if (bid_src.metal == nil || bid_dst.metal == nil) {
            return false;
        }

        // queue the copy operation into the Metal context
        // this will be queued at the end, after any currently ongoing GPU operations
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx_src->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
        id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

        [encoder copyFromBuffer:bid_src.metal
                   sourceOffset:bid_src.offs
                       toBuffer:bid_dst.metal
              destinationOffset:bid_dst.offs
                           size:ggml_nbytes(src)];

        [encoder endEncoding];

        ggml_metal_event_t ev_cpy = ggml_metal_get_ev_cpy(ctx_src);
        ggml_metal_event_encode_signal(ev_cpy, cmd_buf);

        [cmd_buf commit];

        // do not wait here for completion
        //[cmd_buf waitUntilCompleted];

        // instead, remember a reference to the command buffer and wait for it later if needed
        [ctx_src->cmd_bufs_ext addObject:cmd_buf];
        ctx_src->cmd_buf_last = cmd_buf;

        [cmd_buf retain];

        ggml_metal_event_wait(ctx_dst, ev_cpy);

        return true;
    }
}

// Encode nodes [idx_start, idx_end) of gf into one compute encoder of cmd_buf and end it.
static void ggml_metal_encode_nodes(ggml_metal_t ctx, struct ggml_cgraph * gf, id<MTLCommandBuffer> cmd_buf, int idx_start, int idx_end) {
    ggml_metal_op_t ctx_op = ggml_metal_op_init(
        ctx->dev,
        cmd_buf,
        gf,
        idx_start,
        idx_end,
        ctx->use_fusion,
        ctx->use_concurrency,
        ctx->capture_compute,
        ctx->debug_graph,
        ctx->debug_fusion);

    for (int idx = 0; idx < ggml_metal_op_n_nodes(ctx_op); ++idx) {
        const int res = ggml_metal_op_encode(ctx_op, idx);
        if (res == 0) {
            break;
        }

        idx += res - 1;
    }

    ggml_metal_op_free(ctx_op);
}

// Encode nodes [n_nodes_0, n_nodes_0 + n_nodes_1) of ctx->gf into cmd_buf[0.. n_cb) and submit them.
static void ggml_metal_submit_rest(ggml_metal_t ctx) {
    const int n_cb = ctx->n_cb;

    id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);

    for (int cb_idx = 0; cb_idx < n_cb; ++cb_idx) {
        id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];
        [cmd_buf retain];

        if (ctx->cmd_bufs[cb_idx].obj) {
            [ctx->cmd_bufs[cb_idx].obj release];
        }
        ctx->cmd_bufs[cb_idx].obj = cmd_buf;

        // always enqueue the first two command buffers
        // enqueue all of the command buffers if we don't need to abort
        if (cb_idx < 2 || ctx->abort_callback == NULL) {
            [cmd_buf enqueue];

            // update the pointer to the last queued command buffer
            // this is needed to implement synchronize()
            ctx->cmd_buf_last = cmd_buf;
        }
    }

    dispatch_apply(n_cb, ctx->d_queue, ctx->encode_async);
}

//
// MoEShift GPU slot lookup (experimental, uncompiled draft, see docs/les/gpu-slot-lookup.md)
//
// A decode graph built with LLAMA_MOE_GPU_SLOT_LOOKUP runs entirely on Metal. Each MoE layer has a
// host op (the LES slot op, marked with GGML_MOE_GPU_LOOKUP) between the router and the expert
// matmuls. The graph is cut into command buffers so that
//   - the command buffer ending at host op k signals host_event = v_k; a serial host queue waits for
//     v_k and runs the op, which writes the MISSING-phase slot ids and completes one readiness epoch
//     (les_io) of its layer, after the expert reads it started,
//   - the RESIDENT phase (slot ids from the GPU table lookup) follows without waiting,
//   - the command buffer starting at the layer's MISSING phase waits for that epoch.
// The epoch value is fixed here, before anything is committed: the host op begins exactly one epoch.
//

static bool ggml_metal_is_host_op(const struct ggml_tensor * node) {
    return (node->op == GGML_OP_MAP_CUSTOM2 || node->op == GGML_OP_MAP_CUSTOM3) &&
           node->op_params[GGML_MOE_GPU_LOOKUP_PARAM] == GGML_MOE_GPU_LOOKUP;
}

static bool ggml_metal_graph_has_host_ops(const struct ggml_cgraph * gf) {
    for (int i = 0; i < gf->n_nodes; ++i) {
        if (ggml_metal_is_host_op(gf->nodes[i])) {
            return true;
        }
    }
    return false;
}

// first MUL_MAT_ID of a group that may wait for expert reads; returns the ids tensor of the group
static const struct ggml_tensor * ggml_metal_late_ids(const struct ggml_tensor * node) {
    if (node->op != GGML_OP_MUL_MAT_ID || node->op_params[GGML_MOE_PHASE_PARAM] == GGML_MOE_PHASE_RESIDENT) {
        return NULL;
    }
    const struct ggml_tensor * ids = node->src[2];
    return ids->view_src ? ids->view_src : ids;
}

static void ggml_metal_run_host_op(struct ggml_tensor * node) {
    if (node->op == GGML_OP_MAP_CUSTOM2) {
        struct ggml_map_custom2_op_params p;
        memcpy(&p, node->op_params, sizeof(p));
        p.fun(node, node->src[0], node->src[1], 0, 1, p.userdata);
    } else {
        struct ggml_map_custom3_op_params p;
        memcpy(&p, node->op_params, sizeof(p));
        p.fun(node, node->src[0], node->src[1], node->src[2], 0, 1, p.userdata);
    }
}

// false: synchronize found the GPU done without this signal (a failed command buffer)
static bool ggml_metal_host_wait(ggml_metal_t ctx, uint64_t value, int spin_us) {
    id<MTLSharedEvent> event = ctx->host_event;

    if (spin_us > 0) {
        // polling avoids the wake-up latency of a blocking wait at the cost of one busy CPU core
        const uint64_t deadline = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) + (uint64_t) spin_us*1000;
        while (event.signaledValue < value && clock_gettime_nsec_np(CLOCK_UPTIME_RAW) < deadline) {
        }
    }

    const uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    while (event.signaledValue < value) {
        if ([event waitUntilSignaledValue:value timeoutMS:100]) {
            break;
        }
        if (__atomic_load_n(&ctx->host_cancel, __ATOMIC_ACQUIRE)) {
            return event.signaledValue >= value;
        }
        if (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0 > 60ull*1000*1000*1000) {
            GGML_ABORT("%s: timed out waiting for the GPU slot lookup signal\n", __func__);
        }
    }

    return true;
}

struct ggml_metal_host_job {
    struct ggml_tensor * node;
    uint64_t value;
};

struct ggml_metal_segment {
    int start;
    int end;
    void * wait_ticket; // NULL: no readiness wait
    uint64_t wait_value;
    uint64_t signal;    // 0: no host op ends this segment
};

static enum ggml_status ggml_metal_graph_compute_host_ops(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    const int n = gf->n_nodes;

    if (!ctx->host_queue) {
        id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
        ctx->host_event = [device newSharedEvent];
        dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0);
        ctx->host_queue = dispatch_queue_create("ggml-metal-host", attr);
        GGML_ASSERT(ctx->host_event && ctx->host_queue);
    }

    // The readiness values below must be read after the host ops of the previous graph began theirs.
    dispatch_sync(ctx->host_queue, ^{});

    if (ctx->capture_compute >= 0 && --ctx->capture_compute == 0) {
        GGML_LOG_WARN("%s: GPU captures are not supported with the GPU slot lookup; skipping\n", __func__);
        ctx->capture_compute = -1;
    }

    // per ticket: the value before this graph and the epochs begun by host ops of this graph so far
    struct { void * ticket; uint64_t base; uint64_t count; } * tickets = calloc(n, sizeof(*tickets));
    int n_tickets = 0;

    struct ggml_metal_segment * segs = calloc(n + 1, sizeof(*segs));
    struct ggml_metal_host_job * jobs = calloc(n, sizeof(*jobs));
    int n_segs = 0;
    int n_jobs = 0;
    int spin_us = 0;

    const struct ggml_tensor * group = NULL;
    segs[0].start = 0;

    for (int i = 0; i < n; ++i) {
        struct ggml_tensor * node = gf->nodes[i];

        const struct ggml_tensor * ids = ggml_metal_late_ids(node);
        if (ids && ids != group) {
            group = ids;

            uint64_t value = 0;
            void * ticket = les_io_lookup(node->src[0]->data, &value);
            const bool host = ggml_metal_is_host_op(ids);
            bool in_graph = false;
            for (int k = 0; host && k < n_jobs; ++k) {
                in_graph |= jobs[k].node == ids;
            }
            if (!ticket) {
                if (in_graph) {
                    GGML_ABORT("%s: GPU slot lookup without a readiness ticket for '%s'\n", __func__, node->src[0]->name);
                }
            } else {
                int t = 0;
                while (t < n_tickets && tickets[t].ticket != ticket) {
                    t++;
                }
                if (t == n_tickets) {
                    tickets[t].ticket = ticket;
                    tickets[t].base = value;
                    n_tickets++;
                }
                // a host op earlier in this graph begins the next epoch; otherwise it already began
                if (in_graph) {
                    tickets[t].count++;
                }

                if (i > segs[n_segs].start) {
                    segs[n_segs].end = i;
                    segs[++n_segs].start = i;
                }
                segs[n_segs].wait_ticket = ticket;
                segs[n_segs].wait_value = tickets[t].base + tickets[t].count;
            }
        }

        if (ggml_metal_is_host_op(node)) {
            jobs[n_jobs].node = node;
            jobs[n_jobs].value = ++ctx->host_value;
            spin_us = MAX(spin_us, node->op_params[GGML_MOE_GPU_LOOKUP_SPIN_PARAM]);

            segs[n_segs].end = i + 1;
            segs[n_segs].signal = jobs[n_jobs].value;
            n_jobs++;
            segs[++n_segs].start = i + 1;
        }
    }
    segs[n_segs].end = n;
    if (segs[n_segs].end > segs[n_segs].start || segs[n_segs].wait_ticket) {
        n_segs++;
    }

    free(tickets);

    @autoreleasepool {
        ctx->gf = gf;

        // keep the memory wired
        ggml_metal_device_rsets_keep_alive(ctx->dev);

        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);

        // reserve the queue order first; encoding below runs in parallel
        id<MTLCommandBuffer> * cbs = calloc(n_segs, sizeof(id<MTLCommandBuffer>));
        for (int k = 0; k < n_segs; ++k) {
            id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];

            if (segs[k].wait_ticket) {
                les_io_encode_wait(segs[k].wait_ticket, segs[k].wait_value, cmd_buf);
            }
            [cmd_buf enqueue];

            [ctx->cmd_bufs_ext addObject:cmd_buf];
            [cmd_buf retain];

            cbs[k] = cmd_buf;
        }
        ctx->cmd_buf_last = cbs[n_segs - 1];

        // the host ops run in graph order, each once the GPU reached it
        dispatch_async(ctx->host_queue, ^{
            for (int k = 0; k < n_jobs; ++k) {
                if (!ggml_metal_host_wait(ctx, jobs[k].value, spin_us)) {
                    __atomic_store_n(&ctx->host_failed, 1, __ATOMIC_RELEASE);
                    break;
                }
                ggml_metal_run_host_op(jobs[k].node);
            }
            free(jobs);
        });

        void (^encode)(size_t) = ^(size_t k) {
            id<MTLCommandBuffer> cmd_buf = cbs[k];
            ggml_metal_encode_nodes(ctx, gf, cmd_buf, segs[k].start, segs[k].end);
            if (segs[k].signal) {
                [cmd_buf encodeSignalEvent:ctx->host_event value:segs[k].signal];
            }
            [cmd_buf commit];
        };

        // the GPU starts on the first segment while the rest is encoded
        encode(0);
        if (n_segs > 1) {
            dispatch_apply(n_segs - 1, ctx->d_queue, ^(size_t k) { encode(k + 1); });
        }

        free(cbs);
    }

    free(segs);

    return GGML_STATUS_SUCCESS;
}

enum ggml_status ggml_metal_graph_compute(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    if (ctx->handoff_gf) {
        GGML_ABORT("%s: called while a decode handoff gate is pending\n", __func__);
    }

    if (ctx->has_error) {
        GGML_LOG_ERROR("%s: backend is in error state from a previous command buffer failure - recreate the backend to recover\n", __func__);
        return GGML_STATUS_FAILED;
    }

    if (ggml_metal_graph_has_host_ops(gf)) {
        return ggml_metal_graph_compute_host_ops(ctx, gf);
    }

    // number of nodes encoded by the main thread (empirically determined)

    int n_main = MAX(64, 0.1*gf->n_nodes);
    // Keep the shared-expert prefix in a command buffer without an I/O dependency.
    bool ready_prefix = false;
    for (int i = 0; i < gf->n_nodes; ++i) {
        if (strstr(gf->nodes[i]->name, "ffn_shexp") != NULL) ready_prefix = true;
        if (gf->nodes[i]->op == GGML_OP_MUL_MAT_ID && gf->nodes[i]->op_params[GGML_MOE_PHASE_PARAM] != GGML_MOE_PHASE_RESIDENT) {
            if (ready_prefix && i > 0) n_main = i;
            break;
        }
    }

    // number of threads in addition to the main thread
    const int n_cb = ctx->n_cb;

    // keep the memory wired
    ggml_metal_device_rsets_keep_alive(ctx->dev);

    // submit the ggml compute graph to the GPU by creating command buffers and encoding the ops in them
    // the first n_nodes_0 are encoded and submitted for processing directly by the calling thread
    // while these nodes are processing, we start n_cb threads to enqueue the rest of the nodes
    // each thread creates it's own command buffer and enqueues the ops in parallel
    //
    // tests on M1 Pro and M2 Ultra using LLaMA models, show that optimal values for n_cb are 1 or 2

    @autoreleasepool {
        ctx->gf = gf;

        ctx->n_nodes_0 = MIN(n_main, gf->n_nodes);
        ctx->n_nodes_1 = gf->n_nodes - ctx->n_nodes_0;

        ctx->n_nodes_per_cb = (ctx->n_nodes_1 + ctx->n_cb - 1) / ctx->n_cb;

        if (ctx->capture_compute >= 0) {
            ctx->capture_compute--;
        }

        const bool use_capture = ctx->capture_compute == 0;
        if (use_capture) {
            ctx->capture_compute = -1;

            // make sure all previous computations have finished before starting the capture
            if (ctx->cmd_buf_last) {
                [ctx->cmd_buf_last waitUntilCompleted];
                ctx->cmd_buf_last = nil;
            }

            if (!ctx->capture_started) {
                NSString * path = [NSString stringWithFormat:@"/tmp/perf-metal-%d.gputrace", getpid()];

                GGML_LOG_WARN("%s: capturing graph in %s\n", __func__, [path UTF8String]);

                // create capture scope
                id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
                ctx->capture_scope = [[MTLCaptureManager sharedCaptureManager] newCaptureScopeWithDevice:device];

                MTLCaptureDescriptor * descriptor = [MTLCaptureDescriptor new];
                descriptor.captureObject = ctx->capture_scope;
                descriptor.destination = MTLCaptureDestinationGPUTraceDocument;
                descriptor.outputURL = [NSURL fileURLWithPath:path];

                NSError * error = nil;
                if (![[MTLCaptureManager sharedCaptureManager] startCaptureWithDescriptor:descriptor error:&error]) {
                    GGML_LOG_ERROR("%s: error: unable to start capture '%s'\n", __func__, [[error localizedDescription] UTF8String]);
                } else {
                    [ctx->capture_scope beginScope];
                    ctx->capture_started = true;
                }
            }
        }

        // short-hand
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);

        // the main thread commits the first few commands immediately
        // cmd_buf[n_cb]
        {
            id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];
            [cmd_buf retain];

            if (ctx->cmd_bufs[n_cb].obj) {
                [ctx->cmd_bufs[n_cb].obj release];
            }
            ctx->cmd_bufs[n_cb].obj = cmd_buf;

            [cmd_buf enqueue];

            ctx->encode_async(n_cb);
        }

        // remember the command buffer for the next iteration
        ctx->cmd_buf_last = ctx->cmd_bufs[n_cb].obj;

        // prepare the rest of the command buffers asynchronously (optional)
        // cmd_buf[0.. n_cb)
        ggml_metal_submit_rest(ctx);

        // for debugging: block until graph is computed
        //[ctx->cmd_buf_last waitUntilCompleted];

        // enter here only when capturing in order to wait for all computation to finish
        // otherwise, we leave the graph to compute asynchronously
        if (use_capture && ctx->capture_started) {
            // wait for completion and check status of each command buffer
            // needed to detect if the device ran out-of-memory for example (#1881)
            {
                id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[n_cb].obj;
                [cmd_buf waitUntilCompleted];

                MTLCommandBufferStatus status = [cmd_buf status];
                if (status != MTLCommandBufferStatusCompleted) {
                    GGML_LOG_INFO("%s: command buffer %d failed with status %lu\n", __func__, n_cb, status);
                    if (status == MTLCommandBufferStatusError) {
                        GGML_LOG_INFO("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                    }

                    return GGML_STATUS_FAILED;
                }
            }

            for (int i = 0; i < n_cb; ++i) {
                id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[i].obj;
                [cmd_buf waitUntilCompleted];

                MTLCommandBufferStatus status = [cmd_buf status];
                if (status != MTLCommandBufferStatusCompleted) {
                    GGML_LOG_INFO("%s: command buffer %d failed with status %lu\n", __func__, i, status);
                    if (status == MTLCommandBufferStatusError) {
                        GGML_LOG_INFO("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                    }

                    return GGML_STATUS_FAILED;
                }

                id<MTLCommandBuffer> next_buffer = (i + 1 < n_cb ? ctx->cmd_bufs[i + 1].obj : nil);
                if (!next_buffer) {
                    continue;
                }

                const bool next_queued = ([next_buffer status] != MTLCommandBufferStatusNotEnqueued);
                if (next_queued) {
                    continue;
                }

                if (ctx->abort_callback && ctx->abort_callback(ctx->abort_callback_data)) {
                    GGML_LOG_INFO("%s: command buffer %d aborted", __func__, i);
                    return GGML_STATUS_ABORTED;
                }

                [next_buffer commit];
            }

            [ctx->capture_scope endScope];
            [[MTLCaptureManager sharedCaptureManager] stopCapture];

            ctx->capture_started = false;
        }
    }

    return GGML_STATUS_SUCCESS;
}

//
// MoEShift decode handoff (experimental, uncompiled draft, see docs/les/decode-handoff.md)
//
// The scheduler calls these around a host split (the LES slot-map op) between two Metal splits:
//   signal         - after the split before the host split: queue a completion signal
//   compute_prefix - before the host split runs: submit the next split's prefix behind a gate
//   wait           - wait for the completion signal instead of draining the queue
//   finish         - after the host split wrote the prefix inputs: open the gate, submit the rest
//

static void ggml_metal_handoff_init(ggml_metal_t ctx) {
    if (ctx->handoff_done) {
        return;
    }

    id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);

    ctx->handoff_done = [device newSharedEvent];
    ctx->handoff_gate = [device newSharedEvent];

    GGML_ASSERT(ctx->handoff_done && ctx->handoff_gate);
}

uint64_t ggml_metal_handoff_signal(ggml_metal_t ctx) {
    GGML_ASSERT(ctx->handoff_gf == NULL);

    ggml_metal_handoff_init(ctx);

    @autoreleasepool {
        // same queue-order contract as ggml_metal_event_record
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];

        const uint64_t value = ++ctx->handoff_done_value;
        [cmd_buf encodeSignalEvent:ctx->handoff_done value:value];

        [cmd_buf commit];

        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];

        return value;
    }
}

void ggml_metal_handoff_wait(ggml_metal_t ctx, uint64_t value, int spin_us) {
    id<MTLSharedEvent> event = ctx->handoff_done;
    GGML_ASSERT(event && value > 0 && value <= ctx->handoff_done_value);

    if (spin_us > 0) {
        // polling avoids the wake-up latency of a blocking wait at the cost of one busy CPU core
        const uint64_t deadline = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) + (uint64_t) spin_us*1000;
        while (event.signaledValue < value && clock_gettime_nsec_np(CLOCK_UPTIME_RAW) < deadline) {
        }
    }

    if (event.signaledValue < value && ![event waitUntilSignaledValue:value timeoutMS:60000]) {
        GGML_ABORT("%s: timed out waiting for the decode handoff signal\n", __func__);
    }
}

enum ggml_status ggml_metal_handoff_compute_prefix(ggml_metal_t ctx, struct ggml_cgraph * gf, uint64_t * gate) {
    *gate = 0;

    GGML_ASSERT(ctx->handoff_gf == NULL);

    if (ctx->has_error) {
        GGML_LOG_ERROR("%s: backend is in error state from a previous command buffer failure - recreate the backend to recover\n", __func__);
        return GGML_STATUS_FAILED;
    }

    // captures and abortable submission keep the ordinary path (the caller falls back)
    if (ctx->capture_compute >= 0 || ctx->capture_started || (ctx->abort_callback && ctx->n_cb >= 2)) {
        return GGML_STATUS_SUCCESS;
    }

    // The prefix ends before the first operation that may wait for expert reads: encode_async looks
    // up the read epoch at encode time, and the host split that has not run yet begins that epoch.
    // Everything before it (shared expert, resident experts) depends only on buffer addresses here;
    // the slot IDs themselves are read by the kernels when the gate opens.
    int n_prefix = 0;
    while (n_prefix < gf->n_nodes) {
        const struct ggml_tensor * op = gf->nodes[n_prefix];
        if (op->op == GGML_OP_MUL_MAT_ID && op->op_params[GGML_MOE_PHASE_PARAM] != GGML_MOE_PHASE_RESIDENT) {
            break;
        }
        n_prefix++;
    }

    ggml_metal_handoff_init(ctx);

    // keep the memory wired
    ggml_metal_device_rsets_keep_alive(ctx->dev);

    @autoreleasepool {
        const int n_cb = ctx->n_cb;

        ctx->gf = gf;

        ctx->n_nodes_0 = n_prefix;
        ctx->n_nodes_1 = 0;
        ctx->n_nodes_per_cb = 0;

        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);

        id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];
        [cmd_buf retain];

        if (ctx->cmd_bufs[n_cb].obj) {
            [ctx->cmd_bufs[n_cb].obj release];
        }
        ctx->cmd_bufs[n_cb].obj = cmd_buf;

        // the wait precedes the compute encoder created by encode_async
        const uint64_t value = ++ctx->handoff_gate_value;
        [cmd_buf encodeWaitForEvent:ctx->handoff_gate value:value];

        [cmd_buf enqueue];

        // encodes [0, n_prefix) and commits; the GPU reaches the wait once the queue ahead drains
        ctx->encode_async(n_cb);

        ctx->cmd_buf_last = cmd_buf;

        ctx->handoff_gf = gf;
        ctx->handoff_n_prefix = n_prefix;

        *gate = value;
    }

    return GGML_STATUS_SUCCESS;
}

enum ggml_status ggml_metal_handoff_finish(ggml_metal_t ctx, uint64_t gate, bool submit_rest) {
    GGML_ASSERT(ctx->handoff_gf != NULL && gate == ctx->handoff_gate_value);

    struct ggml_cgraph * gf = ctx->handoff_gf;

    // CPU writes to shared buffers precede the signal, as for les_io_signal after expert reads
    ctx->handoff_gate.signaledValue = gate;

    ctx->handoff_gf = NULL;

    if (!submit_rest) {
        return GGML_STATUS_SUCCESS;
    }

    @autoreleasepool {
        ctx->gf = gf;

        ctx->n_nodes_0 = ctx->handoff_n_prefix;
        ctx->n_nodes_1 = gf->n_nodes - ctx->handoff_n_prefix;

        ctx->n_nodes_per_cb = (ctx->n_nodes_1 + ctx->n_cb - 1) / ctx->n_cb;

        // read epochs are looked up now, after the host split began them
        ggml_metal_submit_rest(ctx);
    }

    return GGML_STATUS_SUCCESS;
}

void ggml_metal_graph_optimize(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    //const int64_t t_start = ggml_time_us();

    if (ctx->use_graph_optimize && ggml_metal_graph_has_host_ops(gf)) {
        // GPU slot lookup: reorder only within the command buffers that graph_compute_host_ops cuts,
        // i.e. after each host op and before each layer's MISSING phase.
        const struct ggml_tensor * group = NULL;
        int start = 0;
        for (int i = 0; i <= gf->n_nodes; ++i) {
            bool cut = i == gf->n_nodes;
            if (!cut) {
                const struct ggml_tensor * ids = ggml_metal_late_ids(gf->nodes[i]);
                cut = ids && ids != group;
                group = ids ? ids : group;
                cut |= i > 0 && ggml_metal_is_host_op(gf->nodes[i - 1]);
            }
            if (cut && i > start) {
                struct ggml_cgraph part = ggml_graph_view(gf, start, i);
                ggml_graph_optimize(&part);
                start = i;
            }
        }
    } else if (ctx->use_graph_optimize) {

        // Readiness is an external dependency: the generic memory-only reorder
        // cannot move late kernels into the ready prefix's command buffer.
        int boundary = -1;
        for (int i = 0; i < gf->n_nodes; ++i) {
            if (gf->nodes[i]->op == GGML_OP_MUL_MAT_ID && gf->nodes[i]->op_params[GGML_MOE_PHASE_PARAM] == GGML_MOE_PHASE_MISSING) {
                boundary = i;
                break;
            }
        }
        if (boundary > 0) {
            struct ggml_cgraph ready = ggml_graph_view(gf, 0, boundary);
            struct ggml_cgraph late = ggml_graph_view(gf, boundary, gf->n_nodes);
            ggml_graph_optimize(&ready);
            ggml_graph_optimize(&late);
        } else {
            ggml_graph_optimize(gf);
        }
    }

    //printf("%s: graph optimize took %.3f ms\n", __func__, (ggml_time_us() - t_start) / 1000.0);
}

void ggml_metal_event_record(ggml_metal_t ctx, ggml_metal_event_t ev) {
    @autoreleasepool {
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];

        ggml_metal_event_encode_signal(ev, cmd_buf);

        [cmd_buf commit];

        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

void ggml_metal_event_wait(ggml_metal_t ctx, ggml_metal_event_t ev) {
    @autoreleasepool {
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];

        ggml_metal_event_encode_wait(ev, cmd_buf);

        [cmd_buf commit];

        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

ggml_metal_event_t ggml_metal_get_ev_cpy(ggml_metal_t ctx) {
    return ctx->ev_cpy;
}

void ggml_metal_set_n_cb(ggml_metal_t ctx, int n_cb) {
    if (ctx->n_cb != n_cb) {
        ctx->n_cb = MIN(n_cb, GGML_METAL_MAX_COMMAND_BUFFERS);

        if (ctx->n_cb > 2) {
            GGML_LOG_WARN("%s: n_cb = %d, using n_cb > 2 is not recommended and can degrade the performance in some cases\n", __func__, n_cb);
        }
    }

    if (ctx->encode_async) {
        Block_release(ctx->encode_async);
    }

    ctx->encode_async = Block_copy(^(size_t iter) {
        const int cb_idx = iter;
        const int n_cb_l = ctx->n_cb;

        const int n_nodes_0 = ctx->n_nodes_0;
        const int n_nodes_1 = ctx->n_nodes_1;

        const int n_nodes_per_cb = ctx->n_nodes_per_cb;

        int idx_start = 0;
        int idx_end   = n_nodes_0;

        if (cb_idx < n_cb_l) {
            idx_start = n_nodes_0 + (                                         (cb_idx + 0) * n_nodes_per_cb);
            idx_end   = n_nodes_0 + (MIN((cb_idx == n_cb_l - 1) ? n_nodes_1 : (cb_idx + 1) * n_nodes_per_cb, n_nodes_1));
        }

        id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[cb_idx].obj;


        // Queue a GPU-side dependency before creating the compute encoder.
        // Host encoding and later independent work can proceed immediately.
        void * previous = NULL;
        for (int i = idx_start; i < idx_end; ++i) {
            const struct ggml_tensor * op = ctx->gf->nodes[i];
            if (op->op == GGML_OP_MUL_MAT_ID && op->op_params[GGML_MOE_PHASE_PARAM] != GGML_MOE_PHASE_RESIDENT) {
                uint64_t value = 0;
                void * ticket = les_io_lookup(op->src[0]->data, &value);
                if (ticket && ticket != previous) {
                    les_io_encode_wait(ticket, value, cmd_buf);
                    previous = ticket;
                }
            }
        }

        ggml_metal_encode_nodes(ctx, ctx->gf, cmd_buf, idx_start, idx_end);

        if (cb_idx < 2 || ctx->abort_callback == NULL) {
            [cmd_buf commit];
        }
    });
}

void ggml_metal_set_abort_callback(ggml_metal_t ctx, ggml_abort_callback abort_callback, void * user_data) {
    ctx->abort_callback = abort_callback;
    ctx->abort_callback_data = user_data;
}

bool ggml_metal_supports_family(ggml_metal_t ctx, int family) {
    GGML_ASSERT(ctx->dev != nil);

    id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);

    return [device supportsFamily:(MTLGPUFamilyApple1 + family - 1)];
}

void ggml_metal_capture_next_compute(ggml_metal_t ctx) {
    ctx->capture_compute = 1;
}
