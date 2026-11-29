#pragma once

#include "ggml.h"

#include <memory>

struct llama_model;

class llama_moe_slot_runtime {
public:
    explicit llama_moe_slot_runtime(const llama_model & model);
    ~llama_moe_slot_runtime();

    bool uses_layer(int layer) const;
    bool lookahead_prefetch_enabled() const;
    int  lookahead_prefetch_depth() const;
    /// 每层 decode 窗口宽度（slot 数）。0 = 未启用按层窗口。
    int  decode_window() const;
    // Shared phase boundary for graph construction and expert installation.
    int window_max_rows() const;
    // 0 = off (no next-layer predict / prefetch). 1..16 = predicted experts per layer.
    // Safe between llama_decode calls; in-flight prefetch is drained first.
    void set_lookahead_prefetch_depth(int depth);
    void set_lookahead_pred(ggml_tensor * pred_ids);
    // gpu_ids: from build_gpu_lookup; the slot op then runs on the Metal host thread and returns
    // the ids of the MISSING phase only (docs/les/gpu-slot-lookup.md).
    ggml_tensor * build_slot_ids_tensor(
        ggml_context * ctx,
        ggml_tensor * expert_ids,
        int layer,
        ggml_tensor * gpu_ids = nullptr);
    void process(int layer, const ggml_tensor * expert_ids, ggml_tensor * slot_ids,
                 const ggml_tensor * lookahead_pred = nullptr, const ggml_tensor * gpu_ids = nullptr);

    /// LLAMA_MOE_GPU_SLOT_LOOKUP: publish each decode window's expert-to-slot map to the GPU so the
    /// RESIDENT phase no longer waits for the CPU. Throws if this model or configuration cannot use it.
    /// spin_us is the Metal host thread's polling budget. Call before building graphs.
    void enable_gpu_lookup(int spin_us);
    bool gpu_lookup_enabled() const;
    /// Slot ids the RESIDENT phase uses: table entries of the selected experts, -1 where not visible.
    ggml_tensor * build_gpu_lookup(ggml_context * ctx, ggml_tensor * expert_ids, int layer);

    /// 累加「图执行期间的专家管理耗时」（`map_custom` 回调内）。
    ///
    /// 为什么单独量它：`process()` 是 CPU 自定义 op，跑在图执行中间，
    /// 每层一次、每 token 40 次，且前后都要 GPU/CPU 同步。它占总时间的比例
    /// 决定了「缓存在端上为什么不下速度」—— 是读得慢，还是这段结构本身贵。
    void add_process_ns(int64_t ns);

    /// 诊断计数快照（累计值，纳秒）。调用方在**一次前向**的前后各取一次做差，
    /// 就得到这次前向的分解，不必依赖 flush 的节流窗口去反推。
    ///
    /// 为什么要把 process() 再拆开：实测 1 行步的「非 I/O 记账」是 3.5 ms，
    /// 3 行步却涨到 19.5 ms（5.5×），而 I/O 只涨 1.72×。要定位这笔异常，
    /// 必须知道它是花在「回读 expert_ids」「读盘」还是「写回 slot_ids」上。
    struct counters {
        int64_t process;    // 整个 process() 回调（= 下列各项 + 其余）
        int64_t readids;    // read_i32_ids：从计算后端回读 expert_ids
        int64_t install;    // install_pending：读盘 + 写进 GPU 可见的槽位
        int64_t writeids;   // write_i32_ids：把 slot_ids 写回计算后端
        int64_t miss;       // 本次前向真正 miss 的 (行, 专家) 次数（各层累计）
        int64_t bytes;      // 本次前向真正读到的字节（各层累计）
        int64_t unique;     // 本次前向各层专家**并集**大小之和（= 实际要做的 matvec 次数）
    };
    counters counters_snapshot() const;

    /// 一轮完整生成结束后拆掉专家缓存的 Metal 包装，丢掉宿主物理页。
    /// 下次 process() / llama_decode 会自动再包。页内容作废，必须清 LRU。
    void park_expert_memory();
    void ensure_unparked();
    bool adaptive_phase_change(bool decode) const;
    void set_adaptive_phase(bool decode);

    /// 在 prefill 之前、空闲期把静态预热表读进各层 decode 窗口（见 LLAMA_MOE_PREWARM）。
    /// decode 段与 prefill 段物理分离，所以这笔读能活过 prefill，阶段切换只重挂映射。
    /// 调用期间不得有 decode 在飞（App：mmproj 卸载后、prefill 前）。
    void prewarm_experts();

private:
    static void map_custom(
        ggml_tensor * dst,
        const ggml_tensor * src,
        int ith,
        int nth,
        void * userdata);
    static void map_custom_lookahead(
        ggml_tensor * dst,
        const ggml_tensor * a,
        const ggml_tensor * b,
        int ith,
        int nth,
        void * userdata);
    static void map_custom_gpu(
        ggml_tensor * dst,
        const ggml_tensor * a,
        const ggml_tensor * b,
        int ith,
        int nth,
        void * userdata);
    static void map_custom_gpu_lookahead(
        ggml_tensor * dst,
        const ggml_tensor * a,
        const ggml_tensor * b,
        const ggml_tensor * c,
        int ith,
        int nth,
        void * userdata);

    struct impl;
    std::unique_ptr<impl> pimpl;
};
