#include "models.h"
#include "llama-impl.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "llama-moe-slot.h"
#include "llama-moe-tensor-loader.h"

#include <algorithm>

// Mistral NemoChonk Nano (text only, no MTP head):
//   - GDP layers: gated delta-net with 3 Householder updates per token
//   - MQA layers: one KV head, no RoPE, top-k sparse attention chosen by a lightning indexer
//   - FFN: dense squared-ReLU or latent routed experts plus one shared expert
//   - residual: 3 hyper-connection streams, mixed by fixed per-layer weights

void llama_model_nemochonk::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS,      hparams.f_norm_eps);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,              hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,               hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,               hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK,           hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,              hparams.ssm_n_group);
    ml.get_key(LLM_KV_SSM_DECAY_MIN,                hparams.ssm_decay_min, false);
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,       hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_MOE_LATENT_SIZE,              hparams.moe_latent_size);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,          hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,         hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,          hparams.expert_weights_norm);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,           hparams.expert_gating_func);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer);

    hparams.ssm_householder_count = 3;
    hparams.relu_clamp            = 16.0f;

    // the router bias is added to the sigmoid scores; the "logit" variant is not supported
    std::string bias_space;
    ml.get_key(LLM_KV_ROUTER_BIAS_SPACE, bias_space);
    if (bias_space != "score") {
        throw std::runtime_error("unsupported NemoChonk router bias space: " + bias_space);
    }

    if (hparams.ssm_d_state != 128 || hparams.ssm_dt_rank != hparams.ssm_n_group ||
        hparams.ssm_n_group == 0 || hparams.ssm_d_inner != 64*hparams.ssm_n_group ||
        hparams.ssm_d_conv != 4 || hparams.dsv4_hc_mult != 3 ||
        hparams.expert_gating_func != LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID ||
        hparams.n_expert_shared != 1 || hparams.indexer_top_k == 0 ||
        hparams.indexer_n_head == 0 || hparams.indexer_head_size == 0 || hparams.moe_latent_size == 0) {
        throw std::runtime_error("unsupported NemoChonk configuration");
    }

    uint32_t n_ff_exp = 0;
    for (uint32_t il = 0; il < hparams.n_layer; ++il) {
        hparams.recurrent_layer_arr[il] = hparams.n_head_kv_arr[il] == 0;
        if (!hparams.recurrent_layer_arr[il] && hparams.n_head_kv_arr[il] != 1) {
            throw std::runtime_error(format("NemoChonk attention layer %u must have one KV head", il));
        }
        if (hparams.n_ff_exp_arr[il] > 0) {
            if (hparams.n_ff_arr[il] > 0) {
                throw std::runtime_error(format("NemoChonk layer %u has both a dense and an expert FFN", il));
            }
            n_ff_exp = std::max(n_ff_exp, hparams.n_ff_exp_arr[il]);
        }
    }
    hparams.n_ff_exp = n_ff_exp;

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_nemochonk::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    llama_moe_tensor_loader routed(*this, ml);

    const int64_t n_stream = hparams.dsv4_hc_mult;

    tok_embd     = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,   "weight"), {n_embd, n_vocab}, 0);
    output       = create_tensor(tn(LLM_TENSOR_OUTPUT,       "weight"), {n_embd, n_vocab}, 0);
    output_norm  = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,  "weight"), {n_embd}, 0);
    hc_head_read = create_tensor(tn(LLM_TENSOR_HC_HEAD_READ, "weight"), {n_stream}, 0);

    for (int i = 0; i < n_layer; ++i) {
        auto & l = layers[i];

        l.attn_norm     = create_tensor(tn(LLM_TENSOR_ATTN_NORM,     "weight", i), {n_embd}, 0);
        l.hc_attn_read  = create_tensor(tn(LLM_TENSOR_HC_ATTN_READ,  "weight", i), {n_stream}, 0);
        l.hc_attn_write = create_tensor(tn(LLM_TENSOR_HC_ATTN_WRITE, "weight", i), {n_stream}, 0);
        l.hc_attn_mix   = create_tensor(tn(LLM_TENSOR_HC_ATTN_MIX,   "weight", i), {n_stream, n_stream}, 0);

        if (hparams.is_recurrent(i)) {
            const int64_t h = hparams.ssm_n_group;
            const int64_t d = hparams.ssm_d_state*h;
            const int64_t v = hparams.ssm_d_inner;
            const int64_t r = hparams.ssm_householder_count;
            const int64_t k = hparams.ssm_d_conv;

            l.wq         = create_tensor(tn(LLM_TENSOR_ATTN_Q,       "weight", i), {n_embd, d}, 0);
            l.wk         = create_tensor(tn(LLM_TENSOR_ATTN_K,       "weight", i), {n_embd, d*r}, 0);
            l.wv         = create_tensor(tn(LLM_TENSOR_ATTN_V,       "weight", i), {n_embd, v*r}, 0);
            l.wo         = create_tensor(tn(LLM_TENSOR_ATTN_OUT,     "weight", i), {v, n_embd}, 0);
            l.wqkv_gate  = create_tensor(tn(LLM_TENSOR_ATTN_GATE,    "weight", i), {n_embd, v}, 0);
            l.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,   "weight", i), {k, d + r*(d + v)}, 0);
            l.ssm_alpha  = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,    "weight", i), {n_embd, h}, 0);
            l.ssm_beta   = create_tensor(tn(LLM_TENSOR_SSM_BETA,     "weight", i), {n_embd, h*r}, 0);
            l.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN, "weight", i), {h}, 0);
            l.ssm_dt_b   = create_tensor(tn(LLM_TENSOR_SSM_DT,       "bias",   i), {h}, 0);
            l.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,     "weight", i), {v}, 0);
        } else {
            const int64_t h = hparams.indexer_n_head;
            const int64_t d = hparams.indexer_head_size;

            l.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", i), {n_embd, n_embd_head_k*n_head}, 0);
            l.wk = create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", i), {n_embd, hparams.n_embd_k_gqa(i)}, 0);
            l.wv = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", i), {n_embd, hparams.n_embd_v_gqa(i)}, 0);
            l.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_v*n_head, n_embd}, 0);

            l.indexer_q_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "weight", i), {n_embd}, 0);
            l.indexer_q_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "bias",   i), {n_embd}, 0);
            l.indexer_k_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "weight", i), {d}, 0);
            l.indexer_k_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "bias",   i), {d}, 0);
            l.indexer_attn_q_b = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", i), {n_embd, d*h}, 0);
            l.indexer_attn_k   = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_K,   "weight", i), {n_embd, d}, 0);
            l.indexer_proj     = create_tensor(tn(LLM_TENSOR_INDEXER_PROJ,     "weight", i), {n_embd, h}, 0);
        }

        const int64_t n_ff_dense = hparams.n_ff(i);
        const int64_t n_ff_exp   = hparams.n_ff_exp_arr[i];
        if (!n_ff_dense && !n_ff_exp) {
            continue;
        }

        l.ffn_norm     = create_tensor(tn(LLM_TENSOR_FFN_NORM,     "weight", i), {n_embd}, 0);
        l.hc_ffn_read  = create_tensor(tn(LLM_TENSOR_HC_FFN_READ,  "weight", i), {n_stream}, 0);
        l.hc_ffn_write = create_tensor(tn(LLM_TENSOR_HC_FFN_WRITE, "weight", i), {n_stream}, 0);
        l.hc_ffn_mix   = create_tensor(tn(LLM_TENSOR_HC_FFN_MIX,   "weight", i), {n_stream, n_stream}, 0);

        if (n_ff_dense) {
            l.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, n_ff_dense}, 0);
            l.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff_dense, n_embd}, 0);
        } else {
            const int64_t d = hparams.moe_latent_size;

            l.hc_moe_read      = create_tensor(tn(LLM_TENSOR_HC_MOE_READ,      "weight", i), {n_stream}, 0);
            l.ffn_pre_exp_norm = create_tensor(tn(LLM_TENSOR_FFN_PRE_EXP_NORM, "weight", i), {n_embd}, 0);
            l.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", i), {n_embd, n_expert}, 0);
            l.ffn_exp_probs_b  = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   i), {n_expert}, 0);
            l.ffn_latent_down  = create_tensor(tn(LLM_TENSOR_FFN_LATENT_DOWN,  "weight", i), {n_embd, d}, 0);
            l.ffn_latent_up    = create_tensor(tn(LLM_TENSOR_FFN_LATENT_UP,    "weight", i), {d, n_embd}, 0);
            l.ffn_routed_norm  = create_tensor(tn(LLM_TENSOR_FFN_ROUTED_NORM,  "weight", i), {d}, 0);
            l.ffn_up_exps      = routed.create(tn(LLM_TENSOR_FFN_UP_EXPS,      "weight", i), {d, n_ff_exp, n_expert}, 0);
            l.ffn_down_exps    = routed.create(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", i), {n_ff_exp, d, n_expert}, 0);
            l.ffn_up_shexp     = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,     "weight", i), {n_embd, n_ff_exp}, 0);
            l.ffn_down_shexp   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,   "weight", i), {n_ff_exp, n_embd}, 0);
        }
    }

    routed.finish();
}

std::unique_ptr<llm_graph_context> llama_model_nemochonk::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

namespace {

// writes one indexer key per token into the side cache, at the cells the attention cache uses
class llm_graph_input_nemochonk_idx : public llm_graph_input_i {
public:
    explicit llm_graph_input_nemochonk_idx(const llama_memory_hybrid_idx_context * mctx) : mctx(mctx) {}

    void set_input(const llama_ubatch * ubatch) override {
        mctx->get_idx()->set_input_k_idxs(k_idxs, ubatch);
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);
        return mctx->get_idx() != nullptr && k_idxs->ne[0] == (int64_t) params.ubatch.n_tokens;
    }

    ggml_tensor * k_idxs = nullptr; // I32 [n_tokens]

    const llama_memory_hybrid_idx_context * mctx;
};

} // namespace

llama_model_nemochonk::graph::graph(const llama_model & model, const llm_graph_params & params) :
    llm_build_delta_net_base(params), model(model) {
    const int64_t n_stream = hparams.dsv4_hc_mult;

    auto * inp = build_inp_mem_hybrid();
    auto * ids = build_inp_out_ids();
    auto * x   = build_inp_embd(model.tok_embd);

    // every stream starts as the embedding; streams are the fastest dimension
    auto * streams = ggml_repeat_4d(ctx0, ggml_reshape_2d(ctx0, x, 1, n_embd*n_tokens), n_stream, n_embd*n_tokens, 1, 1);

    // weighted sum of the streams, then the layer norm
    auto read = [&](ggml_tensor * weights, ggml_tensor * norm, int il) {
        auto * sum = build_lora_mm(weights, streams);
        return build_norm(ggml_reshape_2d(ctx0, sum, n_embd, n_tokens), norm, nullptr, LLM_NORM_RMS, il);
    };
    // each stream keeps its mixed share of itself and adds a weighted copy of the update
    auto write = [&](ggml_tensor * mix, ggml_tensor * weights, ggml_tensor * update) {
        auto * w = ggml_reshape_2d(ctx0, weights, 1, n_stream);
        auto * u = ggml_reshape_2d(ctx0, update, 1, n_embd*n_tokens);
        streams = ggml_add(ctx0, build_lora_mm(mix, streams), build_lora_mm(w, u));
    };

    for (int il = 0; il < n_layer; ++il) {
        const auto & l = model.layers[il];

        auto * cur      = read(l.hc_attn_read, l.attn_norm, il);
        // the routed experts read the streams from before this layer's mixer
        auto * shortcut = l.hc_moe_read ? read(l.hc_moe_read, l.ffn_pre_exp_norm, il) : nullptr;
        cb(cur, "attn_norm", il);

        if (hparams.is_recurrent(il)) {
            cur = build_gdp(inp->get_recr(), cur, il);
        } else {
            cur = build_mqa(inp, cur, il);
        }
        write(l.hc_attn_mix, l.hc_attn_write, cur);

        if (l.ffn_norm) {
            cur = read(l.hc_ffn_read, l.ffn_norm, il);
            if (shortcut) {
                cur = build_moe(cur, shortcut, il);
            } else {
                cur = build_ffn(cur,
                        l.ffn_up,   nullptr, nullptr,
                        nullptr,    nullptr, nullptr,
                        l.ffn_down, nullptr, nullptr,
                        nullptr,
                        LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
            }
            write(l.hc_ffn_mix, l.hc_ffn_write, cur);
        }
        cb(streams, "l_out", il);
    }

    x = read(model.hc_head_read, model.output_norm, -1);
    if (ids) {
        x = ggml_get_rows(ctx0, x, ids);
    }
    cb(x, "result_norm", -1);
    res->t_embd = x;

    x = build_lora_mm(model.output, x);
    cb(x, "result_output", -1);
    res->t_logits = x;

    ggml_build_forward_expand(gf, x);
}

ggml_tensor * llama_model_nemochonk::graph::build_gdp(llm_graph_input_rs * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];

    const int64_t h = hparams.ssm_n_group;
    const int64_t d = hparams.ssm_d_state;
    const int64_t v = hparams.ssm_d_inner/h;
    const int64_t r = hparams.ssm_householder_count;
    const int64_t t = ubatch.n_seq_tokens;
    const int64_t s = ubatch.n_seqs;
    const int64_t channels = h*(d + r*(d + v));
    GGML_ASSERT(ubatch.equal_seqs() && t*s == n_tokens);

    auto * qkv = ggml_concat(ctx0, build_lora_mm(l.wq, x), build_lora_mm(l.wk, x), 0);
    qkv = ggml_concat(ctx0, qkv, build_lora_mm(l.wv, x), 0);
    qkv = ggml_reshape_3d(ctx0, qkv, channels, t, s);

    auto * conv  = build_conv_state(inp, inp->mctx->get_r_l(il), qkv, hparams.ssm_d_conv, channels, il);
    auto * mixed = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv, l.ssm_conv1d));

    // q: one set of heads, k and v: r sets, update-major
    auto part = [&](int64_t offset, int64_t width, int64_t steps) {
        return ggml_view_4d(ctx0, mixed, width, h, steps, n_tokens,
                width*mixed->nb[0], width*h*mixed->nb[0], mixed->nb[1], offset*mixed->nb[0]);
    };
    auto * q     = build_gdn_l2_norm(ctx0, part(0,   d, 1), 1e-6f);
    auto * k     = build_gdn_l2_norm(ctx0, part(h*d, d, r), 1e-6f);
    auto * value = part(h*d*(1 + r), v, r);

    auto * beta = ggml_sigmoid(ctx0, build_lora_mm(l.ssm_beta, x));
    auto * g    = ggml_softplus(ctx0, ggml_add(ctx0, build_lora_mm(l.ssm_alpha, x), l.ssm_dt_b));
    g = ggml_mul(ctx0, g, l.ssm_a);
    if (hparams.ssm_decay_min < 0.0f) {
        g = ggml_clamp(ctx0, g, hparams.ssm_decay_min, 0.0f);
    }

    // a token is r delta-net steps: the decay acts on the first one, only the read of the last one is kept
    // (repeated rather than left-padded, which Metal does not support and would run on the CPU)
    q = ggml_repeat_4d(ctx0, q, d, h, r, n_tokens);
    g = ggml_pad(ctx0, ggml_reshape_3d(ctx0, g, h, 1, n_tokens), 0, r - 1, 0, 0);

    // the delta-net kernel expects a square state, so the value rows are padded
    value = ggml_pad(ctx0, value, d - v, 0, 0, 0);

    auto * states = inp->mctx->get_s_l(il);
    auto * state  = ggml_reshape_4d(ctx0, build_rs(inp, states, hparams.n_embd_s(), s), d, d, h, s);
    auto * out = build_recurrent_attn(inp, states,
            ggml_reshape_4d(ctx0, q,     d, h, t*r, s),
            ggml_reshape_4d(ctx0, k,     d, h, t*r, s),
            ggml_reshape_4d(ctx0, value, d, h, t*r, s),
            ggml_reshape_4d(ctx0, g,     1, h, t*r, s),
            ggml_reshape_4d(ctx0, beta,  1, h, t*r, s), state, il);

    // keep the output of the last update of every token
    out = ggml_view_3d(ctx0, out, v, h, n_tokens, out->nb[1], r*out->nb[2], (r - 1)*out->nb[2]);
    out = ggml_cont_2d(ctx0, out, v*h, n_tokens);
    out = ggml_mul(ctx0, out, ggml_silu(ctx0, build_lora_mm(l.wqkv_gate, x)));
    out = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, out, v, h, n_tokens), hparams.f_norm_rms_eps);
    out = ggml_mul(ctx0, ggml_reshape_2d(ctx0, out, v*h, n_tokens), l.ssm_norm);
    return build_lora_mm(l.wo, out);
}

// Lightning indexer: sum over heads of w_h * relu(q_h . k), one key per cached token.
// Returns the indices of the top-k visible cells per query, or nullptr when the cache fits in top-k.
ggml_tensor * llama_model_nemochonk::graph::build_top_k(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];

    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);
    const auto * cache    = mctx_hyb->get_idx();
    GGML_ASSERT(cache && cache->get_n_kv() == inp->get_attn()->mctx->get_n_kv() &&
            "the indexer cache must track the attention cache cell for cell");

    const int64_t dim   = hparams.indexer_head_size;
    const int64_t heads = hparams.indexer_n_head;
    const int64_t n_kv  = cache->get_n_kv();

    // one input for all layers: the keys go to the same cells in every layer
    if (!idx_inp) {
        auto idx = std::make_unique<llm_graph_input_nemochonk_idx>(mctx_hyb);
        idx->k_idxs = cache->build_input_k_idxs(ctx0, ubatch);
        ggml_set_input(idx->k_idxs);
        idx_inp = idx.get();
        res->add_input(std::move(idx));
    }

    auto * k = build_lora_mm(l.indexer_attn_k, x);
    k = build_norm(k, l.indexer_k_norm, l.indexer_k_norm_b, LLM_NORM, il);
    k = ggml_reshape_3d(ctx0, k, dim, 1, n_tokens);
    ggml_build_forward_expand(gf, cache->cpy_k(ctx0, k, static_cast<llm_graph_input_nemochonk_idx *>(idx_inp)->k_idxs, il));

    if (n_kv <= (int64_t) hparams.indexer_top_k) {
        return nullptr;
    }

    // the queries of stream s only meet the keys of stream s
    const int64_t n_stream = mctx_hyb->get_n_stream();
    GGML_ASSERT(n_tokens % n_stream == 0);
    const int64_t tps = n_tokens/n_stream;

    auto * keys = cache->get_k(ctx0, il); // [dim, 1, n_kv, n_stream]
    keys = ggml_view_3d(ctx0, keys, dim, n_kv, n_stream, keys->nb[2], keys->nb[3], 0);

    auto * q = build_norm(x, l.indexer_q_norm, l.indexer_q_norm_b, LLM_NORM, il);
    q = build_lora_mm(l.indexer_attn_q_b, q);
    q = ggml_reshape_3d(ctx0, q, dim, heads*tps, n_stream);

    auto * weights = ggml_scale(ctx0, build_lora_mm(l.indexer_proj, x), 1.0f/sqrtf(float(dim*heads)));
    weights = ggml_reshape_4d(ctx0, weights, 1, heads, tps, n_stream);

    auto * score = ggml_mul_mat(ctx0, keys, q);                     // [n_kv, heads*tps, n_stream]
    score = ggml_reshape_4d(ctx0, score, n_kv, heads, tps, n_stream);
    score = ggml_mul(ctx0, ggml_relu(ctx0, score), weights);
    // sum the heads as strided slices: no permuted copy of the [n_kv, heads, tps, n_stream] scores
    auto * per_head = score;
    score = ggml_view_4d(ctx0, per_head, n_kv, 1, tps, n_stream, per_head->nb[1], per_head->nb[2], per_head->nb[3], 0);
    for (int64_t h = 1; h < heads; ++h) {
        score = ggml_add(ctx0, score, ggml_view_4d(ctx0, per_head, n_kv, 1, tps, n_stream,
                per_head->nb[1], per_head->nb[2], per_head->nb[3], h*per_head->nb[1]));
    }
    score = ggml_reshape_3d(ctx0, heads == 1 ? ggml_cont(ctx0, score) : score, n_kv, tps, n_stream); // [n_kv, tps, n_stream]

    // invisible cells must not win the selection
    auto * mask = inp->get_attn()->get_kq_mask();
    if (mask->type != GGML_TYPE_F32) {
        mask = ggml_cast(ctx0, mask, GGML_TYPE_F32);
    }
    score = ggml_add(ctx0, score, ggml_reshape_3d(ctx0, mask, n_kv, tps, n_stream));
    cb(score, "indexer_score", il);

    auto * top_k = ggml_cont(ctx0, ggml_top_k(ctx0, score, hparams.indexer_top_k));
    top_k = ggml_reshape_4d(ctx0, top_k, hparams.indexer_top_k, tps, 1, n_stream);
    cb(top_k, "indexer_top_k", il);
    return top_k;
}

ggml_tensor * llama_model_nemochonk::graph::build_mqa(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];

    auto * q = ggml_reshape_3d(ctx0, build_lora_mm(l.wq, x), n_embd_head_k, n_head, n_tokens);
    auto * k = ggml_reshape_3d(ctx0, build_lora_mm(l.wk, x), n_embd_head_k, hparams.n_head_kv(il), n_tokens);
    auto * v = ggml_reshape_3d(ctx0, build_lora_mm(l.wv, x), n_embd_head_v, hparams.n_head_kv(il), n_tokens);

    auto * top_k = build_top_k(inp, x, il);
    const float kq_scale = 1.0f/sqrtf(float(n_embd_head_k));

    auto * attn = inp->get_attn();
    if (!top_k) {
        return build_attn(attn, l.wo, nullptr, nullptr, q, k, v, nullptr, nullptr, nullptr, kq_scale, il);
    }

    // sparse attention: the same cache and mask as the dense path, with only the top-k cells unmasked
    if (attn->self_k_rot) {
        q = llama_mul_mat_hadamard(ctx0, q, attn->self_k_rot);
        k = llama_mul_mat_hadamard(ctx0, k, attn->self_k_rot);
    }
    if (attn->self_v_rot) {
        v = llama_mul_mat_hadamard(ctx0, v, attn->self_v_rot);
    }

    ggml_build_forward_expand(gf, q);
    ggml_build_forward_expand(gf, v);
    ggml_build_forward_expand(gf, k);

    const auto * mctx_cur = attn->mctx;
    ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k, attn->get_k_idxs(), il));
    ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v, attn->get_v_idxs(), il));

    auto * kq_mask = attn->get_kq_mask();

    // -inf everywhere, then 0 at the selected cells, then the regular mask on top
    auto * mask_all = ggml_fill(ctx0, kq_mask, -INFINITY);
    mask_all = ggml_view_4d(ctx0, mask_all, 1, mask_all->ne[0], mask_all->ne[1], mask_all->ne[3],
            mask_all->nb[0], mask_all->nb[1], mask_all->nb[2], 0);

    auto * rows = ggml_view_4d(ctx0, top_k, top_k->ne[0], top_k->ne[1], top_k->ne[3], 1,
            top_k->nb[1], top_k->nb[2], top_k->ne[3]*top_k->nb[3], 0);
    auto * zeros = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, ggml_nelements(top_k));
    zeros = ggml_reshape_4d(ctx0, ggml_fill(ctx0, zeros, 0.0f), 1, rows->ne[0], rows->ne[1], rows->ne[2]);

    auto * mask = ggml_set_rows(ctx0, mask_all, zeros, rows);
    mask = ggml_view_4d(ctx0, mask, mask->ne[1], mask->ne[2], 1, mask->ne[3], mask->nb[2], mask->nb[3], mask->nb[3], 0);
    mask = ggml_add(ctx0, mask, kq_mask);

    auto * cur = build_attn_mha(q, mctx_cur->get_k(ctx0, il), mctx_cur->get_v(ctx0, il),
            nullptr, mask, nullptr, nullptr, kq_scale, il);
    cb(cur, "kqv_out", il);

    // the rotation is its own inverse, so undo it on the value side of the output
    if (attn->self_v_rot) {
        cur = llama_mul_mat_hadamard(ctx0, cur, attn->self_v_rot);
    }
    return build_lora_mm(l.wo, cur);
}

// routed experts work in a latent space of moe_latent_size, the shared expert in the hidden space
ggml_tensor * llama_model_nemochonk::graph::build_moe(ggml_tensor * x, ggml_tensor * routed, int il) {
    const auto & l = model.layers[il];

    auto * logits = build_lora_mm(l.ffn_gate_inp, routed);
    auto * latent = build_lora_mm(l.ffn_latent_down, routed);
    // streamed experts: decode steps read the per-layer decode windows instead of the shared prefill bank
    auto * up   = moe_decode_phase && l.ffn_up_exps_dec   ? l.ffn_up_exps_dec   : l.ffn_up_exps;
    auto * down = moe_decode_phase && l.ffn_down_exps_dec ? l.ffn_down_exps_dec : l.ffn_down_exps;
    if (moe_slots) {
        moe_slots->set_lookahead_pred(nullptr);
    }
    latent = build_moe_ffn(latent,
            l.ffn_gate_inp,
            up,
            nullptr,
            down,
            l.ffn_exp_probs_b,
            hparams.n_expert, hparams.n_expert_used,
            LLM_FFN_RELU_SQR, hparams.expert_weights_norm,
            hparams.expert_weights_scale,
            (llama_expert_gating_func_type) hparams.expert_gating_func,
            il, logits);
    latent = build_norm(latent, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, il);

    auto * shared = build_ffn(x,
            l.ffn_up_shexp,   nullptr, nullptr,
            nullptr,          nullptr, nullptr,
            l.ffn_down_shexp, nullptr, nullptr,
            nullptr,
            LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
    return ggml_add(ctx0, shared, build_lora_mm(l.ffn_latent_up, latent));
}
