#pragma once
#include "llama-model.h"
#include "llama-moe-protected-cache.h"
#include <cstdlib>
#include <map>

// Shared prefill banks and decode windows, grouped by family and quantization.
class llama_moe_tensor_loader {
public:
    llama_moe_tensor_loader(llama_model_base & model, llama_model_loader & ml, std::vector<llama_layer> * visits = nullptr);
    ggml_tensor * create(const LLM_TN_IMPL & name, const std::initializer_list<int64_t> & dims, int flags);
    void create_gate_up(llama_layer & layer, int il, int64_t n_ff_exp, int flags);
    void finish();
private:
    llama_model_base & model;
    llama_model_loader & ml;
    const LLM_TN tn;
    std::vector<llama_layer> & slot_layers;
    const bool shared_prefill;
    int64_t dec_c, k_pf, prefill_cap;
    bool dec_enabled;
    std::vector<int32_t> layer_c;
    std::vector<int> decode_owner;
    std::vector<int64_t> decode_width;
    std::map<std::pair<ggml_type, size_t>, std::vector<int>> groups[4];
    std::map<std::string, int64_t> group_slots;
    int protected_override = -1; // set by LLAMA_MOE_VRAM_EXPERT_MIB; -1 = LLAMA_MOE_PROTECTED_SLOTS
    std::vector<int> protected_split; // per layer, set by LLAMA_MOE_VRAM_LAYER_SPLIT; empty = uniform
    std::string family_name(int fi, int il) const;
    void layout_windows();
    size_t group_bytes(int fi, const std::pair<const std::pair<ggml_type, size_t>, std::vector<int>> & group) const;
    size_t slot_bytes() const;
    void apply_vram_budget();
    void apply_layer_split(size_t budget, int uniform);
    int protected_maximum() const {
        return int(std::min<int64_t>({prefill_cap, model.hparams.n_expert, 1024})) - 15;
    }
    bool protected_cache_on(int il) const {
        if (!dec_enabled || il < 0 || il >= (int) layer_c.size()) return false;
        const char * unified = std::getenv("LLAMA_MOE_PREFETCH_UNIFIED");
        return llm_arch_supports_les(model.arch) &&
            std::getenv("LLAMA_LES_DECODE_BANK") && layer_c[il] == 12 && k_pf == 3 &&
            !(unified && *unified == '0');
    }
    int64_t width_of(int il) const {
        if (!dec_enabled || il < 0 || il >= (int) layer_c.size()) return 0;
        const int protected_slots = !protected_cache_on(il) ? 0
            : !protected_split.empty() ? protected_split[il]
            : protected_override >= 0 ? protected_override : les_protected_slots(protected_maximum());
        return layer_c[il] + k_pf + protected_slots;
    }
    int64_t slots_for(const LLM_TN_IMPL & name) const {
        const auto it = group_slots.find(name.str());
        return it == group_slots.end() ? prefill_cap : it->second;
    }
};
