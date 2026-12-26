#include "llama-cparams.h"
#include "llama-graph.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>

static bool check_reset(ggml_backend_t backend, int zero) {
    llm_graph_result result(64);
    llm_graph_params params{};
    params.res = &result;
    params.hparams.n_layer = 1;
    llm_graph_context graph(params);
    auto * ctx = result.get_ctx();
    auto * states = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 2);
    auto * rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2);
    auto * extra = ggml_view_1d(ctx, rows, 0, 0);
    auto * output = graph.build_rs(states, rows, extra, 4, 2, 2, 0, 2, zero);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx, backend));
    if (!buf) return false;
    const float data[] = {1, 2, 3, 4, NAN, INFINITY, -INFINITY, 8};
    const int32_t ids[] = {0, 1};
    ggml_backend_tensor_set(states, data, 0, sizeof(data));
    ggml_backend_tensor_set(rows, ids, 0, sizeof(ids));
    if (ggml_backend_graph_compute(backend, result.get_gf()) != GGML_STATUS_SUCCESS) return false;

    float out[8];
    ggml_backend_tensor_get(output, out, 0, sizeof(out));
    for (int i = 0; i < 8; ++i) {
        const float expected = i/4 == zero ? 0 : data[i];
        if (std::isnan(expected) ? !std::isnan(out[i]) : out[i] != expected) {
            std::fprintf(stderr, "%s reset row %d, element %d: got %g, expected %g\n",
                    ggml_backend_name(backend), zero, i, out[i], expected);
            return false;
        }
    }
    return true;
}

int main() {
    ggml_backend_load_all();
    bool ok = true;
    ggml_backend_ptr cpu(ggml_backend_init_by_name("CPU", nullptr));
    ggml_backend_ptr metal(ggml_backend_init_by_name("MTL0", nullptr));
    if (!cpu) return 1;
    for (int zero : {-1, 1}) {
        ok &= check_reset(cpu.get(), zero);
        if (metal) ok &= check_reset(metal.get(), zero);
    }
    return ok ? 0 : 1;
}
