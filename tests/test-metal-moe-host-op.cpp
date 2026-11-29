// GPU slot lookup host ops on Metal (docs/les/gpu-slot-lookup.md): a chain of MoE "layers" where the
// RESIDENT phase takes its slot ids from a table lookup on the GPU and the MISSING phase waits for
// a host op that the Metal backend runs mid-graph. The result must equal plain mul_mat_id exactly.
#include "ggml.h"
#include "ggml-backend.h"
#include "../ggml/src/ggml-metal/ggml-metal-impl.h"
#include "../ggml/src/ggml-metal/bridge.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

constexpr int n_embd = 32, n_expert = 4, n_used = 2, n_layer = 3;

struct host_layer {
    void * ticket = nullptr;
    int calls = 0;
};

// Writes the MISSING-phase ids from what the GPU saw, then completes one readiness epoch.
void host_op(ggml_tensor * dst, const ggml_tensor * experts, const ggml_tensor * seen, int ith, int, void * userdata) {
    if (ith != 0) return;
    auto * layer = static_cast<host_layer *>(userdata);
    // A slow host op: the MISSING phase must still wait for it.
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    const auto * e = static_cast<const int32_t *>(experts->data);
    const auto * g = static_cast<const int32_t *>(seen->data);
    auto * out = static_cast<int32_t *>(dst->data);
    for (int i = 0; i < n_used; ++i) {
        const int32_t slot = e[i];   // identity slot map
        if (g[i] >= 0 && g[i] != slot) throw std::runtime_error("GPU lookup returned a wrong slot");
        out[i] = g[i] >= 0 ? slot : -slot - 1;
    }
    ++layer->calls;
    les_io_signal(layer->ticket, les_io_begin(layer->ticket));
}

std::vector<float> run(ggml_backend_t backend, bool host, int repeats) {
    auto * ctx = ggml_init({16*1024*1024, nullptr, true});
    // layers 0 and 1 share weights, so their epochs come from one ticket
    ggml_tensor * weights[2] = {
        ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, n_embd, n_expert),
        ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, n_embd, n_expert),
    };
    auto * table = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_expert, n_layer);
    auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, 1, 1);
    ggml_tensor * experts[n_layer];
    host_layer layers[n_layer];
    auto * graph = ggml_new_graph(ctx);
    ggml_tensor * cur = x;
    for (int il = 0; il < n_layer; ++il) {
        auto * w = weights[il < 2 ? 0 : 1];
        experts[il] = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, 1);
        ggml_tensor * out;
        if (host) {
            auto * view = ggml_view_2d(ctx, table, 1, n_expert, sizeof(int32_t), il*table->nb[1]);
            auto * rows = ggml_get_rows(ctx, view, experts[il]);
            ggml_set_output(rows);
            auto * gpu = ggml_reshape_2d(ctx, rows, n_used, 1);
            auto * op = ggml_map_custom2(ctx, experts[il], gpu, host_op, 1, &layers[il]);
            op->op_params[GGML_MOE_GPU_LOOKUP_PARAM] = GGML_MOE_GPU_LOOKUP;
            op->op_params[GGML_MOE_GPU_LOOKUP_SPIN_PARAM] = il == 1 ? 2000 : 0;
            ggml_build_forward_expand(graph, gpu);
            ggml_build_forward_expand(graph, op);
            auto * resident = ggml_mul_mat_id(ctx, w, cur, gpu);
            auto * missing = ggml_mul_mat_id(ctx, w, cur, op);
            resident->op_params[GGML_MOE_PHASE_PARAM] = GGML_MOE_PHASE_RESIDENT;
            missing->op_params[GGML_MOE_PHASE_PARAM] = GGML_MOE_PHASE_MISSING;
            ggml_build_forward_expand(graph, resident);
            out = ggml_add(ctx, resident, missing);
        } else {
            out = ggml_mul_mat_id(ctx, w, cur, experts[il]);
        }
        auto * a = ggml_view_2d(ctx, out, n_embd, 1, out->nb[2], 0);
        auto * b = ggml_view_2d(ctx, out, n_embd, 1, out->nb[2], out->nb[1]);
        cur = ggml_reshape_3d(ctx, ggml_scale(ctx, ggml_add(ctx, a, b), 0.25f), n_embd, 1, 1);
    }
    ggml_build_forward_expand(graph, cur);
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (host && !ggml_backend_buffer_is_host(buffer)) throw std::runtime_error("shared Metal buffers are required");

    std::vector<float> w(n_embd*n_embd*n_expert), input(n_embd);
    for (int k = 0; k < 2; ++k) {
        for (size_t i = 0; i < w.size(); ++i) w[i] = std::sin(float(i + 7*k) * 0.01f);
        ggml_backend_tensor_set(weights[k], w.data(), 0, ggml_nbytes(weights[k]));
    }
    for (int i = 0; i < n_embd; ++i) input[i] = std::cos(float(i) * 0.3f);
    ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
    const int32_t chosen[n_layer][n_used] = {{1, 3}, {0, 2}, {3, 0}};
    // layer 0: both visible, layer 1: none, layer 2: one of two
    const int32_t visible[n_layer][n_expert] = {{0, 1, 2, 3}, {-1, -1, -1, -1}, {-1, -1, -1, 3}};
    for (int il = 0; il < n_layer; ++il) {
        ggml_backend_tensor_set(experts[il], chosen[il], 0, sizeof(chosen[il]));
    }
    void * tickets[2] = {};
    if (host) {
        ggml_backend_tensor_set(table, visible, 0, sizeof(visible));
        for (int k = 0; k < 2; ++k) {
            tickets[k] = les_io_create();
            les_io_register(tickets[k], weights[k]->data);
        }
        for (int il = 0; il < n_layer; ++il) layers[il].ticket = tickets[il < 2 ? 0 : 1];
    }

    std::vector<float> result(n_embd);
    for (int r = 0; r < repeats; ++r) {
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("Metal graph computation failed");
    }
    ggml_backend_tensor_get(cur, result.data(), 0, ggml_nbytes(cur));
    for (int il = 0; host && il < n_layer; ++il) {
        if (layers[il].calls != repeats) throw std::runtime_error("a host op did not run once per graph");
    }
    for (void * ticket : tickets) les_io_destroy(ticket);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return result;
}

} // namespace

int main() {
    ggml_backend_load_all();
    auto backend = ggml_backend_init_by_name("MTL0", nullptr);
    if (!backend) throw std::runtime_error("Metal is required");
    const auto reference = run(backend, false, 1);
    // Several graphs in a row check that the readiness values carry over between graphs.
    const auto lookup = run(backend, true, 3);
    if (std::memcmp(reference.data(), lookup.data(), reference.size()*sizeof(float)) != 0)
        throw std::runtime_error("GPU slot lookup changed the expert result");
    ggml_backend_free(backend);
    return 0;
}
