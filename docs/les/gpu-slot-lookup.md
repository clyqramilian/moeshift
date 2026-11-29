# GPU slot lookup for MoE decode

> **Status: experimental draft, opt-in, not yet compiled for Metal.** Off unless
> `LLAMA_MOE_GPU_SLOT_LOOKUP` is set. This is option C of the
> [decode handoff](decode-handoff.md#c-resident-slot-lookup-on-the-gpu-fewer-splits) analysis.
> The CPU parts build on Linux and their unit tests pass; the Metal parts
> (`ggml-metal-context.m`, `ggml-metal-device.m`, `ggml-metal-ops.cpp`, the Metal test) have not
> been compiled for Metal or run. No speed figure below is measured.

## Problem

In single-token decode every MoE layer sends the router output from Metal to the CPU slot op
(`llama_moe_slot_runtime::process`) and back. With 48 MoE layers on Qwen 3.8 Flash Next the
scheduler runs 98 splits per token, and the GPU waits at each CPU split. The event handoff
(`LLAMA_MOE_DECODE_HANDOFF=2`) shortened that wait by +2.8% but kept the round trip: the GPU
cannot compute even the experts that are already in the decode cache until the CPU has mapped
them to slots.

## Idea

Publish each layer's expert-to-slot map in a table the GPU can read. Right after the router, a
`get_rows` on that table gives the slot ids of the experts that are already resident, and the
RESIDENT phase computes them without waiting. The slot op still runs once per layer, unchanged in
policy, but on a host thread of the Metal backend, while the GPU continues. It maps the remaining
experts, starts their SSD reads and writes the ids of the MISSING phase. Only the MISSING phase
waits for it. The whole decode graph becomes one Metal split.

```mermaid
sequenceDiagram
    participant G as GPU (one command buffer per segment)
    participant H as Metal host thread
    participant R as SSD reader thread
    G->>G: attention(l), router(l), table lookup(l)
    G-->>H: signal host_event = v(l)
    par
        G->>G: shared expert(l), RESIDENT(l) with looked-up slots
    and
        H->>H: process(l): LRFU, slots for the rest, prefetch arm
        H->>H: write MISSING ids, publish table(l) for the next token
        H->>R: start reads (or complete the epoch at once if none)
        R-->>G: signal readiness epoch of layer l
    end
    G->>G: wait epoch(l), MISSING(l), combine, attention(l+1) ...
```

## Data flow per layer

1. **GPU, segment ending at the host op:** router top-k, then
   `ids_gpu = get_rows(table[l], selected_experts)`. The command buffer ends with
   `encodeSignalEvent(host_event, v)`.
2. **GPU, next segment (no wait):** the shared expert and the RESIDENT `mul_mat_id`s use
   `ids_gpu`. Entries of `-1` (not visible) are skipped by the existing kernel, which writes zeros
   for them.
3. **Host thread:** waits for `host_event >= v` (blocking, or polling for up to 2 ms in mode `2`),
   then calls the slot op (`map_custom_gpu[_lookahead]` → `process(..., gpu_ids)`). It
   - reads `selected_experts` and `ids_gpu` directly from shared memory and checks that `ids_gpu`
     equals the table it published last time (otherwise it aborts; see risks);
   - runs the unchanged cache policy (demand LRFU, protected slots, eviction, prefetch arming);
   - writes the MISSING ids: positive where the GPU already computed the expert (the MISSING
     kernel skips it), `-slot-1` everywhere else, including experts that are resident on the CPU
     side but were not visible to the GPU ("soft misses");
   - publishes the new map for the next token, retires a few entries for the prefetch worker and
     updates the worker pins (below);
   - completes exactly one readiness epoch of the layer: through the demand reader after the
     reads, or at once when nothing is missing.
4. **GPU, segment starting at MISSING:** waits for that epoch (`encodeWaitForEvent` on the
   layer's `les_io` event), computes the MISSING experts, adds both phases and continues.

The output equals the switch-off path: the same router experts are computed from the same slot
contents, each expert in exactly one phase, and `resident + missing` adds a zero for the other
phase, exactly as today. Only the split between the phases changes.

## Shared memory layout

| Object | Where | Size | Writer → reader |
|---|---|---|---|
| Slot table `les_gpu_slot_table`, `I32[n_layer][n_expert]`, `-1` = not visible | Runtime-owned Metal buffer from the decode tensors' device buffer type; must be CPU-visible (shared) | 48 × 512 × 4 B = 96 KiB | slot op of layer *l* → lookup of layer *l* in the next token |
| `selected_experts` (argsort result) and `ids_gpu` (`get_rows` result) | Graph compute buffer, marked as graph outputs so the allocator does not reuse them while the host thread reads | ~2 KiB per layer | GPU → host thread after `host_event` |
| Lookahead prediction (`pred`) | Same, also marked as output | ≤ 64 B per layer | GPU → host thread |
| MISSING ids (output of the host op) | Graph compute buffer; live from the host op until MISSING | 40 B per layer | host thread → GPU after the epoch |
| `host_event` | `MTLSharedEvent` of the Metal context, value per host op | — | GPU → host thread |
| Readiness epochs | Existing per-layer `les_io` tickets | — | host thread / reader → GPU |

The CPU keeps a mirror of each table (`les_gpu_lookup::published`) and a per-expert pin mask, both
in `layer_state` and guarded by the layer mutex (`src/llama-moe-gpu-lookup.h`).

## Why the cache stays correct

The invariant: **an entry the GPU can see always names the expert held in that slot, and no writer
touches that slot while a lookup that may have seen it is in flight.**

- **Only the slot op of a layer changes that layer's table** (`les_gpu_lookup::sync` and `retire`).
  It runs after the GPU's lookup of the same token, and the next lookup of that layer runs after
  this layer's readiness epoch, so the change is visible in time (the same CPU-write-before-signal
  assumption the expert reads already make).
- **Demand misses** may evict published experts that the current token did not request: the
  RESIDENT phase of this token reads only requested slots, and the next lookup sees the change.
  Newly read experts are published at once but become visible only after their reads completed.
- **Prefetch worker:** it runs between layers and may claim a slot while the GPU looks up that
  layer, so it must never evict a pinned expert: one that is published or requested in the
  current step (`claim_slot_in_window` passes `lookup.pins` to the protected cache's victim
  choice and skips pinned slots in the LRU fallback). To leave it room, each slot op
  **retires** up to `LLAMA_MOE_PREFETCH_READ` (2) of the oldest unrequested recent entries:
  they stay cached on the CPU side but are hidden from the GPU. If the router selects a retired or
  freshly prefetched expert, the CPU finds it resident, so no read is needed, but it runs in the
  MISSING phase. Prefetched experts therefore never save a read later than today; their first
  use simply moves behind the gate. The retired entries are the ones the worker's victim choice
  would prefer anyway, so cache contents stay close to the switch-off path but are not
  guaranteed identical, and hit rates can differ slightly.
- **Prefetch publication** updates the CPU map only; the next slot op publishes it.
- **Protected cache:** hits, misses, promotions and LRFU scores are computed by the same code in
  the same order. The retirement uses the protected cache's own recent-group victim order.
- **Phase changes:** the first non-window slot op (prefill) after decode hides all tables; entering
  decode clears and republishes them; parking, adaptive phase changes and every
  `clear_layer_cache` clear them; a prewarm eviction unpublishes its victim. These all run while
  no lookup of the affected layers is in flight.
- **Readiness:** the encoder fixes the epoch to wait for before it commits anything:
  the ticket's current value plus the number of host ops on that ticket earlier in the graph.
  The slot op of a lookup graph completes exactly one epoch, after writing its ids and table.
  A MISSING group whose ids come from a host op outside the graph (eval-callback subgraphs)
  waits for the current value instead.
- **Errors:** an exception in the slot op aborts the process, as a failed demand read already
  does (the GPU would otherwise wait for its epoch). A host op whose GPU signal never comes
  (failed command buffer) is detected in `ggml_metal_synchronize`, which puts the backend in its
  error state; a wait longer than 60 s aborts.

Scope: Qwen decode windows only (`qwen4exp`, `qwen35moe`), with the unified prefetch window.
`enable_gpu_lookup` rejects Inkling 2's shared loop windows, partitioned prefetch, missing decode
windows, non-Metal builds and private (non-shared) Metal buffers, so context creation fails with
a message instead of running a path that was not designed for them.

## Switch

`LLAMA_MOE_GPU_SLOT_LOOKUP` in the model configuration's `env`:

| Value | Behaviour |
|---|---|
| unset, `0` | Unchanged (default) |
| `1` | GPU slot lookup; the host thread blocks on the GPU signal |
| `2` | GPU slot lookup; the host thread polls for up to 2 ms first (one busy CPU core during decode) |

The router accepts only these values; `llama_context` validates them and calls
`llama_moe_slot_runtime::enable_gpu_lookup`. With the switch on, decode graphs contain no CPU
split, so `LLAMA_MOE_DECODE_HANDOFF` has nothing to act on.

With the switch off, the only changes on existing paths are: `supports_op` accepts marked
`MAP_CUSTOM2/3` nodes (never built when off), the per-node encoder loop moved into
`ggml_metal_encode_nodes` (mechanical), `ggml_metal_graph_compute` and `graph_optimize` check
the graph for host ops, `synchronize` returns at once when no host queue exists, the LES
condition in `build_moe_ffn` is computed earlier (same expression), and `start_demand` creates
its tickets through `ensure_demand_tickets` (same code).

## Expected gain (unmeasured)

The remaining per-layer cost of the round trip comes from GPU idle between the router split and
the next split plus encoding on the critical path. With the lookup, both overlap with the
RESIDENT phase: the shared expert and ~7 resident experts (~1.75 MB each at ~100–125 GB/s,
roughly 0.1–0.15 ms per layer), while the host turnaround is the wake-up (a few µs polling,
tens of µs blocking), `process()` (~31 µs) and the signal-to-resume latency. Encoding of the whole
token runs on several threads ahead of the GPU.

- **Estimate:** 0–6 ms/token (0–9%, ~66.6 → ~61 ms) if the host turnaround fits under the RESIDENT
  phase. Not a measurement.
- **Could be lower or negative:** ~97 command buffers per token instead of ~98 splits (driver
  cost per command buffer is unknown); soft misses move work behind the gate; layers where most
  experts miss still wait for SSD reads exactly as today (~17–20 ms/token); mode `2` costs a CPU
  core, which may take power from the GPU on a fanless MacBook.

## Risks

- **Visibility of CPU writes** to a buffer a running command buffer reads after an event wait.
  The design relies on the same assumption as `les_io_signal`; the `ids_gpu` check in `process`
  aborts on any mismatch instead of producing wrong output silently.
- **Command buffer count** and the cost of 97 `encodeSignalEvent`/`encodeWaitForEvent` pairs.
- **Host thread latency** under load (QoS user-interactive serial queue).
- **Captures** (`GGML_METAL_CAPTURE_COMPUTE`) are skipped for lookup graphs, and the abort
  callback does not interrupt a lookup graph (every command buffer is committed at once).
- **Graph memory:** marking `selected_experts`, `ids_gpu` and `pred` as outputs keeps ~100 KiB
  more of the compute buffer allocated per decode graph.

## Files touched

| File | Change |
|---|---|
| `src/llama-moe-gpu-lookup.h` (new) | Table mirror, `sync`, `retire`, pins, MISSING ids |
| `src/llama-moe-slot.h`, `.cpp` | `enable_gpu_lookup`, `build_gpu_lookup`, host-op entry points, table maintenance in `process`, worker pins in `claim_slot_in_window`, `ensure_demand_tickets`, `signal_empty_epoch`, clearing on phase changes |
| `src/llama-graph.cpp` | `build_moe_ffn`: lookup before the slot op, RESIDENT uses `ids_gpu`, host op expanded right after the router |
| `src/llama-context.cpp`, `.h` | Reads and validates the switch, enables the runtime |
| `tools/server/server-les-router.cpp` | Allows and validates the variable |
| `ggml/src/ggml-metal/ggml-metal-impl.h` | `GGML_MOE_GPU_LOOKUP` marker and spin parameter |
| `ggml/src/ggml-metal/ggml-metal-device.m` | `supports_op` for marked `MAP_CUSTOM2/3` with shared buffers |
| `ggml/src/ggml-metal/ggml-metal-ops.cpp` | Marked host ops encode nothing |
| `ggml/src/ggml-metal/ggml-metal-context.m` | `ggml_metal_graph_compute_host_ops` (segments, events, epochs, host queue), cuts for `graph_optimize`, host-queue drain in `synchronize` and `free`, `ggml_metal_encode_nodes` extracted |
| `tests/test-les-gpu-lookup.cpp` (new) | CPU simulation of GPU, slot op and prefetch worker |
| `tests/test-metal-moe-host-op.cpp` (new) | Metal: three-layer chain with host ops equals plain `mul_mat_id` bit for bit |
| `tests/test-moeshift-router.py` | Rejects invalid switch values |

## Verified in this draft

On Linux, without Metal (`GGML_METAL=OFF`, local compatibility defines only):

- `llama`, `moeshift` and the new test build; the only new warning is that `enable_gpu_lookup`
  never returns in a non-Metal build.
- `test-les-gpu-lookup` passes (also with ASan/UBSan): 20,000 simulated steps per seed with and
  without the protected cache. It checks that the prefetch worker never claims a slot the GPU may
  read, that published entries always name the expert in their slot, that the MISSING ids cover
  exactly the experts the RESIDENT phase skipped, and that prefetch still lands.
- `test-les-protected-cache` and `tests/test-moeshift-router.py` (25 tests) pass.

- `ggml-metal-ops.cpp` and `test-metal-moe-host-op.cpp` pass a syntax-only `g++` check.

Not compiled or run: the Objective-C files (`ggml-metal-context.m`, `ggml-metal-device.m`),
`test-metal-moe-host-op`, and the whole feature with a real model.

## Checklist for the Mac

### 1. Build and native tests

```bash
cmake --build build --target moeshift test-metal-moe-host-op test-metal-moe-phases test-les-active-ranges test-les-gpu-lookup test-les-protected-cache -j 8
```

```bash
ctest --test-dir build -R '^(test-metal-moe-host-op|test-metal-moe-phases|test-les-active-ranges|test-les-gpu-lookup|test-les-protected-cache|test-kv-state-compat)$' --output-on-failure
```

Check for new warnings in `ggml-metal-context.m` (blocks capturing C arrays,
`waitUntilSignaledValue` availability, `dispatch_queue_attr_make_with_qos_class`).
`test-metal-moe-host-op` must pass; it runs three chained layers (two sharing one readiness
ticket), a 2 ms slow host op, polling and blocking waits, and three graphs in a row.

```bash
PYTHONDONTWRITEBYTECODE=1 python3 tests/test-moeshift-router.py build/bin/moeshift
```

### 2. Engagement

Start the server with `"LLAMA_MOE_QUIET": 0` and `"LLAMA_MOE_GPU_SLOT_LOOKUP": 2`. Expect
`gpu-slot-lookup: on table=98304 bytes spin=2000us retire=2` at load, and after Ctrl-C a line
`gpu-slot-lookup: lookups=… soft_misses=… retired=…` with nonzero lookups. Soft misses
should be a small fraction of lookups; report the ratio.

### 3. Identical output at temperature 0

Use one configuration and change only `LLAMA_MOE_GPU_SLOT_LOOKUP` (`0`, `1`, `2`; keep
`LLAMA_MOE_DECODE_HANDOFF` as in the baseline). Fresh server per value. Compare the full JSON
(`content` and `completion_probabilities`); everything must match exactly.

1. Two 512-token generations, ending early only at the token limit:

   ```bash
   curl -s http://127.0.0.1:8080/v1/completions -H 'Content-Type: application/json' -d '{"model": "MODEL_ID", "prompt": "Explain how SSD expert streaming works.", "max_tokens": 512, "ignore_eos": true, "temperature": 0, "seed": 1, "n_probs": 5}' > lookup-MODE-a.json
   ```

   and the same with `benchmarks/long.json`'s prompt (prefill → decode transition) into
   `lookup-MODE-b.json`.
2. A 3-turn conversation with prompt caching on (`"cache_prompt": true`, default `cache-ram`),
   each turn sending the previous turns plus the reply, 256 tokens per turn, temperature 0. The
   second and third turns exercise decode → prefill → decode and the table clearing.
3. A request after an idle period long enough to park expert memory, if parking is enabled.
4. A client disconnect in the middle of a stream, then another request: no hang, the next
   output still matches.

Run steps 1–2 for `qwen4exp`. If a `qwen35moe` model is at hand, run step 1 there too.
Start `inkling2_loop` once with the switch on and confirm that it refuses with
`LLAMA_MOE_GPU_SLOT_LOOKUP supports Qwen MoE decode windows only`, and once with `0` to confirm
it is unchanged.

A mismatch that comes and goes points to a visibility or ordering problem; an abort with
`does not match the published table` is the `ids_gpu` check catching one.

### 4. Paired, balanced A/B

Configurations: **A** = current best (`LLAMA_MOE_GPU_SLOT_LOOKUP=0`, handoff `2`),
**B** = lookup `1`, **C** = lookup `2`. Same four prompts as the handoff measurement, fixed
512-token outputs (`"max_tokens": 512, "ignore_eos": true`, temperature 0), one warm-up request
per server start that is not counted.

- 12 rounds: each of the 4 prompts in 3 rounds, with the configuration order rotating
  A B C → B C A → C A B, so every configuration takes every time slot equally often.
- Restart the server for every run, or keep one server per configuration and interleave runs;
  do not change anything else between runs (power adapter connected, same desktop load).
- Record generation tok/s from the server timings, plus `powermetrics` GPU frequency and package
  power for one 512-token run per configuration.
- Report per configuration the median of the paired ratios B/A and C/A over the 12 rounds and in
  how many rounds it was faster, as for the handoff results. Also report the soft-miss ratio.

Optionally capture one Metal System Trace per configuration to see the remaining gaps between
the RESIDENT and MISSING command buffers.
