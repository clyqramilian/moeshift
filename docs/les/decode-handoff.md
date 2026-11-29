# Decode handoff between Metal and the slot-map op

> **Status: experimental, opt-in.** Off unless `LLAMA_MOE_DECODE_HANDOFF` is set.
> Measured on Qwen 3.8 Flash Next (M6, 32 GB): mode `2` is about +2.8% generation,
> mode `1` gives no gain; see [results](#results-on-the-mac). The option analysis below
> was written before measurement; its gain figures are estimates.

## Problem

Single-token decode on Qwen 3.8 Flash Next (`qwen4exp`, 48 MoE layers) runs at
about 13 tok/s (~77 ms/token) on a base M6 MacBook. The profile per token:

| Component | Time |
|---|---|
| GPU executing | ~49 ms |
| GPU waiting for SSD expert reads (MISSING phase) | ~17–20 ms |
| GPU idle between the 98 Metal/CPU splits | ~8 ms |
| Output head | ~3.7 ms |
| CPU time encoding/submitting Metal splits | ~3.6 ms (overlaps partly) |
| CPU time in the slot-map op (`process`) | ~1.5 ms |

The idle time comes from one round trip per layer. In the resident/missing
decode graph, `build_moe_ffn` (`src/llama-graph.cpp`, the branch that sets
`GGML_MOE_SLOT_MARKER`) inserts a CPU op (`ggml_map_custom1/2`,
`llama_moe_slot_runtime::map_custom`) between the router and the expert
matmuls. The scheduler therefore produces, per layer, a Metal split ending in
the router top-k, a CPU split with the slot-map op, and the next Metal split.

```text
Metal split k     ... MISSING(l-1), combine, attention(l), router(l) | GPU idle ...................................| shared expert(l), RESIDENT(l), ...
sched (CPU)                      waitUntilCompleted -> wake -> memcpy ids -> process() -> memcpy slots -> encode prefix -> commit
```

The code path per handoff today:

1. `ggml_backend_sched_compute_splits` (`ggml/src/ggml-backend.cpp`) copies the
   router outputs into the CPU split. The CPU backend has no `cpy_tensor_async`,
   so it calls `ggml_backend_synchronize(input_backend)` →
   `ggml_metal_synchronize` → `[cmd_buf_last waitUntilCompleted]`, then
   `ggml_backend_tensor_copy` (a memcpy from the shared Metal buffer).
2. The CPU split runs `process()` (~31 µs): slot assignment, LRFU accounting,
   `start_demand` (asynchronous SSD reads, `les_io_begin`), signed readiness IDs.
3. The next Metal split's input copy synchronizes Metal again (already idle) and
   memcpys the slot IDs into the Metal copy.
4. `ggml_metal_graph_compute` (`ggml-metal-context.m`) encodes the ready prefix
   (shared expert and RESIDENT experts, up to the first non-resident
   `MUL_MAT_ID`) on the calling thread and commits it, then encodes the rest
   (MISSING experts behind `les_io_encode_wait`, combine, next attention and
   router) via `dispatch_apply`.

From the measurements, a handoff costs ~160 µs of GPU idle (8 ms / 49). Of
that, ~31 µs is `process()`, a share of ~73 µs/split goes to encoding (the
prefix is encoded before commit), and the remainder is completion wake-up and
submission latency. That decomposition has not been measured separately; the
first A/B below should confirm it.

## Options

### A. Event-signalled completion (GPU → CPU)

Queue an `MTLSharedEvent` signal after the split that ends in the router and
wait on that event instead of `waitUntilCompleted`. Mode 2 polls
`signaledValue` before falling back to a blocking wait.

- **Expected gain:** part of the wake-up latency, perhaps 20–60 µs per handoff
  with polling (1–3 ms/token). A blocking event wait may not be faster than
  `waitUntilCompleted`; that is unknown.
- **Risk:** low for correctness. Polling keeps one CPU core busy during
  generation; on a fanless MacBook this can take power or thermal headroom from
  the GPU, which must be measured over long generations.
- **Code:** `ggml_backend_sched_compute_splits` (input copy for the CPU split),
  `ggml-metal-context.m` (signal and wait).
- Alone it leaves encoding and submission on the critical path.

### B. Pre-encoded, gated prefix (CPU → GPU), combined with A (drafted)

Before the CPU split runs, while the GPU is still executing the router split,
encode and commit the next split's ready prefix behind
`encodeWaitForEvent(gate, v)`. The CPU then waits for A's signal, runs
`process()`, memcpys the slot IDs into the shared Metal copy and sets
`gate.signaledValue = v`. The GPU starts the prefix immediately, while the CPU
encodes the remaining nodes.

Only the prefix can be pre-encoded. `encode_async` resolves the expert-read
epoch at encode time (`les_io_lookup` in `ggml-metal-context.m`), and
`process()` begins that epoch (`start_demand` → `les_io_begin` in
`src/llama-moe-slot.cpp`). Encoding the MISSING phase before `process()` would
wait for the previous epoch and let the GPU read experts before their reads
complete. The prefix has no such dependency: `mul_mv_id` passes only the phase
to the kernel (`ggml_metal_op_mul_mat_id`, `nei1`), and the kernel reads the
slot IDs and their readiness sign when it runs.

- **Expected gain:** removes prefix encoding and the commit-to-start latency
  from the critical path, and overlaps the rest's encoding with the prefix's
  execution. Combined with A, the idle per handoff could fall from ~160 µs to
  ~40–70 µs (the `process()` time plus two event latencies): 4–6 ms/token,
  roughly 77 → 71–73 ms or 13.7–14.1 tok/s. **Unmeasured estimate.**
- **Risks:**
  - The latency from a CPU signal to the GPU resuming a committed command
    buffer is not documented. If Metal keeps the buffer in the driver until the
    signal, the gain shrinks to the encoding time.
  - While the gate is pending, anything that drains the Metal queue deadlocks.
    The draft aborts with a message in `ggml_metal_synchronize` and
    `ggml_metal_graph_compute` instead of hanging, and the scheduler only uses
    the handoff when every copy is a CPU memcpy (no blits on the queue).
  - CPU writes must be visible to the GPU when the gate opens. This is the same
    assumption `les_io_signal` already makes after expert reads.
  - The completion signal is a separate command buffer after the split, the
    same queue-order assumption as `ggml_metal_event_record`.
- **Code:** listed under [draft implementation](#draft-implementation).

### C. Resident-slot lookup on the GPU (fewer splits)

Keep a GPU-visible `expert_to_slot` table per layer. A small Metal kernel maps
the router's experts to slots and marks misses, so resident experts never wait
for the CPU. A CPU thread, woken by an event signalled mid-command-buffer after
the router, does the LRFU accounting, assigns slots for misses and starts their
reads; the MISSING phase waits for an event that also covers the miss slot IDs.
This would reduce the 98 splits to about two per token.

- **Expected gain:** most of the 8 ms idle, and the 3.6 ms of encoding becomes
  one multi-threaded graph encode: perhaps 8–10 ms/token (~14.5–15 tok/s).
  Speculative.
- **Risk:** high. Cache state becomes shared with the GPU while the prefetch
  worker publishes slots, and protected-cache hits would be counted after the
  fact. Inkling's looped visits share windows. It needs a new kernel or op,
  scheduler changes and regression checks across all three architectures.
- **Code:** `llama-moe-slot.cpp` (table publication, deferred accounting),
  `llama-graph.cpp` (graph without the CPU op), new Metal kernel in
  `ggml-metal.metal`/`ggml-metal-ops.cpp`, readiness in `bridge-cpu.mm`.
- Worth starting only if A+B show that the CPU round trip itself is the
  remaining cost.
- **Drafted** after A+B were measured: see [GPU slot lookup](gpu-slot-lookup.md). The draft keeps
  the slot op and its policy unchanged and runs it on a Metal host thread instead of
  sharing cache state with the GPU; the prefetch worker is kept away from GPU-visible slots.

### D. Smaller variants

- **Shared expert before the handoff.** With A in place, the GPU could compute
  the shared expert while the CPU runs `process()`. Today `les_parallel_ffn` is
  deliberately expanded after the slot op so that it fills the ready prefix and
  hides MISSING reads; moving it trades I/O hiding for handoff overlap. An A/B
  variant on top of B (`src/llama-graph.cpp`, one expand order).
- **Signal inside the split's last command buffer** instead of a separate one.
  Saves one small submission; needs `graph_compute` to know about the handoff.
- **Cheaper `process()`.** It allocates a 512-entry `requested` vector and
  other vectors per call; reuse could save part of the 1.5 ms/token. Behaviour-neutral
  but touches LRFU code.

### E. Cheaper encoding

Caching encoded work (indirect command buffers or re-used command buffers)
would cut the 3.6 ms/token encoding cost. Not all ops map to indirect command
buffers and buffer bindings change with context growth; out of scope here.

### Recommendation

Implement A+B behind a switch (drafted below), measure it, then decide between
D-variants and C based on the remaining idle time.

## Draft implementation

### Switch

`LLAMA_MOE_DECODE_HANDOFF` in the model configuration's `env`:

| Value | Behaviour |
|---|---|
| unset, `0` | Unchanged scheduling (default) |
| `1` | Handoff with a blocking event wait |
| `2` | Handoff, polling the GPU signal for up to 2 ms before blocking |

The router rejects other values; `llama_context` also validates the variable.

### Sequence per layer

```mermaid
sequenceDiagram
    participant S as Scheduler (CPU)
    participant G as Metal queue
    S->>G: split k (..., router l), then signal done=v
    S->>G: prefix of split k+2 behind wait gate=g (shared expert, RESIDENT l)
    S->>S: wait done >= v
    S->>S: memcpy router ids, process() (slot ids, demand reads), memcpy slot ids
    S->>G: gate = g (host signal)
    G->>G: prefix runs
    S->>G: rest of split k+2 (MISSING l with read epoch, attention l+1, router l+1), signal done=v+1
```

### Code paths

| File | Change |
|---|---|
| `ggml/include/ggml-backend.h` | `ggml_backend_sched_set_handoff(sched, eligible, user_data, spin_us)`; `NULL` disables it |
| `ggml/src/ggml-backend-impl.h` | `struct ggml_backend_handoff_i` (signal, wait, compute_prefix, finish), found with `ggml_backend_reg_get_proc_address(reg, "ggml_backend_handoff_i")` |
| `ggml/src/ggml-backend.cpp` | `ggml_backend_sched_handoff_ok` (eligibility), `ggml_backend_sched_compute_handoff`, two hooks in `ggml_backend_sched_compute_splits` |
| `ggml/src/ggml-metal/ggml-metal-context.m` | Two `MTLSharedEvent`s created on first use; `ggml_metal_handoff_*`; `ggml_metal_submit_rest` extracted from `ggml_metal_graph_compute` (mechanical) and shared with `finish`; abort if the queue is drained or a graph computed while a gate is pending |
| `ggml/src/ggml-metal/ggml-metal.cpp` | Interface wrappers and proc address |
| `src/llama-context.cpp`, `.h` | Reads the switch; eligibility predicate checks `GGML_MOE_SLOT_MARKER`; sets the handoff before every compute because the scheduler is recreated at phase changes |
| `tools/server/server-les-router.cpp` | Allows and validates the variable |

### Scope guards

The scheduler uses the handoff for host split *c* only if all of these hold;
otherwise the split runs exactly as before:

- the switch is on, no eval callback is set and pipeline parallelism is off;
- splits *c*−1 and *c*+1 use the same backend, which provides the handoff
  interface (only Metal does), and split *c* runs on the CPU;
- every non-view node of split *c* passes the predicate, i.e. it is the marked
  slot-map op of the resident/missing decode graph (prefill, ordinary graphs and
  other models never carry the marker);
- split *c* reads only outputs of that backend from CPU-addressable (shared)
  Metal buffers, split *c*+1 reads only CPU outputs into CPU-addressable Metal
  buffers, and neither reads user input tensors.

The Metal side declines (the scheduler falls back for that layer) during GPU
captures and when an abort callback is combined with more than two command
buffers.

With the switch off, `compute_splits` keeps an empty vector and evaluates one
extra condition per split. The only change on that path is the extraction of
`ggml_metal_submit_rest`.

### Failure handling

- A failure or exception in the CPU split zeroes the gated inputs (slot 0 is in
  range), opens the gate, drains the queue and returns the error or rethrows,
  so the GPU never waits forever.
- A completion wait longer than 60 s aborts, as `ggml_metal_device_event_synchronize` does.
- `ggml_metal_synchronize` or `ggml_metal_graph_compute` during a pending gate
  aborts with a message instead of deadlocking.

## Results on the Mac

Qwen 3.8 Flash Next (`qwen4exp`, Q8_0 hyper-connections), base M6 with 32 GB, normal desktop load.

| Check | Result |
|---|---|
| Build | Compiles without new warnings |
| Native tests | `test-metal-moe-phases`, `test-les-active-ranges`, `test-kv-state-compat` pass |
| Output, modes `0`/`1`/`2` | Identical at temperature 0: a 3-turn conversation with prompt caching and two 512-token generations per mode; no hangs |
| Speed (paired, balanced) | Same 4 prompts, fixed 512-token outputs, each mode in every time slot: mode `2` +2.8% (median of paired ratios, faster in 11 of 12), mode `1` −0.9% (5 of 12) |

Mode `1` loses the saved GPU time to the wake-up delay of the blocking wait at each of the
49 handoffs per token; mode `2` polls briefly first and keeps one CPU core busy while it does.

Not run: `qwen35moe` and `inkling2_loop` with real models, a client disconnect mid-stream
while a gate is pending, and the `GGML_SCHED_DEBUG` engagement log (engagement was inferred
from the speed change).

## Verification plan (as drafted)


### Build

Build as usual (see [build](../build.md)), with warnings visible. Check for
availability warnings around `waitUntilSignaledValue` (macOS 12+, already used
by `ggml_metal_device_event_synchronize`).

### Correctness: identical output at temperature 0

The handoff changes only synchronization; kernels, slot assignment and
summation order are unchanged, so output should be bit-identical. For each of
`LLAMA_MOE_DECODE_HANDOFF` = `0`, `1`, `2`, start the server with the same
configuration (only that key changed) and run, with a fresh server per run:

```bash
curl -s http://127.0.0.1:8080/v1/completions -H 'Content-Type: application/json' -d '{"model": "MODEL_ID", "prompt": "Explain how SSD expert streaming works.", "max_tokens": 256, "temperature": 0, "seed": 1, "n_probs": 5}' > handoff-MODE.json
```

Compare the generated text and the `n_probs` values; both must match exactly
across modes. Repeat with the long benchmark payload (`benchmarks/long.json`,
prefill to decode transition), with two requests per server (phase changes
recreate the scheduler), with a client disconnect mid-stream (abort and
cancellation), and for all three architectures: `qwen4exp`, `qwen35moe` and
`inkling2_loop`. A mismatch that appears only occasionally points to a
synchronization race (for example the queue-order assumption for the separate
signal command buffer).

Also check that the handoff is engaged: with `GGML_SCHED_DEBUG=1` the scheduler
logs `decode handoff at N of M splits` (expected: one per MoE layer, 48 for
Flash Next decode; 0 for prefill). Run `tests/test-moeshift-inference.py` and
`tests/test-moeshift-router.py` with the switch unset to check the default path.

### Performance

- `python3 benchmarks/run.py --config CONFIG` for each mode on the short and
  long payloads (median of three, as the runner reports).
- `LLAMA_FW_PROBE=1` for per-forward milliseconds and `process()` time.
- Instruments, Metal System Trace: GPU idle gaps between command buffers per
  token, before and after. Expected: the ~160 µs gaps shrink to the time
  between the gate signal and the prefix start.
- For mode 2, a sustained 512-token generation with `powermetrics` (GPU
  frequency and package power) to see whether polling costs GPU clock.

Report median tok/s, GPU idle per token and whether outputs matched.

## Not tested and open questions

- Nothing has run on Metal; `ggml-metal-context.m` has not been compiled.
- CPU-signal-to-GPU-resume latency and `waitUntilSignaledValue` wake-up latency
  on M-series GPUs are unknown and determine most of the gain.
- Whether the prefix (shared expert plus resident experts) runs longer than
  encoding the rest; if not, the GPU idles again at that boundary.
- Behaviour with Inkling's looped visits (one read ticket per physical block) is
  expected to be unchanged, because the rest is still encoded after `process()`,
  but it has not been checked.
- Mode 2's power and thermal cost on a fanless MacBook.
