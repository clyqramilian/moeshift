# Harness hints for expert pre-warming (research)

> **Status: investigation and instrumentation only.** No hint API is implemented. Nothing in
> this document has been measured on a Mac yet. Figures marked *profile* come from the
> [decode handoff](decode-handoff.md) measurements or the [protected decode cache](protected-decode-cache.md)
> tables; figures marked *estimate* are arithmetic on stated assumptions.

## Question

A coding harness such as shiftcode knows things the server does not: what kind of content
comes next (a Python file, a test log, the user's message) and when the model will be idle
(while a shell command runs, while the user types). Could it tell MoEShift to read the experts
it will need before it needs them, hiding SSD read latency?

## How expert reads work today

### Prefill

- Each layer of each microbatch uses the shared prefill bank (512, 256 or 128 slots). The bank
  is cleared before every layer (`clear_layer_cache` in `process()` for the shared bank outside
  window mode), so every expert a layer needs is read from SSD again; nothing carries across
  layers, microbatches or requests. The prefill hit rate is zero by construction.
- A large prefill microbatch routes to most experts of a layer (a code comment records 105–215
  unique experts per layer per microbatch). Prefill is bound by bytes read, not by knowing which
  experts come next. The prefill pipeline already overlaps the next layer's read with Metal work.
- The slot-map op reads (or waits for staged reads) synchronously while the GPU waits.

### Decode

- Each layer has its own window: 12 recent, 3 prefetch and, for the Qwen presets, 24 protected
  slots, so 39 per layer (see [protected decode cache](protected-decode-cache.md)).
- Per layer, a CPU slot-map op sits between the router and the expert matmuls. Missing experts
  are read asynchronously; the GPU computes the shared expert and the resident experts, then waits
  on an `MTLSharedEvent` for the missing ones (`start_demand`, `les_io_encode_wait`).
- Lookahead prefetch runs the next layer's router on the current hidden state, predicts three
  experts and reads two.
- Steady state, *profile* (Flash Next, base M6): about 77 ms per token, of which about 49 ms GPU
  execution and 17–20 ms GPU waiting for SSD reads. After warmup, SSD reads are on the critical
  path, but compute is the larger share.

### Turn boundaries

This is the part that matters for hints.

- On every switch from prefill to decode, the runtime clears all decode-window mappings and the
  protected-cache scores (window entry in `process()`, and `set_adaptive_phase`).
- Physically, the decode windows sit after the prefill bank in the same Metal buffers
  (`llama-moe-tensor-loader.cpp`, adaptive mode). At each phase change,
  `ggml_metal_buffer_active_ranges` marks the whole buffer `MADV_FREE_REUSABLE` and reactivates
  only the ranges of the new phase. During prefill the decode windows are inactive, so macOS may
  discard their pages.
- So every agent turn (tool result, prefill, reply) starts decode with an empty cache. Anything
  warm before the prefill, whether the previous reply's experts or experts read during idle time,
  is gone by the first decode token.
- `LLAMA_MOE_PREWARM` (a static per-layer table) exists but is not accepted by the router. In
  adaptive mode `set_adaptive_phase` drops the placement made before prefill, so the table is read
  synchronously at the first decode step of every turn. It also places experts without assigning a
  protected-cache group: with protected slots enabled, prewarmed experts that are never used can't
  be evicted until the next reset. This must be fixed before any warm-start experiment.

## Where a hint could pay

| Moment | State | Can a hint help? |
|---|---|---|
| Idle: tool running, user typing | Decode phase; windows hold the reply just generated | No under the current design: the next event is a prefill, which discards the windows |
| Prefill of the next content | Bank cleared per layer, dense routing, bandwidth-bound | No: hints don't reduce bytes. Pre-staging the first layer during idle saves at most one layer's read (1/48 of prefill reads for Flash Next) |
| First decode tokens after prefill | Empty windows; every layer misses | Yes, if the warm set is right. This is the only place |

A hint therefore competes with warm starts the server can do on its own:

1. **Previous-turn retention.** Keep the decode windows and scores across the prefill. This
   requires keeping the decode ranges active during prefill, so peak memory rises by the decode
   cache: 39 × 83.8 MB ≈ 3.27 GB for Flash Next and 39 × 113.9 MB ≈ 4.44 GB for Qwen3.6, against
   a reported peak of about 8.5 GB. Retaining only the protected tier costs 2.0 GB or 2.7 GB.
2. **Prefill seeding.** The server has just routed the new content. The experts of its last tokens
   are known without a hint, and the last microbatch has them in the prefill bank.
3. **A static table**, the existing `LLAMA_MOE_PREWARM`.

A harness content hint is only worth building if it predicts the first decode tokens' experts
clearly better than 1 and 2. Those need no protocol, no harness changes and no per-label tables.

## Instrumentation

`env.LLAMA_MOE_SWEEP` in a model configuration names a file (absolute path) that the worker
overwrites when it starts. Off by default; when unset, the only cost is one branch per layer.
When set, it writes one line per layer per step and flushes once per step; this is diagnostic
I/O, so don't use runs with it for benchmark numbers. The file holds expert IDs and timings,
not prompt text.

```text
# moeshift expert sweep v2 layers=48 experts=N window=12 slots=39
S prefill step=1 tokens=3072 t=<µs since start> wall_ms=<Unix ms>
L0 E:<last token's experts> P: H:<expert>:<count>,... m=<misses> u=<unique> ts= ti= td=-1 rd=<µs>
S decode step=1 tokens=1 t=... wall_ms=...
L0 E:<experts used> P:<experts predicted by the previous layer> m= u= ts= ti= td=<µs> rd=-1
```

Times are microseconds from the step's first slot-map op: `ts` its entry, `ti` after slot
assignment, `td` completion of the asynchronous decode read (`-1` if the layer had no miss), `rd`
the time a synchronous install blocked (prefill: waiting for staged or direct reads plus the copy
into slots; `-1` for asynchronous reads). A step is written when the next one starts, because
decode reads finish after the slot-map op returns. Layer numbers are the runtime's slot layers
(Inkling: loop visits).

`tools/moe/expert-sweep.py` turns a sweep file into answers:

- **Hit rate per phase.** Decode hit rate by position in the reply (tokens 0–7, 8–15, 16–31,
  32–63, 64+). Prefill hit rate is zero by design; `u` and `rd` show what prefill reads and waits.
- **Time waiting on SSD per request.** The GPU timeline isn't visible from the CPU, so the script
  estimates it. For each layer, the gap from `ti` to the next layer's `ts` is GPU work plus the
  handoff. Its median over visits without misses is the no-wait baseline. A visit with misses
  stalls by its excess over that baseline. The script also reports an upper bound: read
  completion after `ti`, as if no GPU work overlapped the read. Prefill wait is the sum of `rd`.
  Before trusting the estimate, compare it once with the MISSING-phase waits in an Instruments
  Metal System Trace.
- **Cold-start cost.** The per-token stall of the first 32 decode steps above the steady state
  (step 64 onward), as a share of the request's prompt and generation time.
- **Predictability by content.** The coverage of the expert uses in the first 32 decode steps by
  warm sets of one window's size (39 by default) per layer:
  `previous_turn` (the most recent experts of the previous reply, a stand-in for retention),
  `prefill_last_token`, `prefill_histogram` (the most used experts of this request's prefill),
  `label_hint` (the most used experts of other requests with the same label, i.e. what a content
  hint could select), `global_table` (all other requests, i.e. a static table) and `oracle`
  (this request's own most used experts, the upper bound). It also reports cosine similarity of
  per-layer expert usage within and across labels.

`tests/test-expert-sweep.py` checks the analysis on a synthetic sweep.

## Hint API sketch (only if the criterion below says go)

- **Preferred: a vendor field on the request**, for example `"moeshift": {"content": "python"}`.
  The harness derives the label from the tool it ran (`cat x.py`, `pytest`, `git diff`). At the
  switch to decode the server seeds the decode windows from a per-label table, reusing the prewarm
  path once its protected-cache placement is fixed. No new route: the router already proxies the
  request body. Tables are built offline from sweeps for each model and quantization and named in
  the JSON configuration, which stays the only tuning mechanism.
- **Not preferred: an idle-time endpoint** ("warm for content like this"). Under the current memory
  design it is equivalent to the vendor field, only earlier, and the earlier reads are discarded by
  the prefill. It is only useful together with retention (option 1) and its memory cost, and it
  would occupy the single inference lease, so it must yield to a real request immediately.
- **Not proposed:** sending predicted text for a routing-only pass. Routing at layer *l* depends on
  every earlier layer, so that is a full forward pass: a speculative prefill that costs SSD
  bandwidth and the single slot.

## Expected win

*Estimate.* Assumptions: Flash Next, 83.8144 MB per decode slot across 48 layers (about 1.75 MB
per expert per layer), 39 decode slots per layer; a typical agent turn of a 2,000-token tool
result (about 5.3 s at 374 tok/s) and a 150-token reply (about 10.5 s at 14 tok/s), about 16 s;
effective read throughput between 2 GB/s (small reads serialized behind each layer) and 7 GB/s
(sequential).

- Upper bound on extra cold-start reads per turn: filling every decode slot, 39 × 48 × 1.75 MB
  ≈ 3.3 GB, or 0.5–1.6 s if fully exposed and never read in steady state anyway: **3–10% of a turn**.
- In practice part of each read overlaps GPU work, steady state misses too, and lookahead
  prefetch already covers some experts. A hint recovers only the share it predicts beyond the
  server-only options. The incremental win of harness hints is therefore likely well under the
  upper bound. Only the measurements below can say by how much.

## Risks

- **Bandwidth on the critical path.** At the switch to decode the cache is empty, so a wrong warm
  set evicts nothing. But the warm reads compete with the first token's demand reads; with low
  coverage this is a net loss.
- **Memory.** Retention and idle-time variants need the decode windows active during prefill:
  +2.0–4.4 GB peak, against the product's main promise.
- **Single slot.** Any idle-time work holds the one inference lease and must be cancellable.
- **Maintenance.** Per-label tables per model and quantization; a label taxonomy in the harness;
  hints that are stale after a model update.
- **Protected cache.** Prewarm placement must enter the protected tier correctly (see above).
- **Privacy.** A hint carries a content label, not content. It stays on localhost either way.

## Go / no-go criterion

From `expert-sweep.py analyze` on a collection with two or more requests per label and replies of
at least 64 tokens:

- **C**: median cold-start excess per turn, % of prompt and generation time.
- **G**: `label_hint` coverage minus the better of `previous_turn` and `prefill_histogram`, in
  percentage points.
- **S**: steady-state stall share of a decode step (context: is SSD still on the critical path?).

| Result | Decision |
|---|---|
| C < 5% | No-go for warm starts of any kind. If S is large, spend the effort on steady-state decode (prefetch accuracy, handoff). |
| C ≥ 5%, G < 10 pp | No-go for harness hints. Prototype a server-only warm start, starting with prefill seeding (no memory increase). |
| C ≥ 5%, G ≥ 10 pp | Go: prototype the vendor field behind a configuration switch and A/B it on agent-like turn sequences with `benchmarks/run.py`-style medians. |

The thresholds are `--min-cold-pct` and `--min-gain-pp`.

## Collecting the data on a Mac

Build this branch (see [build](../build.md)), then add the sweep to the model configuration's
`env` and keep the other settings as they are:

```json
"env": {
  "LLAMA_MOE_SWEEP": "/Users/you/moeshift-sweep.txt"
}
```

```sh
cmake --build build --target moeshift -j 8
./build/bin/moeshift --config ~/.config/moeshift/config.json
# second terminal, repository root; MODEL is your configured model ID
python3 tools/moe/expert-sweep.py collect --model MODEL --log ~/moeshift-requests.jsonl
# stop the server with Ctrl-C after "Wrote", then:
python3 tools/moe/expert-sweep.py analyze --sweep ~/moeshift-sweep.txt \
  --log ~/moeshift-requests.jsonl --json ~/moeshift-sweep-report.json
```

Without `--case`, `collect` uses five kinds of repository file (Python, C++, TypeScript,
Markdown, shell), up to four prompts of about 6,000 characters per label, 160-token replies,
`cache_prompt: false`, interleaved by label. It ends with a one-token request so the worker writes the last real step.
Add your own labelled samples, such as saved test logs or harness transcripts, with
`--case test-output=/path/to/pytest.log`. The 19 default requests should take roughly 5–10
minutes on Flash Next, including model loading (*estimate*).
Remove the `LLAMA_MOE_SWEEP` entry afterwards.

## Not tested

- Nothing has run on a Mac or with a real model. The C++ compiles on Linux with and without the
  Metal read path (a stand-in define replaces the macOS-only `F_NOCACHE`); decode tracing can't
  run without Metal.
- The router change passes `tests/test-moeshift-router.py` (Linux build).
- The stall estimator has not been compared with an Instruments trace.
- shiftcode was not inspected; label derivation from tool calls is an assumption.
