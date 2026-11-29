# Expert cache study: decode traces and policy simulation

> **Status: research tooling.** The trace switch is diagnostic and off by default. The
> simulator models the shipped policy; its alternatives are candidates, not supported
> features. No policy change has been measured on a Mac yet.

## Question

On Qwen 3.8 Flash Next (`qwen4exp`, 48 MoE layers, 512 experts of about 1.75 MB, 10 routed per
layer) a base M6 with 32 GB generates about 15 tok/s. Measured per token: about 30% of the 480
expert lookups miss the cache (about 3 per layer), about 300 MB is read from SSD and the GPU
waits 17–20 ms for expert reads. Prefetched experts are used 85–90% of the time.

Already ruled out by measurement: more protected slots (48 per layer: +2.6% generation for about
3 GB more memory), 8 reader threads, splitting single expert reads, and reading 1 or 3 of the
prefetch predictions instead of 2. The open question is whether another policy cuts misses at
the **same memory**. The study answers it offline: record real routing once, then replay it
against candidate policies before spending Mac time on an implementation.

## Recording a trace on the Mac

1. Add the trace path to the Flash Next model configuration and keep the other values
   (decode window 12, prefetch on with depth 3 and read 2, 24 protected slots), so the recorded
   outcomes describe the shipped policy:

   ```json
   "env": {
     "LLAMA_MOE_DECODE_WINDOW": 12,
     "LLAMA_MOE_LOOKAHEAD_PREFETCH": 1,
     "LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH": 3,
     "LLAMA_MOE_PREFETCH_READ": 2,
     "LLAMA_MOE_PROTECTED_SLOTS": 24,
     "LLAMA_MOE_TRACE": "/Users/YOU/moeshift-traces/trace-a.bin"
   }
   ```

   The path must be absolute and its folder must exist (`mkdir -p ~/moeshift-traces`). The worker
   truncates the file when it loads the model, so use a new file name per trace.

2. Start `moeshift` and send about 3,000 generated tokens in a few requests of about 1,000 tokens.
   Each request starts a new decode phase, which clears the decode caches; the trace records that
   as a reset, as in normal use. Mix kinds of text, for example:

   ```sh
   python3 - <<'EOF'
   import json, urllib.request
   MODEL = "qwen-3.8-flash-next-rco-gsq-iq3-xxs"
   PROMPTS = [
       "Explain in detail how a log-structured merge tree works: memtables, compaction "
       "strategies, write amplification and the read path. At least 1500 words.",
       "Write a complete Python module that implements a thread-safe LRU cache with per-entry "
       "TTL, with docstrings and a full unittest suite.",
       "Skriv en utförlig text på svenska om hur Stockholms tunnelbana byggdes, från de första "
       "planerna till i dag.",
   ]
   for prompt in PROMPTS:
       body = {"model": MODEL, "max_tokens": 1100, "messages": [{"role": "user", "content": prompt}]}
       request = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions",
                                        json.dumps(body).encode(), {"Content-Type": "application/json"})
       with urllib.request.urlopen(request, timeout=1200) as response:
           print(json.load(response)["usage"])
   EOF
   ```

3. Stop `moeshift`. Record a second trace (`trace-b.bin`) with different prompts, for example a
   multi-turn conversation and a summary of a long document, so trained policies can be scored on
   text they did not see.

4. Check the files: `python3 tools/moe/cache_sim.py dump ~/moeshift-traces/trace-a.bin --limit 3`
   prints the header and the first records.

Writing the trace is one buffered write of about 40 bytes per layer and one flush per token. Even
so, measure generation speed without the trace. With the defaults a trace is about 2 KB per token;
writing stops at 64 MiB (about 30,000 tokens). Only single-token decode steps are recorded.

## Running the simulator

The simulator needs Python 3 and NumPy.

```sh
python3 tools/moe/cache_sim.py report ~/moeshift-traces/trace-b.bin \
  --train ~/moeshift-traces/trace-a.bin --fit-on-time --base-tok-s 15 --json result-b.json
```

Without `--policies` it runs a default selection; the full catalogue below takes about six
minutes for 3,000 tokens on one core. `--json` keeps every number for later comparison.

The report first checks the model against the recording:

- `recorded`: miss rate, protected hits and hits on prefetched experts as the runtime saw them.
- `lookahead precision by rank`: how often each lookahead prediction for layer L+1 was selected.
- `replay of current vs recorded`: per-lookup hit/miss agreement between the simulated current
  policy and the recording, with simulated and recorded totals. By default the simulator assumes
  that every prefetch lands before its layer runs. `--fit-on-time` searches for the fraction of
  prefetch jobs that land in time so that the replay reproduces the recorded misses, and uses it
  for every policy (several extra replays). Late jobs occupy their slots during the layer, are
  published afterwards and block the next prefetch, as in `lookahead_expert_prefetch::arm`; which
  jobs are late is a deterministic pseudo-random choice, the same for every policy.

Then one row per policy, all at 39 expert slots per layer unless `mem` says otherwise:

| Column | Meaning |
|---|---|
| `miss%`, `miss/t`, `Δmiss` | Demand misses per lookup, per token, and the change against `current` |
| `pf/t`, `pfuse` | Prefetch reads per token and the share of them used before eviction |
| `MB/t` | Demand plus prefetch bytes read per token |
| `wait` | Estimated critical-path SSD wait per token |
| `tok/s` | `--base-tok-s` with the wait difference applied |

`wait` is a model: each layer step costs its demand bytes at an effective bandwidth (default
13.6 GB/s, which reproduces about 18.5 ms for 144 misses per token, including overlap with
resident-expert compute) plus `--layer-latency-ms` per layer step with a miss (default 0).
`--calibrate-wait-ms` rescales the bandwidth so the current policy matches a measured wait.
Prefetch reads are assumed to overlap compute and only add bytes.

### Policies

| Name | Policy |
|---|---|
| `current` | 12 + 3 recent slots, 24 protected, demand LRFU with a 32-step half-life, lookahead prefetch depth 3 / read 2, predicted experts avoided as victims |
| `no-prefetch` | `current` without prefetch or predictions: what prefetch contributes |
| `hl8` … `hl128` | Other LRFU half-lives |
| `lru` | One LRU tier over 39 slots (the policy without the protected tier) |
| `lrfu`, `lrfu-hl8` | One tier; evict the lowest demand score, age breaks ties |
| `recent13`, `recent20`, `recent27` | Other recent/protected splits of the 39 slots |
| `read1`, `read3` | Other prefetch read counts (`read1` and `read3` were measured; they check the model) |
| `no-keep` | Do not avoid evicting predicted experts |
| `pred-vote` | Predicted, unselected experts add 0.5 to the demand score |
| `xlayer` | Prefetch the 2 uncached experts that most often followed this layer's selection in the next layer (learned online from earlier tokens) instead of the router lookahead |
| `blend3`, `blend4` | Router lookahead first, then co-occurrence, 3 or 4 reads |
| `alloc` | Per-layer protected slots chosen greedily from per-layer miss curves, same total. Trained on `--train`, or on the first half of the trace and scored on the second half |
| `opt` | Belady's optimal replacement with demand reads only: a lower bound for any replacement policy without prefetch at 39 slots |
| `p48`, `p12` | 48 or 12 protected slots: more or less memory. `p48` was measured (+2.6% generation) and checks the wait model |

Per-layer windows of different widths already exist in the model layout
(`llama_model::moe_layer_windows`), so `alloc` would not need a new memory layout.

### Validation without real data

`python3 tools/moe/test-cache-sim.py` checks the Python port of `les_protected_cache` against the
cases in `tests/test-les-protected-cache.cpp`, hand-made window cases with known outcomes, the
trace format and the policy invariants. It also compiles `tools/moe/cache_sim_reference.cpp`, a
transcription of the decode-window part of `process()` and `claim/publish_slot_in_window()` on top
of the real `src/llama-moe-protected-cache.h`, and requires identical per-lookup outcomes and
prefetch reads on hand-made, random and Flash Next-shaped traces. `cache_sim.py synth OUT` writes
a synthetic trace (Zipf-like popularity per layer, a drifting hot set per layer, fixed affinities
between consecutive layers, 88% accurate lookahead). Its parameters were chosen to resemble the
measured miss rate and prefetch use; results on it test the tool, not the policies.

Not modelled: timing other than the on-time fraction, prefill, `LLAMA_MOE_PREWARM`, shared
Inkling loop windows (such traces are rejected) and SSD contention between prefetch and demand
reads. Floating-point contraction can differ between compilers; it only affects score ties.

## What would justify implementing a policy

1. **The model must match the recording.** Without fitting, the simulated misses of `current`
   should be within 10% of the recorded misses; with `--fit-on-time`, the per-lookup hit/miss
   agreement should be at least 95%. The `p48` row should predict a gain of the same order as the
   measured +2.6%; if it is off by more than a factor of two, calibrate the wait model first.
2. **Check the headroom.** If `opt` is less than about 15% below `no-prefetch`, no replacement
   policy can gain much at this memory, and the remaining levers are prefetch accuracy and
   timing. The `alloc` row reports its change against `current` on the same held-out tokens.
3. **A candidate is worth a Mac implementation** when, at the same memory and on held-out tokens
   (trace B for anything trained on trace A), it cuts demand misses per token by at least 10% on
   both traces, without raising total bytes read per token by more than the demand bytes it saves.
   At about 0.13 ms per miss (18.5 ms for 144 misses in the measured profile), 10% is about
   1.8 ms per token, roughly +3% at 15 tok/s, comparable to earlier accepted changes. Candidates
   that add prefetch reads must also be checked for later prefetches on the Mac, because the
   simulator treats overlapped reads as free and keeps the fitted on-time fraction fixed.

An implementation would then follow the usual path: an opt-in JSON configuration key, the
protected-cache unit test extended to the new policy, and a paired generation benchmark.

## Trace format

Little-endian. A 32-byte header, then records until the end of the file. A partial last record
(from a killed worker) is ignored by the reader.

| Header offset | Type | Field |
|---:|---|---|
| 0 | 8 bytes | `MOETRACE` |
| 8 | u16 | version, 1 |
| 10 | u16 | model layers (MoE slot layers) |
| 12 | u16 | experts per layer |
| 14 | u16 | decode window (`LLAMA_MOE_DECODE_WINDOW`) |
| 16 | u16 | prefetch depth, 0 when prefetch is off |
| 18 | u16 | prefetch reads per layer |
| 20 | u16 | recent slots of the protected cache, 0 when it is off |
| 22 | u16 | slots per decode window (recent plus protected) |
| 24 | u16 | flags; bit 0: shared loop windows (Inkling) |
| 26 | u16 | reserved |
| 28 | u32 | bytes per expert |

Records:

- `R` (1 byte): the decode caches and scores were cleared (a new decode phase).
- `L`: one decode step of one MoE layer.

  | Offset | Type | Field |
  |---:|---|---|
  | 0 | u8 | `L` |
  | 1 | u8 | n, router-selected experts |
  | 2 | u8 | m, lookahead predictions |
  | 3 | u16 | layer |
  | 5 | u16 × n | expert ids in router score order |
  | 5 + 2n | u8 × n | outcome per expert: 0 decode-window hit, 1 protected hit, 2 miss; +4 when the hit slot was filled by prefetch and not used since |
  | 5 + 3n | u16 × m | predicted experts for layer + 1 in score order; 65535 is invalid |

Code: `trace_init`, `trace_layer` and their call sites in `src/llama-moe-slot.cpp`; validation of
the key in `tools/server/server-les-router.cpp`.
