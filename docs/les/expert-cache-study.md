# Expert cache study: decode traces and policy simulation

> **Status: research tooling.** The trace switch is diagnostic and off by default.

## Question

On Qwen 3.8 Flash Next (`qwen4exp`, 48 MoE layers, 512 experts of about 1.75 MB, 10 routed per
layer) a base M6 with 32 GB generates about 15 tok/s. Measured per token: about 30% of the 480
expert lookups miss the cache (about 3 per layer), about 300 MB is read from SSD and the GPU
waits 17–20 ms for expert reads. Prefetched experts are used 85–90% of the time.

Already ruled out by measurement: more protected slots (48 per layer: +2.6% generation for about
3 GB more memory), 8 reader threads, splitting single expert reads, and reading 1 or 3 of the
prefetch predictions instead of 2. The open question is whether another policy cuts misses at
the **same memory**. The study answers it offline: record real routing once, then replay it
against candidate policies before spending Mac time on an implementation. This page
describes the recording and the trace format.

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

Writing the trace is one buffered write of about 40 bytes per layer and one flush per token. Even
so, measure generation speed without the trace. With the defaults a trace is about 2 KB per token;
writing stops at 64 MiB (about 30,000 tokens). Only single-token decode steps are recorded.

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
