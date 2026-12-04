# Qwen4-35B-A3B UD-Q4_K_XL decode tuning, 2026-12-04

Session from 11:38 to about 12:45 CET on an Apple Silicon Mac. The model,
quantization, routing and greedy output were left unchanged. No engine code was
changed for performance. The installed binary and `~/.config/moeshift/config.json`
were not modified.

## Harness

The scripts are in this directory and need only the standard library.

- `q4bench.py BINARY ALIAS NAME [--env K=V] [--arg K=V] [--penv K=V] [--repeats N] [--long]`
  - Copies the alias's entry from the local config into a scratch config,
    applies the overrides and starts the server on port 8093.
  - Each repeat sends 3 fixed prompts, 300 tokens each, at temperature 0 with
    `cache_prompt: false`.
  - `--long` adds a prompt of about 15.9K tokens.
  - Reports peak RSS over the process tree, `pmset -g therm`, and a SHA of
    every reply.
- `ab.py TAG ROUNDS REPEATS ALIAS -- A_OPTS -- B_OPTS`
  - Runs q4bench interleaved as A B A B, starting a fresh server for each run.
  - Reports pooled medians and spread, paired per-round ratios, and whether
    greedy outputs are identical across all runs.

Definitions:

- **Cold** means the first request after the server starts. The page cache was
  not purged: `sudo purge` is a system action and was out of scope. So cold
  means cold expert cache and a warm OS cache.
- **Warm** means the remaining requests.
- **Short prefill** means prefill of the 3 short prompts, about 30–60 tokens
  each. It is dominated by launch overhead, so it is not a throughput figure.

## Machine state

The machine was heavily loaded by other applications for the whole session:

- WindowServer about 50% CPU, a Codex renderer about 40%, SkyComputerUse about
  20%.
- System swap between 7 and 10 of 11 GB in use.

These numbers are therefore lower and noisier than the about 16 tok/s measured
earlier today on a quieter machine. `pmset -g therm` recorded no thermal or
performance warning in any run.

## Baseline

Local config entry `qwen4-35b-a3b-q4-xl`: protected slots 48,
`LLAMA_MOE_DECODE_HANDOFF=2`, ctx 65536, q8_0 KV.

```
python3 -I q4bench.py <installed llama-server> qwen4-35b-a3b-q4-xl base1 --repeats 3 --long
```

| Metric | Value |
|---|---|
| Warm decode | median 13.36 tok/s, range 12.44–15.27, n=8 |
| Cold decode | 12.54 tok/s |
| Short prefill | median 22.0 tok/s |
| Long prompt, 15,960 tokens | 266.8 tok/s prefill, 11.76 tok/s decode |
| Peak RSS | 8.13 GiB |

## Profile

Run with `LLAMA_MOE_QUIET=0` and `LLAMA_MOE_LOG_EVERY_STEP=1`, the latter set in
the process environment because the config validator rejects it.

- **Expert cache:**
  - About 35–40 misses per token out of 320 expert slices (40 layers × 8), an
    87–89% hit rate.
  - About 67 MiB of SSD reads per token.
  - Prefetch wait (`pfwait`) is 0 ms, so reads complete within the overlap
    window.
- **I/O share of a token:** with `LLAMA_MOE_SKIP_READ=1` (no expert I/O, output
  invalid, attribution only), decode reached 14.82 tok/s against about 13.5
  normally. Expert I/O is therefore about 9–10% of a token. Decode is bound by
  GPU compute and dispatch, not the SSD.
- **Graph:**
  - Qwen4 has 82 scheduler splits and 6,566 nodes per decode token, with no
    CPU fallbacks.
  - Flash Next has 98 splits and 7,988 nodes.
  - Every layer has a Metal/CPU handoff for the routed experts.
- **PLE n-gram table:** 16 rows of IQ4_NL per token, read synchronously in
  `set_input`. That is about 1 ms per token, roughly 1.5%.

### Flash Next control

Same harness and machine state, but the Flash Next quant is a different model,
so this is a control rather than a comparison.

| | Normal | `SKIP_READ=1` | I/O share |
|---|---|---|---|
| Flash Next | 8.26 tok/s | 8.89 tok/s | ~7% |
| Qwen4-35B | ~13.5 tok/s | 14.82 tok/s | ~9–10% |

Both models are compute- and dispatch-bound under SSD streaming. Without I/O,
Qwen4 decodes 1.66× faster than Flash Next, consistent with its smaller active
parameter count.

## A/B experiments

### Protected slots 48 vs 96: rejected

```
python3 -I ab.py p96 4 2 qwen4-35b-a3b-q4-xl -- --penv LLAMA_MOE_QUIET=0 -- --penv LLAMA_MOE_QUIET=0 --env LLAMA_MOE_PROTECTED_SLOTS=96
```

| | 48 (config) | 96 |
|---|---|---|
| Warm decode median | 14.58 | 14.85 (B/A 1.019) |
| Paired per-round ratios | | 1.093, 0.995, 0.925, 1.048 |
| Misses per token | 40.5 | 20.3 |
| SSD reads per token | 134.6 MiB | 76.4 MiB |
| Peak RSS | 8.62 GiB | 11.60 GiB |

Outputs were identical. Halving the misses buys under 2%, within noise, at a
cost of 3 GiB RSS on a machine that is already swapping. This matches the
profile: I/O is not the bottleneck.

### Decode handoff 2 vs off

```
python3 -I ab.py ho 4 2 qwen4-35b-a3b-q4-xl -- -- --env LLAMA_MOE_DECODE_HANDOFF=null
```

| | Handoff 2 (config) | Handoff off |
|---|---|---|
| Warm decode | median 13.65 [8.16–16.48, n=20] | median 15.01 [9.32–16.89, n=20] |
| Per-run medians | 9.22, 12.13, 12.67, 15.36 | 15.66, 15.28, 11.84, 15.07 |
| Cold | 12.02 | 12.13 |
| Short prefill | 23.5 | 24.8 |
| Peak RSS | 8.69 GiB | 8.22 GiB |

- B/A median ratio 1.100.
- Paired per-round ratios: 1.699, 1.260, 0.935, 0.981.
- Greedy outputs identical across all runs.

Mode `2` polls for the GPU signal and keeps one CPU core busy. The two rounds
that favour B by a wide margin coincide with the heaviest background CPU load.
The two that favour A do so by under 7%.

A repeat of this A/B (`ho2`) was stopped after its first run, so the gain is
not confirmed. The local config keeps mode `2`. Turning the handoff off for
Qwen4 is a candidate, not a recommendation, until it is repeated on a quiet
machine.

## Remaining ideas

| Idea | Scope | Expected effect |
|---|---|---|
| Pre-encode the gated per-layer command-buffer prefix so the Metal/CPU handoff costs less (option B in [decode handoff](../../../docs/les/decode-handoff.md)) | Model-agnostic, shared | The largest lever left, because decode is dispatch-bound. Needs a regression run across families. |
| Read the decode-time PLE n-gram rows in parallel, or prefetch them a token ahead | Qwen4 and Flash Next (qwen4exp PLE) | At most about 1.5% per token, below the noise floor measured here |
| More protected slots | Config, any model | Trades RAM for I/O; measured under 2% at +3 GiB |
| Comparison with mainline llama.cpp for the same GGUF | n/a | Blocked: fetching and building mainline was refused in this session and was not retried |

## Blockers and what was not tested

- **True cold start:** not measured, because `sudo purge` would change system
  state.
- **Mainline comparison:** blocked, as above.
- **Quiet machine:** heavy load from other applications makes run-to-run
  spread larger than most of the effects tested. All results should be
  repeated on a quiet machine before any config default changes.
- **Long-context decode with handoff off:** not measured separately.
