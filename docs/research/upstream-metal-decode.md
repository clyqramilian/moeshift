# Upstream llama.cpp changes for batch-1 Metal decode

Research note, November 2026. This note surveys upstream llama.cpp / ggml
changes made after MoEShift diverged that could reduce single-token decode time
on Apple Silicon Metal for Qwen 3.8 Flash Next (`qwen4exp`). It also judges how
portable each change is into this repository.

Nothing in this note was built or measured. MoEShift was not compiled for Metal
while writing it. Every saving below is an estimate from reading code, unless a
number is attributed to an upstream commit message. Treat the estimates as a
reason to measure, not as expected results.

## Baseline being optimized

Base M6 MacBook, 32 GB. Qwen 3.8 Flash Next: 48 layers, 512 experts, 10 active,
mixed IQ2/IQ3/IQ4_NL/Q2_0 experts. A generated token takes about 77 ms
(about 13 tok/s):

| Component | Time per token |
|---|---|
| GPU executing (≈8,560 nodes, ≈5,500 kernel-launching ops, 288 MUL_MAT_ID) | ~49 ms |
| GPU waiting on SSD expert reads | ~17–20 ms |
| GPU idle across 98 Metal↔CPU splits (one CPU slot-mapping op per layer) | ~8 ms |
| Output head | ~3.7 ms |

The target is about 15 tok/s, roughly 10 ms less per token. Speculative
decoding and parallelism above one are out of scope (see `AGENTS.md`).

## Fork point

MoEShift's history is grafted. Its oldest commits come from a predecessor fork.
The upstream merge is `349477c` ("Merge branch 'master' into feat/moe_ssd",
2026-10-12), but the upstream code it brought in is older than that date.

The fork point was found by comparing file blobs at `349477c` with upstream
history:

- Unmodified files match upstream only inside a narrow window. Examples:
  `ggml-metal.metal`, `ggml-metal-ops.cpp`, `ggml-cpu/ops.cpp`, `ggml-vulkan.cpp`,
  `ggml-sycl.cpp`, `ggml-quants.c` and `llama-vocab.cpp`.
- The latest start of these windows is `1f0aa2a69` (2026-05-29). The earliest end
  is `6e093b80e` / `2d9b7c8e9` (2026-05-30).
- Within that window, the upstream tree closest to ours is **`cb47092b0`**
  ("server: bump timeout to 3600s", **2026-05-29**). At that commit, only 48 shared
  files under `ggml/ src/ include/ common/ tools/server` differ, all changed by the
  predecessor fork.
- Version string: `ggml/CMakeLists.txt` reports ggml 0.13.1.

**Approximate fork point: upstream `cb47092b0`, 2026-05-29.** Upstream master on
2026-11-28 (`115deee8e`) is six months ahead. Since the fork point upstream has:

- 163 commits under `ggml/src/ggml-metal/`;
- 30 commits touching `ggml-backend.cpp` / `ggml-backend.h`;
- about 130 commits touching `src/llama-graph.cpp` or `src/models/qwen4exp.cpp`.

**qwen4exp provenance.** `src/models/qwen4exp.cpp` is closest to upstream's first
qwen4exp version, `6c84c7d5d` (2026-08-27): 164 differing lines, mostly LES
additions. None of upstream's later qwen4exp graph optimizations are present.

## What MoEShift changed that a port must respect

Measured against `cb47092b0`:

- **`ggml-metal-context.m`**
  - `graph_compute` splits `ggml_graph_optimize` into a "ready" and a "late" part
    at the first MISSING `MUL_MAT_ID`.
  - `n_main` is set to the end of the shared-expert prefix.
  - A GPU-side `MTLSharedEvent` wait for SSD I/O (`les_io_encode_wait`) is encoded
    before every command buffer that reads non-resident experts.
- **`ggml-metal.metal` and `ggml-metal-ops.cpp`**
  - `kernel_mul_mv_id` takes a phase through `nei1 < 0` (RESIDENT / MISSING).
  - A pending expert `e` is encoded as id `-e-1`, and the inactive phase zeroes its
    column.
  - Own Q2_0 and NVFP4 kernels, F16 `bin_fuse`, and `kernel_repeat_mul_add_f32`
    (fuses the `hc_combine` REPEAT+MUL+ADD).
  - Inkling fused kernels and flash-attention relative-position extras.
  - The monolithic `ggml-metal.metal` is kept (about 11k lines).
- **`ggml-metal-common.cpp`**: Inkling fusion spans in `ggml_graph_optimize`.
- **`ggml-metal.cpp` and `ggml-metal-device.m`**: `is_host_addressable` buffer
  types, buffer park/unpark, expert `active_ranges`, an alloc-only buffer type.
- **`ggml-backend.cpp`**: only `is_host_addressable`. The scheduler is unchanged.
- **`src/llama-moe-slot.cpp`, `src/llama-graph.cpp` and `src/models/qwen4exp.cpp`**:
  - the CPU `map_custom1/2` slot op;
  - the LES decode path (RESIDENT/MISSING phases, shared-expert parallel FFN);
  - lookahead prefetch.

**Porting mechanics.** Upstream commit `b615f5b4b` (2026-08-25, "per-op source
split") moved the kernels into `ggml/src/ggml-metal/kernels/*.metal`. Every
later kernel change therefore lands in files that do not exist here, and
`git cherry-pick` does not work.

What does work is rewriting the diff paths to `ggml/src/ggml-metal/ggml-metal.metal`
and applying with `patch -p1`. This was trial-applied on scratch copies for the
mat-vec and dispatch commits below. Porting `b615f5b4b` itself is not recommended,
because it would collide with MoEShift's own kernels.

## Findings by area

Launch counts assume 48 layers, about 36 GDN (linear attention) and 12 full-attention
layers, and `hc = 4` (the value the first upstream Metal HC kernels hard-coded
while supporting qwen4exp).

### A. qwen4exp graph changes (model-level)

#### A1. Fused hyper-connection ops

**Upstream commits:**
- `0dc74e332` (2026-07-17): adds `GGML_OP_DSV4_HC_PRE/POST/COMB`, the CPU
  implementation and tests.
- `37b53fd45` (2026-09-16): adds `ggml_dsv4_hc_pre_gated` and identity `hc_post`,
  and changes the qwen4exp graph to use them.
- `fffbcbdb9` (2026-08-02): Metal kernels.
- `59fc5a1ca` (2026-09-19): Metal gated and no-comb variants.
- `a894dae93` (2026-09-20): arbitrary `hc` on Metal.

**What it does.** Today each `build_hc_mix` runs SIGMOID, MUL, CONT, `hc-1` ADDs
and a SCALE to gate and average the streams. Upstream replaces all of these with
a single `kernel_dsv4_hc_pre_gated_f32`.

Upstream's `hc_post` no-comb kernel is equivalent to MoEShift's existing
REPEAT+MUL+ADD fusion, so it adds nothing here beyond parity.

**Effect.**
- About 6 fewer launches per mix and two mixes per layer: about 580 fewer
  kernel-launching ops per token, roughly 10% of 5,500.
- These are small dependent kernels, so the cost is mostly launch and barrier
  latency, not bandwidth. A guess of 1.5–3 ms per token.

**Files.** `ggml/include/ggml.h` and `ggml/src/ggml.c` (new op enums and
constructors), `ggml-cpu/ops.cpp` and `ggml-cpu.c` (reference implementation),
Metal device/ops/impl and kernels, `src/models/qwen4exp.cpp`, and
`tests/test-backend-ops.cpp`. Skip CUDA, SYCL and Vulkan.

**Conflicts.**
- Adding ops shifts `GGML_OP_COUNT` and the op-name tables, so this is a shared
  ggml change. Run test-backend-ops for the new ops and regression checks on other
  families.
- Upstream gates the new path with `cparams.fused_dsv4_hc_pre` and the
  `LLM_FUSED_OP` framework (`90e0f5cfc`). MoEShift does not have that framework
  and can call the ops directly in qwen4exp.
- No conflict with LES. The MoE path is untouched.

**Portability: moderate.**

#### A2. RMS_NORM + MUL ordering in the HC norms

**Upstream commit:** `41abbfd59`.

**What it does.** The graph currently runs `rms_norm → reshape_2d → mul([hc_dim])`.
The reshape node between them means Metal's existing RMS_NORM+MUL fusion never
matches. Upstream loads the gamma as `[n_embd, hc]` so the MUL follows the norm
directly. MoEShift lacks `TENSOR_ALLOW_RESHAPE`, so the equivalent here is a
`ggml_reshape_2d` view of `w_norm` in the graph.

**Effect.** About 2 launches per layer plus the head, about 97 per token. The PLE
norms gain too, if the GGUF has PLE layers.

**Files.** `src/models/qwen4exp.cpp` only. **Portability: easy.**

#### A3. Drop the redundant conv-state CONT

**Upstream commit:** `749db7f03`.

**What it does.** `ggml_cpy(ggml_cont(tail), dst)` becomes `ggml_cpy(tail, dst)`.
The commit message says this halves the copies on Qwen3.8-Flash-Next from 72 to
36 per token. The line is `src/models/qwen4exp.cpp:1091`, identical here.

**Effect.** 36 fewer copies per token, small (well under 1 ms).

**Portability: easy.** A one-line change.

#### A4. Read recurrent states in place

**Upstream commit:** `7b74cb92d` (2026-11-27).

**What it does.** `build_rs` currently gathers the whole SSM state of every GDN
layer with GET_ROWS before the delta-net op reads it. When the state already sits
in its cell (single sequence, no zeroing, no snapshots), upstream reads it as a view
of the cache instead. Graph shape stays constant by using zero-row moves.

**Effect.** Removes one full-state copy per GDN layer. The state is
`ssm_d_state² × ssm_dt_rank × 4` bytes:
- If that is 2 MiB per layer (128² × 32, typical for this family, **not verified**
  for our GGUF), the saving is about 144 MiB of traffic per token, roughly 1 ms at
  base-M bandwidth.
- Check `ssm_state_size` and `ssm_time_step_rank` in the GGUF first.

**Files.** `src/llama-graph.cpp`/`.h`, `src/llama-memory-recurrent.cpp`/`.h` and
`src/models/delta-net-base.cpp`.

**Conflicts.**
- Upstream's version builds on recurrent snapshot and replay plumbing that
  MoEShift lacks (`s_copy_tail`, `get_rs_snapshots`, replay).
- It needs a MoEShift-specific minimal version: an in-place view when
  `n_rs == n_seqs == 1`, `rs_z < 0`, and the state is already at `rs_head`.
- It also needs the `can_reuse` flag so graph reuse stays correct.

**Portability: moderate.**

#### A5. Not useful for decode

- `09412af38` (indexer head sum): its commit message says generation is unaffected.
- `889edf43d`: memory only.
- `4e2713c16`, `5c3114268` and `276378515` (TOP_K_MASK for QSA): mask and selection
  construction. At most 0.1–0.3 ms; needs a new op.
- `ccd360f06`: removes non-fused GDN; MoEShift already uses the fused op.
- `8baabd53b` and `3f03b1772` (amax rescaling): add work and are not used by
  qwen4exp.

### B. Metal op fusion

#### B1. Top-k MoE router fusion

**Upstream commits:** `5b59b83f4` (2026-09-19); it needs `f351f415d` for correctness.

**What it does.** The softmax router in `build_moe_ffn` produces SOFT_MAX → ARGSORT
→ GET_ROWS → SUM_ROWS → CLAMP → DIV (plus reshapes). That is the upstream
`topk_moe_norm` pattern, collapsed into one `kernel_topk_moe_f32`. Its
constraints hold for us: n_expert = 512 ≤ 1024, no scale or mask on the softmax.

**Effect.**
- About 5–6 fewer launches per layer, about 250–290 per token.
- These kernels are the serial tail just before each CPU slot split, so the
  saving is on the critical path that every split waits for.
- The upstream commit gives no gain numbers. It does report that a MUL_MAT+UNARY
  fusion was dropped for losing 8% (81.5 vs 88.5 t/s, Qwen3.6-35B-A3B) through
  lost concurrency. Measure, do not assume.

**Files.** `ggml-metal-common.cpp`, `ggml-metal-ops.cpp`, the device files and
`ggml-metal.metal`.

**Conflicts.**
- Upstream builds on the single-source fusion table (`a2878d30d`).
- It also needs graph_optimize alloc dependencies (`57291f264`), which change
  `ggml-backend.cpp` and every backend's interface.
- Taken as committed, it rewrites the code where the Inkling spans and the F16
  `bin_fuse` live.
- **Hand-port in fork style:** match it the way the Inkling fusion matches
  (tag/span plus a dedicated kernel). Keep the router logits alive with the
  existing extra-src approach, and include the all-fused-nodes concurrency check
  from `f351f415d`.

**Portability:** hard as committed, **moderate** as a hand-port.

**Cheaper first step to time.** Expand `selected_experts` before the
weight-normalization chain. GET_ROWS/SUM_ROWS/CLAMP/DIV would then run after the
CPU split, overlapping the shared expert. This needs no new kernel.

#### B2. GDN + CPY state-copy elision

**Upstream commit:** part of `a2878d30d`.

**What it does.** The delta-net kernel writes the new state straight into the
recurrent cache instead of writing a temporary that a CPY then moves. This
complements A4: A4 removes the gather *before* the op, B2 the copy *after* it.

**Effect.** 36 fewer launches and roughly the same bandwidth as A4 (about 1 ms if
the state is 2 MiB per layer, not verified).

**Port.**
- Upstream reads K from `op_params[0]`; MoEShift keeps it in `state->ne[1]`, so the
  match must be adapted.
- The whole fusion-table commit is hard to port. The GDN+CPY piece alone is
  **easy–moderate**.

#### B3. SSM_CONV + SILU

**Upstream commit:** part of `5b59b83f4`.

`qwen4exp.cpp:885–888` matches this pattern, saving 1 launch per GDN layer
(about 36 per token). **Easy–moderate** with B1.

#### B4. MoE weighted-sum reduction (`moe_reduce`)

**Upstream commits:** `5b59b83f4`, `098ce526b`.

**Does not match as-is.** The fusion is capped by
`GGML_METAL_MOE_REDUCE_MAX_EXPERTS 8` and `GGML_METAL_FUSION_MAX 16`, and we use 10
experts.

The structure survives the RESIDENT/MISSING split: `MUL(ADD(resident, missing),
weights)`, then views and ADDs. MoEShift's existing ADD-chain fusion (up to 8) already
reduces it to about 4 kernels per layer. A 10-expert variant that also folds in
the resident+missing ADD would save 2–3 launches per layer (about 96–144 per
token). Include the alias-race fix from `098ce526b`. **Moderate.**

#### B5. Not relevant

- `ea40a3a1e`: DeepSeek-V4/GLM sigmoid routing, not our softmax router.
- `115deee8e`, `a83d68b56`, `7e8324f5f`: ADD-chain and norm fusion rules for
  batched cases.
- `b3c9d1b84`: snake activation (audio).
- `704366d76`: 9-expert `mul_mm` (prefill).

### C. Metal kernels and dispatch

#### C1. Full threadgroups for contiguous unary and row-broadcast binary ops

**Upstream commit:** `6d194531e` (2026-10-29). Use only its unary/binary part.

**What it does.** Two dispatches here launch threadgroups of one thread:
- The contiguous unary path dispatches `n` threadgroups of **one thread** each
  (`ggml-metal-ops.cpp:942–945`).
- The row-broadcast binary path does the same (`ggml-metal-ops.cpp:3346–3347`).

Both were verified in this repository. On Apple GPUs a one-thread threadgroup still
occupies a SIMD group, so these kernels run at a small fraction of lane
utilization. Upstream switches both to up to 256 threads per threadgroup with a
tail check in the kernels.

**Effect.**
- In batch-1 decode these paths cover most SCALE/SIGMOID/SILU and most
  ADD/MUL with a one-row src1: the HC mix/combine ops, gating and residuals.
- That is hundreds to a few thousand of the ~5,500 launches.
- The commit message gives no numbers. Plausibly 1–4 ms per token, **unmeasured**.

**Files.** `ggml-metal-ops.cpp` and the unary/binary kernels in `ggml-metal.metal`.

**Conflicts.** None with the MUL_MAT_ID phases, `kernel_repeat_mul_add_f32` or the
Inkling kernels. The binary change also covers MoEShift's F16 `bin_fuse`.

**Portability: easy.** The patch applies cleanly to scratch copies.

**Related.**
- `c9daee149` (compile fix for older toolchains) should come with it.
- Its GLU part (split rows across threadgroups; a one-row GLU currently runs on one
  GPU core) depends on `95b8b8ec1` (templated GLU) and needs a hand port. That
  affects the shared-expert GLU only. Moderate effort, small gain.
- Its MXFP4 part does not apply to our quants.

#### C2. Idle threads in IQ mat-vec kernels

**Upstream commits:** `88ada91c1`, `aac810230`.

**What it does.** The IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S `mul_mv` and `mul_mv_id`
kernels walk 32-element blocks with one lane per block. When a row has fewer
than 32 such blocks, lanes sit idle. Upstream adds a function constant
(`FC_mul_mv_split`) that spreads rows across lanes.

**When it applies.** It fires only when `ne00/32 < 32` and `32 % (ne00/32) == 0`.
For IQ types that means ne00 = 256 or 512:
- expert gate/up (ne00 = n_embd): never;
- expert down: only if `n_ff_exp ≤ 512`.

`n_ff_exp` could not be read here; it comes from GGUF metadata. Check it with:

```bash
python3 gguf-py/gguf/scripts/gguf_dump.py <first-shard>.gguf | grep -E "embedding_length|expert_feed_forward_length|ssm"
```

**Effect.** If `n_ff_exp = 512`, half the lanes in every routed down projection are
idle today: about a third of routed-expert bytes, 48 × 10 mat-vecs per token. A
guess of 0.5–1.5 ms. Zero if `n_ff_exp` is 768 or more.

**Conflicts.** None. MoEShift's phase wrapper uses the same dispatch signature.
IQ4_NL and Q2_0 use other lane mappings and are not covered.

**Portability: easy.** Both patches apply cleanly to scratch copies.

#### C3. Radix top-k

**Upstream commits:** `2a74817f9`, `3090e45a8`, `57d04820d`.

Speeds up `GGML_OP_TOP_K` in the qwen4exp indexer on the 12 full-attention layers.
The router uses ARGSORT and is unaffected. Small at short context, possibly
ms-scale at 32k+. **Moderate**: kernel hunks need a manual port.

#### C4. Small items and things not to port

- **Small items:**
  - `8ef78e644` (packed q8_0 dequant; helps flash-attention vec with a q8_0 KV
    cache): easy, tens of µs.
  - `df1170213` (argmax): only matters for GPU argmax over the vocab.
- **Q2_0 (`14d3ba45f`).** Same type id (42), block layout and kernels as MoEShift's
  existing Q2_0 port, so there is nothing to gain.
- **`701fd25b3` (MUL_MAT_ID id −1 skips the slot).** No gain, and it is semantically
  incompatible: MoEShift encodes pending expert 0 as −1. If ever ported, the
  skip must apply only when `nei1 >= 0` (phase ALL).
- **Prefill or `mul_mm` only, no effect on batch-1:**
  - few-row MMA: `a3a1c4747`, `988190680`;
  - `mul_mm_id`: `073b74034`, `0a8b29a60`, `0f8a414b7`, `3f03b1772`, `5bda51bfb`;
  - `f7b41cca4`, `87f816e87`, `7135e2fd6` (the commit reports tg128 unchanged on
    M5 Max);
  - `d5d993a09` (tensor API; covers `mul_mm` and flash-attention prefill).

### D. Command buffers and per-graph overhead

- **`52f6e0247`: commit the graph in 256-node chunks with one command-buffer thread.**
  **Do not port verbatim.**
  - MoEShift splits average about 175 nodes, so a whole split would become one
    command buffer. The GPU would start later than with today's ready-prefix
    command buffer.
  - The chunked path also bypasses the per-command-buffer `les_io_encode_wait`.
    The GPU could then read expert slots before the SSD read lands, which is a
    correctness bug.
  - An adapted version could shave encode-before-start latency per split: chunks of
    32–64 nodes, a forced boundary at the first MISSING `MUL_MAT_ID`, and the I/O
    wait kept. Upper bound 0.5–2 ms per token. Moderate effort.
- **`44f91a02b` (keep fusable groups in one command buffer).** Low value here:
  MoEShift's `n_main` boundary is a `MUL_MAT_ID`, never inside a fused group.
- **`3d1998634` (residency heartbeat 500 ms → 5 ms).**
  - No data in the commit.
  - It takes the residency-set lock that park/unpark also uses.
  - Measure before taking it.
- **Leak fixes, not speed:** `915dc6d38`, `fe2120bc9` (autorelease pools) and
  `84e76d8a2` (empty graphs).

No upstream change targets the fixed cost per `graph_compute` call (about 49
calls per token here).

### E. Scheduler (`ggml-backend.cpp`) and the per-split sync

**How the round trip works today.** Our decode runs with `n_copies = 1`, so the
scheduler has no events. Per layer:
1. Metal split A (router, top-k).
2. CPU split C (slot `map_custom`). Before it, the scheduler calls
   `ggml_backend_synchronize(Metal)` (a `waitUntilCompleted`) and then a
   blocking copy of the ids.
3. Metal split D. Its CPU-resident slot-id input goes through another sync and a
   memcpy, because Metal `cpy_tensor_async` only handles Metal↔Metal.

The data dependency ids → host → slots is real. The ~165 µs of idle per layer is
wake-up, `process()`, bookkeeping, and encoding D's first command buffer.

**Upstream since the fork:**

| Change | Effect here | Port |
|---|---|---|
| `3fc4e1052` "sched: less synchronizations", reverted by `86b94708f` | Reverted for a ~50% prefill loss on AMD (issue 25062). Not re-landed. It would not help a CPU destination anyway. | Skip |
| `62d6c8cb3` input async copies | New `fast_async_host_input` capability, set only by CUDA; Metal reports false. A `host_read_pending` sync still follows the copies. Metal's `set_tensor_async` snapshots the source bytes, so that sync is unnecessary on Metal, but the gain on its own is about zero. | Easy, ~0 alone |
| `e95426f16` + `3bce8bd50` + `806b3c2be` + `c56be864f` prefetch | Inputs of split N+1 computed before split N are read back with `get_tensor_async` + an event, so a CPU split can run while an independent GPU split computes. For us it needs a split boundary after top-k, so the shared-expert FFN runs as its own Metal split while the CPU maps slots, and no full sync before D. Estimate 1.5–3 ms per token. | Moderate; shared scheduler, regression checks required |
| `d6cf9acb2`, `c811cb8f0`, `cf34d3113`, `951d465f5`, `6753a033f` upstream MoE cache | Slot lookup is a GPU `get_rows(slot_map, ids)`. The map is a host "weight" refreshed in a pre-submit `callback_copy`, which still drains the GPU once per layer to read the ids. It merges C and D (98 → ~49 splits). Estimate 0.5–1.5 ms per token. Conflicts with lookahead `map_custom2` and the slot-marker assertion (`llama-graph.cpp:1704`). | Moderate |
| `849798132` | Race fix that adds syncs for splits without inputs. | Only if hit |
| `992cb503c`, `dbadb68ee`, `8019dc563`, `dee2a846b`, `43f3dda62`, `418f905a4`, `185103dcf` | No decode-latency effect. `185103dcf` is not compiled on macOS. | Skip |

**Backend (GPU) sampling** (`dd1ea5243`, `a518119d3` and related) is not relevant.
CPU sampling costs 0.1 ms, and GPU sampling does not shrink the 3.7 ms output-head
matmul.

**Beyond upstream.** The largest lever for the ~8 ms is a MoEShift-specific design
that borrows upstream's GPU lookup:
- The expert→slot table lives in an `is_host_addressable` Metal buffer, so
  RESIDENT runs without any host round trip.
- A host thread wakes on an `MTLSharedEvent` signaled after top-k. It assigns
  slots for misses, starts I/O and signals the existing `les_io` ticket that the
  MISSING phase already waits on.

That removes the CPU split entirely and might save 5–7 ms. It is unmeasured, hard,
and not an upstream port, so it is out of this ranking.

## Ranking: top 5 by expected gain per effort

| # | Candidate | Upstream commits | Targets | Expected gain (estimate) | Effort |
|---|---|---|---|---|---|
| 1 | Full threadgroups for contiguous unary and row-broadcast binary ops | `6d194531e` (unary/binary part), `c9daee149` | GPU execution, hundreds+ of tiny kernels | 1–4 ms; widest reach, unmeasured | **Easy** (two dispatch sites + kernel tail checks; patch applies) |
| 2 | qwen4exp HC fusion: gated `hc_pre` op + RMS_NORM/MUL ordering | `0dc74e332` (op/CPU subset), `37b53fd45`, `fffbcbdb9`, `59fc5a1ca`, `a894dae93`, `41abbfd59` | GPU execution, ~680 fewer launches | 1.5–3 ms | **Moderate** (new ggml ops); `41abbfd59` alone is easy |
| 3 | Recurrent-state copy removal | `749db7f03`, GDN+CPY part of `a2878d30d`, `7b74cb92d` | Bandwidth and launches in 36 GDN layers | ~1–2 ms if the state is 2 MiB per layer (verify) | **Easy → moderate** (`749db7f03` one line; GDN+CPY easy–moderate; in-place read moderate) |
| 4 | Top-k MoE router fusion, hand-ported | `5b59b83f4` (TOPK_MOE + SSM_CONV_SILU), `f351f415d` | GPU execution on the serial pre-split tail, ~290–330 fewer launches | 1–2 ms (also shortens each split's wait) | **Moderate** |
| 5 | Scheduler prefetch overlap for the CPU slot split | `e95426f16` (prefetch), `3bce8bd50`, `806b3c2be`, `c56be864f` + split boundary after top-k | Split idle (~8 ms) | 1.5–3 ms | **Moderate**; shared scheduler, regression checks |

Notes on the ranking:

- **Check `n_ff_exp` first.** If it is 512 or less, `88ada91c1` + `aac810230` (C2)
  becomes an easy candidate worth 0.5–1.5 ms and belongs between #1 and #2.
  Otherwise it does nothing.
- **Gains may not add up.** Items 1, 2 and 4 all remove or speed up small dependent
  kernels. Their savings overlap and will not sum linearly. Items 3 and 5 attack
  separate costs (bandwidth, split idle).
- **Path to ~15 tok/s.** Together, items 1–5 plausibly reach the ~10 ms needed, but
  only measurements can confirm that. Items 1–4 alone are more likely to land
  short of it, which makes the split work (#5, or the MoEShift-specific GPU-lookup
  design in section E) the deciding factor.

## Suggested measurement order

1. Dump `n_embd`, `n_ff_exp`, `ssm_state_size` and `ssm_time_step_rank` from the
   GGUF. These numbers settle C2 and size A4/B2.
2. Port #1 (one focused commit). Measure tok/s and per-token GPU time against the
   current baseline with the same prompt, context and configuration.
3. Port `41abbfd59` and `749db7f03` (qwen4exp only, easy). Measure.
4. Decide between the HC op port (#2) and the router fusion (#4) based on the
   remaining GPU execution time. Check fusion with `GGML_METAL_FUSION_DEBUG`.
5. Profile the split idle (wake latency, `process()` time, encode time of D's first
   command buffer) before choosing between #5 and the GPU-lookup design.

Each change touching shared components (ggml ops, Metal dispatch, the scheduler)
needs the regression checks across model families required by `AGENTS.md`. It
also needs a test-backend-ops run for affected ops on Metal.
