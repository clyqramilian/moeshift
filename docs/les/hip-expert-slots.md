# Expert slots in VRAM on HIP (Windows port)

> **Status: implemented, untested on GPU hardware.** Verified only in a Linux
> container without a GPU (see [Verification](#verification)). Nothing here
> has run on Windows, on an AMD GPU or with a real model. The macOS/Metal path
> is unchanged.

Target: Windows 11, Radeon RX 9070 XT (RDNA4, `gfx1201`, 16 GB VRAM), 32 GB
DDR5, PCIe 4.0 NVMe, HIP SDK 7.2. The same code is meant to work for CUDA on
NVIDIA, because `src/` only uses ggml backend interfaces.

## 1. How the current (Metal) design works

All three SSD architectures (`qwen35moe`, `qwen4exp`, `inkling2_loop`) use the
same runtime, `llama_moe_slot_runtime` in `src/llama-moe-slot.cpp`.

- **Slot tensors.** Each routed expert tensor (`gate`/`up`/`down` or
  `gate_up`) is replaced by a *slot tensor* whose `ne[2]` is a number of slots,
  not experts (`llama_moe_tensor_loader`, `src/llama-moe-tensor-loader.cpp`).
  One physical base per family holds a **prefill bank** shared by all layers
  (`moe-prefill-bank` slots) followed by one **decode window** per layer
  (`LLAMA_MOE_DECODE_WINDOW` + 3 prefetch + `LLAMA_MOE_PROTECTED_SLOTS`).
  Inkling loop visits to the same block share one window.
- **Slot map.** A CPU custom op (`ggml_map_custom1/2` → `map_custom` →
  `process()`) sits between the router top-k and the expert matmuls. It reads
  the routed expert IDs, looks them up in the per-layer `expert_to_slot` /
  `slot_to_expert` tables, assigns slots to misses (LRU in the recent group,
  LRFU-scored protected group, see [protected decode cache](protected-decode-cache.md)),
  reads the misses from the prepared expert files and writes slot IDs. The
  expert matmuls (`MUL_MAT_ID`) then index the slot tensors with slot IDs.
  The router stays authoritative: the slot map never changes which experts
  run, only where their weights are.
- **Reads.** `read_experts_directv` `preadv`s one packed expert span
  (all families, contiguous in the file) straight into the slot tensors'
  `tensor->data`. This only works because Metal buffers are host-visible on
  Apple Silicon (unified memory); the runtime refuses non-host slots.
- **Prefetch.** In decode, the next layer's router is evaluated on the current
  hidden state (`lookahead_pred`). A worker (`lookahead_expert_prefetch`)
  claims slots in the *next* layer's window (`kSlotPending`), reads them while
  the GPU computes the current layer and publishes them under the layer mutex.
  `process()` of the next layer first waits for that worker (`take`).
- **Metal resident/missing execution.** In one-token decode the graph builds
  each expert matmul twice, a RESIDENT and a MISSING phase
  (`GGML_MOE_PHASE_PARAM`), and marks the slot-map op
  (`GGML_MOE_SLOT_MARKER`). `process()` returns misses as negative slot IDs and
  starts their reads on a thread (`start_demand`, `les_io_begin`); Metal runs
  resident experts immediately and waits on a shared event
  (`les_io_encode_wait`) before the missing ones.
  `LLAMA_MOE_DECODE_HANDOFF` optionally replaces the queue drain around the
  CPU op with Metal events ([decode handoff](decode-handoff.md)).
- **Phases.** The worker sets `LLAMA_LES_DECODE_BANK`; switching between
  prefill and decode clears the slot maps and, on Metal, releases or restores
  the physical pages of the prefill bank (`ggml_backend_metal_buffer_active_ranges`).
  Parking (`park_expert_memory`) and the prefill read pipeline are
  macOS-only as well.

## 2. What changes on a discrete GPU

Only the **backing store and the upload path** change. Slot assignment, the
LRU/LRFU policy, prefetch prediction, `kSlotPending`, the phases and the
router are untouched.

```text
NVMe ──read──▶ RAM tier entry (pageable) ──memcpy──▶ pinned staging ──H2D (copy stream)──▶ slot in VRAM ──▶ MUL_MAT_ID
                 ▲ hit: skip the read
```

### Slot tensors in VRAM

`create_tensor_own_alloc` asks the device for an `alloc_only` buffer type,
which only Metal implements. On HIP/CUDA it falls back to the layer's default
buffer type, so the slot bases are ordinary VRAM buffers. Expert tensors that
were stripped from the GGUF (`create_expert_tensor_from_manifest`) used to
require `alloc_only`; they now fall back to the same device buffer type. With
`no-mmap: true` (all presets) there is no file mapping to avoid.

The slot counts come from the existing configuration keys, or from
`LLAMA_MOE_VRAM_EXPERT_MIB` (see [VRAM budget](#vram-budget-for-expert-slots)):

```text
VRAM(experts) = prefill_bank x bytes_per_expert_layer                 (shared by all layers)
              + n_layers x (decode_window + 3 + protected) x bytes_per_expert_layer
```

| Model (tested quant) | Expert bytes per layer | Prefill bank | Window 12+3+24 | Window 12+3+60 |
|---|---:|---:|---:|---:|
| Qwen3.6-35B-A3B UD Q6_K XL (40 layers) | 2.85 MB | 256 → 0.73 GB | 4.44 GB | 8.54 GB |
| Qwen 3.8 Flash Next IQ3_XXS (48 layers) | 1.75 MB | 512 → 0.89 GB | 3.27 GB | 6.29 GB |

Per-layer expert bytes are derived from the "extra memory per protected slot"
figures in [protected decode cache](protected-decode-cache.md). Dense weights,
KV cache and compute buffers also need VRAM, and they have not been measured
on this card. Start with the preset (`LLAMA_MOE_PROTECTED_SLOTS: 24`) and raise
it only while VRAM stays below about 14 GB in Task Manager; see
[risks](#risks-to-watch-on-real-hardware).

### VRAM budget for expert slots

The protected-slot count was chosen for Apple unified memory, where every slot competes with the
rest of the system. On a 16 GB card most VRAM then stays unused. `LLAMA_MOE_VRAM_EXPERT_MIB`
(model `env`, MiB, `0` or unset = off) inverts the formula above: the tensor loader
(`llama_moe_tensor_loader::apply_vram_budget`) picks the largest protected count per layer whose
expert slot memory, prefill bank plus every decode window as actually allocated, fits the budget.
It overrides `LLAMA_MOE_PROTECTED_SLOTS` and logs the count and MiB at load.

- Limits: the count is clamped to the protected-slot limit `min(prefill bank, experts, 1024) - 15`
  (241 for Qwen3.6 with a 256 bank, 497 for Flash Next with 512); the log says so. At that limit a
  window holds every expert of its layer. A budget below the fixed part (prefill bank + 15 slots
  per window) gives 0 protected slots and a warning.
- Inkling 2 Mini: visits to a looped block share one window whose width is the sum of the visits'
  widths, capped at `min(prefill bank, experts, 1024)`. The budget uses the same layout, so the
  protected count applies per visit; once the looped windows reach the cap, more slots only widen
  the blocks visited once.
- Ignored with one log line on Metal, when the slots are not all in device memory, or when the
  protected cache is off (it needs decode window 12, prefetch depth 3 and the server's adaptive
  bank; the router enforces the first two).
- After the context is allocated, a warning naming the key appears when the device reports less
  than 1 GiB free. It does not fail the load.

Dense weights, KV cache and compute buffers are not part of the budget. Starting points on a
16 GB card, from the per-layer bytes above (prefill bank kept in VRAM, not measured):

| Model | Fixed part | Per protected slot | 8192 MiB | 10240 MiB |
|---|---:|---:|---:|---:|
| Qwen3.6 UD Q6_K XL, bank 256 | 2324 MiB | 108.6 MiB | 54 slots | 72 slots |
| Flash Next IQ3_XXS, bank 512 | 2052 MiB | 79.9 MiB | 76 slots | 102 slots |

Raise the budget while Task Manager's dedicated GPU memory stays below about 14 GB.

On a discrete GPU the adaptive phase switch keeps the whole allocation; it
only resets the slot maps (VRAM pages cannot be released per range the way
Metal does). The memory saving that `moe-decode-bank` gives on the Mac does
therefore not apply.

### RAM tier and upload staging

`les_host_tier` (`src/llama-moe-host-tier.h`) is a fixed pool of host
entries, each large enough for one packed expert span of the widest layer.
It is the RAM middle tier; every NVMe read lands in one of its entries:

- Key: (expert file, file offset). The key is per layer and expert; Inkling
  loop visits that share a block share entries automatically.
- `acquire` returns a referenced entry. On a hit the bytes are
  already there; on a miss the least recently used unreferenced entry is
  evicted and the caller reads the expert into it, then `publish`es it.
  A second thread asking for an expert that is being read waits for it
  instead of reading it twice. A failed read `abandon`s the entry.
- After the upload the caller `release`s the entry; it stays cached.
- The tier is ordinary pageable memory (`llama_pio_alloc`, 4 KiB-aligned), so
  it can hold many GiB without pinning them. A small separate pool of pinned
  upload buffers (`2 x LLAMA_MOE_IO_THREADS + 2` spans, about 30 MB for
  Qwen3.6 at 4 threads) comes from the device's host buffer type
  (`ggml_backend_dev_host_buffer_type`, `hipHostMalloc` on HIP). If pinning
  fails, ggml falls back to pageable memory and the log says so.

Policy: the demand LRFU score of the [protected decode cache](protected-decode-cache.md),
mirrored in `les_host_tier` (the class itself scores a per-layer expert array
and is not reused). Every decode access to an entry, which on this tier means a
VRAM miss from demand, prefetch or prewarm, adds one vote; votes lose half
their weight every 32 decode steps (the runtime calls `advance_step` once per
step). The lowest score is evicted, ties by least recent access. The score is
stored lazily as `log2(score) + last_step / 32`, which orders entries the
same way as their decayed scores at any later step, so eviction is a sorted
set and only accesses reorder it.

Prompt processing reads vote 0. A hit does not change the entry; a miss
inserts the span with score 0, the cold end, so the next miss reuses that
entry before any entry decode has used. A long prompt therefore displaces at
most about one decode entry per concurrent reader instead of cycling the
whole tier (the previous risk 5), and it gets RAM hits only for experts
decode already keeps there; the rest streams from NVMe, as before. Chosen over
a staging-only path for prompt reads because it needs no second read path
and keeps the in-flight sharing of `acquire`.

Size: `LLAMA_MOE_RAM_CACHE_MIB` in the model's `env` object. It is
rounded down to whole entries and raised to a minimum that covers concurrent
reads (`4 x LLAMA_MOE_IO_THREADS + 16` entries, ~0.1 GB). The Mac ignores it.

**32 GB budget.** Windows and background apps ~5–6 GB; the worker process,
host copies during load, the context checkpoint (`ctx-checkpoints: 1`) and
`cache-ram` (default 8192 MiB, which is a ceiling, not an allocation) need
several more. **8192 MiB** is the conservative baseline. Because the tier is
pageable, 16384 MiB is the tiered setting when `cache-ram` is lowered to 2048
(see [tiered placement](#tiered-placement-on-a-discrete-gpu)). Windows can trim
pageable memory under pressure; a trimmed entry comes back from the page file,
which is slower than the expert file, so lower the tier rather than let that
happen. 8 GiB holds ~3,000 Qwen3.6 spans (~29% of the 10,240 routed experts)
or ~4,900 Flash Next spans (~20% of 24,576).

### Upload path

`les_expert_uploader` (`src/llama-moe-expert-upload.{h,cpp}`) owns the tier
and a second backend instance on the slot device (`ggml_backend_dev_init`),
which on HIP/CUDA has its own non-blocking stream: the **copy stream**.
For each missing expert:

1. `acquire` the tier entry; on a miss read the expert into it and `publish`.
   The read uses the platform I/O layer (`src/llama-pio.h`): it reads the
   sector-aligned superset (`llama_pio_aligned_span`) straight into the
   4 KiB-aligned entry, so an unbuffered Windows handle needs no staging copy.
   The span starts at the superset's `skip`; entries reserve 4 KiB of slack
   for it, and a superset that runs past the end of the file is accepted once
   the requested bytes have arrived.
2. Take a free pinned staging buffer and `memcpy` the span into it (callers
   do this in parallel).
3. Under a copy mutex: `ggml_backend_tensor_set_async` for every family
   (`hipMemcpyAsync` H2D on the copy stream), then `ggml_backend_synchronize`.
4. Return the staging buffer and `release` the entry.

Why a staging copy rather than `hipMemcpyAsync` straight from the pageable
entry: from pageable memory the driver stages through its own pinned buffers
and the call is synchronous with the host, with throughput that varies by
driver. The explicit copy costs one `memcpy` per upload (about 0.2–0.3 ms for
a 2.85 MB Qwen3.6 span, not measured), keeps the DMA at pinned speed, and
gives each upload a buffer that can later carry an event, so the tier entry
is free as soon as the `memcpy` is done ([follow-up 1](#follow-ups)).

**OS file cache.** On builds without Metal the worker sets
`LLAMA_MOE_F_NOCACHE=1` (`tools/server/server-les.cpp`; Metal keeps `0`), so
expert files are opened with the cache bypass: on Windows reads use the
unbuffered handle and land directly in the 4 KiB-aligned tier entry; on Linux
the switch does nothing. Without it every span would sit in RAM twice, once in
the Windows file cache and once in the tier. What else reads the switch:
`fd_for` applies it when a file is opened; the `auto` mode that flips it per
phase is not used; the prefill read pipeline and parking are macOS-only; dense
GGUF weights are loaded by other code and are not affected. The cost: prompt
reads of experts the tier does not hold come from the SSD every time instead
of possibly from the file cache. The key is not in the JSON allowlist, so the
default cannot be changed per model.

All existing writers go through `read_experts_directv`, so the demand path,
the prefetch worker and prewarm need no other change. `copy_from_loop_cache`
(Inkling peer copy) is skipped on the device path: the shared RAM entry makes
it a host-to-device copy anyway. The prefill read pipeline and parking stay
macOS-only.

Why synchronous per expert, not an event per upload:

- **Correctness is by construction.** The upload completes before
  `process()` returns or before the prefetch worker publishes the slot, which
  are exactly the points where Metal's unified memory made the bytes visible.
  The scheduler synchronizes the GPU before every CPU split (the slot-map op
  is a CPU op), so a slot evicted in `process()` is never still being read.
- **Overlap still happens where it matters.** Prefetch uploads run on the copy
  stream while the compute stream executes the current layer.
- The cost on the critical path is the H2D time of demand misses:
  ~2.85 MB at ~20–25 GB/s ≈ 0.1–0.15 ms per Qwen3.6 expert (theoretical PCIe
  4.0 x16, **not measured**), small next to the NVMe read of the same bytes
  (~0.4 ms at 7 GB/s).

Asynchronous demand uploads are deferred; see [follow-ups](#follow-ups).

### Decode graph without the Metal gate (step 5)

`llama_moe_slot_runtime::resident_missing_decode()` is true only when the
decode slots are Metal buffers in a Metal build. Otherwise:

- `build_moe_ffn` builds the ordinary single-phase expert matmuls (no
  `GGML_MOE_SLOT_MARKER`, no `GGML_MOE_PHASE_PARAM`); slot IDs are always
  non-negative.
- `process()` installs misses synchronously (`install_pending`) instead of
  `start_demand`, then arms the next layer's prefetch.
- `LLAMA_MOE_DECODE_HANDOFF` has no eligible node and stays inactive.

On Metal `resident_missing_decode()` is always true, so the graph and
`process()` behave exactly as before.

### Warm start from a usage profile

`LLAMA_MOE_SWEEP=<path>` (existing) writes every decode step's routed experts per layer
(`L<layer> E:<ids> P:<predicted>`). `tools/moe/hotness.py` counts them over one or more dumps and
writes a table for `LLAMA_MOE_PREWARM=<path>` (existing): one line per layer, most used experts
first, `-` for a layer without records. Routing does not depend on the hardware, so the dump can
come from the Mac or the PC.

1. Set `"LLAMA_MOE_SWEEP": "sweep.txt"`, run representative prompts, stop the server.
2. `python tools/moe/hotness.py sweep.txt --out prewarm.txt` (prints 50/80/95% coverage per layer).
3. Set `"LLAMA_MOE_PREWARM": "prewarm.txt"` and remove the sweep key.

At each switch from prompt processing to generation the existing prewarm loads the first ids of
each layer into its decode window (window minus 3 prefetch slots; reads pass through the RAM
tier). With device slots it then loads the ids that did not fit into the RAM tier
(`prewarm_ram_tier`, `les_expert_uploader::preload`): once per worker, ranked across layers
(every layer's next id before any layer's following one), until the tier is full except its
staging entries (`4 x LLAMA_MOE_IO_THREADS + 16`). Each starts with a tier score from its rank,
1 for the best down to 1/n, below one decode access, and decays like any vote; they are not
counted as tier hits or misses. With
`LLAMA_MOE_QUIET: 0` the log reports the VRAM and RAM counts, bytes and wall time.
On Inkling, visits that share a window share one table entry (merged in visit order).

Limits: the RAM part is loaded once per worker; afterwards decode votes decide what stays.
Prompt processing does not displace it (see the policy above). Metal is unchanged (no RAM tier).

## Tiered placement on a discrete GPU

Target: 16 GB VRAM and 32 GB RAM holding as much of the expert set as possible. VRAM holds the
experts decode needs most (decode windows sized by `LLAMA_MOE_VRAM_EXPERT_MIB`, LRFU protected
group), the pageable RAM tier holds the next tier (`LLAMA_MOE_RAM_CACHE_MIB`, decayed decode
votes), and the SSD serves the rest. `LLAMA_MOE_PREWARM` fills both from a usage profile.

Arithmetic from the per-expert bytes of the tested quantizations (not measured on the card;
spans rounded to whole tier entries; the tier entry size follows the widest layer, so mixed
quantizations hold somewhat fewer):

| | Qwen3.6-35B-A3B UD Q6_K XL | Flash Next IQ3_XXS |
|---|---:|---:|
| Expert set | 40 x 256, 2.85 MB each, 29.2 GB | 48 x 512, 1.75 MB each, 42.9 GB |
| `LLAMA_MOE_VRAM_EXPERT_MIB: 9000` | 61 protected, 76 of 256 per layer (29.7%), 8.7 GB + 0.73 GB prefill bank | 86 protected, 101 of 512 per layer (19.7%), 8.5 GB + 0.89 GB prefill bank |
| `LLAMA_MOE_RAM_CACHE_MIB: 16384` | ~6,000 spans (58.8%), 17.1 GB | ~9,800 spans (39.9%), 17.1 GB |
| Held in VRAM or RAM, at most | ~88% | ~60% |

"At most" because the tiers are not exclusive: a span stays in the RAM tier after its upload,
so an expert can be in both. The tier score counts VRAM misses only, so experts that stay in VRAM
lose their RAM entries over time and the overlap shrinks during decode. Flash Next does not fit
mostly in 16 + 32 GB at IQ3_XXS; about 40% of its experts stay on the SSD.

VRAM: dense weights, KV cache and compute buffers come on top of the 9000 MiB (not measured;
expect 3–5 GB). Raise or lower the budget while Task Manager's dedicated GPU memory stays under
about 14.5 GB; the free-memory warning appears below 1 GiB.

RAM: Windows and apps ~6 GB, `cache-ram` 2048 MiB (a ceiling), the worker and the context
checkpoint a few GB, plus the 16 GiB tier: about 26–28 GB of 32. Pinned memory is limited to
the upload staging pool (~30 MB). If the page file grows during generation or Windows reports
low memory, lower the tier in steps of 4096 MiB (12288, then 8192).

Policy summary: VRAM windows keep their LRU recent group and LRFU protected group; the RAM tier
evicts the lowest decayed decode vote and keeps prompt-processing reads at its cold end; the OS
file cache is bypassed for expert files; prewarm loads the profile's head into VRAM at every
switch to generation and the remainder into RAM once per worker.

## 3. Configuration keys

All in the model's `env` object (the existing tuning mechanism):

| Key | Effect on HIP/CUDA |
|---|---|
| `LLAMA_MOE_DECODE_WINDOW`, `LLAMA_MOE_PROTECTED_SLOTS`, `args.moe-prefill-bank` | VRAM slot counts (see table above). Unchanged meaning. |
| `LLAMA_MOE_RAM_CACHE_MIB` | **New.** RAM tier size in MiB; `0` = staging minimum only. Ignored on Metal. |
| `LLAMA_MOE_IO_THREADS` | Existing (default 4, 1–64). Parallel expert reads per layer; now accepted in the JSON config. |
| `LLAMA_MOE_VRAM_EXPERT_MIB` | **New.** Budget in MiB for all expert slots in VRAM; sets the protected count. `0` = off. Ignored on Metal. |
| `LLAMA_MOE_PREWARM`, `LLAMA_MOE_SWEEP` | Existing, now accepted in the JSON config (paths relative to it). Prewarm overflow fills the RAM tier on discrete GPUs. |

## 4. Architectures

- `qwen35moe`, `qwen4exp`: separate gate/up/down; both go through the slot map,
  RAM tier and upload path; decode uses the single-phase graph on HIP.
- `inkling2_loop`: fused `gate_up`, shared loop windows (`decode_owner`) and
  loop peers. Upload is per family, so fused tensors need nothing special;
  peers share RAM entries. Not tested on HIP either.

## Verification

Done in a Linux container without a GPU (exact commands in the commit
messages):

- Linux CPU build of `llama` and the tests.
- `test-les-expert-upload`: writes a synthetic packed expert file, loads
  experts through `les_expert_uploader` into CPU-backend slot tensors (hits,
  misses, eviction, concurrent readers) and compares every slot byte with a
  direct read of the file. Also unit-tests `les_host_tier`.
- `test-les-protected-cache` still passes; the router tests pass on Linux,
  including new checks for `LLAMA_MOE_IO_THREADS` and `LLAMA_MOE_RAM_CACHE_MIB`.
- End to end on a synthetic 4-layer `qwen35moe` (F32, 32 experts, 4 used) with
  prepared experts, `llama-completion`, CPU, `--no-mmap`: 64 greedy tokens are
  identical to plain GGUF loading with prefetch off and on, with the server's
  adaptive settings (`LLAMA_LES_DECODE_BANK=0`, `LLAMA_KV_GROW=1`) and with 6
  protected slots. The same runs were repeated with the runtime forced
  through `les_expert_uploader` (local test change, not committed): identical
  output, and with a 64 MiB RAM tier 418 of 546 installs were tier hits.
- mingw-w64 (GCC 13) syntax check of the new and changed files with
  `GGML_USE_HIP` defined.

- VRAM budget, RAM tier policy and prewarm (later commits): the budget fit
  against brute force (`test-les-protected-cache`); the pageable tier with
  pinned staging, LRFU eviction against directly computed decayed scores,
  prompt reads at the cold end and `preload` (`test-les-expert-upload`);
  `tests/test-moeshift-hotness.py`; router checks for the new keys.

- End to end, committed: `tests/test-moeshift-e2e.py BUILD_DIR` generates tiny
  seeded `qwen35moe`, `qwen4exp` and `inkling2_loop` models
  (`tests/moe-fixtures/make-tiny-moe.py`, F32 and Q8_0 experts on alternate
  layers), prepares and verifies their experts and requires 49 greedy tokens
  identical to plain GGUF loading for every configuration: windows, prefetch
  and protected slots on and off, RAM tier 0, 1 and 64 MiB, VRAM budget below
  the minimum, partial and clamped, 1 and 8 I/O threads,
  `LLAMA_MOE_F_NOCACHE=1`, a sweep, `hotness.py` and a prewarm into the windows
  and the RAM tier, and a worker serving three requests (prompts A, B, A). It
  checks the `total[]` counters (decode steps, routed experts, tier hits plus
  misses equal installs, the repeated prompt reads nothing with a large tier)
  and that `LLAMA_MOE_SKIP_READ=1` changes the text. Without a GPU the device
  path runs on the CPU backend through the test-only switch
  `LLAMA_MOE_DEBUG_FORCE_UPLOAD=1` (`les_debug_force_upload`: host slots count
  as device slots; not a configuration key, ignored on Metal). It found the
  prewarm crash with protected slots fixed in "Admit prewarmed decode slots
  into the protected cache groups". On macOS the same script compares Metal
  output with plain loading and skips the forced cases.

Not tested: anything on Windows, HIP, an AMD GPU or with a real model;
the sector-aligned read path of unbuffered Windows handles (on Linux
`LLAMA_MOE_F_NOCACHE` does nothing); real host-to-device copies and pinned
staging (the CPU copy backend has no pinned memory, so the log says
"pageable, pinning failed"); prefetch hits (random synthetic weights make
the predictions miss); `hipHostMalloc` behavior for multi-GB allocations on
Windows; throughput.

## Risks to watch on real hardware

1. **VRAM over-commit.** Slot bases are allocated at load; if dense weights +
   KV + compute buffers + slots exceed 16 GB, HIP may fail the allocation or
   (on Windows) silently page to shared system memory, which is very slow.
   Watch "Dedicated GPU memory" in Task Manager; lower
   `LLAMA_MOE_VRAM_EXPERT_MIB` (or `LLAMA_MOE_PROTECTED_SLOTS`) or `ctx-size` first.
2. **Pinned staging.** Only the small staging pool is pinned. If
   `hipHostMalloc` fails it falls back to pageable memory (slower uploads; the
   `device slots` log line says `pageable, pinning failed`). A large pageable
   RAM tier can be trimmed by Windows under memory pressure; lower
   `LLAMA_MOE_RAM_CACHE_MIB` if the page file grows during generation.
3. **Wrong output from a missed synchronization.** Symptom: plausible but
   wrong text that changes between runs. Check with `LLAMA_MOE_RAM_CACHE_MIB: 0`
   and `LLAMA_MOE_LOOKAHEAD_PREFETCH: 0`; if the output becomes stable, the
   prefetch/upload ordering is at fault.
4. **Upload stalls.** If decode is far slower than the NVMe read rate
   suggests, compare `install` against `process` time with
   `LLAMA_MOE_QUIET: 0`.
5. **Prompt processing streams from NVMe.** Prompt reads no longer cycle the
   RAM tier, so they hit only experts decode keeps there. If prompt processing
   becomes slower than before on a long prompt, compare the prefill timings
   against a run before this change.
6. **KV growth (`LLAMA_KV_GROW=1`, set by the worker).** It is
   backend-agnostic: the context synchronizes, allocates a larger KV buffer
   from the same (VRAM) buffer type and copies through 1 MiB host chunks. It
   does not touch expert slots. During a growth step the old and the new KV
   buffers coexist, so a long conversation can fail to grow near the 16 GB
   limit ("KV grow: ... original buffers retained"); lower `ctx-size` or
   protected slots if that appears. Not run on HIP.
7. **Single-phase decode cost.** Without resident/missing overlap every miss
   is on the critical path. Expect decode speed to depend strongly on the hit
   rate (protected slots, RAM tier).

## Follow-ups

1. **Event-based demand uploads (deferred overlap work).** Enqueue demand
   uploads without synchronizing, record a `ggml_backend_event` on the copy
   backend, `ggml_backend_event_wait` the compute backend on it inside
   `process()`, and release the tier entries once the event has completed.
   This takes the H2D copy of demand misses off the CPU critical path. Do it
   only if the `install` / `process` counters (`LLAMA_MOE_QUIET: 0`) show that
   H2D time matters.
2. **Two-phase decode on HIP.** The Metal resident/missing split (compute
   resident experts while missing ones load) needs a CUDA/HIP `MUL_MAT_ID`
   that skips negative IDs and a device-side wait. Larger change; only after
   the single-phase path is correct and measured.
3. **Half-life of the RAM tier score.** It reuses the protected cache's 32
   decode steps; the tier sees only VRAM misses, so a longer half-life may
   suit it. Calibrate with real routing traces before changing it.
