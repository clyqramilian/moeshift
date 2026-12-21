# MoEShift architecture

MoEShift is a local MoE inference runtime for Apple Silicon Macs. Its architecture
separates the memory needed to execute selected experts from the storage needed to hold the complete model.

The public application is a localhost HTTP server. One model worker owns the
inference resources, and one inference request runs at a time. The JSON
configuration contains a model configuration for each tested model.

## Supported LLM architectures

See [supported models and tools](supported-architectures.md) for model availability
and verification status. The table below describes the architectures optimized
for SSD streaming. Other GGUF models use the standard inference path in the same
localhost server.

| GGUF architecture | Models | Model-specific graph |
|---|---|---|
| `qwen4exp` | Qwen4-35B-A3B, Qwen 3.8 Flash Next | Hybrid attention, hyper-connections, sparse-attention indexer and optional PLE |
| `qwen35moe` | Legacy Qwen profiles | Hybrid attention with standard residual connections and RMS normalization |
| `inkling2_loop` | Inkling 2 Mini | Block attention residuals, relative-position attention, short convolutions and a three-pass loop |
| `nemochonk` | NemoChonk Nano 95B-A7B | Gated delta-net layers with three Householder updates per token, single-KV-head attention with a top-k indexer, latent ungated ReLU² experts and three-stream hyper-connections |

The first three architectures share expert loading, mixed-quantization prefill banks, adaptive phase
changes, protected decode caching and Metal resident/missing execution.
NemoChonk uses the same expert loading, prefill banks and decode windows. Its ungated
experts take the generic slot path: no lookahead prediction and no resident/missing split.
Qwen4 skips its appended prediction block by default.
Inkling uses 48 successive layer visits over 24 physical blocks. The repeated
visits share source weights and decode windows. Each visit keeps its own KV
cache and convolution state.
The looped graph adapts the llama.cpp Inkling changes, and the Metal
NVFP4 kernels adapt the upstream implementation for the bundled ggml backend.
[Inkling 2 model](https://github.com/ggml-org/llama.cpp/pull/32217) ·
[Looped layers](https://github.com/ggml-org/llama.cpp/pull/32694) ·
[NVFP4 on Metal](https://github.com/ggml-org/llama.cpp/pull/20060)
Tested quantizations and measurements are listed in the [README](../README.md#tests-and-benchmarks);
other models using these architecture names have not been validated.

## 1. Foundations and design boundaries

MoEShift builds on llama.cpp through llama.cpp-omni. Its upstream foundation is
**LES — Lookahead Expert Scheduling**: predict likely expert demand early,
load expert weights ahead of use, and overlap storage access with computation.
Repacking experts into contiguous storage makes those reads practical.

MoEShift adds adaptive prefill and
decode memory budgets, Metal resident/missing execution, a demand-LRFU protected
cache, growing context buffers, a key-only indexer cache, and explicit server and
worker lifetimes.

The model's actual router remains authoritative. Lookahead predictions influence
when weights are fetched and which cache entries are preferred for retention;
they do not replace selected experts or remove required computation. Expert
preparation preserves the original quantized weight bytes.

The supported application boundary is macOS on Apple Silicon with Metal and
localhost HTTP access. Inference parallelism is fixed to one.
[Qwen4 MTP verification](les/qwen4-verification.md) requires an explicit request
in the model configuration.

## 2. Component model

```mermaid
flowchart TB
    Client[Local chat or coding client] --> HTTP[Localhost HTTP server]
    Config[JSON model configuration and CLI overrides] --> HTTP
    HTTP -->|one inference lease| Worker[Model worker]
    Worker --> Graph[Model graph and router]
    Graph --> LES[LES expert scheduler]
    LES --> Readers[Demand and lookahead readers]
    SSD[(Expert files on SSD)] --> Readers
    Readers --> Cache[Host-visible Metal expert buffers]
    Graph --> Metal[Metal graph execution]
    Cache --> Metal
    Context[Attention cache, indexer keys and recurrent state] <--> Graph
    GGUF[(Original GGUF shards)] --> Worker
    Metal --> Worker
    Worker -->|JSON or SSE| HTTP
    HTTP --> Client
```

| Component | Responsibility |
|---|---|
| HTTP server | Validate the requested model, serialize inference requests and proxy responses. |
| Model worker | Own model state, graph execution, expert readers and GPU keepalive. |
| Model graph | Compute routing, attention and expert outputs, then produce token logits. |
| LES scheduler | Resolve expert IDs to slots and coordinate demand reads, lookahead and cache ownership. |
| Metal backend | Execute graph operations and enforce readiness at the missing-expert boundary. |
| Expert store | Supply packed, quantized expert weights through explicit file reads. |

The worker is a separate process, reached through an internal localhost port.
This separates HTTP coordination from model resources while keeping their
lifetimes coupled.

## 3. Model storage contract

A usable model consists of three matching parts:

- All original GGUF shards, which retain model metadata and the original tensors.
- A manifest describing the extracted routed-expert tensors.
- The per-layer binary files referenced by that manifest.

Preparation groups the gate, up and down tensor data for each expert into
contiguous spans. The manifest records tensor identities, quantization, shapes,
file offsets and expert strides. The runtime can therefore locate the bytes for
a selected expert without loading the entire routed-expert tensor into memory.

Preparation copies bytes; it does not strip, rewrite or requantize the GGUFs.
Full verification compares tensor metadata and expert bytes with the originals.
Files from different models, quantizations or preparation runs must not be mixed.

Expert buffers are both CPU-addressable and available to Metal. Readers write
packed weights directly into their destination slots, avoiding a separate
private-GPU upload path. The operating system's file cache remains distinct from
the runtime's explicit expert cache.

## 4. Configuration and request lifecycle

The server resolves one JSON configuration and applies supported CLI overrides.
If no local or user configuration exists, the installed template is copied to
the user configuration path on first launch, preserving existing files.
Relative model paths resolve against the configuration's directory. Runtime
settings belong to the model configuration: inherited shell tuning variables are filtered
before the worker environment is constructed.

The public endpoints are health, model discovery, chat completions and text
completions. Model discovery describes configured model configurations; server health does
not by itself establish model readiness.

An inference request acquires exclusive ownership of the inference path. The
server reuses a live worker for the same model configuration. Switching models stops the
previous worker before starting another. Requests arriving while inference is
busy wait for the current response to release that ownership; this includes the
entire lifetime of an SSE stream.

The worker has one inference slot. HTTP concurrency does not create concurrent
model execution. Client disconnection and server shutdown participate in request
cancellation. Normal shutdown stops admission, waits for the response lease to
be released, and terminates the worker.

The server first requests worker termination, then forcefully stops it if it
does not exit within the shutdown deadline. Independently, the worker monitors
its parent and exits if the main server disappears. This prevents an orphaned
worker from continuing inference or GPU keepalive after server termination.

## 5. Expert loading and Metal execution

### Demand and lookahead

The router produces the expert IDs required for the current token. The scheduler
looks up their slot mappings and determines which weights are ready. A completed
lookahead read can turn a future demand into a cache hit. An incorrect prediction
costs I/O or cache capacity, but a missed required expert still receives a demand
read and is computed.

Slots have an ownership state as well as a location. A slot claimed by a reader
is pending and cannot be evicted. Its mapping is published only after its bytes
have been written. Current-demand pins and pending-read ownership protect data
from replacement while it is needed.

### Resident/missing overlap

Metal separates selected experts into resident and missing work during
single-token decode and supported Qwen4 verification batches.

On Qwen4-35B-A3B, Metal publishes the selected expert IDs in shared memory.
Each layer retains a dedicated slot tensor for the lifetime of the graph.
Split decode uses separate regions of the router buffer for published IDs,
CPU-written slots and GPU-resolved hits. None of these can overlap temporary
routing weights while the preceding command buffer finishes.

For packed IQ3_XXS, Metal resolves resident slots from a snapshot taken
after prefetch reservations and can start those experts immediately. The
CPU assigns later completions to the missing phase. Other layouts wait for
CPU mapping before resident work starts. Dispatch workers read missing
weights directly into their slots. Only the missing phase waits for the
last read. The CPU polls the shared IDs, which can increase CPU usage.

For packed Qwen4-35B-A3B the GPU publishes IDs and computes resident experts in
one command buffer. On macOS, the loader checks whether all pages of a requested
expert are resident in a read-only mapping of its packed file. On a hit, two
workers can copy disjoint halves to the same slot. A cold or unavailable mapping
uses the existing descriptor reader. Clean file pages remain reclaimable by
macOS. The mappings do not reserve Metal storage for the full files.

```mermaid
sequenceDiagram
    participant R as Router and scheduler
    participant IO as SSD readers
    participant G as Metal execution
    R->>R: Resolve selected experts and claim missing slots
    R->>IO: Start demand reads
    R->>G: Submit resident expert work
    par Storage access
        IO->>IO: Fill missing expert slots
    and GPU computation
        G->>G: Compute resident experts
    end
    IO-->>G: Signal demand-read completion
    G->>G: Compute missing experts after readiness wait
    G->>G: Combine expert outputs with router weights
```

Readiness is carried separately from expert identity through the graph's slot
representation. Cache ownership continues to use the underlying slot IDs.
Resident and missing phases populate the corresponding selected-expert output
positions. Outputs are combined before routing weights and the final reduction
are applied, retaining the selected-expert ordering.

The phase vocabulary is shared across scheduling and execution:

| Phase | Meaning |
|---|---|
| `ALL` | Ordinary expert execution without the resident/missing division. |
| `RESIDENT` | Compute selected experts whose weights are already available. |
| `MISSING` | Compute the remaining selected experts after their reads complete. |

Qwen4-35B-A3B reads independent PLE embeddings concurrently. For the hashed
128-column BF16 table, the 32 MiB data cache stores individual 256-byte rows.
The row index and eviction metadata use additional memory. During single-token
decode, Metal pools four Q8_0 indexer keys in one pass. Sparse Q8_0 attention
walks visible cells in their original order and skips entries masked with
negative infinity. The graph reads single-row recurrent state directly when
no reset or copy is needed.

The Qwen4 decode graph groups four output rows of compatible IQ4_XS and Q5_K
attention projections. For 512-column IQ3_S expert projections it splits a
SIMD group into two sets of 16 lanes and reduces each row separately.
The final expert reduction combines resident and missing contributions in
router order. Other shapes use the existing Metal operations.

When a fresh single-sequence prefill starts with empty recurrent state and
MTP off, the linear attention layers read one shared zero row and write their
individual convolution and recurrent caches. For Qwen4-35B-A3B prefill,
Metal reuses query and key loads across four
independent recurrent state rows. The graph uses strided views of the
combined linear attention projection. It fuses the four-stream gate and
the weighted sum of eight experts to avoid large intermediate tensors.
The sparse indexer uses the same block-to-cell mapping, masking and
top-k comparisons, including ties at the cutoff. For large batches, tiled
Flash Attention reuses the half-precision values unpacked from Q8_0 keys
and values across query tiles. The persistent KV cache stays in Q8_0.
The Metal regression test compares these operations with their original
graphs on synthetic inputs.

For the streamed 35B profile, the prefill graph groups routed token indices
into tiles of up to 32 entries per expert. The single-token path updates the
convolution history and recurrent state in place when there is one active
sequence and no rollback history to retain. The Metal tests check both the
output and the updated state.

## 6. Expert caches and phase transitions

Prefill processes prompt microbatches using a shared expert bank. Decode uses
smaller expert windows to limit the memory required for token generation.

Qwen4 uses 256 prefill slots, Flash Next uses 512 and Inkling uses 128.
Decode retains zero shared slots. Each layer or loop visit budgets 15 base
slots plus 6 extra slots for Qwen4 and Inkling, or 24 extra slots for Flash Next.
Packed Qwen4 uses 11 recent and 10 protected slots with the default settings.

Inkling combines the 21-slot budgets of repeated visits into one 63-slot
window per looped block. Later visits use resident experts directly. See the
[protected decode cache](les/protected-decode-cache.md#slot-ownership).

### Demand-LRFU policy

Recent and protected groups share the same physical slot allocation. Hits and
admissions change logical ownership without copying expert weights between
buffers. Protected hits can return to the recent group; eligible recent victims
can move into the protected group.

Expert scores are updated before slot assignment on each layer or loop visit:

```text
score[e] = 2^(-1/32) * score[e] + requested[e]
```

Each actually requested expert receives one vote, including cache hits and
misses. Prefetch alone contributes no vote. The protected group retains experts
according to this decayed demand score, using age to break score ties. Admission
compares an eligible recent victim against the weakest eligible protected entry.
Current requests and pending reads constrain victim selection; predicted experts
are preferentially preserved where possible.

The half-life is 32 updates. This LRFU-inspired policy controls cache
admission and eviction. Increasing protected capacity can reduce reads at
the cost of more resident expert memory.

### Switching between prompt processing and generation

```mermaid
stateDiagram-v2
    [*] --> Prefill
    Prefill: Shared expert bank active
    Decode: Recent and protected cache active
    Prefill --> Decode: Synchronize, invalidate mappings, release unused shared ranges
    Decode --> Prefill: Synchronize, invalidate mappings, restore shared ranges
    Decode --> [*]: Worker stops
    Prefill --> [*]: Worker stops
```

Phase transitions drain demand and lookahead work before changing memory ranges.
Mappings and replacement history are invalidated where the backing expert cache
is reset. Unused shared-bank pages become reclaimable while virtual addresses
remain reserved. A later prefill restores the ranges before they are used.
The usual layout allocates decode windows separately. When the 40-layer
Qwen4-35B-A3B IQ3_XXS layout fits one Metal bank, packed prefill and decode
reuse its storage. Two alternating buffers accept complete layer reads during
pipelined prefill. Metal releases the output weight view while both are active
and restores it before the final projection. Decode uses per-layer windows
with the expert stride from the manifest. Each miss needs one contiguous
expert read. The original slot reader handles incompatible layouts.

The prefill pipeline also stages upcoming expert reads to overlap storage access
with current-layer computation. Its staging memory and the graph's temporary
working memory are separate from persistent decode-cache capacity.

## 7. Context and memory model

Expert offloading addresses only one part of the process's memory requirements.

| Memory class | Lifetime and scaling |
|---|---|
| Resident model tensors | Loaded for the worker; determined by the model and placement. |
| Shared expert bank | Active prefill budget; reduced to the retained bank budget during decode. |
| Expert windows | Recent and protected decode capacity, set by the model configuration. |
| Attention context buffers | Grow with occupied context, up to configured capacity. |
| Indexer keys | Key-only context storage for sparse attention indexing. |
| Recurrent state and checkpoints | Preserve model state and configured checkpoint information. |
| Graph scratch and I/O staging | Temporary working memory determined by the active graph and phase. |

For supported cache layouts, context buffers start below maximum configured
capacity and grow when occupied cells require it. Growth is aligned and uses
geometric capacity increases bounded by the configured context limit. Existing
contents are copied into replacement buffers before live tensors are switched.
The execution graph's memory bindings are invalidated when growth requires it.
Growth can temporarily require both old and replacement allocations.

The sparse-attention indexer stores keys without allocating an unused value
cache. Its token positions follow the attention cache's slot layout. Key-only
storage remains key-only through buffer growth and state handling.

Configured capacity, allocated tensor bytes, reserved virtual addresses and
physical process footprint are different quantities. In particular, releasing
expert ranges does not imply an identical immediate reduction in whole-system
RAM usage, and a larger context limit does not require every growable cache cell
to be physically allocated at startup.

## 8. GPU keepalive

Brief I/O gaps can let the GPU lower its clock frequency. On M4 Pro, the GPU did
not return to maximum frequency quickly enough when computation resumed.
Keepalive maintains GPU activity during these gaps to help sustain frequency.
This frequency behavior has been observed only on M4 Pro.

Keepalive runs on a separate Metal queue with a small private workload and its
own buffer; it does not access model tensors. It belongs to the model worker,
starts before model loading, and stops with the worker. Initialization failure
prevents worker startup; a later keepalive Metal error ends that activity and is
logged. Keepalive increases idle GPU activity and power use and can be disabled
in the model configuration.

## 9. Correctness boundaries and failures

The architecture relies on the following invariants:

- Model routing determines the required experts; lookahead only schedules reads.
- Pending expert bytes are not consumed as ready data.
- Reader ownership and current requests prevent unsafe slot replacement.
- Phase changes synchronize outstanding readers and GPU work before changing
  mappings or active memory ranges.
- The resident/missing path executes on Metal and respects the missing-read
  completion boundary.
- Context growth prepares replacement storage before switching live tensors.
- A new sequence starts with a zero-filled recurrent state row, even if the
  previous sequence left non-finite values in that row.
- One response owns the inference lease until its completion or cancellation.
- Model resources belong to the worker, whose lifetime is bounded by the server.

Unsupported model configuration keys, invalid cache combinations and incompatible expert
layouts are rejected. Worker-load failure is returned as a server error. Resource
exhaustion or backend failure can still terminate a request or worker; the
architecture does not promise transparent replay or recovery of a partial reply.
Preserving expert identities and bytes is a design constraint, not a blanket
claim of bit-identical output across every backend and graph configuration.

## 10. Operational visibility

The runtime reports prompt-processing and generation timings, expert-cache
activity, I/O volume and phase diagnostics. Expert diagnostics are quiet by
default and can be enabled through the JSON configuration. Logical cache hits, read
bytes, allocated memory and physical footprint answer different operational
questions and should be interpreted separately.

Performance depends on prompt length, cache state, SSD throughput, available
memory and GPU behavior. The repository README presents measured benchmarks;
[configuration](../configs/README.md) describes supported controls. Detailed
runtime topics are covered in [adaptive prefill](les/adaptive-prefill.md),
[protected decode cache](les/protected-decode-cache.md), and
[GPU keepalive](les/gpu-keepalive.md).
