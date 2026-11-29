# MoEShift configuration

The wizard uses the following SSD presets. The [standard template](moeshift.json)
contains the Qwen profiles. The [Inkling template](inkling-2-mini.json) is also
available as a standalone config.

| Model ID and alias | Prefill slots | Protected slots per layer or visit |
|---|---:|---:|
| `qwen-3.8-flash-next-rco-gsq-iq3-xxs` | 512 | 24 |
| `inkling-2-mini` | 128 | 6 |
| `qwen-3.6-35b-a3b-q6-xl` | 256 | 24 |

## Ordinary GGUF models

To use a [supported model](../docs/supported-architectures.md) without SSD
expert streaming, add its GGUF path and alias to the configuration:

```json
{
  "host": "127.0.0.1",
  "port": 8080,
  "models": {
    "my-model": {
      "args": {"model": "/path/to/model.gguf", "alias": "my-model"}
    }
  }
}
```

The `env` object and `moe-experts` are optional. Other generic arguments in the
reference below remain available. Omit `moe-prefill-bank`, `moe-decode-bank`,
`prefill-max-tokens` and expert runtime `env` settings for ordinary model configurations;
they are rejected without `moe-experts`. Loading directly from GGUF uses the standard defaults
unless a generic argument is explicitly configured; it does not enable adaptive
expert banks, growing KV buffers or the GPU keepalive.

Both kinds of model configurations can coexist under `models`. Existing SSD model configurations need
no migration. Architecture comes from the GGUF, not the alias: `moe-experts`
requires `qwen4exp`, `qwen35moe` or `inkling2_loop` and a matching manifest. Invalid experts cause
an error; the server never silently switches to ordinary loading.
Qwen models may also use ordinary loading by omitting the expert settings.
A full Qwen model may require substantially more memory than its SSD model configuration.

See [architectures and verification status](../docs/supported-architectures.md).
The wizard prepares experts for the three presets. Use the manual setup steps
below to configure a model outside the wizard.

## Manual setup

1. Download the GGUF for your model, keeping all shards together. If you
   already prepared experts for that exact GGUF, skip to step 3.

   | Tested model | GGUF downloads |
   |---|---|
   | ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF · IQ3_XXS | [Shard 1](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/main/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf?download=true) and [shard 2](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/main/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf?download=true) |
   | unsloth/Qwen3.6-35B-A3B-GGUF · UD-Q6_K_XL | [Single GGUF](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/main/Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf?download=true) |

2. Prepare and verify the experts. For a Homebrew install, the example below
   assumes the Qwen3.6 GGUF is in Downloads. Adjust `MODEL` for your file
   (use the first shard for a split model) and choose a new or empty `EXPERTS`
   directory. Keep both the GGUF and the prepared files.

   ```sh
   MODEL="$HOME/Downloads/Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf"
   EXPERTS="$HOME/.moeshift/models/qwen-3.6-35b-a3b-q6-xl/experts"
   PREFIX="$(brew --prefix moeshift)"
   TOOL="$PREFIX/share/moeshift/tools/moe/experts.py"
   "$PREFIX/libexec/bin/python" "$TOOL" extract --model "$MODEL" --out-dir "$EXPERTS"
   "$PREFIX/libexec/bin/python" "$TOOL" verify --model "$MODEL" --experts "$EXPERTS"
   ```

3. Open the configuration file printed by the wizard. For the default or XDG location:

   ```sh
   open -e "${XDG_CONFIG_HOME:-$HOME/.config}/moeshift/config.json"
   ```

   Under `models`, find your model ID from the table above. In its `args`,
   replace `model` with the full GGUF path and `moe-experts` with the full path
   to the folder containing `manifest.json`. Use actual paths in JSON:
   `~` and `$HOME` are shell shortcuts and are not expanded there.
   Keep the existing alias and tuning values. You can remove model configurations you do not use.

4. Save the file and run `moeshift`. Use the displayed API URL and the model
   ID in your client. The first inference request loads the model.

## Windows (AMD HIP, untested)

Windows support is being ported and has not run on Windows yet. Follow the
[Windows test runbook](../WINDOWS_TEST.md), which contains a complete example
configuration for 16 GB VRAM and 32 GB RAM with every key explained. Differences from the steps above:

- There is no setup wizard or Homebrew install. Prepare experts with
  `.venv\Scripts\python tools\moe\experts.py extract` and `verify` from a source checkout
  (Python 3.10+, `pip install .\gguf-py`). It refuses to start when the drive lacks space.
- Write paths in JSON as `D:/MoEShift/models/...` or `D:\\MoEShift\\models\\...`. A single
  backslash is invalid JSON.
- Pass the file explicitly with `moeshift.exe --config FILE`.
- `env.LLAMA_GPU_KEEPALIVE` and `env.LLAMA_MOE_DECODE_HANDOFF` are Metal features; set the
  keepalive to `0` and leave the handoff unset.
- Use `env.LLAMA_MOE_RAM_CACHE_MIB` and `env.LLAMA_MOE_IO_THREADS` from the reference below
  for the host RAM tier and the NVMe reader threads; start the RAM tier at `8192` on a 32 GB PC.
- `env.LLAMA_MOE_QUIET: 0` prints the expert diagnostics that `tools/moe/bench.py` reads for
  cache hit rate and NVMe bytes per token.
- `env.LLAMA_MOE_VRAM_EXPERT_MIB` sizes the expert slots in VRAM to a budget instead of
  `LLAMA_MOE_PROTECTED_SLOTS`; `env.LLAMA_MOE_PREWARM` warms the slots and the RAM tier from a
  usage profile (see [warm start](#warm-start-from-a-usage-profile)). Both are off by default.
  `env.LLAMA_MOE_VRAM_LAYER_SPLIT: 1` divides the budget between layers by the profile's use
  counts, and `env.LLAMA_MOE_UPLOAD_PIPELINE: 1` overlaps NVMe reads with GPU uploads (both off
  by default).
- Tiered setting for 16 GB VRAM and 32 GB RAM, after the conservative baseline works:
  `LLAMA_MOE_VRAM_EXPERT_MIB: 9000` (keep dedicated GPU memory under about 14.5 GB),
  `LLAMA_MOE_RAM_CACHE_MIB: 16384` with `cache-ram: 2048` (lower the tier in steps of 4096 if
  Windows runs short of memory) and a `LLAMA_MOE_PREWARM` table. The tier is pageable; only a
  small upload staging area is pinned. Expert files bypass the Windows file cache. See
  [tiered placement](../docs/les/hip-expert-slots.md#tiered-placement-on-a-discrete-gpu) and the
  "Tiered run" stage of the [Windows test runbook](../WINDOWS_TEST.md).

## Warm start from a usage profile

Every generation starts with empty decode windows. A prewarm table lists, per layer, the experts
to load before the first generated token. Routing depends on the model and the prompts, not on
the hardware, so a profile recorded on a Mac serves a Windows PC with the same GGUF and vice versa.

1. Record: set `"LLAMA_MOE_SWEEP": "sweep.txt"` in the model's `env`, run prompts typical for
   your use, then stop the server with Ctrl-C. Each worker start overwrites the file; it gains one
   line per generated token and layer, so remove the key afterwards.
2. Convert: `python tools/moe/hotness.py sweep.txt [more dumps ...] --out prewarm.txt`. It prints,
   per layer, how many experts cover 50%, 80% and 95% of uses. `--top N` keeps the N most used
   experts per layer. Each line's comment carries the use counts
   (`3,17,5  # L0 uses=400 counts=120,80,40`) for `LLAMA_MOE_VRAM_LAYER_SPLIT`; builds without
   that key ignore them, and the prewarm reads only the ids.
3. Use: replace the sweep key with `"LLAMA_MOE_PREWARM": "prewarm.txt"`.

Relative paths resolve against the configuration file. Each time generation starts, the first
ids of every layer are loaded into its decode window (window minus the 3 prefetch slots). On a
discrete GPU the ids that do not fit are also loaded into the RAM tier, once per worker, until the
tier is full except its staging entries, with a starting score from their rank; ids beyond that
are ignored. Decode use then decides what stays in the tier. On the Mac only the
window part applies. `env.LLAMA_MOE_QUIET: 0` logs how many ids went to VRAM and to RAM.

## Flash Next with Q8_0 hyper-connections (optional)

The GSQ-RCO GGUF stores the four per-layer hyper-connection matrices in BF16. They are read for
every generated token (about 1.26 GB). `tools/moe/convert_hc_q8.py` writes a first shard with
those matrices in Q8_0 and without the expert tensors, which MoEShift reads from the prepared
expert files. The second shard is symlinked and the prepared experts are reused.

```sh
python tools/moe/convert_hc_q8.py ~/.moeshift/models/qwen-3.8-flash-next-rco-gsq-iq3-xxs \
  ~/.moeshift/models/qwen-3.8-flash-next-hcq8
```

Point `args.model` at the new first shard and keep `args.moe-experts` unchanged. Measured on an
M6 with 32 GB: generation +4.7% and about 0.5 GB less worker memory. Over 8K tokens of English
documentation perplexity was unchanged (ratio 0.9965 ± 0.0028), the mean KL divergence was 0.011
and the top token matched 96.2% of the time, so outputs differ slightly from the published model.
The new folder depends on the original second shard and expert files. `--strip-only` writes a
small equivalent of the original first shard; the setup wizard cannot verify experts against a
stripped shard.

## Configuration reference

Lookup order: explicit `--config FILE`, then `$XDG_CONFIG_HOME/moeshift/config.json`
(or `~/.config/moeshift/config.json`). The current directory is not searched.
When no configuration exists, an interactive launch opens the setup wizard.
Model file paths, including `--model` and `--moe-experts` on the command line, and the
`env.LLAMA_MOE_PREWARM` and `env.LLAMA_MOE_SWEEP` paths resolve relative to the configuration file.

The server accepts requests only for `localhost`, `127.0.0.1` or `[::1]`.
Browser requests from pages on other origins are rejected with status 403.

Command-line settings apply to every configured model; expert settings such as
`--moe-prefill-bank` apply only to models with `moe-experts`. The JSON configuration is the
single source of runtime tuning: shell variables starting with `LLAMA_`, `GGML_`,
`LES_` and `MB_` are not inherited by inference workers. Parallelism is fixed to
1; external hosts and speculative-decoding options are rejected.

Set `"timeout": 1200` at the JSON root to allow up to 20 minutes of HTTP
read/write inactivity. `--timeout 1200` overrides this value. This is not a total
inference deadline. With `"stream": false` (the default), prompt processing and
generation must finish within the read timeout because the worker waits for the
complete result before responding. With `"stream": true`, the timeout applies
before the first SSE chunk (including prompt processing) and during later pauses
without data. A stream that keeps sending data can run longer than the timeout. Clients may have shorter timeouts
of their own. The separate model-loading deadline remains 600 seconds.

The SSD presets use a 12-slot decode window and prediction depth 3.
Positive protected slots require that combination with prefetch enabled.
The policy scores actual router demand with a 32-step half-life.

| Setting | Default and purpose |
|---|---|
| `host`, `port` | `127.0.0.1`, `8080`; localhost only |
| `timeout` | `600` seconds; HTTP read/write timeout for the public server, proxy and worker. Integer in `1..2147483`. Increase it for slow prompt processing or long non-streaming responses. |
| `args.model`, `args.moe-experts` | First GGUF shard (required); matching expert directory/manifest for SSD profiles |
| `args.alias` | Model ID; must equal its key under `models` |
| `args.ctx-size`, `args.ctx-checkpoints` | `65536` tokens; `1` checkpoint |
| `args.threads` | `10` CPU threads for Qwen and `8` for Inkling |
| `args.prefill-max-tokens` | `3072` tokens per prefill microbatch |
| `args.moe-prefill-bank`, `args.moe-decode-bank` | `512` for Flash Next, `256` for Qwen3.6 and `128` for Inkling. Larger prefill banks use more RAM. All presets retain `0` shared slots during decode. |
| `args.n-gpu-layers`, `args.flash-attn` | `99`, `on`; expert execution requires Metal |
| `args.cache-type-k`, `args.cache-type-v` | `q8_0` KV quantization; the Qwen4Exp indexer stores keys only |
| `args.cache-ram` | `8192` MiB; host memory for saved conversation states that let a returning conversation skip prompt processing. `0` disables it. Lower it to bound worst-case memory use. |
| `args.no-mmap` | `true` for explicit reads of model weights |
| `env.LLAMA_MOE_DECODE_WINDOW` | `12` decode slots per layer |
| `env.LLAMA_MOE_PROTECTED_SLOTS` | `24` additional protected slots for Qwen and `6` for Inkling. Larger values use more RAM and can reduce SSD reads. Set to `0` to disable the protected tier. |
| `env.LLAMA_MOE_LOOKAHEAD_PREFETCH` | `1`; enable predictive expert reads |
| `env.LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH`, `env.LLAMA_MOE_PREFETCH_READ` | Predict `3` experts, read `2` |
| `env.LLAMA_MOE_PREFILL_PIPELINE` | `1`; overlap prefill reads with computation |
| `env.LLAMA_GPU_KEEPALIVE` | `1`; keep the GPU active while the worker exists; `0` disables it |
| `env.LLAMA_MOE_QUIET` | `1` suppress expert diagnostics; `0` enables them. |
| `env.LLAMA_MOE_IO_THREADS` | `4`; parallel expert reads per layer (1–64). Raise it only if the storage serves more concurrent reads. |
| `env.LLAMA_MOE_RAM_CACHE_MIB` | `0`. Discrete GPUs (HIP/CUDA) only; ignored on Metal. Host RAM tier for experts evicted from VRAM: a hit skips the SSD read. It keeps the experts decode needed most often and most recently; prompt processing does not displace them. `0` keeps only the minimum staging area (about 0.1 GB). The tier is pageable memory; only a small upload staging area (about 0.03 GB) is pinned. Leave room for the system; on a 32 GB PC start with `8192`. See [HIP expert slots](../docs/les/hip-expert-slots.md). |
| `env.LLAMA_MOE_VRAM_EXPERT_MIB` | `0` (off). Discrete GPUs (HIP/CUDA) only; ignored on Metal with a log line. Integer `0..1048576` MiB for all expert slots in VRAM (prefill bank + every decode window). Sets the protected slots per layer to the largest count that fits and overrides `LLAMA_MOE_PROTECTED_SLOTS`; requires the same decode window 12 and prefetch depth 3. Clamped to `min(prefill bank, experts, 1024) - 15` slots. Dense weights, KV cache and compute buffers need VRAM too; a warning names this key when less than 1 GiB stays free. See [HIP expert slots](../docs/les/hip-expert-slots.md#vram-budget-for-expert-slots). |
| `env.LLAMA_MOE_VRAM_LAYER_SPLIT` | `0` (off). Discrete GPUs (HIP/CUDA) only; ignored on Metal. `1` divides the `LLAMA_MOE_VRAM_EXPERT_MIB` budget between layers by the use counts in the `LLAMA_MOE_PREWARM` table (requires both keys): a layer whose decode uses concentrate on few experts gets fewer protected slots than one that spreads them, so the same VRAM is expected to give more decode hits. Every layer keeps its 15 recent slots. The load log gives the minimum, median and maximum protected count and the predicted decode hit share against the uniform count. A table without counts (written by an older `hotness.py`) keeps the uniform count. See [HIP expert slots](../docs/les/hip-expert-slots.md#per-layer-split-of-the-budget-by-usage). |
| `env.LLAMA_MOE_UPLOAD_PIPELINE` | `0` (off). Discrete GPUs (HIP/CUDA) only; ignored on Metal. `1` lets each expert reader start its next SSD read while the previous expert is still being copied to the GPU, and wait once per batch instead of after every expert (prompt processing, decode misses and the prewarm; prefetch is unchanged). Slots are still complete before they are used. Pins about one more upload buffer per I/O thread (about 40 instead of 30 MB for Qwen3.6 at 4 threads). See [HIP expert slots](../docs/les/hip-expert-slots.md#pipelined-uploads). |
| `env.LLAMA_MOE_PREWARM` | Unset (off). Path of a prewarm table written by `tools/moe/hotness.py` (one line per layer, most used experts first); must exist. Loads those experts at the start of each generation; on discrete GPUs the overflow also fills the RAM tier once. See [warm start](#warm-start-from-a-usage-profile). |
| `env.LLAMA_MOE_SWEEP` | Unset (off). Path of a routing dump to write (one line per generated token and layer); its directory must exist. For recording a usage profile only. |
| `env.LLAMA_MOE_DECODE_HANDOFF` | Unset (`0`). **Experimental.** `1` synchronizes the per-layer Metal/CPU decode handoff with Metal events instead of draining the GPU queue; `2` also polls for the GPU signal, which shortens GPU idle time per layer but keeps one CPU core busy during generation. Measured on Flash Next (M6): `2` about +2.8% generation, `1` no gain. See [decode handoff](../docs/les/decode-handoff.md). |

Use the argument names as CLI overrides (`--ctx-size`, `--threads`, etc.).
`--no-mmap true/false` overrides its JSON boolean. Cache overrides are
`--moe-decode-window` and `--moe-protected-slots`. Other environment entries are
set in the model configuration. Stop with Ctrl-C. The worker, its readers and the GPU
keepalive terminate with the server, including after a forced server exit.

The installed template is `share/moeshift/moeshift.json`. Guided setup writes only the selected model configuration. Manual setup copies both example model configurations and prints the config location. File paths in the generated model configuration are absolute. Downloaded GGUFs and experts live under `~/.moeshift/models/<model-id>/`; local GGUFs stay in place.

An invalid user configuration can be reconfigured interactively. MoEShift reports the reason and saves the original next to the replacement. For unattended startup, supply an existing configuration or pass `--config FILE`.
