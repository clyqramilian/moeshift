# MoEShift configuration

The wizard uses the following SSD presets. The [standard template](moeshift.json)
contains the Qwen profiles. The [Inkling template](inkling-2-mini.json) and the
[NemoChonk template](nemochonk-nano-95b.json) are also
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
requires `qwen4exp`, `qwen35moe`, `inkling2_loop` or `nemochonk` and a matching manifest. Invalid experts cause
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

## Flash Next with Q8_0 hyper-connections (optional)

The GSQ-RCO GGUF stores the four per-layer hyper-connection matrices in BF16. They are read for
every generated token (about 1.26 GB). `tools/moe/convert_hc_q8.py` writes a first shard with
those matrices in Q8_0 and without the expert tensors, which MoEShift reads from the prepared
expert files. The second shard is symlinked and the prepared experts are reused. Run it from a
source checkout, or from `$PREFIX/share/moeshift/tools/moe/` in an installation of this fork.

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

## NemoChonk Nano 95B-A7B

NemoChonk support is experimental, and decode is slow (about 11 to 14 tokens/s on an M6 with 32 GiB). It is configured manually; the wizard does not prepare it. Download the
GSQ-RCO IQ3_XXS GGUF (about 40 GB), then extract and verify the experts
(about 33 GB) as in the [manual setup](#manual-setup), using the model
ID `nemochonk-nano-95b-a7b`. Copy the [NemoChonk template](nemochonk-nano-95b.json)
into your configuration and replace `model` and `moe-experts` with full paths.

The template uses 512 prefill slots, a 12-slot decode window, a 32,768-token
context and a 1,024-token prefill microbatch, which also bounds the indexer
scores computed per layer during prefill. Only the sparse-indexer top-k
attention is used above 2,048 tokens. `LLAMA_MOE_PROTECTED_SLOTS` stays at `0`
and lookahead prefetch is not enabled: NemoChonk supplies no expert prediction.
Larger decode windows raised cache hits but not decode speed in single runs. In single runs on an M6 with
32 GiB, `prefill-max-tokens` 2048 and 3072 raised prefill by about 20% to 30% over 1024 and left decode unchanged;
their memory use was not measured.
KV cache quantization is not covered by checks, so the template keeps the default.

The GGUF has no chat template. MoEShift uses its bundled NemoChonk template for
`/v1/chat/completions`. The MTP draft head and vision are not supported.

## Configuration reference

Lookup order: explicit `--config FILE`, then `$XDG_CONFIG_HOME/moeshift/config.json`
(or `~/.config/moeshift/config.json`). The current directory is not searched.
When no configuration exists, an interactive launch opens the setup wizard.
Model file paths, including `--model` and `--moe-experts` on the command line,
resolve relative to the configuration file.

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

The table lists the values in the shipped templates. Keep those keys in your
configuration: an omitted key uses the runtime fallback, which can need more
memory. The fallbacks are 512 prefill slots for every model, 24 protected slots
(only active with a 12-slot window and prediction depth 3), lookahead off, 32
context checkpoints, the model's full training context, `f16` KV types and
`no-mmap` off. The decode window falls back to 12.

| Setting | Template value and purpose |
|---|---|
| `host`, `port` | `127.0.0.1`, `8080`; localhost only |
| `timeout` | `600` seconds; HTTP read/write timeout for the public server, proxy and worker. Integer in `1..2147483`. Increase it for slow prompt processing or long non-streaming responses. |
| `check-updates` | `true`; daily check for a newer MoEShift release. `false` disables it, as in the NemoChonk template. |
| `binary` | Optional path to the worker executable; the running `moeshift` by default |
| `args.model`, `args.moe-experts` | First GGUF shard (required); matching expert directory/manifest for SSD profiles |
| `args.alias` | Model ID; must equal its key under `models` |
| `args.ctx-size`, `args.ctx-checkpoints` | `65536` tokens; `1` checkpoint |
| `args.threads` | `10` CPU threads for Qwen and `8` for Inkling |
| `args.prefill-max-tokens` | `3072` tokens per prefill microbatch |
| `args.moe-prefill-bank`, `args.moe-decode-bank` | `512` for Flash Next and NemoChonk, `256` for Qwen3.6 and `128` for Inkling. Larger prefill banks use more RAM. A bank smaller than the model's expert count can stop the worker on long prompts unless `prefill-max-tokens` is low enough; the worker warns when it loads. Keep the decode bank at `0`: larger values hold memory without reducing SSD reads. |
| `args.n-gpu-layers`, `args.flash-attn` | `99`, `on`; expert execution requires Metal |
| `args.cache-type-k`, `args.cache-type-v` | `q8_0` KV quantization; the Qwen4Exp indexer stores keys only |
| `args.cache-ram` | `8192` MiB; host memory for saved conversation states that let a returning conversation skip prompt processing. `0` disables it. Lower it to bound worst-case memory use. |
| `args.no-mmap` | `true` for explicit reads of model weights |
| `env.LLAMA_MOE_DECODE_WINDOW` | `12` decode slots per layer, in `1..1024` |
| `env.LLAMA_MOE_PROTECTED_SLOTS` | `24` additional protected slots for Qwen and `6` for Inkling. Larger values use more RAM and can reduce SSD reads. Set to `0` to disable the protected tier. |
| `env.LLAMA_MOE_LOOKAHEAD_PREFETCH` | `1`; enable predictive expert reads |
| `env.LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH`, `env.LLAMA_MOE_PREFETCH_READ` | Predict `3` experts, read `2` |
| `env.LLAMA_MOE_PREFILL_PIPELINE` | `1`; overlap prefill reads with computation |
| `env.LLAMA_GPU_KEEPALIVE` | `1`; keep the GPU active while the worker exists; `0` disables it |
| `env.LLAMA_MOE_QUIET` | `1` suppress expert diagnostics; `0` enables them. |
| `env.LLAMA_MOE_DECODE_HANDOFF` | Unset (`0`). **Experimental.** `1` synchronizes the per-layer Metal/CPU decode handoff with Metal events instead of draining the GPU queue; `2` also polls for the GPU signal, which shortens GPU idle time per layer but keeps one CPU core busy during generation. Measured on Flash Next (M6): `2` about +2.8% generation, `1` no gain. See [decode handoff](../docs/les/decode-handoff.md). |

Use the argument names as CLI overrides (`--ctx-size`, `--threads`, etc.).
`--no-mmap true/false` overrides its JSON boolean. Cache overrides are
`--moe-decode-window` and `--moe-protected-slots`. Other environment entries are
set in the model configuration. Stop with Ctrl-C. The worker, its readers and the GPU
keepalive terminate with the server, including after a forced server exit.

The installed template is `share/moeshift/moeshift.json`. Guided setup writes only the selected model configuration. Manual setup copies both example model configurations and prints the config location. File paths in the generated model configuration are absolute. Downloaded GGUFs and experts live under `~/.moeshift/models/<model-id>/`; local GGUFs stay in place.

An invalid user configuration can be reconfigured interactively. MoEShift reports the reason and saves the original next to the replacement. For unattended startup, supply an existing configuration or pass `--config FILE`.
