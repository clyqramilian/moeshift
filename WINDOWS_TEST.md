# Windows test runbook (AMD Radeon RX 9070 XT, HIP)

Evening runbook for the first MoEShift runs on Windows. Target machine: Windows 11,
RX 9070 XT (16 GB VRAM, `gfx1201`), 32 GB DDR5, PCIe Gen4 NVMe, AMD HIP SDK 7.2.
Use: one request at a time from OpenCode against `http://127.0.0.1:8080/v1`.

**Nothing on this page has run on Windows or on an AMD GPU yet.** Each step says what to
expect. When a step fails, save the log and the command, then stop at that stage.

## Quick path: one command

[`scripts\windows\moeshift-eval.ps1`](scripts/windows/moeshift-eval.ps1) runs sections 1, 2, 5,
6, 7 and 7b with the commands and configurations of this page, then writes a summary and one zip
to send back (section 8). It needs only Windows PowerShell 5.1. Download the models (section 3)
and prepare the experts (the "Prepare experts" steps of sections 6 and 7) first. Then, from the
repository root:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\windows\moeshift-eval.ps1 -Root D:\MoEShift
```

- Stages, in order: `prereq` (Windows, HIP SDK, `clang++.exe`, VS 2022 x64 tools, CMake, Ninja,
  Python, Git, disk, RAM, GPU and driver; stops with the fix on a hard failure), `build`,
  `pytests`, `smoke`, `qwen-baseline`, `qwen-tiered`, `flash-baseline`, `flash-tiered`,
  `collect`. A failed stage records the last 50 log lines and the script continues; the tiered
  stages need a passing baseline.
- Everything goes to `D:\MoEShift\eval`: `configs\`, `logs\`, `results\`, `profiles\`,
  `summary.md` (status, decode and prompt tok/s, TTFT at 4k/16k/32k, hit rates, NVMe reads, peak
  RAM/VRAM per stage) and `moeshift-eval-<commit>-<time>.zip`. Send the zip.
- `-DryRun` prints every command and writes the configs without running anything.
  `-Stages smoke,qwen-baseline,collect` runs a subset, `-SkipBuild` uses the existing build,
  `-Threads N` sets the physical core count, `-QwenSweepFile`/`-FlashSweepFile` take a sweep dump
  or prewarm table (for example from the Mac) instead of recording one, and
  `-TieredVramExpertMiB`/`-TieredRamCacheMiB` change the 7b values. See
  `Get-Help .\scripts\windows\moeshift-eval.ps1 -Detailed`.
- The script starts the server as in section 4 (cmd redirection), waits for `/health`, sends the
  test request and stops the server with CTRL_BREAK. It warns when dedicated GPU memory goes above
  14.5 GiB. In 7b it records the usage profile with the `bench.py correctness` prompts. Flash Next
  correctness and the tiered run use the largest `ctx-size` that worked.
- It skips the optional runs (`-p0` in section 6; `ctx-size` 65536 in section 7 unless added
  with `-FlashCtxSizes`; section 7c), OpenCode and the Mac comparison. The script has not run on
  Windows yet.

The manual steps below remain the reference.

Markers used below:

- **[S2]**: depends on the Windows build and router port (S2). The build commands come from S2.
  S2 reports the JSON-config router (`--config`) now runs on Windows (untested on real Windows).
  The worker fallback in section 4 stays available for debugging.
- **[runtime]**: depends on Windows SSD expert streaming in `src/` (pinned staging buffers,
  unbuffered `ReadFile`, HIP execution of resident and missing experts), being done by the
  other sessions. Until it lands, expect the SSD runs (steps 5–7) to fail at load or first token.

## 0. Before you start

| Item | Notes |
|---|---|
| Windows 11 x64 | |
| AMD Software (Adrenalin) driver | The version listed for HIP SDK 7.2 in AMD's support table. The measurement script records it. |
| AMD HIP SDK for Windows 7.2 | First release that lists `gfx1201`; sets `HIP_PATH`. 7.1.1 had intermittent HIP memory API failures on 9070 cards. |
| Visual Studio 2022 Build Tools | "Desktop development with C++" workload (MSVC and the Windows SDK). |
| CMake 3.23 or newer, Ninja, Git | Ninja: `winget install Ninja-build.Ninja`. |
| Python 3.10 or newer | From python.org, with the `py` launcher. |
| Free NVMe space | Qwen3.6-35B-A3B: **61 GB**. Flash Next: **120 GB**. Both include the GGUF and the prepared experts. |

Put models and experts on the NVMe drive. This page uses `D:\MoEShift`; change it to your drive.
Long paths (over 260 characters) work in `experts.py` without changing any Windows setting.

Optional: Microsoft Defender scans files as they are read. If expert reads look slow, try
adding a Defender exclusion for `D:\MoEShift\models`, and note in the results that you did.

## 1. Build [S2]

Commands from S2 ([docs/windows-build.md](docs/windows-build.md) has the details and a manual
configure if the preset fails). Untested on real Windows. In a **Developer PowerShell for VS 2022
(x64)**, from the repository root:

```powershell
git clone https://github.com/clyqramilian/moeshift-windows D:\MoEShift\src
cd D:\MoEShift\src
$env:Path = "$env:HIP_PATH\bin;$env:Path"
Test-Path "$env:HIP_PATH\bin\clang++.exe"        # must print True
cmake --preset x64-windows-hip-release            # Ninja, Release, GGML_HIP=ON, GPU_TARGETS=gfx1201, HIP clang
cmake --build build-x64-windows-hip-release --target moeshift
.\build-x64-windows-hip-release\bin\moeshift.exe --version
```

Expected: the configure output includes `HIP and hipBLAS found`, and `moeshift --version` prints
the version from `moeshift-version.txt` with `-dev`. The binary is
`build-x64-windows-hip-release\bin\moeshift.exe`. There is no `llama-server` target. Keep
`%HIP_PATH%\bin` on `PATH` in every window that runs the server.

## 2. Python environment and offline checks

```powershell
cd D:\MoEShift\src
py -3 -m venv .venv
.venv\Scripts\python -m pip install .\gguf-py
.venv\Scripts\python tests\test-moeshift-experts.py
.venv\Scripts\python tests\test-moeshift-bench.py
```

Expected: both end with `OK` (12 and 6 tests). These need no model or GPU. They exercise expert
extraction with real Windows paths (drive letters, spaces, over 260 characters) and the
measurement script against a fake server. `tests\test-moeshift-onboarding.py` is Mac/Linux only
(it uses a pseudo-terminal) and is not expected to run on Windows.

## 3. Choose model files and download

| Model | Files (pinned revision, as in the Mac setup wizard) | Exact size in bytes |
|---|---|---:|
| Small smoke test (any ordinary GGUF), suggested: Qwen3-0.6B Q8_0 | <https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf> (link not verified from the build container) | — |
| Qwen3.6-35B-A3B UD-Q6_K_XL (`qwen35moe`) | [Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/a483e9e6cbd595906af30beda3187c2663a1118c/Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf?download=true) | 31,843,777,504 |
| Qwen 3.8 Flash Next GSQ-RCO IQ3_XXS (`qwen4exp`) | [shard 1](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/ed59f92082b1e93c0e96d60a8b11aab089b52f09/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf?download=true) | 47,039,860,096 |
| | [shard 2](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/ed59f92082b1e93c0e96d60a8b11aab089b52f09/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf?download=true) | 28,800,138,432 |

Suggested layout:

```text
D:\MoEShift\models\smoke\Qwen3-0.6B-Q8_0.gguf
D:\MoEShift\models\qwen-3.6-35b-a3b-q6-xl\Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf
D:\MoEShift\models\qwen-3.8-flash-next-rco-gsq-iq3-xxs\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-0000{1,2}-of-00002.gguf
```

Keep both Flash Next shards in the same folder with their original names. Check sizes after
downloading:

```powershell
Get-ChildItem D:\MoEShift\models -Recurse -Filter *.gguf | Select-Object FullName, Length
```

## 4. How to run the server and the measurements

The router and its JSON configuration are the main path **[S2]**. The fallback at the end of
this section runs the worker directly. Use it if the router fails.

JSON paths: write `D:/MoEShift/...` (forward slashes) or `D:\\MoEShift\\...` (doubled
backslashes). A single backslash is invalid JSON. Relative paths resolve from the folder of the
configuration file. Without `--config`, the Windows router reads
`%XDG_CONFIG_HOME%\moeshift\config.json`, then `%HOME%\.config\moeshift\config.json`, then
`%APPDATA%\moeshift\config.json` (S2); this page always passes `--config`.
Save configs under `D:\MoEShift\configs\`, not in the repository (they
contain machine-specific paths).

Start the server in its own **cmd-redirected** window so the log is plain UTF-8 and Ctrl-C works.
PowerShell 5.1's own `2>` rewrites native stderr and is not used here.

```powershell
mkdir D:\MoEShift\logs -Force
cmd /c ".\build-x64-windows-hip-release\bin\moeshift.exe --config D:\MoEShift\configs\CONFIG.json 2> D:\MoEShift\logs\RUN.log"
```

In a second window you can follow the log with `Get-Content D:\MoEShift\logs\RUN.log -Wait -Tail 20`.
Expected in the log: `moeshift: Ready. Listening on http://127.0.0.1:8080/v1 with <model-id>`
(in an interactive console: `MoEShift is ready!`). The first request starts the worker (`loading
<model-id> (pid N)`, then the ROCm device lines) and loads the model, so it is slow. Requests must
use the alias as `"model"`. Ctrl-C stops the router and the worker.

Test once: end the router in Task Manager (or `Stop-Process -Name moeshift` on the router PID
only) while the worker runs. The worker should disappear too (S2 uses a job object). Report it
if a `moeshift.exe` worker stays behind.

A quick request from a third window (`curl.exe` ships with Windows):

```powershell
curl.exe -s http://127.0.0.1:8080/v1/models
curl.exe -s http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" `
  -d '{\"model\":\"MODEL-ID\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hello in Swedish.\"}],\"max_tokens\":32,\"temperature\":0}'
```

### Measurement script

`tools\moe\bench.py` uses only the Python standard library. It talks to the running server and
never starts or stops it. It writes one JSON and one Markdown file per run into `results\`, which
Git ignores.

```powershell
# Speed: about 4k, 16k and 32k prompt tokens, 256 output tokens, 1 warmup and 3 runs per size.
.venv\Scripts\python tools\moe\bench.py perf --config D:\MoEShift\configs\CONFIG.json `
  --server-log D:\MoEShift\logs\RUN.log --backend hip --label win-RUN

# Correctness: fixed prompts at temperature 0, saved for diffing against the Mac.
.venv\Scripts\python tools\moe\bench.py correctness --backend hip --label win-RUN
```

What `perf` records for each prompt size:

| Field | Source |
|---|---|
| Prompt tok/s, decode tok/s, prompt tokens | The server's own `timings` in the final streamed chunk |
| Time to first token | Client clock, from sending the request to the first streamed token |
| Peak RAM | Sum over `moeshift` processes (router and worker): `Get-Process` working set, sampled every 2 s, plus Windows' lifetime `PeakWorkingSet64` |
| Peak VRAM | `Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory.DedicatedUsage` for those PIDs (the same data as `\GPU Process Memory(*)\Dedicated Usage`, but with names that are not localized), with whole-adapter usage as a fallback |
| Expert cache hit rate (VRAM and RAM tier), NVMe bytes per token | Parsed from the server log when the config sets `"LLAMA_MOE_QUIET": 0` (see below) |
| Backend, driver, commit, config | `--backend`, backend lines from the log (`ggml_cuda_init`, `gfx1201`, `offloaded N/N layers`), `Win32_VideoController.DriverVersion`, the Adrenalin version from the registry, `HIP_PATH`, `git rev-parse HEAD`, and the config with its SHA-256 |

Expected console output per run: `prompt N tok at X tok/s, TTFT Y s, decode Z tok/s`. Then
`wrote results\<time>-win-RUN-perf.json` and `.md`. If the server reuses a cached prompt the
script stops with an error instead of reporting invalid numbers. Prompts are synthetic and
deterministic. The script records the actual token count the server reports (the Qwen3.5/3.6
vocabulary gives about 3.9k, 16.0k and 33.0k content tokens).

How the expert statistics are computed (there is no counter endpoint):

- The public router forwards only `/health`, `/v1/models` and the two completion endpoints.
  There is no `/metrics` or `/props`, so `bench.py` reads the server log.
- With `LLAMA_MOE_QUIET=0`, every 8th decode step prints a cumulative
  `[moeshift] total[decode]: ... decode_steps= decode_unique= decode_miss= bytes_all= MiB
  ram_hits= ram_misses=` line. The differences between the first and last such line of a request
  give the exact VRAM hit rate (`1 - misses/unique`), the RAM-tier hit rate and NVMe bytes per
  decode token (including prefetch reads). The JSON records `"method": "total-counters"`.
- Older builds without those counters fall back to sampled per-step lines
  (`"method": "sampled-steps"`); treat those numbers as indicators only.
- Diagnostics add a little logging work; the Mac README numbers were measured with `1`. For
  final speed numbers, repeat `perf` once with `"LLAMA_MOE_QUIET": 1` and without `--server-log`.

### Fallback: run the worker directly (use if the router fails) [S2]

The worker is the same executable with `--worker`. It accepts only the option names of the JSON
`args` plus `--host`, `--port` and `--timeout`. S2's list for Windows is `--host --port --timeout
--model --ctx-size --ctx-checkpoints --n-gpu-layers --flash-attn --cache-type-k --cache-type-v
--cache-ram --threads --no-mmap --alias`. The base code also accepts `--moe-experts`,
`--prefill-max-tokens`, `--moe-prefill-bank` and `--moe-decode-bank`, which the SSD command below
needs (S2 confirmed they work in worker mode; on HIP they also need `--n-gpu-layers 99`). `--no-mmap` takes no value here. The JSON `env`
settings become ordinary environment variables, using the same names (none are new):

```powershell
$env:LLAMA_MOE_QUIET = "0"
$env:LLAMA_MOE_DECODE_WINDOW = "12"
$env:LLAMA_MOE_LOOKAHEAD_PREFETCH = "1"
$env:LLAMA_MOE_PREFETCH_READ = "2"
$env:LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH = "3"
$env:LLAMA_MOE_PREFILL_PIPELINE = "1"
$env:LLAMA_MOE_PROTECTED_SLOTS = "24"
$env:LLAMA_MOE_RAM_CACHE_MIB = "8192"
$env:LLAMA_MOE_IO_THREADS = "4"
$env:LLAMA_GPU_KEEPALIVE = "0"
cmd /c ".\build-x64-windows-hip-release\bin\moeshift.exe --worker --host 127.0.0.1 --port 8080 --alias qwen-3.6-35b-a3b-q6-xl --model D:/MoEShift/models/qwen-3.6-35b-a3b-q6-xl/Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf --moe-experts D:/MoEShift/models/qwen-3.6-35b-a3b-q6-xl/experts --ctx-size 40960 --ctx-checkpoints 1 --prefill-max-tokens 3072 --moe-prefill-bank 256 --moe-decode-bank 0 --n-gpu-layers 99 --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --cache-ram 2048 --threads 8 --no-mmap 2> D:\MoEShift\logs\RUN.log"
```

The worker loads the model at startup, not on the first request. Expected:
`found 1 ROCm devices ... gfx1201` and `moeshift: OpenAI-compatible API listening on
http://127.0.0.1:8080/v1`. Check with `Invoke-RestMethod http://127.0.0.1:8080/health`. The router's validation is
skipped, so check option values carefully. Pass `--config` to `bench.py` anyway (it only records
the file), or leave it out and describe the settings with `--note`.

## 5. Stage (a): small ordinary GGUF smoke test

Goal: the build runs, HIP sees the GPU and layers are offloaded. No expert streaming.

`D:\MoEShift\configs\smoke.json`:

```json
{
  "host": "127.0.0.1",
  "port": 8080,
  "models": {
    "smoke": {
      "args": {
        "model": "D:/MoEShift/models/smoke/Qwen3-0.6B-Q8_0.gguf",
        "alias": "smoke",
        "ctx-size": 8192,
        "n-gpu-layers": 99
      }
    }
  }
}
```

Run (see section 4): start with `CONFIG=smoke`, `RUN=smoke`, send the curl request with
`MODEL-ID=smoke`, then `bench.py correctness --backend hip --label win-smoke`.

Expected in `smoke.log`: `ggml_cuda_init: found 1 ROCm devices (Total VRAM: ... MiB):`, a
`Device 0:` line with `AMD Radeon RX 9070 XT` and `gfx1201`, and `offloaded N/N layers to GPU`. Task Manager › Performance › GPU shows dedicated
memory rising when the model loads. A sensible greeting comes back.

Expert streaming needs the GPU backend: a CPU-only build, or HIP without `n-gpu-layers: 99`,
prints `expert streaming requires a GPU backend (Metal or HIP)`.

If no ROCm device is found: check the HIP SDK and driver versions, and that the build enabled HIP.
Compare with `n-gpu-layers: 0` (CPU only) to separate GPU problems from build problems.

## 6. Stage (b): Qwen3.6-35B-A3B with SSD streaming [S2] [runtime]

### Prepare experts (no GPU needed, can run before the build is finished)

```powershell
$MODEL = "D:\MoEShift\models\qwen-3.6-35b-a3b-q6-xl\Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf"
$EXPERTS = "D:\MoEShift\models\qwen-3.6-35b-a3b-q6-xl\experts"
.venv\Scripts\python tools\moe\experts.py extract --model $MODEL --out-dir $EXPERTS
.venv\Scripts\python tools\moe\experts.py verify --model $MODEL --experts $EXPERTS
```

Expected: `moeshift: wrote <N> tensors in <L> layers (29154607104 bytes)` and the manifest path,
then `moeshift: verified <N> tensors (metadata and bytes)`. The byte total is the one the Mac
wizard expects for this file. Extraction writes about 29 GB. The
byte verification reads about 58 GB, so allow several minutes for each step. `--metadata-only`
skips the byte comparison. If the drive lacks space, extraction stops before writing and prints
how much is needed. Keep the GGUF: the server still reads the non-expert weights from it.

### Configuration

`D:\MoEShift\configs\qwen36.json`, starting from the `qwen-3.6-35b-a3b-q6-xl` profile in
[configs/moeshift.json](configs/moeshift.json), with conservative memory settings for 16 GB VRAM
and 32 GB RAM:

```json
{
  "host": "127.0.0.1",
  "port": 8080,
  "timeout": 1800,
  "models": {
    "qwen-3.6-35b-a3b-q6-xl": {
      "args": {
        "model": "D:/MoEShift/models/qwen-3.6-35b-a3b-q6-xl/Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf",
        "moe-experts": "D:/MoEShift/models/qwen-3.6-35b-a3b-q6-xl/experts",
        "ctx-size": 40960,
        "ctx-checkpoints": 1,
        "prefill-max-tokens": 3072,
        "moe-prefill-bank": 256,
        "moe-decode-bank": 0,
        "n-gpu-layers": 99,
        "flash-attn": "on",
        "cache-type-k": "q8_0",
        "cache-type-v": "q8_0",
        "cache-ram": 2048,
        "threads": 8,
        "no-mmap": true,
        "alias": "qwen-3.6-35b-a3b-q6-xl"
      },
      "env": {
        "LLAMA_MOE_QUIET": 0,
        "LLAMA_GPU_KEEPALIVE": 0,
        "LLAMA_MOE_DECODE_WINDOW": 12,
        "LLAMA_MOE_LOOKAHEAD_PREFETCH": 1,
        "LLAMA_MOE_PREFETCH_READ": 2,
        "LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH": 3,
        "LLAMA_MOE_PREFILL_PIPELINE": 1,
        "LLAMA_MOE_PROTECTED_SLOTS": 24,
        "LLAMA_MOE_RAM_CACHE_MIB": 8192,
        "LLAMA_MOE_IO_THREADS": 4
      }
    }
  }
}
```

Every key, and what was changed from the Mac preset:

| Key | Value | Meaning |
|---|---|---|
| `host`, `port` | `127.0.0.1`, `8080` | Localhost only. OpenCode uses `http://127.0.0.1:8080/v1`. |
| `timeout` | `1800` (Mac default `600`) | HTTP inactivity timeout in seconds. Raised because a 32k prompt on an unmeasured backend may take minutes before the first token. |
| `model` | first GGUF shard | Still needed for the non-expert weights and metadata. |
| `moe-experts` | folder with `manifest.json` | Enables SSD expert streaming. The architecture must be `qwen35moe`, `qwen4exp` or `inkling2_loop`. |
| `ctx-size` | `40960` (preset `65536`) | Fits the 33k-token benchmark prompt plus 256 output tokens with room to spare, and keeps the KV cache smaller. Raise it after the first run works. |
| `ctx-checkpoints` | `1` | Saved recurrent-state checkpoints per conversation. |
| `prefill-max-tokens` | `3072` | Tokens per prefill microbatch. Lower it (for example `2048`) if prefill runs out of memory. |
| `moe-prefill-bank` | `256` | Expert slots shared during prefill. More slots means more memory and fewer reloads. |
| `moe-decode-bank` | `0` | Shared decode slots. All presets keep `0` and use the per-layer decode window instead. |
| `n-gpu-layers` | `99` | Offload all layers to the GPU. On HIP this decides what lives in VRAM; set `0` to compare with CPU. |
| `flash-attn` | `on` | Flash attention. Try `off` if the HIP build rejects it. |
| `cache-type-k`, `cache-type-v` | `q8_0` | Quantized KV cache. |
| `cache-ram` | `2048` (default `8192`) | MiB of host RAM for saved conversation states that let a returning conversation skip prompt processing. Lowered to leave RAM for the expert tiers. `0` disables it. |
| `threads` | `8` (preset `10`) | CPU threads. Set it to your physical core count. |
| `no-mmap` | `true` | Read model weights explicitly instead of memory-mapping the file. |
| `alias` | model ID | Must equal the key under `models`. |
| `LLAMA_MOE_QUIET` | `0` (preset `1`) | `0` prints the `[moeshift]` expert diagnostics that `bench.py` parses for hit rate and NVMe reads. |
| `LLAMA_GPU_KEEPALIVE` | `0` (preset `1`) | The keepalive is implemented for Metal only; set to `0` so it is clearly off. |
| `LLAMA_MOE_DECODE_WINDOW` | `12` | Decode slots per layer, kept across tokens. |
| `LLAMA_MOE_LOOKAHEAD_PREFETCH` | `1` | Predict and read the next layer's experts ahead of time. |
| `LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH`, `LLAMA_MOE_PREFETCH_READ` | `3`, `2` | Predict 3 experts, read 2. |
| `LLAMA_MOE_PREFILL_PIPELINE` | `1` | Overlap prefill reads with computation. |
| `LLAMA_MOE_PROTECTED_SLOTS` | `24` | Extra protected cache slots per layer (requires window `12`, prefetch `1`, depth `3`, as above). On HIP these slots and the decode window live in VRAM [S4]. Keep VRAM under about 14 GB in Task Manager; if it goes higher, lower this (`0` disables the tier). |
| `LLAMA_MOE_RAM_CACHE_MIB` | `8192` | **New, Windows/HIP [S4].** MiB of host RAM used as the middle tier between NVMe and VRAM. `0` is the minimum. Lower it if system RAM gets tight. |
| `LLAMA_MOE_IO_THREADS` | `4` | **New, Windows/HIP [S4].** Threads reading experts from the NVMe. |

`LLAMA_MOE_DECODE_HANDOFF` (an experimental Metal/CPU handoff) is left unset: it is Metal-specific.

The two new keys and the VRAM placement are described in
[HIP expert slots](docs/les/hip-expert-slots.md). The router validates them
(`LLAMA_MOE_IO_THREADS` 1–64, `LLAMA_MOE_RAM_CACHE_MIB` 0–1048576).

**Wrong or garbled output?** Rerun with `"LLAMA_MOE_RAM_CACHE_MIB": 0` and
`"LLAMA_MOE_LOOKAHEAD_PREFETCH": 0`. If the output is then correct, the RAM tier or prefetch path
is the suspect; include both logs.

### Run

1. Start the server with `CONFIG=qwen36`, `RUN=qwen36` (section 4).
2. Send the curl request with `MODEL-ID=qwen-3.6-35b-a3b-q6-xl`. The first request loads the model.
   Expected: the backend lines from stage (a), then `[moeshift]` lines, then a short answer.
   Check that `qwen36.log` contains the worker's `[moeshift] decode #...` lines. The router passes
   the worker's output through (S2). If they are missing, `bench.py` cannot report hit rate or
   NVMe reads; report it.
3. `bench.py perf --config D:\MoEShift\configs\qwen36.json --server-log D:\MoEShift\logs\qwen36.log --backend hip --label win-qwen36`
   (about 20–40 minutes depending on prefill speed; nothing is known yet).
4. `bench.py correctness --backend hip --label win-qwen36`.
5. Optional: set `LLAMA_MOE_PROTECTED_SLOTS` to `0`, restart, repeat 3 with `--label win-qwen36-p0`
   to see what the protected tier contributes.
6. Point OpenCode at `http://127.0.0.1:8080/v1` with model `qwen-3.6-35b-a3b-q6-xl` and try a real task.

Watch Task Manager while it runs. If VRAM goes above about 14 GB, lower
`LLAMA_MOE_PROTECTED_SLOTS`, then `moe-prefill-bank`. If system RAM is near full, lower
`LLAMA_MOE_RAM_CACHE_MIB`, then `cache-ram`. Change one value at a time.

### Compare correctness with the Mac

On the Mac, with the same model, run against the normal MoEShift server:

```sh
python3 tools/moe/bench.py correctness --backend metal --label mac-qwen36
```

Copy both `*-correctness.json` files into `results\` on one machine, then:

```powershell
.venv\Scripts\python tools\moe\bench.py compare results\<mac>-correctness.json results\<win>-correctness.json -v
```

Expected: every output is either `identical` or `DIFFERENT` with the character position of the
first difference. Metal and HIP round floating point differently, so greedy output can diverge
after some tokens; identical output is not required. Warning signs are empty answers, garbage,
endless repetition, or a difference in the first few characters of most prompts. The exit code is
`1` when anything differs.

## 7. Stage (c): Flash Next IQ3_XXS, small context first [S2] [runtime]

Prepare experts as in stage (b), with the first shard as the model:

```powershell
$MODEL = "D:\MoEShift\models\qwen-3.8-flash-next-rco-gsq-iq3-xxs\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
$EXPERTS = "D:\MoEShift\models\qwen-3.8-flash-next-rco-gsq-iq3-xxs\experts"
.venv\Scripts\python tools\moe\experts.py extract --model $MODEL --out-dir $EXPERTS
.venv\Scripts\python tools\moe\experts.py verify --model $MODEL --experts $EXPERTS
```

Expected: `wrote ... tensors in ... layers (42912972800 bytes)`, then `verified ...`. This needs
about 43 GB more on the NVMe.

`D:\MoEShift\configs\flash.json`: copy `qwen36.json`, rename the key and `alias` to
`qwen-3.8-flash-next-rco-gsq-iq3-xxs`, set `model` and `moe-experts` to the paths above, and
change:

| Key | Value | Why |
|---|---|---|
| `ctx-size` | `8192` | Start small. The memory use of this model on HIP is unknown. |
| `moe-prefill-bank` | `512` | The Flash Next preset value. If memory is short, try `256`. |

Run in this order. Raise `ctx-size` only after the previous step worked, and watch peak RAM/VRAM:

1. `ctx-size` `8192`: curl request, then `bench.py perf ... --sizes 4096 --label win-flash-8k`.
2. `ctx-size` `20480`: `bench.py perf ... --sizes 4096,16384 --label win-flash-20k`.
3. `ctx-size` `40960`: `bench.py perf ... --label win-flash-40k` (all three sizes).
4. Optional: `65536` (the Mac preset) with `--sizes 32768`.
5. `bench.py correctness --backend hip --label win-flash`, and compare with a Mac dump.

The optional Q8_0 hyper-connection variant (`tools\moe\convert_hc_q8.py`, see
[configs/README.md](configs/README.md)) works on Windows without symlink rights: it falls back to
a hard link for shard 2, which needs the output folder on the same drive. Untested on Windows.

## 7b. Tiered run (follow-up, after the baseline stages) [runtime]

Run this only after stages (b) and (c) above worked and their `results\` files exist. Those
conservative runs are the baseline; keep them unchanged. This stage gives the experts most of the
VRAM and half the RAM: VRAM holds the most used experts, a 16 GiB pageable RAM tier holds the
next ones, and the SSD serves the rest
([tiered placement](docs/les/hip-expert-slots.md#tiered-placement-on-a-discrete-gpu)).

### 1. Record a usage profile

Copy `qwen36.json` to `qwen36-sweep.json` and add one key to its `env`:

```json
"LLAMA_MOE_SWEEP": "D:/MoEShift/profiles/qwen36-sweep.txt"
```

Create `D:\MoEShift\profiles` first; the router refuses a sweep path in a missing folder. Start
the server with this config and use it the way you will use it later (OpenCode on a real task,
several requests), or run `bench.py correctness --backend hip --label win-qwen36-sweep`. Avoid
recording with `bench.py perf`: its prompts are synthetic and would tune the profile to the
benchmark. Stop the server with Ctrl-C. The file grows by one line per generated token and layer.
A profile recorded on the Mac with the same GGUF works too (routing does not depend on hardware).

```powershell
.venv\Scripts\python tools\moe\hotness.py D:\MoEShift\profiles\qwen36-sweep.txt `
  --out D:\MoEShift\profiles\qwen36-prewarm.txt
```

Expected: a table with, per layer, how many experts cover 50%, 80% and 95% of uses, then
`hotness: wrote ...`. Send the printed table back with the results.

### 2. Configuration

`D:\MoEShift\configs\qwen36-tiered.json`: copy `qwen36.json` (not the sweep copy) and change
only these keys:

| Key | Value | Why |
|---|---|---|
| `LLAMA_MOE_VRAM_EXPERT_MIB` | `9000` | Sizes the VRAM expert slots to a budget; overrides `LLAMA_MOE_PROTECTED_SLOTS` (keep that key, it still needs window 12 and depth 3). Expected in the log: `apply_vram_budget: LLAMA_MOE_VRAM_EXPERT_MIB=9000: 61 protected slots per window`. |
| `LLAMA_MOE_RAM_CACHE_MIB` | `16384` | RAM tier, pageable. Expected: `device slots on ...: RAM tier ~6000 entries ... (pageable), upload staging ... (pinned)`. |
| `LLAMA_MOE_PREWARM` | `D:/MoEShift/profiles/qwen36-prewarm.txt` | Loads the profile's most used experts into VRAM when generation starts and the next ones into the RAM tier once. Expected: `prewarm: VRAM windows N, RAM tier M of K ids beyond them ...`. |
| `cache-ram` | `2048` | Unchanged from the baseline; needed to leave room for the tier. |

Tuning, one value at a time, restarting the server after each change:

- **VRAM.** Watch "Dedicated GPU memory" in Task Manager during a 32k-token `perf` run. Keep it
  under about 14.5 GB. If it is higher, or the log shows `only ... MiB free on ...`, lower
  `LLAMA_MOE_VRAM_EXPERT_MIB` by 1000. If it stays under 13 GB, raise it by 1000.
- **RAM.** Watch "Memory" in Task Manager and the page file (Performance tab, "Committed").
  If memory stays above about 90% or the disk shows page file traffic while generating, lower
  `LLAMA_MOE_RAM_CACHE_MIB` to `12288`, then `8192`. Close other large applications first.

Flash Next: the same steps with `flash.json` as the base (`ctx-size` that worked in stage (c)),
the same three keys and a Flash Next profile. Its experts total 42.9 GB, so about 40% of them stay
on the SSD even with this setting. Its dense weights are larger; start
`LLAMA_MOE_VRAM_EXPERT_MIB` at `9000` and expect to lower it.

### 3. Run and compare

1. Start the server with `CONFIG=qwen36-tiered`, `RUN=qwen36-tiered` (section 4) and send the
   curl request.
2. `bench.py perf --config D:\MoEShift\configs\qwen36-tiered.json --server-log D:\MoEShift\logs\qwen36-tiered.log --backend hip --label win-qwen36-tiered`
3. `bench.py correctness --backend hip --label win-qwen36-tiered`
4. Compare with the baseline: put `results\<time>-win-qwen36-perf.md` and
   `results\<time>-win-qwen36-tiered-perf.md` side by side (decode tok/s, TTFT, VRAM and RAM
   tier hit rates, NVMe bytes per token, peak RAM and VRAM). For correctness run
   `bench.py compare results\<baseline>-correctness.json results\<tiered>-correctness.json -v`;
   the tiers change where experts are read from, not what is computed, so the outputs are
   expected to be identical on the same machine (not verified).
5. Flash Next: the same with `--label win-flash-tiered` against the stage (c) results.

If the tiered output differs from the baseline on the same machine, rerun with
`"LLAMA_MOE_PREWARM"` removed, then with `"LLAMA_MOE_VRAM_EXPERT_MIB": 0`, and send all logs.

## 7c. Per-layer split + upload pipeline (optional, after 7b) [runtime]

Run this only after 7b worked; its `results\` files are the comparison. Two opt-in keys on top of
the tiered config, both off by default, so 7b and the baselines stay as they are
([per-layer split](docs/les/hip-expert-slots.md#per-layer-split-of-the-budget-by-usage),
[pipelined uploads](docs/les/hip-expert-slots.md#pipelined-uploads)):

- `LLAMA_MOE_VRAM_LAYER_SPLIT` gives layers whose decode uses spread over many experts more
  protected VRAM slots and concentrated layers fewer, within the same `LLAMA_MOE_VRAM_EXPERT_MIB`.
- `LLAMA_MOE_UPLOAD_PIPELINE` lets each reader thread read the next expert from the SSD while the
  previous one is still being copied to the GPU.

### 1. Profile with use counts

The split needs the use counts that the current `hotness.py` writes into each line's comment.
Check the 7b table:

```powershell
Select-String -Path D:\MoEShift\profiles\qwen36-prewarm.txt -Pattern 'counts=' | Select-Object -First 1
```

If that prints nothing (the table came from an older `hotness.py`), write it again from the 7b
sweep dump with the command of 7b step 1. The ids do not change, so 7b's prewarm is unaffected.

### 2. Configuration

`D:\MoEShift\configs\qwen36-7c.json`: copy `qwen36-tiered.json` and add two keys to its `env`:

| Key | Value | Expected in the log |
|---|---|---|
| `LLAMA_MOE_VRAM_LAYER_SPLIT` | `1` | After the 7b `apply_vram_budget: ... 61 protected slots per window` line (61 from the 7b arithmetic): `apply_layer_split: LLAMA_MOE_VRAM_LAYER_SPLIT: protected slots per layer min A, median B, max C (uniform 61) over 40 layers, expert slots M MiB; predicted decode hit share X% (uniform Y%) from ...`. `M` stays within the budget. At the first generation: `protected-cache: layers=40 recent=15 protected=A..C (sum S, per-layer split)`. `no use counts in ...` means step 1 was skipped. |
| `LLAMA_MOE_UPLOAD_PIPELINE` | `1` | `device slots on ...: ... upload staging 14 x ... MiB (pinned), copy backend ready, upload pipeline depth 2 (events)`. `(no events: ...)` still works, with less overlap; report it. |

Pinned memory grows by about 11 MB (14 instead of 10 staging buffers at 4 I/O threads). VRAM use
for expert slots stays within the same budget, so the 7b VRAM limits apply unchanged.

### 3. Run and compare

1. Start the server with `CONFIG=qwen36-7c`, `RUN=qwen36-7c` (section 4) and send the curl request.
2. `bench.py perf --config D:\MoEShift\configs\qwen36-7c.json --server-log D:\MoEShift\logs\qwen36-7c.log --backend hip --label win-qwen36-7c`
3. `bench.py correctness --backend hip --label win-qwen36-7c`
4. Compare `results\<time>-win-qwen36-7c-perf.md` with the 7b `-tiered-perf.md` (decode tok/s, TTFT
   at each size, VRAM and RAM tier hit rates, NVMe bytes per token). For correctness run
   `bench.py compare results\<baseline>-correctness.json results\<7c>-correctness.json -v`; the
   outputs are expected to be identical to the baseline on the same machine (not verified).
5. Optional, to separate the two effects: the same run with only `LLAMA_MOE_VRAM_LAYER_SPLIT`
   (`--label win-qwen36-7c-split`) and with only `LLAMA_MOE_UPLOAD_PIPELINE`
   (`--label win-qwen36-7c-pipeline`). The split is expected to change mostly decode hit rates,
   the pipeline mostly prompt processing (TTFT), where most uploads happen; neither is measured.
6. Flash Next: the same keys on its 7b tiered config, with `--label win-flash-7c`.

Send the `apply_layer_split` line with the results: its predicted hit share can then be compared
with the measured VRAM hit rate. If the output differs from the baseline, rerun with
`"LLAMA_MOE_UPLOAD_PIPELINE": 0`, then also with `"LLAMA_MOE_VRAM_LAYER_SPLIT": 0`, and send all logs.

`scripts\windows\moeshift-eval.ps1` does not run this stage; run it by hand.

## 8. What to send back

For every stage: the `results\*.md` and `*.json` files, the server log of the run, the exact
config used, and a line on what else was running. For failures: the last 50 lines of the log
and the command.

## Strata baseline

**TBD.** Run the same `bench.py perf` sizes with Strata on this PC for a like-for-like comparison.
Nothing has been measured yet.

## Mac-only parts that are not ported

These stay Mac-only. Windows uses the commands above instead.

- **Homebrew install and setup wizard.** `brew install` and the first-run wizard are macOS-only.
  The native launcher starts the wizard only under `__APPLE__`
  (`tools/server/server-les.cpp`). `tools/moe/onboarding.py` imports `fcntl`, `pty`, `termios`
  and `tty` at module level, so it cannot even be imported on Windows. It also uses a POSIX
  pseudo-terminal for `hf` progress, `fcntl.flock`, `os.execv`, `st_blocks`, a venv layout with
  `bin/` (Windows uses `Scripts\`), POSIX `shlex` parsing of pasted paths (which breaks
  backslashes), and symlinks for split shards in different folders. Use `experts.py` directly.
- **README quick start** (`brew install`, `moeshift` with the wizard) and the Homebrew paths in
  `configs/README.md` (`brew --prefix`, `libexec/bin/python`, `open -e`).
- **GPU keepalive** (`LLAMA_GPU_KEEPALIVE`) and the **decode handoff**
  (`LLAMA_MOE_DECODE_HANDOFF`): Metal-specific.
- **Update-check cache**: documented as `$XDG_CACHE_HOME/moeshift` or `~/Library/Caches/moeshift`;
  the Windows location was not checked. Set `"check-updates": false` at the JSON root if it causes trouble.
- `tools/moe/experts.py`, `strip_experts.py` and `bench.py` have no Mac-only dependencies.
  `convert_hc_q8.py` falls back to a hard link on Windows.

## What was not tested

Checked in a Linux container (no Windows, no AMD GPU, no Mac):

- `tests/test-moeshift-experts.py`: 12 tests pass. Windows path logic tested with
  `PureWindowsPath` (drive letters, UNC, over 260 characters); extract and verify run on real files
  with spaces and a path over 260 characters, a split model, corruption and the free-space check.
- `tests/test-moeshift-bench.py`: 6 tests pass against a fake streaming server (timings, TTFT,
  log parsing including UTF-16 logs, cached-prompt rejection, correctness dump and compare).
- Tiered run (7b): `tests/test-moeshift-hotness.py` (synthetic sweep dump), the RAM tier and
  upload unit tests (`test-les-expert-upload`), the VRAM budget arithmetic
  (`test-les-protected-cache`) and the router checks for the new keys pass. The budget, the
  pageable tier, the prewarm into RAM and the unbuffered reads have not run on a GPU; the
  slot counts in 7b are arithmetic, not log output.
- Section 7c: the per-layer split (allocator against brute force, use counts, end-to-end output
  identical to plain loading with the device-slot path forced onto the CPU backend) and the upload
  pipeline (unit test with concurrent batches and a failure mid-batch, the same end-to-end cases);
  see [HIP expert slots](docs/les/hip-expert-slots.md#verification). On the CPU backend copies are
  synchronous and there are no events, so the overlap itself and the event path have not run.
- The existing `tests/test-moeshift-onboarding.py` (12) and `tests/test-benchmarks.py` (7) still pass.
- Synthetic prompt sizes were counted with `llama-tokenize` and `models/ggml-vocab-qwen35.gguf`.
- `scripts/windows/moeshift-eval.ps1`: run with PowerShell 7.4 on Linux against a stand-in server
  (the fake server of `tests/test-moeshift-bench.py`), every stage in `-DryRun` and the run stages
  for real; its JSON configs equal the ones on this page. PSScriptAnalyzer's Windows PowerShell 5.1
  compatibility rules report nothing. Not run on Windows: the CIM queries, the GPU memory sampler,
  the cmd start and the CTRL_BREAK stop.

Not tested at all:

- Anything on Windows: Python on Windows, the `\\?\` long-path prefix, `os.link` fallback,
  PowerShell/CIM memory, VRAM and driver queries (their syntax was not checked either), cmd log
  redirection, the build, the router and the worker.
- Anything on the RX 9070 XT or HIP: GPU offload, SSD streaming, memory use, speed, output quality.
- The model download links from this container (Hugging Face was not reachable). The Qwen3.6 and
  Flash Next links use the revisions pinned in `tools/moe/onboarding.py`.
- The configuration values above are reasoned starting points, not measured ones.
