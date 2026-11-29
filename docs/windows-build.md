# Building on Windows with HIP (AMD Radeon)

> **Status: untested on real Windows.** Every step below was written without access to
> Windows or an AMD GPU. The Linux CPU build and a mingw-w64 cross-compile of the server
> were checked; see [What was verified](#what-was-verified). Please report the first
> step that fails, with its full output.

This guide builds the `moeshift` OpenAI-compatible server with the ggml HIP backend for
an AMD Radeon RX 9070 / 9070 XT (RDNA4, `gfx1201`) on Windows 11. macOS remains the
primary platform; nothing here changes the macOS build.

To build and run the whole Windows test in one command, use `scripts\windows\moeshift-eval.ps1`
(see the [Windows test runbook](../WINDOWS_TEST.md#quick-path-one-command)).

## Current limitations on Windows

- **SSD expert streaming is experimental.** On a build without Metal, `moe-experts` is accepted
  only when a GPU backend (HIP) is present; a CPU-only build exits with "expert streaming
  requires a GPU backend (Metal or HIP)". Use `n-gpu-layers` 99, because the device expert slots
  require full offload. Start with an ordinary GGUF to check the build.
- The setup wizard requires macOS. Write the configuration file by hand (see [Run](#run)).

## Prerequisites

| Component | Version | Notes |
|---|---|---|
| Windows | 11, x64 | |
| GPU | Radeon RX 9070 XT (`gfx1201`) | Listed as supported by HIP SDK for Windows 7.2. |
| AMD Software: Adrenalin Edition | The driver version listed for HIP SDK 7.2 in AMD's [Windows system requirements](https://rocm.docs.amd.com/projects/install-on-windows/en/latest/reference/system-requirements.html) | Check that table before installing; not verified here. |
| AMD HIP SDK for Windows | **7.2** | Earlier 7.1.x releases had intermittent HIP memory API failures on RX 9070 cards. The installer sets `HIP_PATH`. |
| Visual Studio 2022 Build Tools | 17.x | Workload "Desktop development with C++" (MSVC v143, Windows 11 SDK). Provides the linker, C runtime and SDK headers. |
| CMake | ≥ 3.23 | Required for `CMakePresets.json` version 4. |
| Ninja | any recent | `winget install Ninja-build.Ninja` |
| Git | any recent | |
| Python 3 | 3.10 or newer | Not needed to build; only for the `tools/moe` scripts. |

## Build

Open **Developer PowerShell for VS 2022** with the x64 toolset. If it starts with x86, run:

```powershell
& "${env:ProgramFiles(x86)}\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\Launch-VsDevShell.ps1" -Arch amd64 -HostArch amd64
```

Check that the HIP compiler is where the preset expects it:

```powershell
$env:HIP_PATH
Test-Path "$env:HIP_PATH\bin\clang++.exe"
& "$env:HIP_PATH\bin\clang++.exe" --version
```

If `Test-Path` prints `False`, search for `clang++.exe` under `$env:HIP_PATH` and use the
manual configure command below with that path.

Configure and build with the preset (from the repository root):

```powershell
$env:Path = "$env:HIP_PATH\bin;$env:Path"
cmake --preset x64-windows-hip-release
cmake --build build-x64-windows-hip-release --target moeshift
```

The preset `x64-windows-hip-release` (visible only on Windows hosts) sets:

```
-G Ninja -DCMAKE_BUILD_TYPE=Release
-DGGML_HIP=ON -DGPU_TARGETS=gfx1201
-DCMAKE_PREFIX_PATH=%HIP_PATH%
-DCMAKE_C_COMPILER=%HIP_PATH%/bin/clang.exe
-DCMAKE_CXX_COMPILER=%HIP_PATH%/bin/clang++.exe
```

Equivalent manual configure, for example if `clang++.exe` lives elsewhere:

```powershell
cmake -S . -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DGGML_HIP=ON -DGPU_TARGETS=gfx1201 `
  -DCMAKE_PREFIX_PATH="$env:HIP_PATH" `
  -DCMAKE_C_COMPILER="$env:HIP_PATH\bin\clang.exe" `
  -DCMAKE_CXX_COMPILER="$env:HIP_PATH\bin\clang++.exe"
cmake --build build-hip --target moeshift
```

Build only the `moeshift` target. The other tools and tests have not been checked on Windows.
The HIP kernels take a long time to compile; one GPU target keeps the build shorter.
The configure output should include `HIP and hipBLAS found`.

### HIP build options

The defaults suit RDNA4; the preset does not change them.

| Option | Default | Effect on RDNA4 |
|---|---|---|
| `GPU_TARGETS` | set to `gfx1201` | Kernels are compiled only for the RX 9070 series. A binary built this way will not run on other AMD GPUs. |
| `GGML_CUDA_FA` | `ON` | Compiles the FlashAttention kernels. On RDNA3/RDNA4 they use the native WMMA instructions (`AMD_WMMA_AVAILABLE`) automatically. |
| `GGML_HIP_ROCWMMA_FATTN` | `OFF` | Keep `OFF`. Enables the older rocWMMA FlashAttention path, which needs rocWMMA headers that are an extra dependency. The native WMMA path above covers RDNA4. |
| `GGML_HIP_GRAPHS` | `ON` | Uses HIP graphs where supported. |
| `GGML_HIP_NO_VMM` | `ON` | Do not use HIP virtual memory management. |
| `GGML_HIP_MMQ_MFMA` | `ON` | CDNA only; no effect on RDNA4. |
| `GGML_NATIVE` | `ON` | The CPU backend is optimized for the build machine's CPU. |

## Run

Keep `%HIP_PATH%\bin` on `PATH` so the hipBLAS and rocBLAS DLLs are found.

### With a configuration file (normal use)

Create a configuration as described in the [configuration reference](../configs/README.md),
for example `C:\moeshift\config.json` for a small ordinary GGUF. In JSON, write Windows paths
with forward slashes or doubled backslashes:

```json
{
  "host": "127.0.0.1",
  "port": 8080,
  "models": {
    "small": {
      "args": {"model": "C:/models/small-model.gguf", "alias": "small",
               "n-gpu-layers": 99, "flash-attn": "on"}
    }
  }
}
```

```powershell
$env:Path = "$env:HIP_PATH\bin;$env:Path"
.\build-x64-windows-hip-release\bin\moeshift.exe --config C:\moeshift\config.json
```

Without `--config`, MoEShift reads `%XDG_CONFIG_HOME%\moeshift\config.json`, then
`%HOME%\.config\moeshift\config.json`, then `%APPDATA%\moeshift\config.json`, using the
first of these variables that is set.

The router prints `MoEShift is ready!` and the API URL. The first request for a model starts a
worker process that loads it; requests name the model by its alias (`"model": "small"`).
The worker runs in a Windows job object, so it exits when the router exits, even if the router
is killed. The worker inherits only the router's standard input, output and error handles, so its
log lines (including `[moeshift]` diagnostics) appear in the router's console or in a file
redirected with `2> log`.

Ctrl-C in the console stops the router. The worker runs in its own console process group and
does not receive that Ctrl-C; the router stops it by sending CTRL_BREAK to that group, which
the worker handles like a stop request, and terminates it if it has not exited within
10 seconds. CTRL_BREAK only reaches the worker when both share a console. When the router runs
without a console (for example as a background task), the worker is terminated after the
10 seconds.

### Worker mode (for debugging)

A worker can also be started directly, without a configuration file:

```powershell
.\build-x64-windows-hip-release\bin\moeshift.exe --worker `
  --model C:\models\small-model.gguf --n-gpu-layers 99 --flash-attn on `
  --host 127.0.0.1 --port 8080
```

Worker mode accepts only `--host`, `--port`, `--timeout` and the model options
`--model`, `--moe-experts`, `--ctx-size`, `--ctx-checkpoints`, `--prefill-max-tokens`,
`--moe-prefill-bank`, `--moe-decode-bank`, `--n-gpu-layers`, `--flash-attn`,
`--cache-type-k`, `--cache-type-v`, `--cache-ram`, `--threads`, `--no-mmap` and `--alias`.
The host is always `127.0.0.1`. Stop it with Ctrl-C.

When the model loads, the log should list the GPU, similar to `found 1 ROCm devices` and
`AMD Radeon RX 9070 XT, gfx1201`.

## Smoke check

In a second PowerShell window:

```powershell
Invoke-RestMethod http://127.0.0.1:8080/health
Invoke-RestMethod http://127.0.0.1:8080/v1/models

$body = @{
  model    = "small"
  messages = @(@{ role = "user"; content = "Say hello in one short sentence." })
  max_tokens = 32
} | ConvertTo-Json -Depth 4
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8080/v1/chat/completions `
  -ContentType "application/json" -Body $body | ConvertTo-Json -Depth 6
```

Or with the `curl.exe` that ships with Windows:

```powershell
curl.exe -s http://127.0.0.1:8080/v1/models
curl.exe -s http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" `
  -d '{\"model\":\"small\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hello.\"}],\"max_tokens\":32}'
```

OpenCode and other OpenAI-compatible clients use the base URL `http://127.0.0.1:8080/v1`
and the model alias. In worker mode, the model name in requests is not checked.

## Troubleshooting

- **`clang: error: cannot find ROCm device library`**: find the directory under `%HIP_PATH%`
  that contains `oclc_abi_version_400.bc`, set `$env:HIP_DEVICE_LIB_PATH` to it, delete the
  build directory and configure again.
- **`find_package(hip)` or `hipblas` not found**: check `$env:HIP_PATH` and that the preset's
  `CMAKE_PREFIX_PATH` points at the HIP SDK root.
- **No ROCm device found, or `invalid device function` / no kernel image at run time**: check
  that the Adrenalin driver matches the HIP SDK 7.2 requirements and that the build used
  `GPU_TARGETS=gfx1201`.
- **HIP runtime version mismatch**: the Adrenalin driver installs an `amdhip64_7.dll` in
  `System32`, which Windows loads before any DLL on `PATH`. If the log reports a HIP runtime
  that does not match the SDK, copy `amdhip64_7.dll` (and `amd_comgr*.dll`) from
  `%HIP_PATH%\bin` next to `moeshift.exe`. Upstream llama.cpp bundles them this way.
- **`Worker failed to load model`**: the worker's own log lines above this message give the
  cause. Run the same model in worker mode to see them directly.
- **Debug builds**: use Release. `ggml-hip` compiles HIP sources as C++ on Windows and
  forces `-O2 -g` for Debug.

## What was verified

Checked in a Linux container (no Windows, no AMD GPU):

- Linux CPU-only build of `moeshift` with `-DGGML_METAL=OFF` (GCC 13, Ninja); `moeshift --help`
  and worker-mode argument parsing run.
- The Windows changes to the router and worker leave the Linux preprocessed source of
  `server-les-router.cpp` and `server-les.cpp` byte-identical, so the POSIX path is unchanged.
- mingw-w64 (GCC 13) cross-build of the CPU-only `moeshift`, `test-pio` and
  `test-les-expert-upload` targets for Windows, including the platform I/O layer and the device
  expert slots: everything compiles and links. Two mingw header gaps in upstream code
  (`THREAD_POWER_THROTTLING_STATE` in `ggml-cpu.c`, the `pid_t` typedef in `tools/omni`) had to be
  patched out locally for that check; they do not apply to the Windows SDK headers used with
  the HIP SDK's clang or MSVC. The resulting `.exe` files were not run.
- `CMakePresets.json` parses with CMake 3.28; the HIP preset is hidden on non-Windows hosts.

Not verified:

- Any step on Windows: HIP SDK paths, the preset, the MSVC/clang toolchain, linking, DLL
  loading, running on the RX 9070 XT, the smoke check, and the router's worker start, stop
  (CTRL_BREAK, then termination after 10 seconds) and job-object cleanup.
- A HIP compile of any kind. The AMD package repository is not reachable from the container,
  and the distribution's ROCm (5.7) is older than the 6.1 minimum `ggml-hip` requires.
- The Adrenalin driver version: AMD's compatibility page could not be fetched.
- Performance. No benchmark data exists for this platform.
