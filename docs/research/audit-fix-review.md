# Review of the audit fixes (`6feaeb8`..`8f9d886`)

A second review of the nine commits on `main` that fix the audit findings. Each
commit was read with its surrounding code. The router fix was also tested against
a live router.

**Verdict:** no correctness bugs found in the fixes. The localhost filter, the
current-directory change, the router override, default and depth changes, and the
slot release are correct as written. The most important remaining issue is a
deliberate behaviour change with no opt-out: browser extensions, app webviews and
file pages can no longer reach the server (finding 1). Everything else is low
severity or a nit.

## What was run

| Check | Result |
|---|---|
| `tests/test-moeshift-router.py` against a Linux CPU build of `moeshift` | **23/23 pass**, including the new origin/host, current-directory config, depth, host/port default and mixed-override tests |
| `tests/test-moeshift-onboarding.py` (numpy 2.5.3, in-tree `gguf-py`) | **12/12 pass**, plus a new `verify --layers` test (see below) |
| Live router probe with unusual `Host`/`Origin` values (table under finding 1) | Behaviour matches the code reading |
| New `ExpertsVerifyTest` against the pre-fix `experts.py` | Fails (2 subtests), so the test covers `1400a67` |

How the Linux build was made (local build directory only, nothing committed):
MoEShift targets macOS, and `main` does not build on Linux/x86 as is.

- `src/llama-moe-slot.cpp` uses the macOS-only `F_NOCACHE`. Built with `-DF_NOCACHE=48`.
- `ggml-cpu` has no x86 mapping for `ggml_vec_dot_q2_0_q8_0`; only ARM defines it,
  and `arch-fallback.h` does not alias the `_generic` version. Built with
  `-Dggml_vec_dot_q2_0_q8_0_generic=ggml_vec_dot_q2_0_q8_0` in the C flags.

The router tests use the fake Python worker, so these shims are never on the
tested path.

**Not run or not verifiable here:**

- **Metal, real models and the native tests.** Nothing in `src/llama-moe-slot.cpp`
  or `src/llama-model.cpp` was executed. The slot-release review below is by code
  reading only.
- **A real worker behind the router.** Proxying from router to worker was checked
  by reading `server_http_proxy`, not end to end. A worker needs a model.
- **The pinned Hugging Face revisions in `234f61b`.** The environment's network
  policy blocks `huggingface.co`, so neither the revisions nor the file sizes were
  checked.
- **Behaviour in a real browser.** Preflight and `Authorization` handling (nit 9)
  was not tried in Chrome, Safari or Firefox.

## Findings, by severity

### 1. Medium: extensions, app webviews and file pages are now locked out, with no opt-out

`tools/server/server-http.cpp:293-299` (`middleware_local_only`)

Only `http://` and `https://` Origins with a loopback host pass. Before `6feaeb8`,
every Origin was reflected. Local clients that send a non-web Origin now get 403:

| Origin sent | Typical client | Result now |
|---|---|---|
| `chrome-extension://…` / `moz-extension://…` | Browser-extension chat sidebars for local LLMs | 403 |
| `vscode-webview://…` | VS Code extension webviews | 403 |
| `tauri://localhost` | Tauri desktop apps on macOS | 403 |
| `app://…`, `file://` | Electron/Obsidian-style app renderers | 403 |
| `null` | An HTML file opened from disk | 403 |

All of these were probed against the live router. **Failure scenario:** someone
who was using a browser-extension or Tauri chat client with MoEShift upgrades, and
every request fails as a CORS error with no hint of the cause. That is the
security fix working as designed, but the docs gave no warning (now addressed, see
"Commits on this branch") and there is no way to opt back in.

**Suggested fix.** Keep `null` rejected: sandboxed iframes on any website send
`Origin: null`. Then pick one of:

- **(a) Default allow-list.** Also accept the app schemes a remote web page cannot
  produce: `tauri://`, `vscode-webview://`, `vscode-file://`, `app://`. This is
  small and needs no new settings. For comparison, Ollama's default origin list
  makes a similar choice. That is from memory and was not checked here.
- **(b) Opt-in setting.** Add an `"allowed-origins": [...]` key at the JSON root.
  It is passed to `server_http_context` and checked after the loopback test. This
  covers extensions (`chrome-extension://<id>`), which should stay opt-in. Per
  AGENTS.md, settings belong in the JSON configuration, so the key would live
  there, documented in `configs/README.md`.

Either option is a product decision, so it is not implemented on this branch.

### 2. Low: a `moeshift.json` in the current directory is now ignored without notice

`tools/server/server-les.cpp:72-86`

The change itself is correct and tested by `test_current_directory_config_is_ignored`.
The problem is that it is silent. **Failure scenario:** a user kept their
configuration as `./moeshift.json`, which the docs used to recommend. After the
update, `moeshift` either starts the wizard or serves a different
`~/.config/moeshift/config.json`, and nothing explains why their settings
disappeared.

**Suggested fix:** when `--config` is absent and `moeshift.json` exists in the
current directory, print one stderr line, e.g. "moeshift: ignoring ./moeshift.json;
pass --config moeshift.json to use it". Do not read the file.

### 3. Low: expert-only CLI overrides are silently ignored when no model uses SSD experts

`tools/server/server-les-router.cpp:200-202`

Skipping ordinary GGUF profiles is the intended fix, and mixed configurations now
work (tested). The side effect: if *no* profile has `moe-experts`, then
`--moe-protected-slots 23` or `--moe-prefill-bank 128` used to fail validation and
is now silently dropped. **Failure scenario:** a typo'd config without
`moe-experts`, plus CLI tuning, starts normally and ignores the tuning.

**Suggested fix:** in `apply_overrides`, require that each expert-only key matched
at least one profile, e.g. `"--moe-prefill-bank requires a model with moe-experts"`.

### 4. Low: relative paths in `--model` and `--moe-experts` resolve against the configuration directory, not the current directory

`tools/server/server-les-router.cpp:126`; documented in `configs/README.md` by `05d5625`

This was already the behaviour; `05d5625` only documented it. **Failure
scenario:** `cd ~/models && moeshift --model ./q.gguf` looks for
`~/.config/moeshift/q.gguf` and fails.

**Suggested fix:** make CLI path values absolute against the current directory in
`apply_overrides`, keeping config-relative resolution for paths written in the
JSON. Because this changes documented behaviour, it is listed here rather than
fixed.

### 5. Low (test gap): the default port is not actually tested

`tests/test-moeshift-router.py:269` (`test_host_and_port_default`)

The test removes `host` and `port`, then passes `--port 0`. That proves the
missing `host` no longer errors, but the port default (`config.value("port",
json(8080))`, `server-les-router.cpp:233`) is never reached. Port 8080 may be busy
on CI, so a direct bind test would be flaky.

**Suggested fix:** assert on the "Listening on …:8080" log line in a variant that
skips when 8080 is in use, or accept the gap.

### 6. Low (test gap): slot release has no automated coverage

`src/llama-moe-slot.cpp:1072-1078`, `1145-1206`

The failure branches need an injected read error. A small hook would make a native
test possible: an env-free test seam, or `read_expert_directv` throwing on a
closed fd. This is noted only; the code review below found the change correct.

### 7. Nit: no `Vary: Origin` header on reflected CORS responses

`tools/server/server-http.cpp:322`

`Access-Control-Allow-Origin` echoes the request Origin. A caching intermediary
could serve one local origin's response to another. This is unlikely on
localhost. Add `res.set_header("Vary", "Origin")` in the same branch.

### 8. Nit: duplicate `Host` headers are not rejected

Probe: `Host: 127.0.0.1:P` followed by `Host: evil.com` gives 403; the reverse
order gives 200. Browsers never send two `Host` headers, so this cannot be used
for DNS rebinding. RFC 9112 §3.2 requires a 400 for this case. Optional fix: count
`Host` headers in `middleware_local_only` and reject more than one. Two `Origin`
headers behave the same way. The checked value and the reflected value come from
the same `get_header_value` call, so they are consistent.

### 9. Nit (existing upstream behaviour, unverified): the preflight wildcard does not cover `Authorization`

`tools/server/server-http.cpp:326-329`

The preflight answers `Access-Control-Allow-Headers: *` together with
`Access-Control-Allow-Credentials: true`. Per the Fetch spec, `*` never covers
`Authorization`, and it is literal for credentialed requests. A local web UI that
always sends `Authorization: Bearer …` (the OpenAI JS SDK does) may fail the
preflight. This comes from upstream llama.cpp and was not tried in a browser. If
it shows up in practice, echo `Access-Control-Request-Headers` instead of `*`.

### 10. Info: `main` does not build on Linux/x86

This is outside MoEShift's macOS target, but it blocks running the router tests on
ordinary Linux CI runners. The two causes and the local workarounds are listed
under "What was run".

## Areas checked and found correct

**Localhost filter (`6feaeb8`).**

- **Host values.** `LOCALHOST` passes (the check is case-insensitive), as do
  `[::1]` and a missing `Host`. Rejected: `localhost.` (trailing dot),
  `app.localhost`, `[0:0:0:0:0:0:0:1]`, `127.0.0.2`, `localhost:` and
  `localhost:8080:9`. All of these are safe; the rejections are stricter than
  needed.
- **Origin values.** `http://localhost.example.com`, `http://127.0.0.1@evil`-style
  values and an empty Origin are all rejected.
- **Reflection and preflight.** `Access-Control-Allow-Origin` is now set only for
  accepted origins. A preflight from a foreign origin gets 403 without CORS
  headers.
- **Router to worker.** `server_http_proxy` rewrites `Host` to `127.0.0.1:<port>`
  and forwards the already-accepted `Origin`, so the worker's own copy of the
  filter accepts it. The router's `/health` poll uses `Host: 127.0.0.1:<port>`.
  The router strips the worker's `access-control-*` headers, so they are not
  duplicated.

**Configuration from the current directory (`ce87747`).** No other code path, doc
or test still reads `./moeshift.json`.

**Router overrides, defaults and depth (`05d5625`).**

- **Override order.** `stable_partition` applies `--moe-experts` before the
  expert-only checks.
- **Errors.** A bad `--port` value still falls back to validating the file and
  reports the original error.
- **Depth validation** rejects `-1`, `17`, `x`, `+3`, ` 3` and `3.0`. JSON integers
  pass through `scalar()`.

**Depth parsing (`b755130`).** `moe_prefetch_slots()` now matches
`lookahead.init()` exactly: same "on" test, `atoi`, `0..16` (`kMaxDepth = 16`),
otherwise 8.

**Slot release (`87239a6`).**

- **Lock ordering.** The prefetch failure path takes only `st.mutex`. The
  lookahead worker does not hold `mtx` while reading, and `read_one` already
  catches the rethrown exception (`llama-moe-slot.cpp:450`), so nothing reaches
  `std::terminate`. `throw;` runs after the `lock_guard` scope ends, so the lock is
  released during unwinding.
- **Pending slots.** Only the claiming thread changes a `kSlotPending` slot.
  `clear_layer_cache` keeps pending slots, and the main-path eviction skips them.
  Freeing unconditionally is therefore safe.
- **Protected-cache accounting.** `les_protected_cache::reconcile` sets
  `group[i] = 0` for every `-1` slot at the start of each `hit`/`miss`, so a
  released slot drops out of the recent group automatically. One leftover: if
  `miss()` demoted another slot (`group[old] = 2; ++admissions`,
  `llama-moe-protected-cache.h:99`) before the read failed, that demotion and the
  counter stay. This is harmless accounting drift, not a correctness issue.
- **Prewarm.** `failed` is indexed in the same order `q` is built from `tasks`.
  Each thread writes a distinct byte, and `join()` orders those writes before they
  are read. Slots that failed to read are freed, and the evicted expert was already
  unmapped by the claim. Before this fix they were published with partial data.

**Pinned revisions (`234f61b`).** Making `revision` a required field breaks no
callers; the tests use `dataclasses.replace`. The `hf download --revision` and
`/resolve/<rev>/` URLs are built correctly. The SHAs themselves were not checked
(see "Not run").

**`verify --layers` (`1400a67`).** Correct. Layers missing from a partial
extraction are still caught by the final set comparison. This is now covered by a
test.

**Inkling template and gitlink (`495142e`, `8f9d886`).** Consistent with the docs
and the other presets.

## Commits on this branch

- `Test experts.py verify --layers on a full extraction`: regression test for
  `1400a67`, added to `tests/test-moeshift-onboarding.py`.
- `Document rejected origin kinds and the prefetch depth range`: two doc lines in
  `configs/README.md`.
- This document.
