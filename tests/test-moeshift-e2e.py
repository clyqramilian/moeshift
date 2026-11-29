#!/usr/bin/env python3
"""End-to-end expert streaming check on tiny synthetic MoE models.

    PYTHONDONTWRITEBYTECODE=1 python3 tests/test-moeshift-e2e.py BUILD_DIR [--arch ARCH ...] [-v]

BUILD_DIR is a CMake build directory (or its bin/) with llama-completion and moeshift. Needs
numpy (the gguf-py dependencies). For each architecture the test writes a seeded model with
tests/moe-fixtures/make-tiny-moe.py into a temporary directory, prepares and verifies its experts
with tools/moe/experts.py, and requires greedy output identical to plain GGUF loading for every
expert streaming configuration below. A run with LLAMA_MOE_SKIP_READ=1 must differ, which shows
that wrong expert bytes change the text. The expert diagnostics (LLAMA_MOE_QUIET=0) are parsed
and the cumulative total[...] counters checked.

Without Metal the device-slot path (les_expert_uploader: RAM tier, staging, VRAM budget and its
per-layer split, RAM tier prewarm, pipelined uploads, single-phase decode) only runs with slots in
device memory. The test-only switch
LLAMA_MOE_DEBUG_FORCE_UPLOAD=1 makes the runtime treat the CPU backend's host slots as device
slots, so those cases also run in a CPU build. Metal builds ignore the switch, so on macOS the
forced cases are skipped and the test compares Metal output with plain loading.

The worker cases start `moeshift --worker` directly (the router does not pass LLAMA_ variables)
and send three requests to one process (prompts A, B, A), which exercises the prefill/decode phase
switch across requests and, with the RAM tier, its persistence: the repeated prompt reads nothing.
"""
from __future__ import annotations

import argparse
import http.client
import importlib.util
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
EXPERTS = ROOT / "tools/moe/experts.py"
HOTNESS = ROOT / "tools/moe/hotness.py"
METAL = sys.platform == "darwin"

PROMPT = "the quick brown fox jumps over the lazy dog and then the cat sat on the mat"
PROMPT_B = "a small model routes every token to a few experts"
N_PREDICT = 49  # 48 decode steps: total[] lines (every 8 steps) fall on request boundaries
UBATCH = 16     # several prompt-processing ubatches per prompt

# Expert streaming as the server configures it: decode windows of 12 + 3 prefetch slots, the
# adaptive bank (LLAMA_LES_DECODE_BANK) and the protected cache.
STREAMING = {
    "LLAMA_MOE_DECODE_WINDOW": "12",
    "LLAMA_MOE_LOOKAHEAD_PREFETCH": "1",
    "LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH": "3",
    "LLAMA_MOE_PROTECTED_SLOTS": "6",
    "LLAMA_LES_DECODE_BANK": "0",
    "LLAMA_KV_GROW": "1",
}
FORCE = {"LLAMA_MOE_DEBUG_FORCE_UPLOAD": "1"}
TOTAL = re.compile(r"total\[(\w+)\]: miss=(\d+) .*?decode_steps=(\d+) decode_unique=(\d+) decode_miss=(\d+)"
                   r"(?: .*?ram_hits=(\d+) ram_misses=(\d+))?")

VERBOSE = False


def log(message: str) -> None:
    print(message, flush=True)


def load_generator():
    spec = importlib.util.spec_from_file_location("make_tiny_moe", ROOT / "tests/moe-fixtures/make-tiny-moe.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def clean_env(extra: dict | None = None) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_", "LES_", "MB_"))}
    env.update(extra or {})
    return env


def totals(log_text: str) -> list[dict]:
    rows = []
    for match in TOTAL.finditer(log_text):
        kind, miss, steps, unique, dmiss, hits, misses = match.groups()
        rows.append(dict(kind=kind, miss=int(miss), decode_steps=int(steps), decode_unique=int(unique),
                         decode_miss=int(dmiss), ram_hits=None if hits is None else int(hits),
                         ram_misses=None if misses is None else int(misses)))
    return rows


class Fixture:
    def __init__(self, arch: str, bin_dir: Path, tmp: Path, generator):
        self.arch, self.bin, self.dir = arch, bin_dir, tmp / arch
        self.dir.mkdir()
        self.model = self.dir / "model.gguf"
        self.experts = self.dir / "experts"
        self.info = generator.build(arch, self.model)
        self.bank = self.info["n_expert"]
        run([sys.executable, str(EXPERTS), "extract", "--model", str(self.model), "--out-dir", str(self.experts)])
        run([sys.executable, str(EXPERTS), "verify", "--model", str(self.model), "--experts", str(self.experts)])
        self.failures: list[str] = []
        self.minimum_mib = 1  # set from the log of the VRAM budget case below the minimum
        self.device_slots = False  # slots in GPU memory without forcing (HIP/CUDA), set from the first run

    def completion(self, env: dict | None, streaming: bool = True, prompt: str = PROMPT) -> tuple[str, str]:
        command = [str(self.bin / "llama-completion"), "-m", str(self.model), "-p", prompt, "-n", str(N_PREDICT),
                   "--temp", "0", "--top-k", "1", "--seed", "1", "-c", "512", "-b", str(UBATCH), "-ub", str(UBATCH),
                   "-t", "2", "-ngl", "99", "--no-mmap", "--no-warmup", "-no-cnv", "--no-display-prompt", "-fit", "off",
                   "-lv", "4"]  # info level: the VRAM budget lines
        if streaming:
            command += ["--moe-experts", str(self.experts), "--moe-slot-bank", str(self.bank)]
        # Every token is one character. llama-completion prints through the common logger, which is
        # never flushed at exit (common_log_main()), so a loaded machine can lose the end of the text:
        # run again when it is short.
        for _ in range(5):
            result = subprocess.run(command, env=clean_env({"LLAMA_MOE_QUIET": "0", **(env or {})}),
                                    capture_output=True, timeout=300)
            stderr = result.stderr.decode(errors="replace")
            if result.returncode != 0:
                raise RuntimeError(f"llama-completion exited with {result.returncode}:\n{stderr[-4000:]}")
            text = result.stdout.decode(errors="replace").rstrip("\n")
            if len(text) == N_PREDICT:
                break
        return text, stderr

    def partial_budget(self, env: dict) -> int:
        """Smallest whole MiB budget above the fixed slot memory that gives some protected slots but
        not all; the tiny models span only a few MiB, so it is found by loading, not computed."""
        for mib in range(self.minimum_mib, self.minimum_mib + 16):
            probe = {**env, "LLAMA_MOE_VRAM_EXPERT_MIB": str(mib)}
            command = [str(self.bin / "llama-completion"), "-m", str(self.model), "--moe-experts", str(self.experts),
                       "--moe-slot-bank", str(self.bank), "-p", "a", "-n", "1", "-t", "2", "--no-mmap",
                       "--no-warmup", "-no-cnv", "-fit", "off", "-lv", "4"]
            result = subprocess.run(command, env=clean_env(probe), capture_output=True, timeout=300)
            stderr = result.stderr.decode(errors="replace")
            if re.search(r"protected slots per window, \d+ MiB; clamped", stderr):
                break
            if re.search(r"[1-9]\d* protected slots per window \(overrides", stderr):
                return mib
        self.failures.append(f"{self.arch}: no whole MiB VRAM budget gives a partial protected group")
        return self.minimum_mib

    def check_counters(self, name: str, stderr: str, env: dict) -> dict:
        rows = totals(stderr)
        final = [row for row in rows if row["kind"] == "final"]
        row = final[-1] if final else (rows[-1] if rows else None)
        problems = []
        if row is None:
            problems.append("no total[] line")
        else:
            steps = N_PREDICT - 1
            per_step = self.info["visits"] * self.info["n_used"]
            if row["decode_steps"] != steps:
                problems.append(f"decode_steps={row['decode_steps']}, expected {steps}")
            if row["decode_unique"] != steps * per_step:
                problems.append(f"decode_unique={row['decode_unique']}, expected {steps * per_step}")
            if not 0 <= row["decode_miss"] <= row["decode_unique"]:
                problems.append(f"decode_miss={row['decode_miss']} outside 0..decode_unique")
            if row["decode_miss"] > row["miss"]:
                problems.append("decode_miss exceeds miss")
            # Device slots: forced on the CPU backend, or a GPU backend without Metal.
            device = "device slots on " in stderr
            if device != (self.device_slots or (env.get("LLAMA_MOE_DEBUG_FORCE_UPLOAD") == "1" and not METAL)):
                problems.append("device slots " + ("unexpected" if device else "missing"))
            if device:
                if row["ram_hits"] is None:
                    problems.append("device slots without ram_hits/ram_misses")
                elif row["ram_hits"] + row["ram_misses"] != row["miss"]:
                    problems.append(f"ram_hits+ram_misses={row['ram_hits'] + row['ram_misses']} != miss={row['miss']}")
                elif int(env.get("LLAMA_MOE_RAM_CACHE_MIB", "0")) >= 64:
                    # The tier holds every expert: each is read once at most.
                    if row["ram_hits"] <= 0:
                        problems.append("large RAM tier without hits")
                    limit = self.info["layers"] * self.info["n_expert"]
                    if row["ram_misses"] > limit:
                        problems.append(f"ram_misses={row['ram_misses']} > {limit} distinct experts")
            elif row["ram_hits"] is not None:
                problems.append("RAM tier counters without device slots")
        if problems:
            self.failures.append(f"{self.arch} {name}: counters: " + "; ".join(problems))
        return row or {}

    def worker(self, env: dict | None, streaming: bool, prompts: list[str]) -> tuple[list[str], str]:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        # No context checkpoints: they split the prompt before its last 4 tokens, except for Inkling with
        # expert streaming and cache_prompt false, and the synthetic Inkling output depends on the split.
        command = [str(self.bin / "moeshift"), "--worker", "--model", str(self.model), "--ctx-size", "512",
                   "--ctx-checkpoints", "0",
                   "--threads", "2", "--n-gpu-layers", "99", "--no-mmap", "--alias", "tiny", "--host", "127.0.0.1",
                   "--port", str(port)]
        if streaming:
            # One prompt-processing ubatch, as in the plain worker (n_ubatch 512).
            command += ["--moe-experts", str(self.experts), "--moe-prefill-bank", str(self.bank),
                        "--moe-decode-bank", "0", "--prefill-max-tokens", "512"]
        # With experts the worker sets LLAMA_LES_DECODE_BANK and LLAMA_KV_GROW itself, and always
        # LLAMA_MOE_F_NOCACHE.
        worker_env = dict(env or {})
        if streaming:
            worker_env = {k: v for k, v in worker_env.items() if k not in ("LLAMA_LES_DECODE_BANK", "LLAMA_KV_GROW")}
        log_path = self.dir / f"worker-{port}.log"
        texts = []
        with log_path.open("w+", errors="replace") as output:
            proc = subprocess.Popen(command, env=clean_env({"LLAMA_MOE_QUIET": "0", **worker_env}),
                                    stdout=output, stderr=output)
            try:
                deadline = time.monotonic() + 120
                while True:
                    try:
                        if http_json(port, "GET", "/health").get("status") == "ok":
                            break
                    except (OSError, ValueError, RuntimeError, http.client.HTTPException):
                        pass  # not listening yet, or 503 while the model loads
                    if proc.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError("worker did not start:\n" + log_path.read_text(errors="replace")[-4000:])
                    time.sleep(0.1)
                for prompt in prompts:
                    # cache_prompt false: every request processes its whole prompt.
                    result = http_json(port, "POST", "/v1/completions", {
                        "model": "tiny", "prompt": prompt, "max_tokens": N_PREDICT, "temperature": 0, "top_k": 1,
                        "seed": 1, "cache_prompt": False})
                    if result["usage"]["completion_tokens"] != N_PREDICT:
                        raise RuntimeError(f"worker predicted {result['usage']['completion_tokens']} tokens")
                    texts.append(result["choices"][0]["text"])
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        return texts, log_path.read_text(errors="replace")


def http_json(port: int, method: str, path: str, body: dict | None = None) -> dict:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    try:
        conn.request(method, path, None if body is None else json.dumps(body), {"Content-Type": "application/json"})
        response = conn.getresponse()
        data = response.read()
        if response.status != 200:
            raise RuntimeError(f"{method} {path}: HTTP {response.status}: {data[:500]!r}")
        return json.loads(data)
    finally:
        conn.close()


def run(command: list[str], env: dict | None = None) -> str:
    result = subprocess.run(command, env=clean_env(env), capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
        raise RuntimeError(f"{' '.join(command)} failed:\n{result.stdout}{result.stderr}")
    return result.stdout


def completion_cases() -> list[tuple[str, dict, str | None]]:
    """(name, environment, regular expression the log must match)."""
    cases = [
        ("prepared experts, no decode window", {}, None),
        ("prepared experts, server streaming settings", STREAMING, r"protected-cache: "),
        ("prefetch off", {**STREAMING, "LLAMA_MOE_LOOKAHEAD_PREFETCH": "0", "LLAMA_MOE_PROTECTED_SLOTS": "0"}, None),
        ("protected slots off", {**STREAMING, "LLAMA_MOE_PROTECTED_SLOTS": "0"}, None),
        ("protected slots at the limit", {**STREAMING, "LLAMA_MOE_PROTECTED_SLOTS": "max"}, r"protected-cache: "),
        ("LLAMA_MOE_F_NOCACHE=1", {**STREAMING, "LLAMA_MOE_F_NOCACHE": "1"}, None),
    ]
    if METAL:
        return cases
    forced = {**STREAMING, **FORCE}
    for mib in ("0", "1", "64"):
        cases.append((f"forced upload, RAM tier {mib} MiB", {**forced, "LLAMA_MOE_RAM_CACHE_MIB": mib},
                      r"device slots on \S+: RAM tier \d+ entries"))
    cases += [
        ("forced upload, prefetch off", {**forced, "LLAMA_MOE_RAM_CACHE_MIB": "1",
                                         "LLAMA_MOE_LOOKAHEAD_PREFETCH": "0", "LLAMA_MOE_PROTECTED_SLOTS": "0"}, None),
        ("forced upload, protected slots off", {**forced, "LLAMA_MOE_RAM_CACHE_MIB": "1",
                                                "LLAMA_MOE_PROTECTED_SLOTS": "0"}, None),
        ("forced upload, no decode window", {**FORCE, "LLAMA_MOE_RAM_CACHE_MIB": "1"}, r"device slots on "),
        ("forced upload, VRAM budget below the minimum", {**forced, "LLAMA_MOE_VRAM_EXPERT_MIB": "1"},
         r"LLAMA_MOE_VRAM_EXPERT_MIB=1 is below the minimum expert slot memory of (\d+) MiB"),
        ("forced upload, VRAM budget for a few slots", {**forced, "LLAMA_MOE_VRAM_EXPERT_MIB": "budget"},
         r"LLAMA_MOE_VRAM_EXPERT_MIB=\d+: ([1-9]\d*) protected slots per window \(overrides"),
        ("forced upload, VRAM budget clamped to all resident",
         {**forced, "LLAMA_MOE_VRAM_EXPERT_MIB": "100000", "LLAMA_MOE_RAM_CACHE_MIB": "64"},
         r"LLAMA_MOE_VRAM_EXPERT_MIB=100000: \d+ protected slots per window, \d+ MiB; clamped"),
        ("forced upload, one I/O thread", {**forced, "LLAMA_MOE_IO_THREADS": "1", "LLAMA_MOE_RAM_CACHE_MIB": "0"},
         r"RAM tier 20 entries .* upload staging 4 x"),
        ("forced upload, eight I/O threads", {**forced, "LLAMA_MOE_IO_THREADS": "8", "LLAMA_MOE_RAM_CACHE_MIB": "1"},
         r"RAM tier 48 entries .* upload staging 18 x"),
        ("forced upload, LLAMA_MOE_F_NOCACHE=1",
         {**forced, "LLAMA_MOE_F_NOCACHE": "1", "LLAMA_MOE_RAM_CACHE_MIB": "1"}, None),
    ]
    # Pipelined uploads: batches per reader thread (the inline reader with one I/O thread), staging 3 x threads + 2.
    pipeline = {**forced, "LLAMA_MOE_UPLOAD_PIPELINE": "1"}
    cases += [
        ("forced upload, upload pipeline", {**pipeline, "LLAMA_MOE_RAM_CACHE_MIB": "1"},
         r"upload staging 14 x .*, upload pipeline depth 2 \("),
        ("forced upload, upload pipeline, one I/O thread", {**pipeline, "LLAMA_MOE_IO_THREADS": "1",
                                                            "LLAMA_MOE_RAM_CACHE_MIB": "0"},
         r"RAM tier 20 entries .* upload staging 5 x .*, upload pipeline depth 2 \("),
        ("forced upload, upload pipeline, eight I/O threads, RAM tier 64 MiB",
         {**pipeline, "LLAMA_MOE_IO_THREADS": "8", "LLAMA_MOE_RAM_CACHE_MIB": "64"},
         r"upload staging 26 x .*, upload pipeline depth 2 \("),
        ("forced upload, upload pipeline, no decode window",
         {**FORCE, "LLAMA_MOE_UPLOAD_PIPELINE": "1", "LLAMA_MOE_RAM_CACHE_MIB": "1"}, r"upload pipeline depth 2 \("),
        ("forced upload, upload pipeline off", {**forced, "LLAMA_MOE_UPLOAD_PIPELINE": "0", "LLAMA_MOE_RAM_CACHE_MIB": "1"},
         r"upload staging 10 x [\d.]+ MiB \([^)]*\), copy backend ready\n"),
    ]
    return cases


def resolve(fixture: Fixture, env: dict) -> dict:
    """Fills the placeholders that depend on the model or on an earlier run."""
    env = dict(env)
    if env.get("LLAMA_MOE_PROTECTED_SLOTS") == "max":
        env["LLAMA_MOE_PROTECTED_SLOTS"] = str(min(fixture.bank, fixture.info["n_expert"], 1024) - 15)
    if env.get("LLAMA_MOE_VRAM_EXPERT_MIB") == "budget":
        env["LLAMA_MOE_VRAM_EXPERT_MIB"] = str(fixture.partial_budget(env))
    return env


def check_arch(arch: str, bin_dir: Path, tmp: Path, generator) -> list[str]:
    fixture = Fixture(arch, bin_dir, tmp, generator)
    expected, _ = fixture.completion(None, streaming=False)
    fixture.device_slots = "device slots on " in fixture.completion(STREAMING)[1]
    log(f"{arch}: plain GGUF: {expected.strip()!r}")
    if len(set(expected[len(expected) // 2:])) < 5:
        fixture.failures.append(f"{arch}: plain output is too repetitive to test routing: {expected!r}")

    def compare(name: str, env: dict, expect: str | None = None) -> str:
        env = resolve(fixture, env)
        try:
            text, stderr = fixture.completion(env)
        except RuntimeError as error:
            fixture.failures.append(f"{arch} {name}: {error}")
            log(f"FAIL {arch}: {name}: crashed")
            return ""
        row = fixture.check_counters(name, stderr, env)
        ok = text == expected
        if not ok:
            fixture.failures.append(f"{arch} {name}: output differs\n  expected {expected!r}\n  got      {text!r}")
        if expect:
            match = re.search(expect, stderr)
            if not match:
                ok = False
                fixture.failures.append(f"{arch} {name}: log does not match {expect!r}")
            elif "below the minimum" in expect:
                fixture.minimum_mib = int(match.group(1))
        tier = f" ram_hits={row.get('ram_hits')} ram_misses={row.get('ram_misses')}" if row.get("ram_hits") is not None else ""
        log(f"{'PASS' if ok else 'FAIL'} {arch}: {name} (decode_miss={row.get('decode_miss')}{tier})")
        if VERBOSE:
            log("\n".join(line for line in stderr.splitlines() if "[moeshift]" in line or " W " in line or " E " in line))
        return stderr

    # Negative control: wrong expert bytes must change the text.
    skipped, _ = fixture.completion({**STREAMING, "LLAMA_MOE_SKIP_READ": "1"})
    if skipped == expected:
        fixture.failures.append(f"{arch}: LLAMA_MOE_SKIP_READ=1 did not change the output; the test cannot see expert errors")
    log(f"{'PASS' if skipped != expected else 'FAIL'} {arch}: skipped reads change the output")

    for name, env, expect in completion_cases():
        compare(name, env, expect)

    # Usage profile: record a sweep, convert it with hotness.py, prewarm from it.
    sweep, table = fixture.dir / "sweep.txt", fixture.dir / "prewarm.txt"
    compare("sweep recording", {**STREAMING, "LLAMA_MOE_SWEEP": str(sweep)})
    run([sys.executable, str(HOTNESS), str(sweep), "--out", str(table)])
    compare("prewarm", {**STREAMING, "LLAMA_MOE_PREWARM": str(table)}, r"prewarm: \S+ \d+ \S+ -> \S+ \d+ / \S+ \d+ / \S+ [1-9]")
    if not METAL:
        for mib in ("0", "1", "64"):
            # The 0 MiB tier has no room beyond its staging entries; the larger ones take the overflow.
            compare(f"forced upload, prewarm, RAM tier {mib} MiB",
                    {**STREAMING, **FORCE, "LLAMA_MOE_PREWARM": str(table), "LLAMA_MOE_RAM_CACHE_MIB": mib},
                    r"prewarm: VRAM windows \d+, RAM tier 0 of \d+ ids beyond them \(no room" if mib == "0"
                    else r"prewarm: VRAM windows \d+, RAM tier [1-9]\d* of \d+ ids beyond them \(read")
        # Per-layer VRAM split by the table's use counts, at a partial budget and with room for every slot.
        split = {**STREAMING, **FORCE, "LLAMA_MOE_PREWARM": str(table), "LLAMA_MOE_VRAM_LAYER_SPLIT": "1",
                 "LLAMA_MOE_RAM_CACHE_MIB": "1"}
        compare("forced upload, per-layer VRAM split", {**split, "LLAMA_MOE_VRAM_EXPERT_MIB": "budget"},
                r"LLAMA_MOE_VRAM_LAYER_SPLIT: protected slots per (?:layer|visit) min \d+, median \d+, max \d+ "
                r"\(uniform [1-9]\d*\) .* predicted decode hit share [\d.]+% \(uniform [\d.]+%\)")
        compare("forced upload, per-layer VRAM split at the limit", {**split, "LLAMA_MOE_VRAM_EXPERT_MIB": "100000"},
                r"LLAMA_MOE_VRAM_LAYER_SPLIT: protected slots per (?:layer|visit) .* predicted decode hit share "
                r"([\d.]+)% \(uniform \1%\)")
        # Section 7c of WINDOWS_TEST.md: the split with pipelined uploads, including the prewarm reads.
        compare("forced upload, per-layer VRAM split + upload pipeline",
                {**split, "LLAMA_MOE_VRAM_EXPERT_MIB": "budget", "LLAMA_MOE_UPLOAD_PIPELINE": "1"},
                r"(?s)LLAMA_MOE_VRAM_LAYER_SPLIT: protected slots per .*upload pipeline depth 2 \(.*prewarm: VRAM windows")
        # A table without counts (older hotness.py) keeps the uniform count.
        old_table = fixture.dir / "prewarm-ids.txt"
        old_table.write_text(re.sub(r" uses=\d+ counts=[\d,]+", "", table.read_text()))
        compare("forced upload, per-layer VRAM split, table without counts",
                {**split, "LLAMA_MOE_PREWARM": str(old_table), "LLAMA_MOE_VRAM_EXPERT_MIB": "budget"},
                r"LLAMA_MOE_VRAM_LAYER_SPLIT: no use counts in .*; [1-9]\d* protected slots per window")

    # One worker process, three requests: A, B, A.
    # LLAMA_KV_GROW as the worker sets it for expert streaming.
    plain, _ = fixture.worker({"LLAMA_KV_GROW": "1"}, False, [PROMPT, PROMPT_B, PROMPT])
    if plain[0] != plain[2]:
        fixture.failures.append(f"{arch}: plain worker is not deterministic across requests")
    # Without Metal the worker streams experts only into device slots (forced on the CPU backend).
    worker_cases = [("worker", STREAMING)] if METAL or fixture.device_slots else []
    if not METAL:
        worker_cases += [("worker, forced upload, RAM tier 64 MiB", {**STREAMING, **FORCE, "LLAMA_MOE_RAM_CACHE_MIB": "64"}),
                         ("worker, forced upload, RAM tier 0 MiB", {**STREAMING, **FORCE, "LLAMA_MOE_RAM_CACHE_MIB": "0"}),
                         ("worker, forced upload, prewarm", {**STREAMING, **FORCE, "LLAMA_MOE_RAM_CACHE_MIB": "1",
                                                            "LLAMA_MOE_PREWARM": str(table)}),
                         ("worker, forced upload, per-layer VRAM split",
                          {**STREAMING, **FORCE, "LLAMA_MOE_RAM_CACHE_MIB": "64", "LLAMA_MOE_PREWARM": str(table),
                           "LLAMA_MOE_VRAM_LAYER_SPLIT": "1", "LLAMA_MOE_VRAM_EXPERT_MIB": "budget"}),
                         ("worker, forced upload, per-layer split + upload pipeline",
                          {**STREAMING, **FORCE, "LLAMA_MOE_RAM_CACHE_MIB": "64", "LLAMA_MOE_PREWARM": str(table),
                           "LLAMA_MOE_VRAM_LAYER_SPLIT": "1", "LLAMA_MOE_VRAM_EXPERT_MIB": "budget",
                           "LLAMA_MOE_UPLOAD_PIPELINE": "1"})]
    for name, env in worker_cases:
        env = resolve(fixture, env)
        try:
            texts, worker_log = fixture.worker(env, True, [PROMPT, PROMPT_B, PROMPT])
        except RuntimeError as error:
            fixture.failures.append(f"{arch} {name}: {error}")
            log(f"FAIL {arch}: {name}: crashed")
            continue
        ok = texts == plain
        if not ok:
            fixture.failures.append(f"{arch} {name}: output differs from the plain worker\n  expected {plain!r}\n  got      {texts!r}")
        rows = [row for row in totals(worker_log) if row["kind"] == "decode"]
        steps = N_PREDICT - 1
        ends = {row["decode_steps"]: row for row in rows if row["decode_steps"] % steps == 0}
        problems = []
        if sorted(ends) != [steps, 2 * steps, 3 * steps]:
            problems.append(f"no total[decode] line at each request end: {sorted(ends)}")
        elif env.get("LLAMA_MOE_RAM_CACHE_MIB") == "64":
            # The third request repeats the first: every expert it needs is in the RAM tier.
            if ends[3 * steps]["ram_misses"] != ends[2 * steps]["ram_misses"]:
                problems.append(f"repeated prompt missed the RAM tier: ram_misses {ends[2 * steps]['ram_misses']} -> "
                                f"{ends[3 * steps]['ram_misses']}")
            if ends[3 * steps]["ram_hits"] <= ends[2 * steps]["ram_hits"]:
                problems.append("repeated prompt without RAM tier hits")
        if problems:
            ok = False
            fixture.failures.append(f"{arch} {name}: counters: " + "; ".join(problems))
        log(f"{'PASS' if ok else 'FAIL'} {arch}: {name} (3 requests)")
        if VERBOSE:
            log("\n".join(line for line in worker_log.splitlines() if "total[" in line or "adaptive" in line))
    return fixture.failures


def main() -> int:
    global VERBOSE
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("build", type=Path, help="CMake build directory or its bin/")
    parser.add_argument("--arch", action="append", help="architecture to test (default: all the generator supports)")
    parser.add_argument("-v", "--verbose", action="store_true", help="print the expert diagnostics of every run")
    parser.add_argument("--keep", type=Path, help="write models and logs here instead of a temporary directory")
    args = parser.parse_args()
    VERBOSE = args.verbose
    bin_dir = args.build / "bin" if (args.build / "bin" / "llama-completion").exists() else args.build
    for binary in ("llama-completion", "moeshift"):
        if not (bin_dir / binary).exists() and not (bin_dir / (binary + ".exe")).exists():
            parser.error(f"{bin_dir / binary} not found; build llama-completion and moeshift")
    generator = load_generator()
    archs = args.arch or list(generator.ARCHS)
    failures = []
    with tempfile.TemporaryDirectory(prefix="moeshift-e2e-") as tmp:
        root = args.keep or Path(tmp)
        root.mkdir(parents=True, exist_ok=True)
        if METAL:
            log("Metal build: forced-upload cases skipped (the switch is ignored on Metal)")
        for arch in archs:
            failures += check_arch(arch, bin_dir.resolve(), root, generator)
    if failures:
        print("\n".join(["", f"{len(failures)} failure(s):"] + failures), file=sys.stderr)
        return 1
    log(f"all expert streaming cases match plain loading ({', '.join(archs)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
