#!/usr/bin/env python3
"""Measure a running MoEShift server and dump fixed outputs for cross-platform comparison.

Standard library only (psutil is used when it is already installed). The server must already be
running; this script never starts or stops it. Results go to ./results/ (ignored by Git).

    python tools/moe/bench.py perf --config my-config.json --server-log server.log --backend hip
    python tools/moe/bench.py correctness --label windows-hip
    python tools/moe/bench.py compare results/A-correctness.json results/B-correctness.json

perf:        synthetic prompts of about 4k, 16k and 32k tokens, temperature 0, fixed output length.
             Records server timings, streaming time to first token, peak RAM/VRAM of the server
             processes, expert cache statistics parsed from the server log, and system details.
correctness: fixed prompts at temperature 0; outputs are saved for diffing between machines.
compare:     reports per-prompt equality and the first point where two correctness dumps differ.
"""
from __future__ import annotations

import argparse
import difflib
from datetime import datetime, timezone
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = 1
DEFAULT_SIZES = (4096, 16384, 32768)
DEFAULT_PROCESSES = ("moeshift", "llama-server")
# Calibrated with llama-tokenize and models/ggml-vocab-qwen35.gguf: targets 4096/16384/32768 give
# 3890/16009/33030 content tokens. Reports use the server's own prompt_n, not this estimate.
TOKENS_PER_WORD = 1.55

# ---------------------------------------------------------------------------------------------
# Prompts

WORDS = (
    "river stone lantern harbor quiet meadow signal copper window garden engine paper winter "
    "market bridge forest letter silver morning valley station ladder orchard canvas thunder "
    "pocket circle anchor island candle mirror basket hammer violet desert shadow pillow "
    "ribbon tunnel castle feather rocket marble cotton helmet jungle kettle magnet needle "
    "pepper puzzle saddle timber tower velvet wagon yellow zipper blanket button cabinet "
    "carpet compass cushion dragon falcon glacier honey jacket kitchen lemon meteor napkin "
    "ocean parrot quartz rabbit salmon tablet umbrella village walnut almond beacon cedar "
    "dolphin ember fossil granite harvest iris juniper kayak lagoon maple nectar olive "
    "pebble quill raven saffron tulip urchin vapor willow yarrow zephyr amber bramble "
    "clover dune elm fern grove heron ivory jade kelp lilac moss north opal pine reed sage "
    "thistle umber vine wren"
).split()
VERBS = ("carried", "found", "moved", "painted", "counted", "measured", "opened", "repaired",
         "followed", "described", "collected", "noticed", "placed", "checked", "weighed", "sorted")
LINKS = ("near", "behind", "under", "beside", "above", "beyond", "inside", "around")


class Lcg:
    """64-bit LCG: identical sequences on every platform and Python version."""

    def __init__(self, seed: int):
        self.state = seed & (2**64 - 1)

    def below(self, n: int) -> int:
        self.state = (self.state * 6364136223846793005 + 1442695040888963407) & (2**64 - 1)
        return (self.state >> 33) % n


def synthetic_text(n_words: int, seed: int = 42) -> str:
    rng = Lcg(seed)
    sentences = []
    count = 0
    note = 1
    while count < n_words:
        words = [WORDS[rng.below(len(WORDS))] for _ in range(3 + rng.below(4))]
        sentence = (f"Note {note}: the {words[0]} {VERBS[rng.below(len(VERBS))]} the {words[1]} "
                    f"{LINKS[rng.below(len(LINKS))]} the {' '.join(words[2:])}.")
        sentences.append(sentence)
        count += len(sentence.split())
        note += 1
    return " ".join(sentences)


def perf_prompt(target_tokens: int) -> str:
    body = synthetic_text(max(16, round(target_tokens / TOKENS_PER_WORD) - 40))
    return ("The following notes are synthetic test data.\n\n" + body +
            "\n\nWrite a long, detailed story that uses as many of the objects from the notes as possible.")


CORRECTNESS_PROMPTS = (
    ("arithmetic", "What is 17 multiplied by 23? Answer with the number and one sentence showing the steps."),
    ("python", "Write a Python function `is_prime(n)` that returns True for prime numbers. Only output the code."),
    ("facts", "List the planets of the solar system in order from the Sun, one per line."),
    ("swedish", "Translate into Swedish: 'The seminar group meets on Tuesday to review the draft report.'"),
    ("json", 'Return a JSON object with keys "city" and "country" for the capital of Sweden. Output only JSON.'),
    ("reasoning", "A train leaves at 09:40 and arrives at 13:15. How long is the journey? Explain briefly."),
    ("summary", "Summarize in two sentences why solid-state drives are faster than hard disk drives."),
    ("retrieval", synthetic_text(1500, seed=7) +
     "\n\nWhich object is mentioned in Note 3? Answer with the full text of Note 3 only."),
)

# ---------------------------------------------------------------------------------------------
# HTTP


class Server:
    def __init__(self, base_url: str, timeout: float):
        parts = urlsplit(base_url.rstrip("/"))
        if parts.scheme != "http" or not parts.hostname:
            raise ValueError("--base-url must be an http:// URL, for example http://127.0.0.1:8080/v1")
        self.host = parts.hostname
        self.port = parts.port or 80
        self.prefix = parts.path
        self.timeout = timeout

    def connection(self) -> http.client.HTTPConnection:
        return http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)

    def get(self, path: str) -> dict:
        connection = self.connection()
        try:
            connection.request("GET", self.prefix + path)
            response = connection.getresponse()
            body = response.read()
            if response.status != 200:
                raise ValueError(f"GET {path} returned HTTP {response.status}")
            return json.loads(body)
        finally:
            connection.close()

    def chat(self, payload: dict) -> dict:
        connection = self.connection()
        try:
            connection.request("POST", self.prefix + "/chat/completions", body=json.dumps(payload),
                               headers={"Content-Type": "application/json"})
            response = connection.getresponse()
            body = response.read()
            if response.status != 200:
                raise ValueError(f"chat/completions returned HTTP {response.status}: {body[:300]!r}")
            return json.loads(body)
        finally:
            connection.close()

    def stream(self, payload: dict) -> dict:
        """Stream a chat completion; return client timings, server timings and the text."""
        connection = self.connection()
        start = time.perf_counter()
        first_event = first_token = last_token = None
        n_chunks = 0
        text = []
        timings = usage = finish = None
        try:
            connection.request("POST", self.prefix + "/chat/completions",
                               body=json.dumps({**payload, "stream": True,
                                                "stream_options": {"include_usage": True}}),
                               headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
            response = connection.getresponse()
            if response.status != 200:
                raise ValueError(f"chat/completions returned HTTP {response.status}: {response.read()[:300]!r}")
            for raw in response:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                now = time.perf_counter()
                first_event = first_event or now
                event = json.loads(data)
                if "error" in event:
                    raise ValueError(f"server error: {event['error']}")
                timings = event.get("timings", timings)
                usage = event.get("usage") or usage
                for choice in event.get("choices", []):
                    delta = choice.get("delta") or {}
                    piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                    if piece:
                        first_token = first_token or now
                        last_token = now
                        n_chunks += 1
                        text.append(piece)
                    finish = choice.get("finish_reason") or finish
        finally:
            connection.close()
        end = time.perf_counter()
        ms = lambda t: None if t is None else (t - start) * 1000  # noqa: E731
        client_decode = None
        if first_token and last_token and n_chunks > 1 and last_token > first_token:
            client_decode = (n_chunks - 1) / (last_token - first_token)
        return {"wall_ms": ms(end), "first_event_ms": ms(first_event), "ttft_ms": ms(first_token),
                "content_chunks": n_chunks, "client_decode_chunks_per_second": client_decode,
                "timings": timings, "usage": usage, "finish_reason": finish, "text": "".join(text)}


def pick_model(server: Server, model: str | None) -> str:
    if model:
        return model
    data = server.get("/models").get("data") or []
    if not data:
        raise ValueError("the server lists no models; pass --model")
    return data[0]["id"]


def base_payload(model: str, max_tokens: int) -> dict:
    return {"model": model, "temperature": 0, "seed": 42, "max_tokens": max_tokens,
            "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}

# ---------------------------------------------------------------------------------------------
# System information and memory sampling


def run(command: list[str], timeout: float = 20) -> str | None:
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout,
                                encoding="utf-8", errors="replace")
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout if result.returncode == 0 else None


def powershell(script: str, timeout: float = 30):
    exe = shutil.which("pwsh") or shutil.which("powershell")
    if exe is None:
        return None
    out = run([exe, "-NoProfile", "-NonInteractive", "-Command",
               "$ProgressPreference='SilentlyContinue'; " + script + " | ConvertTo-Json -Compress -Depth 4"], timeout)
    try:
        return json.loads(out) if out and out.strip() else None
    except json.JSONDecodeError:
        return None


def as_list(value):
    return [] if value is None else value if isinstance(value, list) else [value]


def git_info() -> dict:
    head = run(["git", "-C", str(ROOT), "rev-parse", "HEAD"])
    status = run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"])
    return {"commit": head.strip() if head else None,
            "dirty": bool(status.strip()) if status is not None else None}


def system_info() -> dict:
    info = {"platform": platform.platform(), "machine": platform.machine(),
            "processor": platform.processor(), "python": platform.python_version()}
    if os.name == "nt":
        # CIM class and property names are not localized, unlike performance counter paths.
        info["gpus"] = as_list(powershell(
            "Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion,DriverDate,AdapterRAM"))
        info["amd_software"] = powershell(
            "Get-ItemProperty 'HKLM:\\SOFTWARE\\AMD\\CN' -ErrorAction SilentlyContinue | "
            "Select-Object RadeonSoftwareVersion,DriverVersion,RadeonSoftwareEdition")
        memory = powershell("Get-CimInstance Win32_ComputerSystem | Select-Object TotalPhysicalMemory")
        info["ram_bytes"] = (memory or {}).get("TotalPhysicalMemory")
        info["hip_path"] = os.environ.get("HIP_PATH")
    elif sys.platform == "darwin":
        info["chip"] = (run(["sysctl", "-n", "machdep.cpu.brand_string"]) or "").strip() or None
        ram = run(["sysctl", "-n", "hw.memsize"])
        info["ram_bytes"] = int(ram) if ram and ram.strip().isdigit() else None
    else:
        try:
            meminfo = Path("/proc/meminfo").read_text()
            info["ram_bytes"] = int(re.search(r"MemTotal:\s+(\d+) kB", meminfo)[1]) * 1024
        except (OSError, TypeError):
            info["ram_bytes"] = None
        version = Path("/opt/rocm/.info/version")
        info["rocm_version"] = version.read_text().strip() if version.is_file() else None
        info["gpus"] = rocm_smi_json("--showproductname")
    return info


def rocm_smi_json(*args):
    exe = shutil.which("rocm-smi")
    out = run([exe, *args, "--json"]) if exe else None
    try:
        return json.loads(out) if out else None
    except json.JSONDecodeError:
        return None


def norm_name(name: str) -> str:
    name = name.lower()
    return name[:-4] if name.endswith(".exe") else name


class Sampler(threading.Thread):
    """Poll RAM and VRAM of the server processes; keep the peaks."""

    def __init__(self, names: tuple[str, ...], interval: float):
        super().__init__(daemon=True)
        self.names = {norm_name(name) for name in names}
        self.interval = interval
        self.stop_event = threading.Event()
        self.peak_ram = 0
        self.peak_vram = 0
        self.peak_adapter_vram = 0
        self.lifetime_peak_ram = 0
        self.samples = 0
        self.pids: set[int] = set()
        self.ram_method = self.vram_method = None
        self.errors: list[str] = []
        try:
            import psutil  # type: ignore  # optional, only if already installed
            self.psutil = psutil
        except ImportError:
            self.psutil = None

    def run(self) -> None:
        while True:
            try:
                self.sample()
            except Exception as error:  # noqa: BLE001 - sampling must never break a measurement
                if len(self.errors) < 5:
                    self.errors.append(repr(error))
            if self.stop_event.wait(self.interval):
                break

    def finish(self) -> dict:
        self.stop_event.set()
        self.join()
        try:
            self.sample()  # one final reading, including lifetime peak working set on Windows
        except Exception as error:  # noqa: BLE001
            self.errors.append(repr(error))
        return {"ram_method": self.ram_method, "vram_method": self.vram_method, "samples": self.samples,
                "pids": sorted(self.pids), "peak_ram_bytes": self.peak_ram or None,
                "lifetime_peak_working_set_bytes": self.lifetime_peak_ram or None,
                "peak_vram_process_bytes": self.peak_vram or None,
                "peak_vram_adapter_bytes": self.peak_adapter_vram or None,
                "errors": self.errors}

    def sample(self) -> None:
        self.samples += 1
        if os.name == "nt":
            self.sample_windows()
        else:
            self.sample_posix()

    def note(self, ram: int, lifetime: int = 0) -> None:
        self.peak_ram = max(self.peak_ram, ram)
        self.lifetime_peak_ram = max(self.lifetime_peak_ram, lifetime)

    def sample_windows(self) -> None:
        names = ",".join(f"'{name}'" for name in sorted(self.names))
        data = powershell(
            "$p = @(Get-Process -Name " + names + " -ErrorAction SilentlyContinue); "
            "$ids = @($p | ForEach-Object { $_.Id }); "
            "$g = @(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory "
            "-ErrorAction SilentlyContinue | Where-Object { $_.Name -match '^pid_(\\d+)_' -and "
            "$ids -contains [int]$Matches[1] } | ForEach-Object { [double]$_.DedicatedUsage }); "
            "$a = @(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory "
            "-ErrorAction SilentlyContinue | ForEach-Object { [double]$_.DedicatedUsage }); "
            "[pscustomobject]@{ procs = @($p | Select-Object Id,WorkingSet64,PeakWorkingSet64); "
            "vram = ($g | Measure-Object -Sum).Sum; adapter = ($a | Measure-Object -Maximum).Maximum; "
            "vram_n = $g.Count }")
        if data is None:
            raise RuntimeError("PowerShell sampling failed")
        procs = as_list(data.get("procs"))
        self.pids.update(int(p["Id"]) for p in procs)
        self.ram_method = "Get-Process WorkingSet64"
        self.note(sum(int(p.get("WorkingSet64") or 0) for p in procs),
                  sum(int(p.get("PeakWorkingSet64") or 0) for p in procs))
        if data.get("vram_n"):
            self.vram_method = "CIM GPUProcessMemory.DedicatedUsage (per process)"
            self.peak_vram = max(self.peak_vram, int(data.get("vram") or 0))
        if data.get("adapter") is not None:
            self.peak_adapter_vram = max(self.peak_adapter_vram, int(data["adapter"]))
            self.vram_method = self.vram_method or "CIM GPUAdapterMemory.DedicatedUsage (whole GPU)"

    def sample_posix(self) -> None:
        if self.psutil is not None:
            total = 0
            for proc in self.psutil.process_iter(["name", "pid"]):
                if norm_name(proc.info["name"] or "") in self.names:
                    try:
                        total += proc.memory_info().rss
                        self.pids.add(proc.info["pid"])
                    except self.psutil.Error:
                        pass
            self.ram_method = "psutil rss"
            self.note(total)
        elif Path("/proc").is_dir():
            total = lifetime = 0
            for entry in Path("/proc").iterdir():
                if not entry.name.isdigit():
                    continue
                try:
                    if norm_name((entry / "comm").read_text().strip()) not in self.names:
                        continue
                    status = (entry / "status").read_text()
                except OSError:
                    continue
                self.pids.add(int(entry.name))
                rss = re.search(r"VmRSS:\s+(\d+) kB", status)
                hwm = re.search(r"VmHWM:\s+(\d+) kB", status)
                total += int(rss[1]) * 1024 if rss else 0
                lifetime += int(hwm[1]) * 1024 if hwm else 0
            self.ram_method = "/proc VmRSS (VmHWM for lifetime peak)"
            self.note(total, lifetime)
        else:
            out = run(["ps", "-A", "-o", "pid=,rss=,comm="]) or ""
            total = 0
            for line in out.splitlines():
                parts = line.split(None, 2)
                if len(parts) == 3 and norm_name(Path(parts[2]).name) in self.names:
                    self.pids.add(int(parts[0]))
                    total += int(parts[1]) * 1024
            self.ram_method = "ps rss"
            self.note(total)
        smi = rocm_smi_json("--showmeminfo", "vram")
        if smi:
            used = [int(card.get("VRAM Total Used Memory (B)", 0)) for card in smi.values() if isinstance(card, dict)]
            if used:
                self.vram_method = "rocm-smi VRAM Total Used Memory (whole GPU)"
                self.peak_adapter_vram = max(self.peak_adapter_vram, max(used))

# ---------------------------------------------------------------------------------------------
# Server log: backend lines and expert cache statistics

BACKEND_RE = re.compile(r"ggml_cuda_init|ROCm|HIP|gfx\d+|ggml_metal|Metal|ggml_vulkan|Vulkan|"
                        r"using device|offloaded \d+/\d+ layers", re.I)
DECODE_RE = re.compile(r"\[moeshift\] decode #(\d+) .*?\bmiss=(\d+) hit=(\d+) .*?\breadall=([\d.]+)MiB "
                       r".*?\bspan=(\d+)")
STEP_RE = re.compile(r"\[moeshift\] (decode|prefill) #\d+ ")
TOTAL_RE = re.compile(r"\[moeshift\] total\[(\w+)\]: miss=(\d+) bytes=([\d.]+) MiB pread=\S+"
                      r"(?: decode_steps=(\d+) decode_unique=(\d+) decode_miss=(\d+) bytes_all=([\d.]+) MiB)?"
                      r"(?: ram_hits=(\d+) ram_misses=(\d+))?")


def read_log(path: Path, offset: int = 0) -> tuple[str, int]:
    data = path.read_bytes()
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16", "replace")[offset:], len(data.decode("utf-16", "replace"))
    text = data.decode("utf-8", "replace")
    return text[offset:], len(text)


def backend_lines(log: Path | None) -> list[str]:
    if log is None or not log.is_file():
        return []
    text, _ = read_log(log)
    seen = []
    for line in text.splitlines():
        if BACKEND_RE.search(line) and "[moeshift]" not in line and line.strip() not in seen:
            seen.append(line.strip()[:200])
            if len(seen) >= 12:
                break
    return seen


def moe_stats(text: str) -> dict:
    """Expert statistics from `LLAMA_MOE_QUIET=0` diagnostics logged during one request.

    Preferred: the cumulative `total[decode]` counters (decode_steps, decode_unique, decode_miss,
    bytes_all, and ram_hits/ram_misses on discrete GPUs). Differences between the first and last
    such line of the request give an exact hit rate and NVMe bytes per decode step for the steps
    in between; `bytes_all` includes prefetch reads.

    Fallback for builds without those counters: the throttled per-step decode lines (steps 1-8,
    then every 32nd). `miss`/`hit` describe the logged step only, and `readall` covers reads since
    the previous logged line; only decode lines that follow a decode line count for bytes.
    """
    hits = misses = 0
    read_mib = 0.0
    steps = 0
    lines = 0
    previous = None
    decode_totals = []
    for line in text.splitlines():
        step = STEP_RE.search(line)
        if step:
            match = DECODE_RE.search(line)
            if match:
                lines += 1
                misses += int(match[2])
                hits += int(match[3])
                if previous == "decode":
                    read_mib += float(match[4])
                    steps += int(match[5])
            previous = step[1]
        total = TOTAL_RE.search(line)
        if total and total[1] == "decode" and total[4] is not None:
            decode_totals.append([int(total[4]), int(total[5]), int(total[6]), float(total[7]),
                                  None if total[8] is None else int(total[8]),
                                  None if total[9] is None else int(total[9])])
    if len(decode_totals) >= 2 and decode_totals[-1][0] > decode_totals[0][0]:
        first, last = decode_totals[0], decode_totals[-1]
        d_steps, d_unique, d_miss = last[0] - first[0], last[1] - first[1], last[2] - first[2]
        result = {"available": True, "method": "total-counters", "decode_steps_covered": d_steps,
                  "hit_rate": 1 - d_miss / d_unique if d_unique else None,
                  "decode_unique": d_unique, "decode_miss": d_miss,
                  "read_bytes_per_token": (last[3] - first[3]) * 1048576 / d_steps,
                  "ram_tier_hit_rate": None}
        if first[4] is not None and last[4] is not None:
            d_hits, d_ram_miss = last[4] - first[4], last[5] - first[5]
            result["ram_tier_hits"], result["ram_tier_misses"] = d_hits, d_ram_miss
            if d_hits + d_ram_miss:
                result["ram_tier_hit_rate"] = d_hits / (d_hits + d_ram_miss)
        return result
    if not lines:
        return {"available": False}
    return {"available": True, "method": "sampled-steps", "decode_lines": lines,
            "hit_rate": hits / (hits + misses) if hits + misses else None,
            "sampled_hits": hits, "sampled_misses": misses,
            "read_bytes_per_token": read_mib * 1048576 / steps if steps else None,
            "decode_steps_covered": steps}

# ---------------------------------------------------------------------------------------------
# Reports


def output_paths(out_dir: Path, label: str, kind: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", label).strip("-") or "run"
    base = out_dir / f"{stamp}-{safe}-{kind}"
    return base.with_suffix(".json"), base.with_suffix(".md")


def write_json(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, allow_nan=False, ensure_ascii=False)
        handle.write("\n")


def config_info(path: Path | None, model: str) -> dict | None:
    if path is None:
        return None
    raw = path.read_bytes()
    info = {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}
    try:
        config = json.loads(raw)
        info["profile"] = (config.get("models") or {}).get(model)
        info["root"] = {key: value for key, value in config.items() if key != "models"}
    except (json.JSONDecodeError, AttributeError):
        info["profile"] = None
    return info


def fmt(value, scale=1.0, digits=1, unit=""):
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "n/a"
    return f"{value / scale:.{digits}f}{unit}"


def perf_markdown(report: dict) -> str:
    env = report["environment"]
    gpu = "; ".join(f"{g.get('Name')} (driver {g.get('DriverVersion')})" for g in env["system"].get("gpus") or []
                    if isinstance(g, dict) and g.get("Name")) or "n/a"
    lines = [f"# MoEShift measurement: {report['label']}", "",
             f"- Time (UTC): {report['created_utc']}",
             f"- Model: `{report['model']}`; backend: {env['backend']}",
             f"- Commit: `{env['git']['commit']}`{' (modified)' if env['git']['dirty'] else ''}",
             f"- Config: {Path(env['config']['path']).name if env['config'] else 'not given'}",
             f"- System: {env['system']['platform']}; GPU: {gpu}",
             f"- Output tokens per run: {report['max_tokens']} (ignore_eos); runs: {report['runs']} "
             f"after {report['warmup']} warmup", "",
             "| Target | Prompt tok | Prompt tok/s | TTFT s | Decode tok/s | Hit rate | RAM tier hit "
             "| NVMe MiB/tok | Peak RAM GB | Peak VRAM GB |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for item in report["results"]:
        m = item["median"]
        moe = item.get("moe_last_run") or {}
        mem = item["memory"]
        vram = mem.get("peak_vram_process_bytes") or mem.get("peak_vram_adapter_bytes")
        lines.append(
            f"| {item['target_tokens']} | {fmt(m.get('prompt_n'), digits=0)} | {fmt(m.get('prompt_per_second'))} "
            f"| {fmt(m.get('ttft_ms'), 1000, 2)} | {fmt(m.get('predicted_per_second'), digits=2)} "
            f"| {fmt(moe.get('hit_rate'), 0.01, 1, '%')} | {fmt(moe.get('ram_tier_hit_rate'), 0.01, 1, '%')} "
            f"| {fmt(moe.get('read_bytes_per_token'), 1048576, 1)} "
            f"| {fmt(mem.get('peak_ram_bytes'), 1e9, 2)} | {fmt(vram, 1e9, 2)} |")
    lines += ["", "Medians of the measured runs. Hit rate and NVMe reads come from `LLAMA_MOE_QUIET=0` "
              "server-log diagnostics of the last measured run (exact decode counters where the build has "
              "them, otherwise sampled steps; see `method` in the JSON); `n/a` means no log was given "
              "or the diagnostics were off. VRAM is per process where Windows reports it, otherwise "
              "whole-GPU. See the JSON file for every run and method.", ""]
    return "\n".join(lines)


def perf(args) -> int:
    server = Server(args.base_url, args.timeout)
    model = pick_model(server, args.model)
    log = Path(args.server_log) if args.server_log else None
    if log is not None and not log.is_file():
        raise ValueError(f"server log not found: {log}")
    label = args.label or model
    json_path, md_path = output_paths(Path(args.out_dir), label, "perf")
    environment = {"backend": args.backend, "backend_log_lines": backend_lines(log), "git": git_info(),
                   "config": config_info(Path(args.config) if args.config else None, model),
                   "system": system_info(), "base_url": args.base_url, "note": args.note}
    report = {"schema_version": SCHEMA, "kind": "perf", "label": label, "model": model,
              "created_utc": datetime.now(timezone.utc).isoformat(), "max_tokens": args.max_tokens,
              "runs": args.runs, "warmup": args.warmup, "tokens_per_word": TOKENS_PER_WORD,
              "environment": environment, "results": []}
    for target in args.sizes:
        prompt = perf_prompt(target)
        payload = {**base_payload(model, args.max_tokens), "ignore_eos": True,
                   "messages": [{"role": "user", "content": prompt}]}
        sampler = Sampler(tuple(args.process_name), args.sample_interval)
        sampler.start()
        runs = []
        moe = None
        try:
            for index in range(args.warmup + args.runs):
                warm = index < args.warmup
                print(f"{target} tokens: {'warmup' if warm else 'run'} "
                      f"{index + 1 - (0 if warm else args.warmup)}", flush=True)
                offset = read_log(log)[1] if log else 0
                result = server.stream(payload)
                result.pop("text")
                if log:
                    moe = moe_stats(read_log(log, offset)[0])
                    result["moe"] = moe
                timings = result.get("timings") or {}
                if timings.get("cache_n"):
                    raise ValueError("the server reused a cached prompt; measurements would be invalid")
                result["warmup"] = warm
                runs.append(result)
                print(f"  prompt {timings.get('prompt_n')} tok at {fmt(timings.get('prompt_per_second'))} tok/s, "
                      f"TTFT {fmt(result['ttft_ms'], 1000, 2)} s, decode "
                      f"{fmt(timings.get('predicted_per_second'), digits=2)} tok/s", flush=True)
        finally:
            memory = sampler.finish()
        measured = [r for r in runs if not r["warmup"]]

        def median(values):
            values = [v for v in values if isinstance(v, (int, float))]
            return statistics.median(values) if values else None

        summary = {key: median([(r.get("timings") or {}).get(key) for r in measured])
                   for key in ("prompt_n", "prompt_per_second", "predicted_n", "predicted_per_second")}
        summary.update({key: median([r.get(key) for r in measured]) for key in ("ttft_ms", "wall_ms")})
        report["results"].append({"target_tokens": target,
                                  "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                                  "runs": runs, "median": summary, "memory": memory, "moe_last_run": moe})
    write_json(json_path, report)
    md_path.write_text(perf_markdown(report), encoding="utf-8")
    print(f"wrote {json_path}\nwrote {md_path}")
    return 0


def correctness(args) -> int:
    server = Server(args.base_url, args.timeout)
    model = pick_model(server, args.model)
    label = args.label or model
    json_path, md_path = output_paths(Path(args.out_dir), label, "correctness")
    outputs = []
    for name, prompt in CORRECTNESS_PROMPTS:
        print(f"{name}…", flush=True)
        payload = {**base_payload(model, args.max_tokens), "stream": False,
                   "messages": [{"role": "user", "content": prompt}]}
        response = server.chat(payload)
        choice = response["choices"][0]
        message = choice.get("message") or {}
        outputs.append({"id": name, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                        "content": message.get("content") or "",
                        "reasoning_content": message.get("reasoning_content"),
                        "finish_reason": choice.get("finish_reason"), "usage": response.get("usage")})
    report = {"schema_version": SCHEMA, "kind": "correctness", "label": label, "model": model,
              "created_utc": datetime.now(timezone.utc).isoformat(), "max_tokens": args.max_tokens,
              "environment": {"backend": args.backend, "git": git_info(), "system": system_info(),
                              "note": args.note},
              "outputs": outputs}
    write_json(json_path, report)
    md = [f"# Correctness dump: {label}", "", f"Model `{model}`, backend {args.backend}, "
          f"commit `{report['environment']['git']['commit']}`", ""]
    for item in outputs:
        md += [f"## {item['id']}", "", "```text", item["content"], "```", ""]
    md_path.write_text("\n".join(md), encoding="utf-8")
    print(f"wrote {json_path}\nwrote {md_path}")
    return 0


def compare(args) -> int:
    reports = [json.loads(Path(path).read_text(encoding="utf-8")) for path in (args.a, args.b)]
    for report, path in zip(reports, (args.a, args.b)):
        if report.get("kind") != "correctness":
            raise ValueError(f"{path} is not a correctness dump")
    a, b = ({item["id"]: item for item in report["outputs"]} for report in reports)
    print(f"A: {reports[0]['label']} ({reports[0]['environment']['backend']})")
    print(f"B: {reports[1]['label']} ({reports[1]['environment']['backend']})")
    if reports[0]["model"] != reports[1]["model"] or reports[0]["max_tokens"] != reports[1]["max_tokens"]:
        print("warning: model or max_tokens differ")
    different = 0
    for name in sorted(set(a) | set(b)):
        left, right = a.get(name), b.get(name)
        if left is None or right is None:
            print(f"{name:12} missing in {'A' if left is None else 'B'}")
            different += 1
            continue
        if left["prompt_sha256"] != right["prompt_sha256"]:
            print(f"{name:12} different prompt text (script versions differ)")
            different += 1
            continue
        x, y = left["content"], right["content"]
        if x == y:
            print(f"{name:12} identical ({len(x)} chars)")
            continue
        different += 1
        prefix = len(os.path.commonprefix([x, y]))
        ratio = difflib.SequenceMatcher(None, x, y).ratio()
        print(f"{name:12} DIFFERENT: first difference at char {prefix} of {len(x)}/{len(y)}, "
              f"similarity {ratio:.3f}")
        if args.verbose:
            for line in difflib.unified_diff(x.splitlines(), y.splitlines(), "A", "B", lineterm=""):
                print("    " + line)
    print(f"{different} of {len(set(a) | set(b))} outputs differ")
    return 1 if different else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def common(sub):
        sub.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
        sub.add_argument("--model", help="model ID (default: first entry of /v1/models)")
        sub.add_argument("--label", help="name used in result file names (default: the model ID)")
        sub.add_argument("--backend", default="unknown", help="backend name to record, e.g. hip or metal")
        sub.add_argument("--note", help="free text stored with the results")
        sub.add_argument("--out-dir", default=str(ROOT / "results"))
        sub.add_argument("--timeout", type=float, default=1800, help="HTTP timeout in seconds")

    p = commands.add_parser("perf", help="speed, TTFT, memory and expert cache measurements")
    common(p)
    p.add_argument("--sizes", default=",".join(map(str, DEFAULT_SIZES)),
                   type=lambda s: [int(x) for x in s.split(",") if x.strip()],
                   help="approximate prompt sizes in tokens (default: 4096,16384,32768)")
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--config", help="JSON configuration used by the server (recorded with its SHA-256)")
    p.add_argument("--server-log", help="server stderr log; with LLAMA_MOE_QUIET=0 it provides expert statistics")
    p.add_argument("--process-name", action="append",
                   help=f"server process name to measure (repeatable; default: {', '.join(DEFAULT_PROCESSES)})")
    p.add_argument("--sample-interval", type=float, default=2.0, help="seconds between memory samples")
    p.set_defaults(func=perf)

    c = commands.add_parser("correctness", help="dump fixed temperature-0 outputs")
    common(c)
    c.add_argument("--max-tokens", type=int, default=128)
    c.set_defaults(func=correctness)

    d = commands.add_parser("compare", help="compare two correctness dumps")
    d.add_argument("a")
    d.add_argument("b")
    d.add_argument("-v", "--verbose", action="store_true", help="print a unified diff for each difference")
    d.set_defaults(func=compare)

    args = parser.parse_args()
    if getattr(args, "process_name", "unset") is None:
        args.process_name = list(DEFAULT_PROCESSES)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("interrupted; no report written", file=sys.stderr)
        return 130
    except (OSError, ValueError, KeyError, http.client.HTTPException) as error:
        print(f"bench: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
