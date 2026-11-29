#!/usr/bin/env python3
"""tools/moe/bench.py checks against an in-process fake server; no model needed.

    PYTHONDONTWRITEBYTECODE=1 python3 tests/test-moeshift-bench.py
"""
import hashlib
import http.server
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "tools/moe/bench.py"
sys.path.insert(0, str(ROOT / "tools/moe"))
import bench  # noqa: E402

# Same field order as flush_ubatch() and log_io() in src/llama-moe-slot.cpp.
DECODE = ("[moeshift] decode #{idx} tok=1 used=8 layers=40 unique/l=8 miss={miss} hit={hit} pack=40/40 nth=4 "
          "pread_wall=3ms pread_sum=5ms bytes=20MiB par=1.50 io=900MiB/s readall={mib}MiB calls=30 "
          "realio=700MiB/s span={span} pmgmt=0.5ms pfskip=0 pfwait=0/0.0ms pfread=10 pfpub=10 pfhit=5 "
          "pfpredict=0 pevsave=0 pevforced=0 pfcached=0 usedpf=3 runs=5 avg_run=1.2 max_run=3 zerocopy=50%")
PREFILL = DECODE.replace("decode #", "prefill #").replace("tok=1", "tok=512")
# log_io() with the cumulative decode counters and the discrete-GPU RAM tier.
TOTAL = ("[moeshift] total[decode]: miss={miss} bytes=4567.0 MiB pread=89ms decode_steps={steps} "
         "decode_unique={unique} decode_miss={dmiss} bytes_all={mib} MiB ram_hits={rh} ram_misses={rm}")


class Fake:
    def __init__(self, log: Path, cached=False, counters=True):
        self.log = log
        self.cached = cached
        self.counters = counters
        self.requests = []
        fake = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def reply(self, status, body, content_type="application/json"):
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/v1/models":
                    self.reply(200, b'{"object":"list","data":[{"id":"fake-moe"}]}')
                else:
                    self.reply(404, b"{}")

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append(body)
                text = "echo:" + hashlib.sha256(json.dumps(body["messages"]).encode()).hexdigest()[:12]
                with fake.log.open("a", encoding="utf-8") as log:
                    log.write(PREFILL.format(idx=1, miss=900, hit=100, mib=500, span=1) + "\n")
                    for idx, miss, hit in ((8, 10, 310), (32, 20, 300), (64, 0, 320)):
                        log.write(DECODE.format(idx=idx, miss=miss, hit=hit, mib=64, span=32) + "\n")
                    if fake.counters:
                        log.write(TOTAL.format(miss=1200, steps=8, unique=2560, dmiss=200, mib=1000.0,
                                               rh=50, rm=150) + "\n")
                        log.write(TOTAL.format(miss=1234, steps=72, unique=23040, dmiss=1224, mib=1640.0,
                                               rh=850, rm=174) + "\n")
                timings = {"cache_n": 5 if fake.cached else 0, "prompt_n": 100, "prompt_ms": 50.0,
                           "prompt_per_second": 2000.0, "predicted_n": body["max_tokens"],
                           "predicted_ms": 400.0, "predicted_per_second": 10.0}
                if not body.get("stream"):
                    self.reply(200, json.dumps({"choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                                                "usage": {"prompt_tokens": 100, "completion_tokens": 3},
                                                "timings": timings}).encode())
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                chunks = [{"choices": [{"delta": {"role": "assistant"}}]}]
                chunks += [{"choices": [{"delta": {"content": part}}]} for part in ("a", "b", "c")]
                chunks.append({"choices": [{"delta": {}, "finish_reason": "length"}], "timings": timings})
                chunks.append({"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 3}})
                for chunk in chunks:
                    self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.httpd.shutdown()
        self.httpd.server_close()


class BenchTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.log = self.root / "server log.txt"
        self.log.write_text("ggml_cuda_init: found 1 ROCm devices:\n"
                            "  Device 0: AMD Radeon RX 9070 XT, gfx1201 (0x1201), VMM: no, Wave Size: 32\n",
                            encoding="utf-8")
        self.out = self.root / "results"

    def bench(self, *args, check=True):
        result = subprocess.run([sys.executable, str(BENCH), *args], capture_output=True, text=True, timeout=120)
        if check and result.returncode != 0:
            self.fail(result.stdout + result.stderr)
        return result

    def test_perf_report(self):
        config = self.root / "config.json"
        config.write_text(json.dumps({"port": 8080, "models": {"fake-moe": {"args": {"ctx-size": 40960},
                                                                            "env": {"LLAMA_MOE_QUIET": 0}}}}))
        with Fake(self.log) as fake:
            self.bench("perf", "--base-url", fake.url, "--sizes", "64,256", "--runs", "2", "--warmup", "1",
                       "--max-tokens", "16", "--server-log", str(self.log), "--config", str(config),
                       "--backend", "hip", "--label", "win hip/test", "--process-name", "python3",
                       "--sample-interval", "0.2", "--out-dir", str(self.out))
        self.assertEqual(len(fake.requests), 6)
        for request in fake.requests:
            self.assertEqual((request["temperature"], request["max_tokens"], request["ignore_eos"],
                              request["cache_prompt"], request["stream"]), (0, 16, True, False, True))
            self.assertEqual(request["model"], "fake-moe")
        report_path = next(self.out.glob("*-win-hip-test-perf.json"))
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual([r["target_tokens"] for r in report["results"]], [64, 256])
        first = report["results"][0]
        self.assertEqual(sum(not r["warmup"] for r in first["runs"]), 2)
        self.assertEqual(first["median"]["predicted_per_second"], 10.0)
        self.assertIsNotNone(first["median"]["ttft_ms"])
        moe = first["moe_last_run"]
        # Exact counters: 64 steps, 1024 misses of 20480 unique experts, 640 MiB, RAM tier 800/824.
        self.assertEqual(moe["method"], "total-counters")
        self.assertEqual(moe["decode_steps_covered"], 64)
        self.assertAlmostEqual(moe["hit_rate"], 1 - 1024 / 20480)
        self.assertAlmostEqual(moe["read_bytes_per_token"], 640 * 1048576 / 64)
        self.assertAlmostEqual(moe["ram_tier_hit_rate"], 800 / 824)
        env = report["environment"]
        self.assertEqual(env["backend"], "hip")
        self.assertTrue(any("gfx1201" in line for line in env["backend_log_lines"]))
        self.assertEqual(env["config"]["profile"]["args"]["ctx-size"], 40960)
        self.assertIn("commit", env["git"])
        self.assertIsNotNone(first["memory"]["ram_method"])
        markdown = report_path.with_suffix(".md").read_text(encoding="utf-8")
        self.assertIn("| 64 | 100 | 2000.0 |", markdown)
        self.assertIn("| 95.0% | 97.1% | 10.0 |", markdown)

    def test_sampled_fallback_without_counters(self):
        with Fake(self.log, counters=False) as fake:
            self.bench("perf", "--base-url", fake.url, "--sizes", "64", "--runs", "1", "--warmup", "0",
                       "--server-log", str(self.log), "--out-dir", str(self.out))
        report = json.loads(next(self.out.glob("*-perf.json")).read_text(encoding="utf-8"))
        moe = report["results"][0]["moe_last_run"]
        self.assertEqual(moe["method"], "sampled-steps")
        self.assertAlmostEqual(moe["hit_rate"], 930 / 960)
        # The first decode line follows a prefill line: only the next two count for bytes.
        self.assertEqual(moe["decode_steps_covered"], 64)
        self.assertAlmostEqual(moe["read_bytes_per_token"], 2 * 64 * 1048576 / 64)

    def test_cached_prompt_is_rejected(self):
        with Fake(self.log, cached=True) as fake:
            result = self.bench("perf", "--base-url", fake.url, "--sizes", "64", "--runs", "1", "--warmup", "0",
                                "--out-dir", str(self.out), check=False)
        self.assertEqual(result.returncode, 2)
        self.assertIn("cached prompt", result.stderr)
        self.assertFalse(list(self.out.glob("*.json")))

    def test_correctness_dump_and_compare(self):
        with Fake(self.log) as fake:
            self.bench("correctness", "--base-url", fake.url, "--label", "mac", "--out-dir", str(self.out))
            self.bench("correctness", "--base-url", fake.url, "--label", "win", "--out-dir", str(self.out))
        self.assertTrue(all(not r.get("stream") and r["temperature"] == 0 for r in fake.requests))
        mac = next(self.out.glob("*-mac-correctness.json"))
        win = next(self.out.glob("*-win-correctness.json"))
        same = self.bench("compare", str(mac), str(win))
        self.assertIn(f"0 of {len(bench.CORRECTNESS_PROMPTS)} outputs differ", same.stdout)
        changed = json.loads(win.read_text(encoding="utf-8"))
        changed["outputs"][1]["content"] = changed["outputs"][1]["content"][:10] + "X"
        win.write_text(json.dumps(changed), encoding="utf-8")
        diff = self.bench("compare", "-v", str(mac), str(win), check=False)
        self.assertEqual(diff.returncode, 1)
        self.assertIn("first difference at char 10", diff.stdout)

    def test_prompts_are_stable(self):
        # Cross-machine comparisons depend on byte-identical prompts.
        self.assertEqual(bench.synthetic_text(12), "Note 1: the tulip described the ocean inside the mirror tower fern.")
        self.assertEqual(hashlib.sha256(bench.perf_prompt(4096).encode()).hexdigest(),
                         "9e513fb0bc0cf04bad4e896b4f409c70235c7d83bb840584e04ad2e09d8b1b43")

    def test_log_parsing_handles_utf16_and_missing_diagnostics(self):
        self.assertEqual(bench.moe_stats("no diagnostics here\n"), {"available": False})
        log = self.root / "utf16.log"
        log.write_bytes(("\ufeff" + DECODE.format(idx=8, miss=1, hit=3, mib=1, span=1) + "\n").encode("utf-16-le"))
        text, _ = bench.read_log(log)
        self.assertAlmostEqual(bench.moe_stats(text)["hit_rate"], 0.75)


if __name__ == "__main__":
    unittest.main()
