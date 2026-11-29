#!/usr/bin/env python3
"""Integration checks for the native LES router, using a lightweight fake worker."""

import concurrent.futures
import http.client
import http.server
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import struct
import sys
import tempfile
import threading
import time
import unittest


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def fake_worker():
    args = {}
    values = iter([arg for arg in sys.argv[2:] if arg != "--worker"])
    for key in values:
        args[key] = True if key == "--no-mmap" else next(values)
    if args["--model"].endswith("fail.gguf"):
        return 1
    log_path = os.environ["MOESHIFT_ROUTER_TEST_LOG"]

    def log(event):
        with open(log_path, "a") as output:
            output.write(json.dumps({"event": event, "pid": os.getpid(), "time": time.monotonic()}) + "\n")

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"status":"ok"}')

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            log("request_start")
            time.sleep(body.get("delay", 0))
            self.send_response(200)
            if body.get("stream"):
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b'data: {"first":true}\n\n')
                self.wfile.flush()
                for _ in range(body.get("chunks", 1)):
                    time.sleep(body.get("chunk_delay", 0.6))
                    self.wfile.write(b"data: {}\n\n")
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
            else:
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({
                    "pid": os.getpid(), "args": args, "path": self.path,
                    "env": {key: value for key, value in os.environ.items() if key.startswith(("LLAMA_", "GGML_", "LES_", "MB_"))},
                }).encode())
            log("request_end")

    server = http.server.HTTPServer(("127.0.0.1", int(args["--port"])), Handler)
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown).start())
    log("start")
    try:
        server.serve_forever(poll_interval=0.05)
    finally:
        server.server_close()
        log("stop")
    return 0


class RouterFixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="les router ")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.events = self.root / "events.jsonl"
        worker = self.root / "fake worker"
        worker.write_text(
            f"#!{sys.executable}\nimport runpy, sys\nsys.argv.insert(1, '--fake-worker')\n"
            f"runpy.run_path({str(Path(__file__).resolve())!r}, run_name='__main__')\n"
        )
        worker.chmod(0o755)
        self.port = free_port()
        example = json.loads((Path(__file__).resolve().parents[1] / "configs/moeshift.json").read_text())
        profile = example["models"]["qwen-3.8-flash-next-rco-gsq-iq3-xxs"]
        self.config = {"check-updates": False, "binary": str(worker), "host": "127.0.0.1", "port": self.port, "models": {}}
        for name, ctx in (("a", 2048), ("b", 4096), ("fail", 2048)):
            value = json.loads(json.dumps(profile))
            value["args"].update({"alias": name, "model": f"{name}.gguf", "ctx-size": ctx})
            value["env"]["LLAMA_MOE_DECODE_WINDOW"] = ctx // 1024
            value["env"]["LLAMA_MOE_PROTECTED_SLOTS"] = 0
            if name == "b":
                for key in ("moe-experts", "moe-prefill-bank", "moe-decode-bank", "prefill-max-tokens"):
                    value["args"].pop(key, None)
                del value["env"]
            self.config["models"][name] = value
        if hasattr(self, "http_timeout"):
            self.config["timeout"] = self.http_timeout
        self.path = self.root / "server.json"
        self.path.write_text(json.dumps(self.config))
        self.log = open(self.root / "router.log", "w+")
        self.addCleanup(self.log.close)
        env = dict(os.environ, MOESHIFT_ROUTER_TEST_LOG=str(self.events), LLAMA_MOE_F_NOCACHE="1",
                   LLAMA_MOE_PROTECTED_POLICY="ignored", LLAMA_ARG_THREADS="999",
                   LLAMA_LES_DECODE_BANK="511", LLAMA_KV_GROW="0",
                   LLAMA_GRAPH_REUSE_DISABLE="1", LLAMA_QWEN_SEPARATE_PREFILL_BANKS="1",
                   GGML_METAL_FUSION_DISABLE="1", LES_BLOCK_DIAG="1", MB_DUMP_INP_EMBD="1")
        self.proc = subprocess.Popen([BINARY, "--config", str(self.path)], env=env,
                                     stdout=self.log, stderr=self.log)
        self.addCleanup(self.stop)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            try:
                if self.request("GET", "/health")[0] == 200:
                    return
            except OSError:
                pass
            if self.proc.poll() is not None:
                break
            time.sleep(0.05)
        self.log.seek(0)
        self.fail("Router failed to start: " + self.log.read())

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
                raise

    def request(self, method, path, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        try:
            conn.request(method, path, None if body is None else json.dumps(body),
                         {"Content-Type": "application/json"})
            response = conn.getresponse()
            return response.status, json.loads(response.read())
        finally:
            conn.close()

    def infer(self, name, path="/v1/chat/completions"):
        status, body = self.request("POST", path, {"model": name, "messages": []})
        self.assertEqual(status, 200, body)
        return body


class RouterTest(RouterFixture):
    def test_runtime_environment_cannot_override_profile(self):
        worker = self.infer("a")
        for key in ("LLAMA_LES_DECODE_BANK", "LLAMA_KV_GROW", "LLAMA_GRAPH_REUSE_DISABLE",
                    "LLAMA_QWEN_SEPARATE_PREFILL_BANKS", "GGML_METAL_FUSION_DISABLE",
                    "LES_BLOCK_DIAG", "MB_DUMP_INP_EMBD"):
            self.assertNotIn(key, worker["env"])
        self.assertEqual(worker["env"]["LLAMA_MOE_DECODE_WINDOW"], "2")

    def test_reject_parallel_and_external_host(self):
        for args in (("--parallel", "2"), ("--host", "0.0.0.0")):
            result = subprocess.run([BINARY, "--config", str(self.path), *args],
                                    capture_output=True, timeout=5)
            self.assertNotEqual(result.returncode, 0)

    def test_worker_rejects_speculative_options(self):
        for option in ("--spec-type", "--model-draft", "--parallel"):
            result = subprocess.run([BINARY, "--worker", option, "none"],
                                    capture_output=True, timeout=5)
            self.assertEqual(result.returncode, 1)
            self.assertIn(b"Unsupported worker option", result.stderr)

    def test_cli_overrides(self):
        self.stop()
        self.proc = subprocess.Popen(
            [BINARY, "--config", str(self.path), "--moe-prefill-bank", "128", "--ctx-size", "8192",
             "--timeout", "1200", "--moe-protected-slots", "23", "--moe-decode-window", "12"],
            env=dict(os.environ, MOESHIFT_ROUTER_TEST_LOG=str(self.events)),
            stdout=self.log, stderr=self.log)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                if self.request("GET", "/health")[0] == 200:
                    break
            except OSError:
                pass
            time.sleep(0.05)
        response = self.infer("a")
        self.assertEqual(response["args"]["--ctx-size"], "8192")
        self.assertEqual(response["args"]["--timeout"], "1200")
        self.assertEqual(response["env"]["LLAMA_MOE_PROTECTED_SLOTS"], "23")
        self.assertEqual(response["args"]["--moe-prefill-bank"], "128")
        # Expert overrides skip the ordinary GGUF profile instead of rejecting the configuration.
        response = self.infer("b")
        self.assertEqual(response["args"]["--ctx-size"], "8192")
        self.assertNotIn("--moe-prefill-bank", response["args"])
        self.assertNotIn("LLAMA_MOE_PROTECTED_SLOTS", response["env"])

    def raw_request(self, method, headers, body=b""):
        with socket.create_connection(("127.0.0.1", self.port), timeout=15) as sock:
            lines = [f"{method} /v1/chat/completions HTTP/1.1", *(f"{k}: {v}" for k, v in headers.items()),
                     f"Content-Length: {len(body)}", "Connection: close", "", ""]
            sock.sendall("\r\n".join(lines).encode() + body)
            data = b""
            while chunk := sock.recv(65536):
                data += chunk
        head = data.split(b"\r\n\r\n", 1)[0].decode().lower()
        return int(head.split()[1]), head

    def test_local_origins_and_hosts_only(self):
        body = json.dumps({"model": "a", "messages": []}).encode()
        local = f"127.0.0.1:{self.port}"
        for headers in ({"Host": local, "Origin": "https://example.com"},
                        {"Host": local, "Origin": "null"},
                        {"Host": local, "Origin": "http://localhost.example.com"},
                        {"Host": f"rebind.example.com:{self.port}"}):
            with self.subTest(headers=headers):
                for method in ("POST", "OPTIONS"):
                    status, head = self.raw_request(method, {**headers, "Content-Type": "text/plain"}, body)
                    self.assertEqual(status, 403)
                    self.assertNotIn("access-control-allow-origin", head)
        for host, origin in ((local, f"http://localhost:{self.port}"), (f"localhost:{self.port}", "http://[::1]:5173"),
                             (f"[::1]:{self.port}", None)):
            with self.subTest(host=host, origin=origin):
                headers = {"Host": host, "Content-Type": "application/json"}
                if origin:
                    headers["Origin"] = origin
                status, head = self.raw_request("POST", headers, body)
                self.assertEqual(status, 200)
                if origin:
                    self.assertIn(f"access-control-allow-origin: {origin.lower()}", head)

    def test_current_directory_config_is_ignored(self):
        marker = self.root / "worker ran"
        script = self.root / "planted"
        script.write_text(f"#!/bin/sh\ntouch '{marker}'\n")
        script.chmod(0o755)
        planted = dict(self.config, binary=str(script))
        (self.root / "moeshift.json").write_text(json.dumps(planted))
        home = self.root / "home"
        home.mkdir()
        result = subprocess.run([BINARY], cwd=self.root, capture_output=True, timeout=5, stdin=subprocess.DEVNULL,
                                env=dict(os.environ, HOME=str(home), XDG_CONFIG_HOME=""))
        self.assertEqual(result.returncode, 1)
        self.assertIn(b"config.json", result.stderr)
        self.assertFalse(marker.exists())

    def test_cache_ram(self):
        self.assertEqual(self.infer("a")["args"].get("--cache-ram"), None)
        self.stop()
        self.config["models"]["b"]["args"]["cache-ram"] = 3072
        self.path.write_text(json.dumps(self.config))
        self.proc = subprocess.Popen([BINARY, "--config", str(self.path), "--cache-ram", "1024"],
                                     env=dict(os.environ, MOESHIFT_ROUTER_TEST_LOG=str(self.events)),
                                     stdout=self.log, stderr=self.log)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                if self.request("GET", "/health")[0] == 200:
                    break
            except OSError:
                pass
            time.sleep(0.05)
        self.assertEqual(self.infer("b")["args"]["--cache-ram"], "1024")
        self.stop()
        for value in (-1, "1.5", "x"):
            with self.subTest(value=value):
                self.config["models"]["b"]["args"]["cache-ram"] = value
                self.path.write_text(json.dumps(self.config))
                result = subprocess.run([BINARY, "--config", str(self.path)], capture_output=True, timeout=5)
                self.assertEqual(result.returncode, 1)
                self.assertIn(b"cache-ram must be a nonnegative integer", result.stderr)

    def test_prefetch_depth_validation(self):
        for depth in ("-1", "17", "x"):
            with self.subTest(depth=depth):
                self.config["models"]["a"]["env"]["LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH"] = depth
                self.path.write_text(json.dumps(self.config))
                result = subprocess.run([BINARY, "--config", str(self.path)], capture_output=True, timeout=5)
                self.assertEqual(result.returncode, 1)
                self.assertIn(b"LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH must be an integer in 0..16", result.stderr)

    def test_expert_io_settings(self):
        self.stop()
        self.config["models"]["a"]["env"].update(LLAMA_MOE_IO_THREADS=8, LLAMA_MOE_RAM_CACHE_MIB=8192)
        self.path.write_text(json.dumps(self.config))
        self.proc = subprocess.Popen([BINARY, "--config", str(self.path)],
                                     env=dict(os.environ, MOESHIFT_ROUTER_TEST_LOG=str(self.events)),
                                     stdout=self.log, stderr=self.log)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                if self.request("GET", "/health")[0] == 200:
                    break
            except OSError:
                pass
            time.sleep(0.05)
        response = self.infer("a")
        self.assertEqual(response["env"]["LLAMA_MOE_IO_THREADS"], "8")
        self.assertEqual(response["env"]["LLAMA_MOE_RAM_CACHE_MIB"], "8192")
        self.stop()
        for key, value, message in (
                ("LLAMA_MOE_IO_THREADS", "0", b"LLAMA_MOE_IO_THREADS must be an integer in 1..64"),
                ("LLAMA_MOE_IO_THREADS", "65", b"LLAMA_MOE_IO_THREADS must be an integer in 1..64"),
                ("LLAMA_MOE_RAM_CACHE_MIB", "-1", b"LLAMA_MOE_RAM_CACHE_MIB must be an integer"),
                ("LLAMA_MOE_RAM_CACHE_MIB", "1048577", b"LLAMA_MOE_RAM_CACHE_MIB must be an integer")):
            with self.subTest(key=key, value=value):
                env = dict(self.config["models"]["a"]["env"], **{key: value})
                config = dict(self.config, models=dict(self.config["models"], a=dict(self.config["models"]["a"], env=env)))
                self.path.write_text(json.dumps(config))
                result = subprocess.run([BINARY, "--config", str(self.path)], capture_output=True, timeout=5)
                self.assertEqual(result.returncode, 1)
                self.assertIn(message, result.stderr)

    def restart(self):
        self.path.write_text(json.dumps(self.config))
        self.proc = subprocess.Popen([BINARY, "--config", str(self.path)],
                                     env=dict(os.environ, MOESHIFT_ROUTER_TEST_LOG=str(self.events)),
                                     stdout=self.log, stderr=self.log)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                if self.request("GET", "/health")[0] == 200:
                    break
            except OSError:
                pass
            time.sleep(0.05)

    def rejected(self, env, message):
        config = dict(self.config, models=dict(self.config["models"], a=dict(self.config["models"]["a"], env=env)))
        self.path.write_text(json.dumps(config))
        result = subprocess.run([BINARY, "--config", str(self.path)], capture_output=True, timeout=5)
        self.assertEqual(result.returncode, 1)
        self.assertIn(message, result.stderr)

    def test_vram_expert_budget(self):
        self.stop()
        self.config["models"]["a"]["env"].update(LLAMA_MOE_DECODE_WINDOW=12, LLAMA_MOE_VRAM_EXPERT_MIB=10240)
        self.restart()
        self.assertEqual(self.infer("a")["env"]["LLAMA_MOE_VRAM_EXPERT_MIB"], "10240")
        self.stop()
        env = self.config["models"]["a"]["env"]
        for value in ("-1", "1048577", "1.5", "x"):
            with self.subTest(value=value):
                self.rejected(dict(env, LLAMA_MOE_VRAM_EXPERT_MIB=value),
                              b"LLAMA_MOE_VRAM_EXPERT_MIB must be an integer in 0..1048576")
        # The budget sizes the protected cache, which needs window 12 and prefetch depth 3.
        self.rejected(dict(env, LLAMA_MOE_DECODE_WINDOW=2), b"Protected LRFU cache requires decode window 12")
        self.rejected(dict(env, LLAMA_MOE_LOOKAHEAD_PREFETCH=0), b"Protected LRFU cache requires decode window 12")
        self.config["models"]["a"]["env"].update(LLAMA_MOE_DECODE_WINDOW=2, LLAMA_MOE_VRAM_EXPERT_MIB=0)
        self.restart()
        self.assertEqual(self.infer("a")["env"]["LLAMA_MOE_VRAM_EXPERT_MIB"], "0")

    def test_vram_layer_split(self):
        self.stop()
        (self.root / "hot.txt").write_text("1,2  # L0 uses=5 counts=3,2\n")
        self.config["models"]["a"]["env"].update(LLAMA_MOE_DECODE_WINDOW=12, LLAMA_MOE_VRAM_EXPERT_MIB=10240,
                                                 LLAMA_MOE_PREWARM="hot.txt", LLAMA_MOE_VRAM_LAYER_SPLIT=1)
        self.restart()
        self.assertEqual(self.infer("a")["env"]["LLAMA_MOE_VRAM_LAYER_SPLIT"], "1")
        self.stop()
        env = self.config["models"]["a"]["env"]
        for value in ("2", "yes", "-1", "01"):
            with self.subTest(value=value):
                self.rejected(dict(env, LLAMA_MOE_VRAM_LAYER_SPLIT=value), b"LLAMA_MOE_VRAM_LAYER_SPLIT must be 0 or 1")
        # The split divides the VRAM budget by the profile's use counts: it needs both.
        message = b"LLAMA_MOE_VRAM_LAYER_SPLIT requires LLAMA_MOE_VRAM_EXPERT_MIB and a LLAMA_MOE_PREWARM table"
        self.rejected(dict(env, LLAMA_MOE_VRAM_EXPERT_MIB=0), message)
        self.rejected({k: v for k, v in env.items() if k != "LLAMA_MOE_PREWARM"}, message)
        self.config["models"]["a"]["env"].update(LLAMA_MOE_VRAM_LAYER_SPLIT=0, LLAMA_MOE_VRAM_EXPERT_MIB=0)
        self.restart()
        self.assertEqual(self.infer("a")["env"]["LLAMA_MOE_VRAM_LAYER_SPLIT"], "0")

    def test_upload_pipeline(self):
        self.stop()
        self.config["models"]["a"]["env"].update(LLAMA_MOE_UPLOAD_PIPELINE=1)
        self.restart()
        self.assertEqual(self.infer("a")["env"]["LLAMA_MOE_UPLOAD_PIPELINE"], "1")
        self.stop()
        env = self.config["models"]["a"]["env"]
        for value in ("2", "on", "-1", "1.0"):
            with self.subTest(value=value):
                self.rejected(dict(env, LLAMA_MOE_UPLOAD_PIPELINE=value), b"LLAMA_MOE_UPLOAD_PIPELINE must be 0 or 1")

    def test_expert_files_resolve_relative_to_config(self):
        self.stop()
        (self.root / "profiles").mkdir()
        (self.root / "profiles" / "hot.txt").write_text("1,2\n")
        self.config["models"]["a"]["env"].update(LLAMA_MOE_PREWARM="profiles/hot.txt",
                                                 LLAMA_MOE_SWEEP="profiles/sweep.txt")
        self.restart()
        env = self.infer("a")["env"]
        self.assertEqual(env["LLAMA_MOE_PREWARM"], str(self.root / "profiles" / "hot.txt"))
        self.assertEqual(env["LLAMA_MOE_SWEEP"], str(self.root / "profiles" / "sweep.txt"))
        self.stop()
        env = self.config["models"]["a"]["env"]
        for key, value, message in (
                ("LLAMA_MOE_PREWARM", "profiles/missing.txt", b"LLAMA_MOE_PREWARM file does not exist"),
                ("LLAMA_MOE_PREWARM", "profiles", b"LLAMA_MOE_PREWARM file does not exist"),
                ("LLAMA_MOE_PREWARM", 3, b"File paths must be strings"),
                ("LLAMA_MOE_SWEEP", "missing/sweep.txt", b"LLAMA_MOE_SWEEP must name a file in an existing directory"),
                ("LLAMA_MOE_SWEEP", "profiles", b"LLAMA_MOE_SWEEP must name a file in an existing directory")):
            with self.subTest(key=key, value=value):
                self.rejected(dict(env, **{key: value}), message)
        # Absolute paths stay as they are.
        self.config["models"]["a"]["env"]["LLAMA_MOE_PREWARM"] = str(self.root / "profiles" / "hot.txt")
        self.restart()
        self.assertEqual(self.infer("a")["env"]["LLAMA_MOE_PREWARM"], str(self.root / "profiles" / "hot.txt"))

    def test_host_and_port_default(self):
        del self.config["host"], self.config["port"]
        self.path.write_text(json.dumps(self.config))
        result = subprocess.run([BINARY, "--config", str(self.path), "--port", "0"], capture_output=True, timeout=5)
        self.assertIn(b"port must be in 1..65535", result.stderr)
        self.assertNotIn(b"host", result.stderr)

    def test_routing_environment_reuse_failure_recovery_and_cleanup(self):
        self.assertFalse(self.events.exists(), "Models must load lazily")
        self.assertEqual([v["id"] for v in self.request("GET", "/v1/models")[1]["data"]], ["a", "b", "fail"])
        self.assertEqual(self.request("POST", "/v1/chat/completions", {})[0], 400)
        self.assertEqual(self.request("POST", "/v1/chat/completions", {"model": "unknown"})[0], 404)
        a = self.infer("a")
        self.assertEqual(a["pid"], self.infer("a")["pid"])
        self.assertEqual(self.request("POST", "/v1/completions", {"model": "unknown"})[0], 404)
        self.assertEqual(a["pid"], self.infer("a")["pid"])
        self.assertEqual(a["env"]["LLAMA_MOE_F_NOCACHE"], "0")
        self.assertNotIn("LLAMA_ARG_THREADS", a["env"])
        self.assertNotIn("LLAMA_MOE_PROTECTED_POLICY", a["env"])
        self.assertNotIn("--parallel", a["args"])
        self.assertIs(a["args"]["--no-mmap"], True)
        self.assertEqual(a["args"]["--ctx-size"], "2048")
        b = self.infer("b", "/v1/completions")
        self.assertNotEqual(a["pid"], b["pid"])
        self.assertEqual(b["args"]["--ctx-size"], "4096")
        self.assertEqual(b["path"], "/v1/completions")
        self.assertNotIn("--moe-experts", b["args"])
        self.assertEqual(b["env"], {"LLAMA_MOE_F_NOCACHE": "0"})
        self.assertEqual(self.request("POST", "/v1/completions", {"model": "fail"})[0], 503)
        recovered = self.infer("a")
        os.kill(recovered["pid"], signal.SIGKILL)
        time.sleep(0.1)
        restarted = self.infer("a")
        self.assertNotEqual(recovered["pid"], restarted["pid"])
        self.stop()
        self.assertEqual(self.proc.returncode, 0)
        with self.assertRaises(ProcessLookupError):
            os.kill(restarted["pid"], 0)

    def test_stream_finishes_before_switch(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        self.addCleanup(conn.close)
        conn.request("POST", "/v1/chat/completions", json.dumps({"model": "a", "stream": True}),
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        self.assertEqual(response.status, 200)
        self.assertTrue(response.getheader("Content-Type").startswith("text/event-stream"))
        self.assertEqual(response.readline(), b'data: {"first":true}\n')
        self.assertEqual(response.readline(), b"\n")
        with concurrent.futures.ThreadPoolExecutor() as pool:
            pending = pool.submit(self.infer, "b")
            time.sleep(0.1)
            self.assertFalse(pending.done())
            self.assertIn(b"data: [DONE]", response.read())
            b = pending.result(timeout=15)
        events = [json.loads(line) for line in self.events.read_text().splitlines()]
        first_end = next(i for i, event in enumerate(events) if event["event"] == "request_end")
        next_start = next(i for i, event in enumerate(events) if event["event"] == "start" and event["pid"] == b["pid"])
        self.assertLess(first_end, next_start)

    def test_shutdown_during_stream(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        self.addCleanup(conn.close)
        conn.request("POST", "/v1/chat/completions", json.dumps({"model": "a", "stream": True}),
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        self.assertEqual(response.readline(), b'data: {"first":true}\n')
        events = [json.loads(line) for line in self.events.read_text().splitlines()]
        pid = next(event["pid"] for event in events if event["event"] == "start")
        self.stop()
        self.assertEqual(self.proc.returncode, 0)
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)

    def test_logs_identify_moeshift(self):
        self.infer("a")
        self.stop()
        self.log.seek(0)
        output = self.log.read()
        self.assertIn("moeshift", output)
        self.assertIn(f"moeshift: Ready. Listening on http://127.0.0.1:{self.port}/v1 with a b fail", output)
        self.assertNotIn("moeshift models:", output)
        self.assertNotIn("LES router", output)
        for line in output.splitlines():
            if line.strip(): self.assertIn("moeshift", line)

    def test_generic_profile_rejects_expert_tuning(self):
        self.stop()
        profile = self.config["models"]["b"]
        for key in ("moe-prefill-bank", "moe-decode-bank", "prefill-max-tokens"):
            profile["args"][key] = 12
            self.path.write_text(json.dumps(self.config))
            result = subprocess.run([BINARY, "--config", str(self.path)], capture_output=True, timeout=5)
            self.assertIn((key + " requires moe-experts").encode(), result.stderr)
            del profile["args"][key]
        profile["env"] = {"LLAMA_GPU_KEEPALIVE": "1"}
        self.path.write_text(json.dumps(self.config))
        result = subprocess.run([BINARY, "--config", str(self.path)], capture_output=True, timeout=5)
        self.assertIn(b"require moe-experts", result.stderr)

    def test_timeout_validation(self):
        self.stop()
        for value in (0, -1, True, "1200", 1.5, 2147484, 2**64 - 1, None):
            with self.subTest(timeout=value):
                self.config["timeout"] = value
                self.path.write_text(json.dumps(self.config))
                result = subprocess.run([BINARY, "--config", str(self.path)],
                                        capture_output=True, timeout=5)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(b"timeout must be an integer", result.stderr)

    def test_default_timeout_forwarded(self):
        self.assertEqual(self.infer("a")["args"]["--timeout"], "600")

    def test_worker_rejects_experts_for_other_architecture(self):
        # A metadata-only GGUF needs no model download or Python GGUF dependencies.
        model = self.root / "llama.gguf"
        def string(value):
            data = value.encode()
            return struct.pack("<Q", len(data)) + data
        model.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 0, 1) +
                          string("general.architecture") + struct.pack("<I", 8) + string("llama"))
        result = subprocess.run([BINARY, "--worker", "--model", str(model),
                                 "--moe-experts", str(self.root / "experts")],
                                capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 1)
        self.assertIn(b"moe-experts requires a qwen4exp, qwen35moe or inkling2_loop", result.stderr)
        result = subprocess.run([BINARY, "--worker", "--model", str(model)],
                                capture_output=True, timeout=10)
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn(b"adaptive expert streaming requires", result.stderr)
        self.assertNotIn(b"keepalive:", result.stderr)
        self.assertIn(b"Model loading failed", result.stderr)
        for arch in ("qwen4exp", "qwen35moe", "inkling2_loop"):
            model.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 0, 1) +
                             string("general.architecture") + struct.pack("<I", 8) + string(arch))
            result = subprocess.run([BINARY, "--worker", "--model", str(model),
                                     "--moe-experts", str(self.root / "missing-experts")],
                                    env=dict(os.environ, LLAMA_GPU_KEEPALIVE="0"),
                                    capture_output=True, timeout=10)
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn(b"moe-experts requires a qwen4exp, qwen35moe or inkling2_loop", result.stderr)
            self.assertTrue(b"manifest" in result.stderr or b"requires a GPU backend" in result.stderr,
                            result.stderr)

    def test_reject_removed_configuration(self):
        self.stop()
        for category, key, value in (("args", "parallel", 1), ("env", "LLAMA_MOE_F_NOCACHE", 0),
                                     ("env", "LLAMA_MOE_PROTECTED_POLICY", "demand-lrfu")):
            with self.subTest(key=key):
                profile = self.config["models"]["a"][category]
                profile[key] = value
                self.path.write_text(json.dumps(self.config))
                result = subprocess.run([BINARY, "--config", str(self.path)], capture_output=True, timeout=5)
                self.assertEqual(result.returncode, 1)
                self.assertIn(key.encode(), result.stderr)
                del profile[key]


    def test_update_option_validation(self):
        self.config["check-updates"] = "false"
        self.path.write_text(json.dumps(self.config))
        result = subprocess.run([BINARY, "--config", str(self.path)], capture_output=True, timeout=5)
        self.assertEqual(result.returncode, 1)
        self.assertIn(b"check-updates must be a boolean", result.stderr)

    def test_version_without_config(self):
        result = subprocess.run([BINARY, "--version"], cwd=self.root, capture_output=True, timeout=5)
        self.assertEqual(result.returncode, 0)
        self.assertTrue(result.stdout.startswith(b"MoEShift "))
        self.assertEqual(result.stderr, b"")


class TimeoutTest(RouterFixture):
    http_timeout = 1

    def test_silent_response_times_out(self):
        for name in ("a", "b"):
            with self.subTest(model=name):
                self.infer(name)
                conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
                try:
                    start = time.monotonic()
                    conn.request("POST", "/v1/chat/completions",
                                 json.dumps({"model": name, "delay": 2}),
                                 {"Content-Type": "application/json"})
                    response = conn.getresponse()
                    self.assertEqual(response.status, 500)
                    self.assertIn(b"proxy error:", response.read())
                    self.assertLess(time.monotonic() - start, 2)
                finally:
                    conn.close()

    def test_stalled_stream_times_out(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.request("POST", "/v1/chat/completions",
                         json.dumps({"model": "a", "stream": True, "chunk_delay": 2}),
                         {"Content-Type": "application/json"})
            response = conn.getresponse()
            self.assertEqual(response.status, 200)
            data = response.read()
            self.assertIn(b'"first":true', data)
            self.assertIn(b"proxy error:", data)
            self.assertNotIn(b"[DONE]", data)
        finally:
            conn.close()

    def test_active_stream_outlives_timeout(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            start = time.monotonic()
            conn.request("POST", "/v1/chat/completions",
                         json.dumps({"model": "a", "stream": True, "chunks": 4, "chunk_delay": 0.4}),
                         {"Content-Type": "application/json"})
            response = conn.getresponse()
            self.assertEqual(response.status, 200)
            self.assertIn(b"data: [DONE]", response.read())
            self.assertGreater(time.monotonic() - start, 1)
        finally:
            conn.close()


class LongerTimeoutTest(RouterFixture):
    http_timeout = 3

    def test_silent_response_succeeds_with_longer_timeout(self):
        for name in ("a", "b"):
            with self.subTest(model=name):
                status, body = self.request("POST", "/v1/chat/completions",
                                            {"model": name, "delay": 2})
                self.assertEqual(status, 200, body)
                self.assertEqual(body["args"]["--timeout"], "3")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--fake-worker":
        sys.exit(fake_worker())
    BINARY = str(Path(sys.argv.pop(1)).resolve())
    unittest.main()
