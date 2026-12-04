#!/usr/bin/env python3
"""q4bench.py BINARY ALIAS NAME [--env K=V ...] [--arg K=V ...] [--repeats N] [--long] [--profile]

Private MoEShift server on port 8093 from a scratch copy of ~/.config/moeshift/config.json
(never modified). Runs the three short prompts N times (temperature 0, 300 tokens, prompt cache off,
first request = cold), optionally one 15.7K-token prompt, samples peak RSS and records per-request
server timings and reply hashes to NAME.json beside this script.
"""
import hashlib, json, signal, subprocess, sys, threading, time, urllib.request
from pathlib import Path
HERE = Path(__file__).resolve().parent
PORT = 8093
PROMPTS = [("Explain how a hash map handles collisions, with a short Python example.", False),
           ("Describe what a mutex is and when to use one, in a few paragraphs.", False),
           ("What is 17 * 23? Think it through.", True)]
DOCS = ["docs/architecture.md", "configs/README.md", "docs/supported-architectures.md", "README.md", "benchmarks/tuning/REPORT.md"]

def kv(s):
    k, v = s.split("=", 1)
    try: v = json.loads(v)
    except json.JSONDecodeError: pass
    return k, v

argv = sys.argv[1:]
binary, alias, name = argv[:3]
env, args, repeats, long_prompt, profile, penv_extra = {}, {}, 3, False, False, {}
i = 3
while i < len(argv):
    a = argv[i]
    if a == "--env": k, v = kv(argv[i + 1]); env[k] = v; i += 2
    elif a == "--arg": k, v = kv(argv[i + 1]); args[k] = v; i += 2
    elif a == "--penv": k, v = argv[i + 1].split("=", 1); penv_extra[k] = v; i += 2
    elif a == "--repeats": repeats = int(argv[i + 1]); i += 2
    elif a == "--long": long_prompt = True; i += 1
    elif a == "--profile": profile = True; i += 1
    else: raise SystemExit(f"unknown option {a}")
if profile:
    env.update({"LLAMA_MOE_QUIET": 0})

cfg = json.load(open(Path.home() / ".config/moeshift/config.json"))
model = json.loads(json.dumps(cfg["models"][alias]))
model["args"].update(args)
model["env"].update(env)
model["env"] = {k: v for k, v in model["env"].items() if v is not None}
cfg = {**cfg, "port": PORT, "models": {alias: model}}
cpath = HERE / f"{name}.config.json"; cpath.write_text(json.dumps(cfg, indent=1))

def therm():
    return subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True).stdout.strip().replace("\n", " | ")

peak = [0.0]; stop = threading.Event()
def sampler():
    # the server process and all its descendants (router + worker)
    while not stop.is_set():
        rows = [l.split() for l in subprocess.run(["ps", "-axo", "pid=,ppid=,rss="], capture_output=True, text=True).stdout.splitlines()]
        kids, tree, total = {}, {proc.pid}, 0
        for pid, ppid, rss in rows: kids.setdefault(int(ppid), []).append(int(pid))
        todo = [proc.pid]
        while todo:
            for c in kids.get(todo.pop(), []): tree.add(c); todo.append(c)
        total = sum(int(rss) for pid, _, rss in rows if int(pid) in tree)
        peak[0] = max(peak[0], total / 1048576); time.sleep(0.5)

def post(body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
        json.dumps({"model": alias, "temperature": 0, "seed": 1, "cache_prompt": False, **body}).encode(), {"Content-Type": "application/json"})
    t = time.time(); d = json.load(urllib.request.urlopen(req, timeout=3600)); return d, time.time() - t

res = {"name": name, "penv": penv_extra, "env": model["env"], "args": model["args"], "therm_before": therm(), "requests": []}
log = open(HERE / f"{name}.log", "w")
t0 = time.time()
import os
penv = {**os.environ, **({"LLAMA_MOE_LOG_EVERY_STEP": "1"} if profile else {}), **penv_extra}
proc = subprocess.Popen([binary, "--config", str(cpath)], cwd=Path.home(), stdout=log, stderr=log, env=penv)
threading.Thread(target=sampler, daemon=True).start()
try:
    for _ in range(600):
        try: urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2); break
        except OSError: time.sleep(0.5)
    res["health_s"] = time.time() - t0
    n = 0
    for r in range(repeats):
        for p, think in PROMPTS:
            d, wall = post({"messages": [{"role": "user", "content": p}], "max_tokens": 300, "chat_template_kwargs": {"enable_thinking": think}})
            m = d["choices"][0]["message"]; tm = d["timings"]
            text = (m.get("reasoning_content") or "") + "\x00" + (m.get("content") or "")
            res["requests"].append({"kind": "short", "repeat": r, "prompt": p[:24], "cold": n == 0, "wall_s": wall,
                "prompt_n": tm["prompt_n"], "prompt_tps": tm["prompt_per_second"], "gen_n": tm["predicted_n"], "gen_tps": tm["predicted_per_second"],
                "sha": hashlib.sha256(text.encode()).hexdigest()[:16]})
            n += 1
    if long_prompt:
        docs = "\n\n".join((HERE.parents[2] / p).read_text() for p in DOCS)
        d, wall = post({"messages": [{"role": "user", "content": docs + "\n\nIn three sentences: which architectures does MoEShift stream from SSD, and what is protected decode caching?"}],
                        "max_tokens": 200, "chat_template_kwargs": {"enable_thinking": False}})
        tm = d["timings"]; m = d["choices"][0]["message"]
        res["requests"].append({"kind": "long", "wall_s": wall, "prompt_n": tm["prompt_n"], "prompt_tps": tm["prompt_per_second"],
            "gen_n": tm["predicted_n"], "gen_tps": tm["predicted_per_second"], "sha": hashlib.sha256((m.get("content") or "").encode()).hexdigest()[:16]})
finally:
    proc.send_signal(signal.SIGINT)
    try: proc.wait(timeout=60)
    except subprocess.TimeoutExpired: proc.kill(); proc.wait()
    stop.set(); log.close()
res["peak_rss_gib"] = peak[0]; res["therm_after"] = therm()
(HERE / f"{name}.json").write_text(json.dumps(res, indent=1))
import statistics as st
warm = [q["gen_tps"] for q in res["requests"] if q["kind"] == "short" and not q["cold"]]
cold = [q["gen_tps"] for q in res["requests"] if q["kind"] == "short" and q["cold"]]
pp = [q["prompt_tps"] for q in res["requests"] if q["kind"] == "short"]
print(f"{name}: warm gen median {st.median(warm):.2f} tok/s (min {min(warm):.2f} max {max(warm):.2f}, n={len(warm)}); cold gen {cold[0]:.2f}; "
      f"short prefill median {st.median(pp):.1f} tok/s; peak RSS {peak[0]:.2f} GiB; health {res['health_s']:.1f}s")
for q in res["requests"]:
    if q["kind"] == "long": print(f"  long: {q['prompt_n']} tok prefill {q['prompt_tps']:.1f} tok/s, gen {q['gen_tps']:.2f} tok/s")
print("  shas:", sorted({(q['prompt'], q['sha']) for q in res['requests'] if q['kind'] == 'short'}))
