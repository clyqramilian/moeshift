#!/usr/bin/env python3
"""ab.py TAG ROUNDS REPEATS ALIAS -- A_OPTS... -- B_OPTS...   interleaved A,B,A,B runs of q4bench.py; summary of warm decode."""
import json, statistics as st, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
tag, rounds, repeats, alias = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
rest = sys.argv[5:]; i = rest.index("--", 1)
opts = {"A": rest[1:i], "B": rest[i + 1:]}
BIN = str(HERE.parents[2] / "build/bin/moeshift")
res = {"A": [], "B": []}
for r in range(rounds):
    for v in ("A", "B") if r % 2 == 0 else ("B", "A"):
        name = f"{tag}-{v}{r}"
        subprocess.run(["python3", "-I", str(HERE / "q4bench.py"), BIN, alias, name, "--repeats", repeats, *opts[v]], check=True, capture_output=True)
        res[v].append(json.loads((HERE / f"{name}.json").read_text()))
print(f"{tag}: A={' '.join(opts['A']) or '(config)'}  B={' '.join(opts['B'])}")
shas = {}
for v in ("A", "B"):
    warm = [q["gen_tps"] for run in res[v] for q in run["requests"] if q["kind"] == "short" and not q["cold"]]
    cold = [q["gen_tps"] for run in res[v] for q in run["requests"] if q["kind"] == "short" and q["cold"]]
    pp = [q["prompt_tps"] for run in res[v] for q in run["requests"] if q["kind"] == "short"]
    per_run = [st.median([q["gen_tps"] for q in run["requests"] if q["kind"] == "short" and not q["cold"]]) for run in res[v]]
    rss = max(run["peak_rss_gib"] for run in res[v])
    shas[v] = {(q["prompt"], q["sha"]) for run in res[v] for q in run["requests"] if q["kind"] == "short"}
    print(f"  {v}: warm decode median {st.median(warm):.2f} tok/s [min {min(warm):.2f}, max {max(warm):.2f}, n={len(warm)}], per-run medians {['%.2f' % x for x in per_run]}; "
          f"cold {st.median(cold):.2f}; short prefill {st.median(pp):.1f} tok/s; peak RSS {rss:.2f} GiB")
wa = st.median([q["gen_tps"] for run in res["A"] for q in run["requests"] if q["kind"] == "short" and not q["cold"]])
wb = st.median([q["gen_tps"] for run in res["B"] for q in run["requests"] if q["kind"] == "short" and not q["cold"]])
pairs = [st.median([q["gen_tps"] for q in b["requests"] if q["kind"] == "short" and not q["cold"]]) /
         st.median([q["gen_tps"] for q in a["requests"] if q["kind"] == "short" and not q["cold"]]) for a, b in zip(res["A"], res["B"])]
print(f"  B/A median {wb / wa:.3f}; paired per-round ratios {['%.3f' % p for p in pairs]}")
print(f"  greedy outputs identical across all runs: {len(shas['A'] | shas['B']) == 3}  ({len(shas['A'] | shas['B'])} distinct (prompt, sha))")
