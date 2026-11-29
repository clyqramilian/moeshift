#!/usr/bin/env python3
"""Turn LLAMA_MOE_SWEEP routing dumps into a LLAMA_MOE_PREWARM table.

Standard library only. Routing depends on the model and the prompts, not on the hardware, so a
dump recorded on a Mac serves a Windows PC with the same GGUF and vice versa.

    python tools/moe/hotness.py sweep-1.txt sweep-2.txt --out prewarm.txt [--top 64]

Input: the `L<layer> E:<ids> P:<predicted>` lines that LLAMA_MOE_SWEEP writes for every decode
step and layer (src/llama-moe-slot.cpp, sweep_write). Prompt-processing lines (`P<layer> ...`),
comments and malformed lines are skipped; a line without its ` P:` field was cut short.

Output: one line per layer, starting at layer 0, with the expert ids that layer used, most used
first (ties: lower id first). A layer without decode records gets `-`, which keeps the line
numbering (the runtime skips empty and comment lines). `--top N` keeps the N most used ids per layer.
The line's comment carries the use counts: `3,17,5  # L0 uses=400 counts=120,80,40`, with `uses`
the layer's routed uses including ids dropped by --top. LLAMA_MOE_VRAM_LAYER_SPLIT divides the VRAM
budget between layers by these counts; the prewarm itself and builds without the split read only the
ids before the `#`.

The summary lists, per layer, how many experts cover 50%, 80% and 95% of that layer's uses.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import re
import sys

LINE = re.compile(r"^L(\d+) E:([0-9,]*) P:[0-9,]*\s*$")
COVERAGE = (0.5, 0.8, 0.95)


def read_sweeps(paths: list[Path]) -> tuple[dict[int, Counter], int]:
    """Returns per-layer expert counts and the number of skipped lines."""
    counts: dict[int, Counter] = {}
    skipped = 0
    for path in paths:
        with open(path, encoding="utf-8", errors="replace") as source:
            for line in source:
                if not line.strip() or line.startswith("#") or line.startswith("P"):
                    continue
                match = LINE.match(line)
                if not match:
                    skipped += 1
                    continue
                layer = int(match.group(1))
                experts = [int(value) for value in match.group(2).split(",") if value]
                counts.setdefault(layer, Counter()).update(experts)
    return counts, skipped


def ranked(counter: Counter) -> list[int]:
    return [expert for expert, _ in sorted(counter.items(), key=lambda item: (-item[1], item[0]))]


def coverage(counter: Counter, share: float) -> int:
    """Smallest number of experts whose uses reach `share` of the layer's uses."""
    total = sum(counter.values())
    covered = 0
    for n, (_, uses) in enumerate(sorted(counter.items(), key=lambda item: -item[1]), 1):
        covered += uses
        if covered >= share * total:
            return n
    return 0


def prewarm_table(counts: dict[int, Counter], top: int | None, layers: int | None) -> str:
    n_layers = layers if layers is not None else (max(counts) + 1 if counts else 0)
    lines = ["# LLAMA_MOE_PREWARM table from tools/moe/hotness.py: one line per layer from 0,",
             "# expert ids most used first; '-' marks a layer without records; uses/counts: routed uses."]
    for layer in range(n_layers):
        ids = ranked(counts[layer])[:top] if layer in counts else []
        if not ids:
            lines.append(f"-  # L{layer}")
            continue
        uses = sum(counts[layer].values())
        lines.append(",".join(map(str, ids)) + f"  # L{layer} uses={uses} counts=" +
                     ",".join(str(counts[layer][expert]) for expert in ids))
    return "\n".join(lines) + "\n"


def summary(counts: dict[int, Counter]) -> str:
    shares = [f"{int(share * 100)}%" for share in COVERAGE]
    rows = [f"{'layer':>5} {'uses':>7} {'experts':>7} " + " ".join(f"{share:>5}" for share in shares)]
    for layer in sorted(counts):
        counter = counts[layer]
        rows.append(f"{layer:5d} {sum(counter.values()):7d} {len(counter):7d} " +
                    " ".join(f"{coverage(counter, share):5d}" for share in COVERAGE))
    means = [sum(coverage(counter, share) for counter in counts.values()) / len(counts) for share in COVERAGE]
    rows.append(f"{'mean':>5} {'':>7} {'':>7} " + " ".join(f"{mean:5.1f}" for mean in means))
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sweeps", nargs="+", type=Path, help="LLAMA_MOE_SWEEP dump files")
    parser.add_argument("--out", type=Path, help="prewarm table to write (LLAMA_MOE_PREWARM)")
    parser.add_argument("--top", type=int, help="keep the N most used experts per layer")
    parser.add_argument("--layers", type=int, help="number of layer lines (default: highest recorded layer + 1)")
    args = parser.parse_args(argv)
    if args.top is not None and args.top < 1:
        parser.error("--top must be at least 1")
    if args.layers is not None and args.layers < 1:
        parser.error("--layers must be at least 1")
    try:
        counts, skipped = read_sweeps(args.sweeps)
    except OSError as error:
        parser.error(str(error))
    if not counts:
        print("hotness: no decode records (L<layer> E:...) in the input", file=sys.stderr)
        return 1
    if args.layers is not None and max(counts) >= args.layers:
        parser.error(f"--layers {args.layers} is below the highest recorded layer {max(counts)}")
    print(summary(counts))
    if skipped:
        print(f"hotness: skipped {skipped} malformed lines", file=sys.stderr)
    if args.out:
        args.out.write_text(prewarm_table(counts, args.top, args.layers), encoding="utf-8")
        print(f"hotness: wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
