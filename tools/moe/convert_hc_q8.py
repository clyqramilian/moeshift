#!/usr/bin/env python3
"""Write a Qwen 3.8 Flash Next first shard with Q8_0 hyper-connection matrices.

MoEShift reads routed experts from the prepared expert files, never from the GGUF, so the new
first shard leaves the expert tensors out (`split.tensors.count` is adjusted). The second shard
is symlinked from the source folder (hard-linked on Windows without symlink rights) and the
prepared experts are reused unchanged.

The four per-layer hyper-connection matrices (`blk.N.hc_{attn,ffn}_{up,down}.weight`) are BF16 in
the GSQ-RCO GGUF and are read for every generated token. Q8_0 halves that traffic. All other
tensors are copied byte for byte.

    python tools/moe/convert_hc_q8.py SRC_DIR OUT_DIR [--strip-only]

SRC_DIR holds both source shards. OUT_DIR must not exist. --strip-only only drops the expert
tensors, which gives a small first shard equivalent to the original. The source is only read.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gguf-py"))

import numpy as np  # noqa: E402
from gguf import GGUFReader, GGUFValueType, GGUFWriter, GGMLQuantizationType  # noqa: E402
from gguf.quants import quantize  # noqa: E402

SHARD1 = "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
SHARD2 = "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf"
HC = re.compile(r"blk\.\d+\.hc_(attn|ffn)_(up|down)\.weight")
EXPERT = re.compile(r"blk\.\d+\.ffn_(gate|up|down|gate_up)_exps\.weight")


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 2:
        raise SystemExit(__doc__)
    convert = "--strip-only" not in sys.argv
    src_dir, out_dir = Path(args[0]).resolve(), Path(args[1]).resolve()
    if not (src_dir / SHARD1).is_file() or not (src_dir / SHARD2).is_file():
        raise SystemExit(f"{src_dir} must contain {SHARD1} and {SHARD2}")
    if out_dir == src_dir or out_dir.exists():
        raise SystemExit(f"refusing: {out_dir} must be a new folder")
    out_dir.mkdir(parents=True)

    reader = GGUFReader(src_dir / SHARD1)
    writer = GGUFWriter(out_dir / SHARD1, reader.fields["general.architecture"].contents())

    dropped = sum(1 for t in reader.tensors if EXPERT.fullmatch(t.name))
    for name, field in reader.fields.items():
        if name == "general.architecture" or name.startswith("GGUF."):
            continue
        value = field.contents()
        if name == "split.tensors.count":
            value -= dropped  # the loader checks this against the tensors found in all shards
        vtype = field.types[0]
        writer.add_key_value(name, value, vtype, sub_type=field.types[-1] if vtype == GGUFValueType.ARRAY else None)

    converted = 0
    for t in reader.tensors:
        if EXPERT.fullmatch(t.name):
            continue
        if convert and HC.fullmatch(t.name):
            if t.tensor_type != GGMLQuantizationType.BF16:
                raise SystemExit(f"{t.name}: expected BF16, found {t.tensor_type.name}")
            # The reader exposes BF16 as raw bytes (rows x 2*cols): pair them before widening to F32.
            f32 = (np.ascontiguousarray(t.data).view(np.uint16).astype(np.uint32) << 16).view(np.float32)
            if not np.isfinite(f32).all():
                raise SystemExit(f"{t.name}: non-finite values")
            q = quantize(f32, GGMLQuantizationType.Q8_0)
            writer.add_tensor(t.name, q, raw_shape=q.shape, raw_dtype=GGMLQuantizationType.Q8_0)
            converted += 1
        else:
            writer.add_tensor(t.name, t.data, raw_shape=t.data.shape, raw_dtype=t.tensor_type,
                              tensor_endianess=reader.endianess)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    linked = "symlinked"
    try:
        (out_dir / SHARD2).symlink_to(src_dir / SHARD2)
    except OSError:
        if os.name != "nt":
            raise
        # Windows symlinks need Developer Mode or administrator rights; a hard link needs the same volume.
        os.link(src_dir / SHARD2, out_dir / SHARD2)
        linked = "hard-linked"
    print(f"converted {converted} hyper-connection tensors to Q8_0, dropped {dropped} expert tensors")
    print(f"{out_dir / SHARD1}: {(out_dir / SHARD1).stat().st_size / 1e9:.2f} GB; {SHARD2} {linked}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
