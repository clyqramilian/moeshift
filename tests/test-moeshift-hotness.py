#!/usr/bin/env python3
"""tools/moe/hotness.py checks on a synthetic LLAMA_MOE_SWEEP dump; no model needed.

    PYTHONDONTWRITEBYTECODE=1 python3 tests/test-moeshift-hotness.py
"""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/moe"))
import hotness  # noqa: E402

# Same format as sweep_write() and sweep_write_prefill() in src/llama-moe-slot.cpp.
SWEEP_A = """# layer real_experts | predicted_experts(desc)
P0 E:9,9,9,9
P2 E:9,9,9,9
L0 E:1,2,3,4 P:1,2,5
L2 E:7,8 P:
L0 E:1,2,5,6 P:1,2,3
L2 E:7,9 P:7
L0 E:1,3,5,7 P:
"""
SWEEP_B = """L0 E:1,2,3,8 P:1
L2 E:7,8 P:8
L0 E:1,2
L2 E:8,"""


def parse_prewarm(text, n_layers):
    """Mirrors prewarm_init() in src/llama-moe-slot.cpp: one table line per layer."""
    table, layer = [], 0
    for line in text.splitlines():
        p = line.lstrip(" \t")
        if layer >= n_layers or not p or p[0] in "#\r":
            continue
        ids, i = [], 0
        while i < len(p):
            while i < len(p) and p[i] in " \t,":
                i += 1
            if i >= len(p) or p[i] in "\r#":
                break
            j = i + (p[i] in "+-")
            while j < len(p) and p[j].isdigit():
                j += 1
            if j == i + (p[i] in "+-"):
                i += 1
                continue
            value = int(p[i:j])
            if value >= 0:
                ids.append(value)
            i = j
        table.append(ids)
        layer += 1
    return table


class HotnessTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.a = self.root / "sweep-a.txt"
        self.b = self.root / "sweep-b.txt"
        self.a.write_text(SWEEP_A)
        self.b.write_text(SWEEP_B)

    def run_main(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = hotness.main([str(arg) for arg in args])
        return code, out.getvalue(), err.getvalue()

    def test_counts_skip_prefill_and_malformed_lines(self):
        counts, skipped = hotness.read_sweeps([self.a, self.b])
        self.assertEqual(skipped, 2)  # "L0 E:1,2" and "L2 E:8," lack the P: field: cut short
        self.assertEqual(counts[0], {1: 4, 2: 3, 3: 3, 5: 2, 4: 1, 6: 1, 7: 1, 8: 1})
        self.assertEqual(counts[2], {7: 3, 8: 2, 9: 1})
        self.assertNotIn(1, counts)
        self.assertEqual(hotness.ranked(counts[0]), [1, 2, 3, 5, 4, 6, 7, 8])

    def test_coverage(self):
        counts, _ = hotness.read_sweeps([self.a, self.b])
        # Layer 0: 16 uses; 1+2 cover 7 (< 8) so 50% needs 3, 1+2+3+5 cover 12 (< 12.8) so 80% needs 5,
        # and 95% (15.2) needs all 8.
        self.assertEqual([hotness.coverage(counts[0], share) for share in hotness.COVERAGE], [3, 5, 8])
        # Layer 2: 6 uses; 7 covers 3 (50%), 7+8 cover 5 (83%), 95% needs all 3.
        self.assertEqual([hotness.coverage(counts[2], share) for share in hotness.COVERAGE], [1, 2, 3])

    def test_table_round_trips_through_the_runtime_format(self):
        out = self.root / "prewarm.txt"
        code, stdout, _ = self.run_main(self.a, self.b, "--out", out)
        self.assertEqual(code, 0)
        self.assertIn("mean", stdout)
        text = out.read_text()
        self.assertEqual(parse_prewarm(text, 3), [[1, 2, 3, 5, 4, 6, 7, 8], [], [7, 8, 9]])
        code, _, _ = self.run_main(self.a, self.b, "--out", out, "--top", "2", "--layers", "5")
        self.assertEqual(code, 0)
        self.assertEqual(parse_prewarm(out.read_text(), 5), [[1, 2], [], [7, 8], [], []])
        # A model with fewer layers reads only its own lines.
        self.assertEqual(parse_prewarm(out.read_text(), 1), [[1, 2]])

    def test_table_carries_use_counts_in_comments(self):
        # LLAMA_MOE_VRAM_LAYER_SPLIT reads these (les_parse_prewarm_line); the ids before '#' are unchanged.
        out = self.root / "prewarm.txt"
        self.assertEqual(self.run_main(self.a, self.b, "--out", out)[0], 0)
        lines = [line for line in out.read_text().splitlines() if not line.startswith("#")]
        self.assertEqual(lines, ["1,2,3,5,4,6,7,8  # L0 uses=16 counts=4,3,3,2,1,1,1,1",
                                 "-  # L1",
                                 "7,8,9  # L2 uses=6 counts=3,2,1"])
        # --top keeps all uses, so the dropped ids' share stays known.
        self.assertEqual(self.run_main(self.a, self.b, "--out", out, "--top", "2")[0], 0)
        lines = [line for line in out.read_text().splitlines() if not line.startswith("#")]
        self.assertEqual(lines[0], "1,2  # L0 uses=16 counts=4,3")

    def test_summary_only_and_errors(self):
        code, stdout, stderr = self.run_main(self.a)
        self.assertEqual(code, 0)
        self.assertTrue(stdout.splitlines()[0].split() == ["layer", "uses", "experts", "50%", "80%", "95%"])
        self.assertEqual(stderr, "")
        empty = self.root / "empty.txt"
        empty.write_text("# layer real_experts | predicted_experts(desc)\nP0 E:1,2\n")
        code, _, stderr = self.run_main(empty)
        self.assertEqual(code, 1)
        self.assertIn("no decode records", stderr)
        for args in (("--top", "0"), ("--layers", "2"), ("--layers", "0")):
            with self.subTest(args=args), self.assertRaises(SystemExit):
                self.run_main(self.a, "--out", self.root / "x.txt", *args)
        with self.assertRaises(SystemExit):
            self.run_main(self.root / "missing.txt")


if __name__ == "__main__":
    unittest.main()
