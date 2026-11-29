#!/usr/bin/env python3
"""Expert extraction checks for paths that differ between macOS, Linux and Windows.

Run with the gguf-py dependencies available (see docs/build.md):

    PYTHONDONTWRITEBYTECODE=1 python3 tests/test-moeshift-experts.py
"""
import argparse
import ast
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/moe"))
import experts  # noqa: E402
from gguf import GGUFWriter  # noqa: E402

POSIX_ONLY = {"fcntl", "termios", "tty", "pty", "resource", "grp", "pwd", "posix"}


def write_model(path: Path, *, split: bool = False, layers: int = 2) -> Path:
    writer = GGUFWriter(path, "qwen35moe", split_max_tensors=1 if split else 0)
    writer.add_uint32("qwen35moe.expert_count", 4)
    writer.add_uint32("qwen35moe.expert_used_count", 2)
    for layer in range(layers):
        for index, family in enumerate(("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")):
            data = np.arange(4 * 8 * 16, dtype=np.float32).reshape(4, 8, 16) + 1000 * layer + 100 * index
            writer.add_tensor(f"blk.{layer}.{family}.weight", data)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    if split:
        return path.with_name(f"{path.stem}-00001-of-{layers * 3:05d}.gguf")
    return path


class WindowsPathTest(unittest.TestCase):
    """Pure path logic for Windows, checked on any host."""

    def test_drive_paths_get_extended_prefix(self):
        path = PureWindowsPath(r"D:\Models\Qwen 3.6\experts\layer_000.bin")
        self.assertEqual(str(experts.native_path(path, windows=True)),
                         r"\\?\D:\Models\Qwen 3.6\experts\layer_000.bin")

    def test_long_path_over_max_path(self):
        long_dir = PureWindowsPath("C:\\") / "\\".join(["very long folder name"] * 15)
        path = long_dir / "layer_039.bin"
        self.assertGreater(len(str(path)), 260)
        native = experts.native_path(path, windows=True)
        self.assertTrue(str(native).startswith("\\\\?\\C:\\very long folder name\\"))
        self.assertEqual(native.name, "layer_039.bin")
        self.assertEqual(experts.plain_path(native), path)

    def test_unc_share(self):
        path = PureWindowsPath(r"\\nas\models\Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf")
        native = experts.native_path(path, windows=True)
        self.assertEqual(str(native), r"\\?\UNC\nas\models\Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf")
        self.assertEqual(experts.plain_path(native), path)

    def test_relative_prefixed_and_posix_paths_unchanged(self):
        relative = PureWindowsPath(r"models\experts")
        self.assertEqual(experts.native_path(relative, windows=True), relative)
        prefixed = PureWindowsPath(r"\\?\C:\models")
        self.assertEqual(experts.native_path(prefixed, windows=True), prefixed)
        posix = PurePosixPath("/Users/me/.moeshift/models/experts")
        self.assertEqual(experts.native_path(posix, windows=False), posix)
        self.assertEqual(experts.plain_path(posix), posix)

    def test_split_names_with_windows_paths(self):
        first = PureWindowsPath(r"E:\HF cache\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
        match = experts.SPLIT_RE.match(first.name)
        self.assertIsNotNone(match)
        second = first.with_name(f"{match['prefix']}00002-of-00002{match['suffix']}")
        self.assertEqual(str(second), r"E:\HF cache\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf")

    def test_experts_imports_only_portable_modules(self):
        tree = ast.parse((ROOT / "tools/moe/experts.py").read_text(encoding="utf-8"))
        modules = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules.add(node.module.split(".")[0])
        self.assertFalse(modules & POSIX_ONLY, modules & POSIX_ONLY)


class ExtractVerifyTest(unittest.TestCase):
    """Real extraction and byte verification on the host filesystem."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.log = StringIO()

    def run_tool(self, command, **kwargs):
        args = argparse.Namespace(**{"layers": None, "force": False, "metadata_only": False, **kwargs})
        with redirect_stdout(self.log):
            return getattr(experts, command)(args)

    def test_spaces_and_long_folder(self):
        # Over 260 characters, as on Windows with deep OneDrive or HF cache folders.
        # The fixture itself goes through native_path so it also works on Windows without long paths.
        source = self.root.joinpath("Model files with spaces", *["deep folder with spaces"] * 12)
        experts.native_path(source).mkdir(parents=True)
        model = source / "Qwen3.6 35B A3B.gguf"
        write_model(experts.native_path(model))
        out = source / "prepared experts"
        self.assertGreater(len(str(out / "layer_000.bin")), 260)
        self.assertEqual(self.run_tool("extract", model=model, out_dir=out), 0)
        self.assertEqual(self.run_tool("verify", model=model, experts=out), 0)
        native_out = experts.native_path(out)
        manifest = json.loads((native_out / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["source"]["model_files"], [str(model)])
        self.assertEqual(sorted(p.name for p in native_out.glob("layer_*.bin")), ["layer_000.bin", "layer_001.bin"])
        self.assertFalse(list(native_out.glob(".*.tmp.*")))

    def test_split_model_relative_path(self):
        source = self.root / "split model"
        source.mkdir()
        first = write_model(source / "tiny.gguf", split=True)
        self.assertTrue(first.exists())
        cwd = os.getcwd()
        os.chdir(self.root)
        try:
            relative = Path("split model") / first.name
            self.assertEqual(self.run_tool("extract", model=relative, out_dir=Path("out")), 0)
            self.assertEqual(self.run_tool("verify", model=relative, experts=Path("out") / "manifest.json"), 0)
        finally:
            os.chdir(cwd)
        manifest = json.loads((self.root / "out/manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(manifest["source"]["model_files"]), 6)
        self.assertTrue(all(Path(name).is_absolute() for name in manifest["source"]["model_files"]))

    def test_corrupted_bytes_are_detected(self):
        model = write_model(self.root / "model.gguf")
        out = self.root / "experts"
        self.run_tool("extract", model=model, out_dir=out)
        layer = out / "layer_001.bin"
        data = bytearray(layer.read_bytes())
        data[-1] ^= 0xFF
        layer.write_bytes(bytes(data))
        with self.assertRaisesRegex(SystemExit, "byte mismatch"):
            self.run_tool("verify", model=model, experts=out)
        self.assertEqual(self.run_tool("verify", model=model, experts=out, metadata_only=True), 0)

    def test_free_space_refused_before_writing(self):
        model = write_model(self.root / "model.gguf")
        out = self.root / "experts"
        with patch("shutil.disk_usage", return_value=shutil._ntuple_diskusage(100, 99, 1)):
            with self.assertRaisesRegex(SystemExit, "GB of free space"):
                self.run_tool("extract", model=model, out_dir=out)
        self.assertEqual(list(out.iterdir()), [])

    def test_force_counts_existing_layers(self):
        model = write_model(self.root / "model.gguf")
        out = self.root / "experts"
        self.run_tool("extract", model=model, out_dir=out)
        layer_size = (out / "layer_000.bin").stat().st_size
        # Re-extracting the same layers needs room for one temporary layer only.
        with patch("shutil.disk_usage", return_value=shutil._ntuple_diskusage(10**9, 0, layer_size)) as usage:
            self.assertEqual(self.run_tool("extract", model=model, out_dir=out, force=True), 0)
        usage.assert_called_once()
        with patch("shutil.disk_usage", return_value=shutil._ntuple_diskusage(10**9, 0, layer_size - 1)):
            with self.assertRaisesRegex(SystemExit, "free space"):
                self.run_tool("extract", model=model, out_dir=out, force=True)

    def test_native_path_is_identity_on_this_host_unless_windows(self):
        path = self.root / "x"
        expected = Path("\\\\?\\" + str(path)) if os.name == "nt" else path
        self.assertEqual(experts.native_path(path), expected)


if __name__ == "__main__":
    unittest.main()
