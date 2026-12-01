#!/usr/bin/env python3
"""Checks tools/moe/expert-sweep.py analyze on a synthetic version 2 sweep file."""

import http.server
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import threading
import unittest

TOOL = Path(__file__).resolve().parents[1] / 'tools/moe/expert-sweep.py'
LAYERS, EXPERTS, USED, SLOTS = 4, 64, 4, 8
GAP_US, MISS_US = 100, 400


def write_sweep(path, plan):
    """plan: list of (label, wall_ms). Label A routes to experts 0..15, label B to 32..47."""
    rng = random.Random(1)
    lines = [f'# moeshift expert sweep v2 layers={LAYERS} experts={EXPERTS} window=4 slots={SLOTS}']
    t = 0
    log = []
    for label, wall in plan:
        pool = range(0, 16) if label == 'A' else range(32, 48)
        start = wall
        # One prefill ubatch: its histogram follows the label.
        lines.append(f'S prefill step=1 tokens=32 t={t} wall_ms={wall}')
        for layer in range(LAYERS):
            hist = ','.join(f'{e}:{2}' for e in list(pool)[:12])
            lines.append(f'L{layer} E:{",".join(map(str, list(pool)[:USED]))} P: H:{hist} '
                         f'm=12 u=12 ts={layer * 1000} ti={layer * 1000 + 900} td=-1 rd=800')
        t += 10000
        wall += 10
        cache = [set() for _ in range(LAYERS)]
        for step in range(80):
            lines.append(f'S decode step={step + 1} tokens=1 t={t} wall_ms={wall}')
            ts = 0
            for layer in range(LAYERS):
                used = sorted(rng.sample(list(pool)[:SLOTS + 2], USED))
                miss = len([e for e in used if e not in cache[layer]])
                cache[layer].update(used)
                ti = ts + 20
                td = ti + 300 if miss else -1
                lines.append(f'L{layer} E:{",".join(map(str, used))} P: m={miss} u={USED} '
                             f'ts={ts} ti={ti} td={td} rd=-1')
                ts = ti + GAP_US + (MISS_US if miss else 0)
            t += ts + 1000
            wall += 1
        log.append({'label': label, 'file': f'{label}.txt', 'chunk': 0, 'start_ms': start, 'end_ms': wall,
                    'usage': {'prompt_tokens': 32}, 'timings': {'prompt_ms': 10.0, 'predicted_ms': 80.0}})
        wall += 1000
    path.write_text('\n'.join(lines) + '\n')
    return log


class ExpertSweepTest(unittest.TestCase):
    def test_analyze(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = write_sweep(root / 'sweep.txt', [('A', 1_000_000), ('B', 1_100_000),
                                                   ('A', 1_200_000), ('B', 1_300_000)])
            (root / 'log.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in log))
            result = subprocess.run([sys.executable, str(TOOL), 'analyze', '--sweep', str(root / 'sweep.txt'),
                                     '--log', str(root / 'log.jsonl'), '--json', str(root / 'report.json')],
                                    capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads((root / 'report.json').read_text())
            self.assertEqual(report['capacity'], SLOTS)
            self.assertEqual(len(report['requests']), 4)
            cov = report['coverage']
            self.assertAlmostEqual(cov['none'], 0.0)
            self.assertAlmostEqual(cov['oracle'], 1.0, delta=0.15)
            # Alternating labels: the previous turn used other experts, the label and prompt did not.
            self.assertLess(cov['previous_turn'], 0.05)
            self.assertGreater(cov['label_hint'], 0.6)
            self.assertGreater(cov['prefill_histogram'], 0.6)
            sim = report['similarity']['decode_first_steps']
            self.assertGreater(sim['within_label'], sim['across_labels'])
            # Cold steps miss and stall by MISS_US per missing layer; steady steps rarely miss.
            early, late = report['by_position']['0-7'], report['by_position']['64+']
            self.assertLess(early['hit'], late['hit'])
            self.assertGreater(early['stall_ms'], late['stall_ms'])
            self.assertLessEqual(early['stall_ms'], (LAYERS - 1) * MISS_US / 1000 + 1e-9)
            for r in report['requests']:
                self.assertAlmostEqual(r['prefill_read_wait_ms'], LAYERS * 0.8)
                self.assertGreater(r['cold_excess_ms'], 0)
            self.assertIn('verdict', report['decision'])

    def test_collect(self):
        seen = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                seen.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
                body = json.dumps({'usage': {'prompt_tokens': 9}, 'timings': {'prompt_ms': 1.0}}).encode()
                self.send_response(200)
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'a.py').write_text('print("secret")\n' * 40)
            (root / 'b.md').write_text('Some prose here.\n' * 40)
            result = subprocess.run([sys.executable, str(TOOL), 'collect', '--model', 'm',
                                     '--port', str(server.server_address[1]), '--log', str(root / 'log.jsonl'),
                                     '--case', f'python={root / "a.py"}', '--case', f'prose={root / "b.md"}',
                                     '--chars', '300', '--chunks', '2', '--max-tokens', '7'],
                                    capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            log = [json.loads(line) for line in (root / 'log.jsonl').read_text().splitlines()]
            self.assertEqual([r['label'] for r in log], ['python', 'prose', 'python', 'prose', '_flush'])
            self.assertNotIn('secret', (root / 'log.jsonl').read_text())
            self.assertTrue(all(r['end_ms'] >= r['start_ms'] for r in log))
            self.assertEqual([r['max_tokens'] for r in seen], [7, 7, 7, 7, 1])
            self.assertTrue(all(r['cache_prompt'] is False and r['model'] == 'm' for r in seen))
            self.assertIn('secret', seen[0]['messages'][0]['content'])
            again = subprocess.run([sys.executable, str(TOOL), 'collect', '--model', 'm', '--log',
                                    str(root / 'log.jsonl')], capture_output=True, text=True, timeout=60)
            self.assertEqual(again.returncode, 1)
            self.assertIn('exists', again.stderr)

    def test_rejects_version_1(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'sweep.txt').write_text('# layer real_experts | predicted_experts(desc)\nL0 E:1,2 P:3\n')
            (root / 'log.jsonl').write_text('')
            result = subprocess.run([sys.executable, str(TOOL), 'analyze', '--sweep', str(root / 'sweep.txt'),
                                     '--log', str(root / 'log.jsonl')], capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 1)
            self.assertIn('version 1', result.stderr)


if __name__ == '__main__':
    unittest.main()
