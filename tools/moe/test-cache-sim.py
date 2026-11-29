#!/usr/bin/env python3
"""Checks for tools/moe/cache_sim.py: protected-cache port, trace format, and replay parity with
the C++ policy (tools/moe/cache_sim_reference.cpp around src/llama-moe-protected-cache.h).

    python tools/moe/test-cache-sim.py

The parity tests compile the reference with `c++` and are skipped when no compiler is found.
"""
import importlib.util
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location("cache_sim", HERE / "cache_sim.py")
sim = importlib.util.module_from_spec(spec)
sys.modules["cache_sim"] = sim
spec.loader.exec_module(sim)


def hand_trace(steps, n_layers=2, n_expert=8):
    """steps: list of None (reset) or (layer, ids, pred)."""
    header = sim.Header(n_layers=n_layers, n_expert=n_expert, depth=3, read_n=2, recent=0, width=0)
    events = [None if s is None else sim.Step(s[0], tuple(s[1]), (sim.UNKNOWN,) * len(s[1]), tuple(s[2]))
              for s in steps]
    return header, events


def protected_scan():
    steps, scan = [None], iter(range(1, 64))
    for _ in range(12):
        steps += [(0, [0, next(scan)], []), (0, [next(scan), next(scan)], []), (0, [next(scan), next(scan)], [])]
    return steps


def outcomes(header, events, **policy):
    pol = replace(sim.Policy("t"), **policy)
    return sim.simulate(header, events, pol, keep_outcomes=True)


class ProtectedCachePort(unittest.TestCase):
    def test_decay_matches_cpp_literal(self):
        self.assertEqual(sim.ProtectedCache(15, 39, 4).decay, np.float32(0.9785720621))

    def test_half_life(self):
        cache = sim.ProtectedCache(2, 4, 4)
        cache.begin_step({0})
        for _ in range(32):
            cache.begin_step(set())
        self.assertAlmostEqual(cache.fl[0], 0.5, places=5)

    def test_demand_lrfu(self):
        # Mirrors test_demand_lrfu in tests/test-les-protected-cache.cpp.
        cache = sim.ProtectedCache(2, 4, 6)
        ids, ages = [0, 1, 2, 3], [1, 2, 3, 4]
        cache.group = [1, 1, 2, 2]
        requested = {0, 2, 4}
        cache.begin_step(requested)
        scores = list(cache.fl)
        self.assertEqual(scores, [1, 0, 1, 0, 1, 0])
        cache.hit(0, ids, ages, requested, ())     # recent hit
        cache.hit(2, ids, ages, requested, ())     # protected hit
        self.assertEqual(cache.miss(ids, ages, requested, ()), -1)  # both recent slots pinned
        for _ in range(20):
            slot = cache.miss(ids, ages, (), ())
            self.assertGreaterEqual(slot, 0)
            ids[slot] = sim.PENDING
            self.assertEqual(cache.fl, scores)     # prefetch earns no credit
            ids[slot] = sim.FREE
            cache.dirty = True

        ids = [0, 1, 2, 3]
        cache.reset(ids)
        cache.group = [1, 1, 2, 2]
        for _ in range(256):
            cache.begin_step({2})
        self.assertGreater(cache.fl[2], 40)
        for _ in range(33):
            cache.begin_step({0})
        self.assertGreater(cache.fl[0], cache.fl[2])
        cache.freq[3] = cache.freq[2] + 1
        cache.fl = cache.freq.tolist()
        self.assertEqual(cache.miss(ids, ages, (), ()), 2)  # admit the recent hot expert over stale history

        cache.group = [1, 1, 2, 2]
        self.assertEqual(cache.victim(2, ids, ages, (), {2}), 3)
        self.assertEqual(cache.victim(2, ids, ages, {2, 3}, {2}), -1)
        ids = [sim.PENDING, sim.FREE, sim.FREE, sim.FREE]
        cache.reset(ids)
        self.assertEqual((cache.group.count(1), cache.group.count(2), cache.steps), (1, 0, 0))


class HandCases(unittest.TestCase):
    def test_lru_window_with_prefetch(self):
        # Layer 0 predicts expert 5 for layer 1; prefetch makes it a prefetched hit there.
        header, events = hand_trace([
            None,
            (0, [0, 1], [5, 6, 7]), (1, [5, 2], []),
            (0, [0, 2], [2, 6, 7]), (1, [2, 3], []),
        ])
        r = outcomes(header, events, recent=4, protected=0, read_n=1)
        M, H, P = sim.MISS, sim.RECENT_HIT, sim.PREFETCHED
        self.assertEqual(r.outcomes, [M, M, H | P, M, H, M, H, M])
        # The second prediction skips 2 (cached in layer 1) and reads 6, which goes unused.
        self.assertEqual((r.prefetch_reads, r.prefetch_used), (2, 1))

    def test_protected_tier_retains_frequent_expert(self):
        # Expert 0 returns every third step between one-off experts. LRU(3) always evicts it first;
        # once its LRFU score exceeds the one-offs', the protected slot keeps it.
        header, events = hand_trace(protected_scan(), n_layers=1, n_expert=64)
        lru = outcomes(header, events, recent=3, protected=0, prefetch="none", keep_predicted=False)
        lrfu = outcomes(header, events, recent=2, protected=1, prefetch="none", keep_predicted=False)
        hits = lambda r: [c != sim.MISS for i, c in enumerate(r.outcomes) if i % 6 == 0]
        self.assertFalse(any(hits(lru)))
        self.assertEqual(hits(lrfu), [False, False] + [True] * 10)

    def test_reset_clears_cache_and_scores(self):
        header, events = hand_trace([None, (0, [0, 1], []), None, (0, [0, 1], [])], n_layers=1)
        r = outcomes(header, events)
        self.assertEqual(r.outcomes, [sim.MISS] * 4)


class TraceFormat(unittest.TestCase):
    def test_round_trip_and_truncation(self):
        header, events = sim.synthesize(tokens=20, seed=3, layers=4, experts=64)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t.bin"
            sim.write_trace(path, header, events)
            h2, e2 = sim.read_trace(path)
            self.assertEqual(h2, header)
            self.assertEqual(e2, events)
            data = path.read_bytes()
            self.assertEqual(sim.HEADER.size, 32)
            path.write_bytes(data[:-3])          # killed worker: partial last record
            self.assertEqual(sim.read_trace(path)[1], events[:-1])

    def test_agreement_with_recorded_outcomes(self):
        header, events = sim.synthesize(tokens=40, seed=4, layers=6, experts=128)
        r = sim.simulate(header, events, sim.catalogue(header)["current"], keep_outcomes=True)
        it = iter(r.outcomes)
        recorded = [None if ev is None else replace(ev, outcome=tuple(next(it) for _ in ev.ids)) for ev in events]
        stats = sim.trace_stats(header, recorded)
        self.assertAlmostEqual(stats["recorded_miss_rate"], r.misses / r.lookups)
        agree = sim.agreement(header, recorded, r.outcomes)
        self.assertEqual(agree["hit_miss_agreement"], 1.0)
        self.assertEqual(agree["simulated_misses"], agree["recorded_misses"])

    def test_fit_on_time(self):
        header, events = sim.synthesize(tokens=60, seed=6, layers=12, experts=128)
        policy = sim.catalogue(header)["current"]
        r = sim.simulate(header, events, replace(policy, on_time=0.7), keep_outcomes=True)
        it = iter(r.outcomes)
        recorded = [None if ev is None else replace(ev, outcome=tuple(next(it) for _ in ev.ids)) for ev in events]
        self.assertAlmostEqual(sim.fit_on_time(header, recorded, policy), 0.7, delta=0.05)


class Policies(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.header, cls.events = sim.synthesize(tokens=150, seed=5)
        cls.cat = sim.catalogue(cls.header)
        cls.res = {n: sim.simulate(cls.header, cls.events, cls.cat[n])
                   for n in ("current", "no-prefetch", "lru", "opt", "p48", "p12")}

    def test_bounds_and_memory_ordering(self):
        r = self.res
        self.assertLessEqual(r["opt"].misses, r["no-prefetch"].misses)
        self.assertLessEqual(r["opt"].misses, r["lru"].misses)
        self.assertLess(r["current"].misses, r["no-prefetch"].misses)
        self.assertLess(r["p48"].misses, r["current"].misses)
        self.assertLess(r["current"].misses, r["p12"].misses)

    def test_late_prefetch_costs_misses(self):
        late = sim.simulate(self.header, self.events, replace(self.cat["current"], on_time=0.5))
        self.assertGreater(late.misses, self.res["current"].misses)

    def test_allocation_keeps_budget(self):
        train, _ = sim.split_tokens(self.events)
        widths = sim.allocate(self.header, train, self.cat["current"], step=8, max_protected=48)
        self.assertEqual(sum(widths), 39 * self.header.n_layers)
        self.assertTrue(all(15 <= w <= 15 + 48 for w in widths))

    def test_cost_model(self):
        cost = sim.CostModel(1_000_000, bandwidth_gbs=10.0, layer_latency_ms=0.1)
        self.assertAlmostEqual(cost.wait_ms(10, 2), 0.2 + 1.0)


@unittest.skipUnless(shutil.which(os.environ.get("CXX", "c++")), "no C++ compiler")
class ReferenceParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.binary = Path(cls.tmp.name) / "cache_sim_reference"
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O1", "-I", str(ROOT / "src"),
                        str(HERE / "cache_sim_reference.cpp"), "-o", str(cls.binary)], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def compare(self, header, events, recent, protected, read_n=2):
        path = Path(self.tmp.name) / "trace.bin"
        sim.write_trace(path, header, events)
        ref = subprocess.run([str(self.binary), str(path), str(recent), str(recent + protected), "3", str(read_n)],
                             capture_output=True, check=True)
        pol = replace(sim.Policy("t"), recent=recent, protected=protected, read_n=read_n)
        r = sim.simulate(header, events, pol, keep_outcomes=True)
        self.assertEqual(len(ref.stdout), len(r.outcomes))
        first = next((i for i, (a, b) in enumerate(zip(ref.stdout, r.outcomes)) if a != b), None)
        self.assertIsNone(first, f"first divergence at access {first}")
        self.assertEqual(ref.stderr.decode().strip(), f"reads={r.prefetch_reads}")

    def test_hand_cases(self):
        header, events = hand_trace([
            None,
            (0, [0, 1], [5, 6, 7]), (1, [5, 2], [1, 3]),
            (0, [0, 2], [2, 6, 7]), (1, [2, 3], []),
            (0, [3, 4], [1, 5, 6]), (1, [1, 7], []),
            (0, [0, 5], [4, 0, 2]), (1, [4, 0], []),
            None,
            (0, [6, 7], [0, 1, 2]), (1, [0, 3], []),
        ])
        for recent, protected in ((4, 0), (4, 2), (5, 3)):
            with self.subTest(recent=recent, protected=protected):
                self.compare(header, events, recent, protected, read_n=2)
        header, events = hand_trace(protected_scan(), n_layers=1, n_expert=64)
        self.compare(header, events, 2, 1)
        self.compare(header, events, 3, 0)

    def test_random_small_windows(self):
        rnd = random.Random(7)
        for case in range(20):
            n_expert, k = 24, 3
            steps = []
            for t in range(120):
                if t % 50 == 0:
                    steps.append(None)
                for layer in range(3):
                    ids = rnd.sample(range(n_expert), k)
                    pred = rnd.sample(range(n_expert), 3) if layer < 2 else []
                    steps.append((layer, ids, pred))
            header, events = hand_trace(steps, n_layers=3, n_expert=n_expert)
            recent = rnd.choice((5, 6, 8))
            protected = rnd.choice((0, 1, 4, 9))
            with self.subTest(case=case, recent=recent, protected=protected):
                self.compare(header, events, recent, protected, read_n=rnd.choice((1, 2, 3)))

    def test_flash_next_shape(self):
        header, events = sim.synthesize(tokens=120, seed=11)
        for recent, protected in ((15, 24), (15, 0), (15, 48)):
            with self.subTest(protected=protected):
                self.compare(header, events, recent, protected)


if __name__ == "__main__":
    unittest.main()
