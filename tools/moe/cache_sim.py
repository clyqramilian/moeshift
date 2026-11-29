#!/usr/bin/env python3
"""Replay MoE decode routing traces against expert cache and prefetch policies.

A trace is written by a worker with `env.LLAMA_MOE_TRACE` set (format and procedure:
docs/les/expert-cache-study.md). The `current` policy models src/llama-moe-slot.cpp and
src/llama-moe-protected-cache.h for per-layer decode windows: 12 decode + 3 prefetch recent slots,
24 protected slots, demand LRFU with a 32-step half-life and router-lookahead prefetch (depth 3,
read 2). Alternatives use the same number of expert slots unless their name says otherwise.

    python tools/moe/cache_sim.py report TRACE [--policies a,b,...] [--json OUT]
    python tools/moe/cache_sim.py synth OUT [--tokens N] [--seed S]
    python tools/moe/cache_sim.py dump TRACE [--limit N]

Only the decode phase is traced and simulated. Shared Inkling loop windows are not modelled.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import struct
import sys
import zlib
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

MAGIC = b"MOETRACE"
HEADER = struct.Struct("<8s10HI")
FREE, PENDING = -1, -2
RECENT_HIT, PROTECTED_HIT, MISS, PREFETCHED, UNKNOWN = 0, 1, 2, 4, 255
# Measured on an M6 (Flash Next): ~144 demand misses per token cost ~18.5 ms of GPU wait,
# i.e. an effective 13.6 GB/s including overlap with resident-expert compute.
DEFAULT_BANDWIDTH_GBS = 13.6
DEFAULT_TOKENS_PER_S = 15.0


# --------------------------------------------------------------------------- trace I/O

@dataclass
class Header:
    version: int = 1
    n_layers: int = 48
    n_expert: int = 512
    decode_window: int = 12
    depth: int = 3
    read_n: int = 2
    recent: int = 15
    width: int = 39
    flags: int = 0
    reserved: int = 0
    bytes_per_expert: int = 1746133

    def pack(self) -> bytes:
        return HEADER.pack(MAGIC, self.version, self.n_layers, self.n_expert, self.decode_window,
                           self.depth, self.read_n, self.recent, self.width, self.flags,
                           self.reserved, self.bytes_per_expert)


@dataclass(frozen=True)
class Step:
    """One decode step of one MoE layer: router ids in score order, recorded outcome per id
    (UNKNOWN for synthetic traces) and the lookahead prediction for the next layer."""
    layer: int
    ids: tuple
    outcome: tuple
    pred: tuple


def read_trace(path) -> tuple[Header, list]:
    """Return the header and the events: a Step per record, None for a cache reset."""
    data = Path(path).read_bytes()
    if len(data) < HEADER.size or data[:8] != MAGIC:
        raise ValueError(f"{path}: not a MoEShift trace")
    fields = HEADER.unpack_from(data)
    header = Header(*fields[1:])
    if header.version != 1:
        raise ValueError(f"{path}: unsupported trace version {header.version}")
    if header.flags & 1:
        raise ValueError(f"{path}: shared loop windows (Inkling) are not modelled")
    events, pos, end = [], HEADER.size, len(data)
    while pos < end:
        tag = data[pos]
        if tag == ord("R"):
            events.append(None)
            pos += 1
            continue
        if tag != ord("L"):
            raise ValueError(f"{path}: bad record tag {tag} at byte {pos}")
        if pos + 5 > end:
            break  # truncated final record
        n, n_pred = data[pos + 1], data[pos + 2]
        layer = int.from_bytes(data[pos + 3:pos + 5], "little")
        size = 5 + 3 * n + 2 * n_pred
        if pos + size > end:
            break
        body = pos + 5
        ids = struct.unpack_from(f"<{n}H", data, body)
        outcome = tuple(data[body + 2 * n:body + 3 * n])
        pred = tuple(e for e in struct.unpack_from(f"<{n_pred}H", data, body + 3 * n) if e != 0xFFFF)
        events.append(Step(layer, ids, outcome, pred))
        pos += size
    return header, events


def write_trace(path, header: Header, events) -> None:
    out = bytearray(header.pack())
    for ev in events:
        if ev is None:
            out += b"R"
            continue
        n, n_pred = len(ev.ids), len(ev.pred)
        out += struct.pack("<BBBH", ord("L"), n, n_pred, ev.layer)
        out += struct.pack(f"<{n}H", *ev.ids)
        out += bytes(ev.outcome)
        out += struct.pack(f"<{n_pred}H", *ev.pred)
    Path(path).write_bytes(bytes(out))


# --------------------------------------------------------------------------- policy model

class ProtectedCache:
    """Port of les_protected_cache (src/llama-moe-protected-cache.h). Scores are float32 like the C++.
    Group 0 free, 1 recent, 2 protected. `reconcile` is skipped while no slot became free,
    which gives the same result as the C++ per-call scan."""

    def __init__(self, recent: int, width: int, experts: int, half_life: float = 32.0):
        assert 0 < recent < width
        self.recent_limit = recent
        self.group = [0] * width
        self.freq = np.zeros(experts, dtype=np.float32)
        self.fl = [0.0] * experts
        self.decay = np.float32(2.0 ** (-1.0 / half_life))
        self.steps = self.protected_hits = self.admissions = 0
        self.dirty = False

    def reset(self, ids):
        self.group = [1 if e == PENDING else 0 for e in ids]
        self.freq[:] = 0
        self.fl = [0.0] * len(self.fl)
        self.steps = self.protected_hits = self.admissions = 0
        self.dirty = False

    def begin_step(self, requested, bonus=None, weight=0.0):
        f = self.freq
        f *= self.decay
        f[list(requested)] += np.float32(1.0)
        if bonus:
            f[list(bonus)] += np.float32(weight)
        self.fl = f.tolist()
        self.steps += 1

    def reconcile(self, ids):
        if self.dirty:
            g = self.group
            for i, e in enumerate(ids):
                if e == FREE:
                    g[i] = 0
            self.dirty = False

    def victim(self, which, ids, ages, requested, predicted):
        g, fl = self.group, self.fl
        for pass_ in (0, 1):
            best = -1
            for i in range(len(g)):
                e = ids[i]
                if g[i] != which or e < 0 or e in requested or (not pass_ and e in predicted):
                    continue
                if best < 0:
                    best = i
                elif which == 2:
                    fe, fb = fl[e], fl[ids[best]]
                    if fe < fb or (fe == fb and ages[i] < ages[best]):
                        best = i
                elif ages[i] < ages[best]:
                    best = i
            if best >= 0:
                return best
        return -1

    def hit(self, slot, ids, ages, requested, predicted):
        self.reconcile(ids)
        if self.group[slot] != 2:
            return
        self.protected_hits += 1
        if self.group.count(1) >= self.recent_limit:
            old = self.victim(1, ids, ages, requested, predicted)
            if old < 0:
                return
            self.group[old] = 2
        self.group[slot] = 1

    def miss(self, ids, ages, requested, predicted):
        self.reconcile(ids)
        g = self.group
        free = ids.index(FREE) if FREE in ids else -1
        if g.count(1) < self.recent_limit and free >= 0:
            g[free] = 1
            return free
        old = self.victim(1, ids, ages, requested, predicted)
        if old < 0:
            return -1
        if free >= 0:
            g[old] = 2
            g[free] = 1
            self.admissions += 1
            return free
        cold = self.victim(2, ids, ages, requested, predicted)
        if cold >= 0 and self.fl[ids[old]] >= self.fl[ids[cold]]:
            g[old] = 2
            g[cold] = 1
            self.admissions += 1
            return cold
        return old


class Window:
    """One layer's decode window: the slot logic of process() and claim/publish_slot_in_window().

    mode "current": protected LRFU when width > recent, else plain LRU (prefetch unified).
    mode "lrfu": single tier, evict the lowest demand score (age breaks ties).
    """

    def __init__(self, width, recent, n_expert, half_life=32.0, mode="current"):
        self.width = width
        self.ids = [FREE] * width
        self.ages = [0] * width
        self.age = 0
        self.where = {}
        self.prefetched = [False] * width
        self.mode = mode
        self.pc = None
        self.scores = None
        if mode == "current" and recent and width > recent:
            self.pc = ProtectedCache(recent, width, n_expert, half_life)
        elif mode == "lrfu":
            self.scores = ProtectedCache(1, 2, n_expert, half_life)  # only its scores are used

    def reset(self):
        self.ids = [FREE] * self.width
        self.ages = [0] * self.width
        self.age = 0
        self.where = {}
        self.prefetched = [False] * self.width
        if self.pc:
            self.pc.reset(self.ids)
        if self.scores:
            self.scores.reset([FREE, FREE])

    def _lru_victim(self, requested, keep):
        ids, ages = self.ids, self.ages
        for pass_ in (0, 1):
            best, oldest = -1, None
            for i in range(self.width):
                e = ids[i]
                if e == PENDING or (not pass_ and e in keep) or e in requested:
                    continue
                if oldest is None or ages[i] < oldest:
                    best, oldest = i, ages[i]
            if best >= 0:
                return best
        return -1

    def _score_victim(self, requested, keep):
        ids, ages, fl = self.ids, self.ages, self.scores.fl
        for pass_ in (0, 1):
            best = -1
            for i in range(self.width):
                e = ids[i]
                if e < 0 or e in requested or (not pass_ and e in keep):
                    continue
                if best < 0 or fl[e] < fl[ids[best]] or (fl[e] == fl[ids[best]] and ages[i] < ages[best]):
                    best = i
            if best >= 0:
                return best
        return -1

    def _allocate(self, requested, keep):
        if self.pc:
            return self.pc.miss(self.ids, self.ages, requested, keep)
        if FREE in self.ids:
            return self.ids.index(FREE)
        if self.scores:
            return self._score_victim(requested, keep)
        return self._lru_victim(requested, keep)

    def demand(self, experts, keep, bonus=None, bonus_weight=0.0):
        """Install one token's router selection. Returns outcome codes in router order."""
        requested = set(experts)
        scorer = self.pc or self.scores
        if scorer:
            scorer.begin_step(requested, bonus, bonus_weight)
        ids, ages, where, pc = self.ids, self.ages, self.where, self.pc
        out, slots = [], []
        for e in experts:
            s = where.get(e)
            if s is not None:
                code = PROTECTED_HIT if pc and pc.group[s] == 2 else RECENT_HIT
                if self.prefetched[s]:
                    code |= PREFETCHED
                if pc:
                    pc.hit(s, ids, ages, requested, keep)
                out.append(code)
                slots.append(s)
                continue
            s = self._allocate(requested, keep)
            if s < 0:
                raise RuntimeError("no unpinned slot; window too small for the router width")
            old = ids[s]
            if old >= 0:
                del where[old]
            self.age += 1
            ages[s] = self.age
            ids[s] = e
            where[e] = s
            out.append(MISS)
            slots.append(s)
        for s in slots:
            self.age += 1
            ages[s] = self.age
            self.prefetched[s] = False
        return out

    def claim(self, e):
        """claim_slot_in_window(cache_only=false). Returns the pending slot or -1."""
        if e in self.where:
            return -1
        if self.pc:
            s = self.pc.miss(self.ids, self.ages, (), ())
        elif FREE in self.ids:
            s = self.ids.index(FREE)
        elif self.scores:
            s = self._score_victim((), ())
        else:  # oldest non-pending slot, no exclusions
            s, oldest = -1, None
            for i in range(self.width):
                if self.ids[i] != PENDING and (oldest is None or self.ages[i] < oldest):
                    s, oldest = i, self.ages[i]
        if s < 0:
            return -1
        old = self.ids[s]
        if old >= 0:
            del self.where[old]
        self.ids[s] = PENDING
        return s

    def publish(self, e, s):
        if e in self.where:
            self.ids[s] = FREE
            if self.pc:
                self.pc.dirty = True
            return False
        self.ids[s] = e
        self.where[e] = s
        self.age += 1
        self.ages[s] = self.age
        self.prefetched[s] = True
        return True


@dataclass
class Policy:
    name: str
    desc: str = ""
    recent: int = 15
    protected: int = 24
    widths: list | None = None        # per-layer total slots; overrides recent + protected
    half_life: float = 32.0
    mode: str = "current"             # current | lrfu | opt
    prefetch: str = "router"          # router | none | xlayer | blend
    depth: int = 3                    # router predictions used (<= trace depth)
    read_n: int = 2                   # prefetch reads per layer
    pred_vote: float = 0.0            # demand-score weight of predicted, not requested experts
    on_time: float = 1.0              # fraction of armed prefetch jobs that land before the layer runs
    keep_predicted: bool = True       # avoid evicting predicted experts (pass 0)
    budget: str = "same"              # same | more | less (memory relative to current)

    def width(self, layer):
        return self.widths[layer] if self.widths else self.recent + self.protected


@dataclass
class Result:
    policy: str
    desc: str = ""
    budget: str = "same"
    slots_per_layer: float = 0.0
    tokens: int = 0
    lookups: int = 0
    misses: int = 0
    protected_hits: int = 0
    prefetch_reads: int = 0
    prefetch_used: int = 0
    layers_with_miss: int = 0
    misses_by_layer: list = field(default_factory=list)
    outcomes: list | None = None

    def metrics(self, cost: "CostModel") -> dict:
        t = max(self.tokens, 1)
        reads = self.misses + self.prefetch_reads
        return {
            "policy": self.policy, "budget": self.budget, "slots_per_layer": round(self.slots_per_layer, 2),
            "miss_rate": self.misses / max(self.lookups, 1),
            "misses_per_token": self.misses / t,
            "layers_with_miss_per_token": self.layers_with_miss / t,
            "protected_hit_rate": self.protected_hits / max(self.lookups, 1),
            "prefetch_reads_per_token": self.prefetch_reads / t,
            "prefetch_used_fraction": self.prefetch_used / max(self.prefetch_reads, 1),
            "mb_read_per_token": reads * cost.bytes_per_expert / 1e6 / t,
            "ssd_wait_ms_per_token": cost.wait_ms(self.misses, self.layers_with_miss) / t,
        }


@dataclass
class CostModel:
    """Critical-path SSD wait: each layer step with misses costs `layer_latency_ms` plus its demand
    bytes at the effective bandwidth. Prefetch reads overlap compute and only add bytes."""
    bytes_per_expert: int
    bandwidth_gbs: float = DEFAULT_BANDWIDTH_GBS
    layer_latency_ms: float = 0.0

    def wait_ms(self, misses, layers_with_miss):
        return layers_with_miss * self.layer_latency_ms + misses * self.bytes_per_expert / (self.bandwidth_gbs * 1e6)


class CrossLayer:
    """Online co-occurrence of experts in consecutive layers of the same token (no lookahead)."""

    def __init__(self, n_layers, n_expert):
        self.co = np.zeros((n_layers, n_expert, n_expert), dtype=np.float32)

    def update(self, layer, prev_ids, ids):
        if prev_ids:
            self.co[layer - 1][np.ix_(prev_ids, ids)] += 1.0

    def rank(self, layer, ids, k, exclude):
        """Experts most often seen in layer+1 after this layer's ids, best first."""
        if layer + 1 >= self.co.shape[0]:
            return []
        score = self.co[layer][list(ids)].sum(axis=0)
        order = np.argsort(-score, kind="stable")[: k + len(exclude) + 16]
        return [int(e) for e in order if score[e] > 0 and e not in exclude][:k]


def _late(token, layer, on_time):
    if on_time >= 1.0:
        return False
    return (zlib.crc32(struct.pack("<II", token, layer)) & 0xFFFFFF) / float(1 << 24) >= on_time


def simulate(header: Header, events, policy: Policy, keep_outcomes=False) -> Result:
    if policy.mode == "opt":
        return simulate_opt(header, events, policy)
    nl, ne = header.n_layers, header.n_expert
    windows = [Window(policy.width(l), policy.recent, ne, policy.half_life, policy.mode) for l in range(nl)]
    res = Result(policy.name, policy.desc, policy.budget, misses_by_layer=[0] * nl)
    res.slots_per_layer = sum(policy.width(l) for l in range(nl)) / nl
    res.outcomes = [] if keep_outcomes else None
    predicted = [()] * nl
    pending = [[] for _ in range(nl)]   # late prefetch claims: (expert, slot)
    skip_arm_after = -1                 # layer whose late job blocks the next arm
    xl = CrossLayer(nl, ne) if policy.prefetch in ("xlayer", "blend") else None
    prev_ids, first_layer, token = (), None, -1
    for ev in events:
        if ev is None:
            for w in windows:
                w.reset()
            predicted = [()] * nl
            pending = [[] for _ in range(nl)]
            prev_ids = ()
            continue
        L = ev.layer
        if first_layer is None:
            first_layer = L
        if L == first_layer:
            token += 1
            res.tokens += 1
            prev_ids = ()
        w = windows[L]
        keep = set(predicted[L]) if policy.keep_predicted else set()
        predicted[L] = ()
        bonus = [e for e in keep if e not in ev.ids] if policy.pred_vote else None
        out = w.demand(ev.ids, keep, bonus, policy.pred_vote)
        for e, slot in pending[L]:     # late prefetch publishes after the layer used its slots
            w.publish(e, slot)
        pending[L] = []
        n_miss = 0
        for code in out:
            if code == MISS:
                n_miss += 1
            elif code & 3 == PROTECTED_HIT:
                res.protected_hits += 1
            if code != MISS and code & PREFETCHED:
                res.prefetch_used += 1
        res.lookups += len(out)
        res.misses += n_miss
        res.misses_by_layer[L] += n_miss
        res.layers_with_miss += n_miss > 0
        if res.outcomes is not None:
            res.outcomes.extend(out)
        if xl:
            xl.update(L, prev_ids, list(ev.ids))
        prev_ids = list(ev.ids)

        # Lookahead prediction for L+1 (computed from this layer's hidden state).
        nxt = L + 1
        if nxt >= nl or not ev.pred and not xl:
            continue
        router_pred = list(ev.pred[: policy.depth])
        target = windows[nxt]
        if policy.prefetch == "xlayer":
            cand = xl.rank(L, ev.ids, policy.read_n, set(target.where))
            pred_keep = cand
        elif policy.prefetch == "blend":
            cand = [e for e in router_pred if e not in target.where]
            cand += xl.rank(L, ev.ids, max(0, policy.read_n - len(cand)), set(target.where) | set(cand))
            pred_keep = router_pred
        else:
            cand = [e for e in router_pred if e not in target.where]
            pred_keep = router_pred
        predicted[nxt] = tuple(pred_keep)
        blocked, skip_arm_after = skip_arm_after == L, -1
        if policy.prefetch == "none" or policy.read_n <= 0 or not cand or blocked:
            continue                  # blocked: the previous late job is still running, arm() drops this one
        job, seen = [], set()
        for e in cand:
            if len(job) >= policy.read_n:
                break
            if 0 <= e < ne and e not in seen:
                seen.add(e)
                job.append(e)
        late = _late(token, nxt, policy.on_time)
        claims = [(e, target.claim(e)) for e in job]
        res.prefetch_reads += sum(1 for _, s in claims if s >= 0)
        if late:
            pending[nxt] = [(e, s) for e, s in claims if s >= 0]
            skip_arm_after = nxt
        else:
            for e, s in claims:
                if s >= 0:
                    target.publish(e, s)
    return res


def simulate_opt(header: Header, events, policy: Policy) -> Result:
    """Belady's optimal replacement per layer, demand reads only: a lower bound on demand misses
    for any replacement policy without prefetch at this capacity."""
    nl = header.n_layers
    per_layer = [[] for _ in range(nl)]       # (event index, ids) per layer
    for i, ev in enumerate(events):
        if ev is not None:
            per_layer[ev.layer].append((i, ev.ids))
    next_use = {}
    for L in range(nl):
        last = {}
        for i, ids in reversed(per_layer[L]):
            next_use[i] = {e: last.get(e, math.inf) for e in ids}
            for e in ids:
                last[e] = i
    res = Result(policy.name, policy.desc, policy.budget, misses_by_layer=[0] * nl)
    res.slots_per_layer = sum(policy.width(l) for l in range(nl)) / nl
    cache = [dict() for _ in range(nl)]       # expert -> next use index
    first_layer = None
    for i, ev in enumerate(events):
        if ev is None:
            cache = [dict() for _ in range(nl)]
            continue
        if first_layer is None:
            first_layer = ev.layer
        if ev.layer == first_layer:
            res.tokens += 1
        c, cap, nu = cache[ev.layer], policy.width(ev.layer), next_use[i]
        req = set(ev.ids)
        n_miss = 0
        for e in ev.ids:
            if e not in c:
                n_miss += 1
                if len(c) >= cap:
                    victim = max((x for x in c if x not in req), key=lambda x: c[x])
                    del c[victim]
            c[e] = nu[e]
        res.lookups += len(ev.ids)
        res.misses += n_miss
        res.misses_by_layer[ev.layer] += n_miss
        res.layers_with_miss += n_miss > 0
    return res


# --------------------------------------------------------------------------- policy catalogue

def catalogue(header: Header) -> dict:
    base = Policy("current", "12+3 recent, 24 protected, LRFU hl 32, router prefetch 3/2")
    width = base.recent + base.protected
    p = {"current": base}

    def add(name, desc, **kw):
        p[name] = replace(base, name=name, desc=desc, **kw)

    add("no-prefetch", "current without prefetch reads or predictions", prefetch="none", keep_predicted=False)
    for hl in (8, 16, 64, 128):
        add(f"hl{hl}", f"LRFU half-life {hl}", half_life=float(hl))
    add("lru", f"single LRU over {width} slots", recent=width, protected=0)
    add("lrfu", f"single tier, evict lowest LRFU score (hl 32) over {width} slots", mode="lrfu")
    add("lrfu-hl8", f"single tier LRFU, hl 8, {width} slots", mode="lrfu", half_life=8.0)
    for r in (13, 20, 27):
        add(f"recent{r}", f"{r} recent + {width - r} protected", recent=r, protected=width - r)
    add("read1", "router prefetch, read 1", read_n=1)
    add("read3", "router prefetch, read 3", read_n=3)
    add("no-keep", "do not avoid evicting predicted experts", keep_predicted=False)
    add("pred-vote", "predicted experts add 0.5 to the demand score", pred_vote=0.5)
    add("xlayer", "prefetch 2 by layer-to-layer co-occurrence instead of the router", prefetch="xlayer")
    add("blend3", "router predictions, then co-occurrence, read 3", prefetch="blend", read_n=3)
    add("blend4", "router predictions, then co-occurrence, read 4", prefetch="blend", read_n=4)
    add("opt", f"Belady optimum, demand only, {width} slots (bound)", mode="opt", prefetch="none")
    add("p48", "48 protected slots (more memory; measured +2.6% generation)", protected=48, budget="more")
    add("p12", "12 protected slots (less memory)", protected=12, budget="less")
    return p


DEFAULT_POLICIES = ("current,no-prefetch,hl16,hl64,lru,lrfu,recent20,read3,no-keep,pred-vote,"
                    "xlayer,blend3,alloc,opt,p48")


def allocate(header: Header, events, policy: Policy, step=8, max_protected=72):
    """Per-layer protected slots by observed demand: greedy on per-layer miss curves measured on
    `events`, keeping the total equal to the policy's. Returns per-layer widths."""
    nl = header.n_layers
    grid = list(range(0, max_protected + 1, step))
    curves = []
    for p in grid:
        r = simulate(header, events, replace(policy, protected=p, widths=None))
        curves.append(r.misses_by_layer)
    budget = policy.protected * nl
    alloc = [0] * nl
    spent = 0
    while True:
        best, gain = -1, 0.0
        for L in range(nl):
            k = alloc[L] // step
            if k + 1 >= len(grid) or spent + step > budget:
                continue
            g = curves[k][L] - curves[k + 1][L]
            # Look one more step ahead so a flat step before a drop is not missed.
            if k + 2 < len(grid):
                g = max(g, (curves[k][L] - curves[k + 2][L]) / 2)
            if g > gain:
                best, gain = L, g
        if best < 0:
            break
        alloc[best] += step
        spent += step
    leftover = budget - spent
    for L in sorted(range(nl), key=lambda x: -sum(c[x] for c in curves)):
        if leftover <= 0:
            break
        add = min(leftover, max_protected - alloc[L])
        alloc[L] += add
        leftover -= add
    return [policy.recent + a for a in alloc]


def split_tokens(events, fraction=0.5):
    """Split at the token boundary nearest `fraction` of the decode steps."""
    first = next((ev.layer for ev in events if ev is not None), 0)
    starts = [i for i, ev in enumerate(events) if ev is not None and ev.layer == first]
    if len(starts) < 2:
        return events, events
    cut = starts[int(len(starts) * fraction)]
    return events[:cut], events[cut:]


# --------------------------------------------------------------------------- trace statistics

def trace_stats(header: Header, events) -> dict:
    steps = [ev for ev in events if ev is not None]
    first = steps[0].layer if steps else 0
    stats = {"tokens": sum(1 for ev in steps if ev.layer == first), "layer_steps": len(steps),
             "resets": sum(1 for ev in events if ev is None), "layers": len({ev.layer for ev in steps})}
    known = [c for ev in steps for c in ev.outcome if c != UNKNOWN]
    if known:
        stats["recorded_miss_rate"] = sum(c == MISS for c in known) / len(known)
        stats["recorded_protected_hit_rate"] = sum(c & 3 == PROTECTED_HIT for c in known) / len(known)
        tokens = max(stats["tokens"], 1)
        stats["recorded_prefetched_hits_per_token"] = sum(c != MISS and c & PREFETCHED > 0 for c in known) / tokens
        stats["recorded_misses_per_token"] = sum(c == MISS for c in known) / max(stats["tokens"], 1)
    # Lookahead quality: share of the prediction for L+1 that L+1 actually selected.
    hits = [0] * max(header.depth, 1)
    total = 0
    prev = None
    for ev in events:
        if ev is None:
            prev = None
            continue
        if prev is not None and prev.layer + 1 == ev.layer and prev.pred:
            total += 1
            chosen = set(ev.ids)
            for k, e in enumerate(prev.pred[: len(hits)]):
                hits[k] += e in chosen
        prev = ev
    if total:
        stats["prediction_precision_by_rank"] = [h / total for h in hits]
    return stats


def agreement(header: Header, events, simulated) -> dict | None:
    """Compare recorded outcomes with a simulated replay of the current policy."""
    recorded = [c for ev in events if ev is not None for c in ev.outcome]
    if not recorded or all(c == UNKNOWN for c in recorded) or len(recorded) != len(simulated):
        return None
    pairs = [(r, s) for r, s in zip(recorded, simulated) if r != UNKNOWN]
    miss_r = sum(r == MISS for r, _ in pairs)
    miss_s = sum(s == MISS for _, s in pairs)
    pf_r = sum(r != MISS and r & PREFETCHED > 0 for r, _ in pairs)
    pf_s = sum(s != MISS and s & PREFETCHED > 0 for _, s in pairs)
    return {
        "hit_miss_agreement": sum((r == MISS) == (s == MISS) for r, s in pairs) / len(pairs),
        "recorded_misses": miss_r, "simulated_misses": miss_s,
        "recorded_prefetched_hits": pf_r, "simulated_prefetched_hits": pf_s,
    }


def fit_on_time(header: Header, events, policy: Policy, iterations=7) -> float:
    """On-time fraction whose replay reproduces the recorded demand misses (bisection)."""
    recorded = sum(c == MISS for ev in events if ev is not None for c in ev.outcome)
    lo, hi = 0.0, 1.0
    if simulate(header, events, replace(policy, on_time=1.0)).misses >= recorded:
        return 1.0
    for _ in range(iterations):
        mid = (lo + hi) / 2
        if simulate(header, events, replace(policy, on_time=mid)).misses > recorded:
            lo = mid
        else:
            hi = mid
    return round((lo + hi) / 2, 3)


# --------------------------------------------------------------------------- synthetic traces

def synthesize(tokens=3000, seed=1, layers=48, experts=512, k=10, depth=3, prompts=3,
               zipf=1.1, hot=20, reuse=0.55, cross=0.2, drift=0.15, accuracy=0.88) -> tuple[Header, list]:
    """Zipf-like per-layer popularity with a drifting per-layer hot set (temporal locality),
    fixed affinities between consecutive layers and a noisy lookahead prediction."""
    rng = random.Random(seed)
    ranks = [1.0 / (r + 1) ** zipf for r in range(experts)]
    perms = [rng.sample(range(experts), experts) for _ in range(layers)]
    weights = []
    for L in range(layers):
        w = [0.0] * experts
        for r, e in enumerate(perms[L]):
            w[e] = ranks[r]
        weights.append(w)
    cum = [list(_accumulate(w)) for w in weights]
    affinity = [[rng.sample(range(experts), 4) for _ in range(experts)] for _ in range(layers)]

    def draw(L):
        return _bisect(cum[L], rng.random() * cum[L][-1])

    header = Header(n_layers=layers, n_expert=experts, depth=depth)
    events = []
    per_prompt = max(1, tokens // prompts)
    hot_sets = None
    for t in range(tokens):
        if t % per_prompt == 0 and t // per_prompt < prompts:
            events.append(None)
            hot_sets = [[draw(L) for _ in range(hot)] for L in range(layers)]
        token = []
        prev = []
        for L in range(layers):
            hs = hot_sets[L]
            if rng.random() < drift * 4:
                for _ in range(1 + int(rng.random() < drift)):
                    hs[rng.randrange(hot)] = draw(L)
            chosen, seen = [], set()
            while len(chosen) < k:
                u = rng.random()
                if u < reuse:
                    e = hs[rng.randrange(hot)]
                elif u < reuse + cross and prev:
                    e = rng.choice(affinity[L][rng.choice(prev)])
                else:
                    e = draw(L)
                if e not in seen:
                    seen.add(e)
                    chosen.append(e)
            token.append(chosen)
            prev = chosen
        for L in range(layers):
            pred = ()
            if L + 1 < layers:
                nxt = token[L + 1]
                pred, seen = [], set()
                for r in range(depth):
                    e = nxt[r] if rng.random() < accuracy else draw(L + 1)
                    while e in seen:
                        e = draw(L + 1)
                    seen.add(e)
                    pred.append(e)
                pred = tuple(pred)
            events.append(Step(L, tuple(token[L]), (UNKNOWN,) * k, pred))
    return header, events


def _accumulate(xs):
    total = 0.0
    for x in xs:
        total += x
        yield total


def _bisect(cum, x):
    lo, hi = 0, len(cum) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if cum[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return lo


# --------------------------------------------------------------------------- CLI

def run_report(args) -> int:
    header, events = read_trace(args.trace)
    if header.n_layers == 0 or not any(ev is not None for ev in events):
        raise SystemExit("trace has no decode steps")
    if header.recent and header.recent != 15 or header.width and header.width != 39:
        print(f"note: trace recorded with recent={header.recent} width={header.width}; "
              "policies use 15 recent + 24 protected unless named otherwise", file=sys.stderr)
    cost = CostModel(header.bytes_per_expert, args.bandwidth_gbs, args.layer_latency_ms)
    cat = catalogue(header)
    names = [n for n in args.policies.split(",") if n]
    unknown = [n for n in names if n not in cat and n != "alloc"]
    if unknown:
        raise SystemExit(f"unknown policies: {', '.join(unknown)}; available: {', '.join(cat)}, alloc")
    stats = trace_stats(header, events)
    if args.fit_on_time:
        if "recorded_miss_rate" not in stats:
            raise SystemExit("--fit-on-time needs a trace with recorded outcomes")
        args.on_time = fit_on_time(header, events, cat["current"])
    base_policy = replace(cat["current"], on_time=args.on_time)
    current = simulate(header, events, base_policy, keep_outcomes=True)
    agree = agreement(header, events, current.outcomes)
    if args.calibrate_wait_ms:
        m = current.metrics(cost)
        if m["ssd_wait_ms_per_token"] > 0:
            cost.bandwidth_gbs *= m["ssd_wait_ms_per_token"] / args.calibrate_wait_ms
    results = []
    for name in names:
        if name == "current":
            results.append(current)
            continue
        if name == "alloc":
            if args.train:
                th, train = read_trace(args.train)
                widths = allocate(th, train, base_policy, args.alloc_step)
                test, label = events, f"trained on {Path(args.train).name}"
            else:
                train, test = split_tokens(events)
                widths = allocate(header, train, base_policy, args.alloc_step)
                label = "trained on first half, scored on second half"
            pol = replace(base_policy, name="alloc", widths=widths,
                          desc=f"per-layer protected slots by demand ({label})")
            r = simulate(header, test, pol)
            r.ref = simulate(header, test, replace(base_policy, name="current@test"))
            r.desc += f"; Δ vs current on the same tokens ({100 * r.ref.misses / max(r.ref.lookups, 1):.2f}% misses)"
            r.alloc = widths
            results.append(r)
            continue
        pol = cat[name] if cat[name].mode == "opt" else replace(cat[name], on_time=args.on_time)
        results.append(simulate(header, events, pol))
    rows = []
    for r in results:
        m = r.metrics(cost)
        m["desc"] = r.desc
        base = r.ref.metrics(cost) if hasattr(r, "ref") else current.metrics(cost)
        m["delta_misses"] = m["misses_per_token"] / base["misses_per_token"] - 1 if base["misses_per_token"] else 0.0
        token_ms = 1000.0 / args.base_tok_s
        m["est_tok_s"] = 1000.0 / max(token_ms - (base["ssd_wait_ms_per_token"] - m["ssd_wait_ms_per_token"]), 1e-6)
        if hasattr(r, "alloc"):
            m["protected_per_layer"] = [w - base_policy.recent for w in r.alloc]
        rows.append(m)
    print_report(args.trace, header, stats, agree, rows, cost, args)
    if args.json:
        Path(args.json).write_text(json.dumps({
            "trace": str(args.trace), "header": header.__dict__, "stats": stats, "agreement": agree,
            "cost_model": {"bandwidth_gbs": cost.bandwidth_gbs, "layer_latency_ms": cost.layer_latency_ms,
                           "bytes_per_expert": cost.bytes_per_expert, "base_tok_s": args.base_tok_s},
            "on_time": args.on_time, "results": rows}, indent=2))
    return 0


def print_report(path, header, stats, agree, rows, cost, args):
    print(f"trace {path}: {stats['tokens']} tokens, {stats['layers']} MoE layers, {stats['resets']} resets, "
          f"{header.n_expert} experts, {header.bytes_per_expert / 1e6:.3f} MB/expert")
    if "recorded_miss_rate" in stats:
        print(f"recorded: miss rate {stats['recorded_miss_rate']:.4f}, "
              f"{stats['recorded_misses_per_token']:.1f} misses/token, "
              f"protected hits {stats['recorded_protected_hit_rate']:.4f}, "
              f"prefetched hits {stats['recorded_prefetched_hits_per_token']:.1f}/token")
    if "prediction_precision_by_rank" in stats:
        print("lookahead precision by rank: " + ", ".join(f"{p:.3f}" for p in stats["prediction_precision_by_rank"]))
    if agree:
        print(f"replay of current vs recorded: hit/miss agreement {agree['hit_miss_agreement']:.4f}, "
              f"misses {agree['simulated_misses']} simulated / {agree['recorded_misses']} recorded, "
              f"prefetched hits {agree['simulated_prefetched_hits']} / {agree['recorded_prefetched_hits']}")
    print(f"cost model: {cost.bandwidth_gbs:.2f} GB/s effective, {cost.layer_latency_ms:.3f} ms per layer with misses, "
          f"prefetch on time {args.on_time:.2f}, base {args.base_tok_s:.1f} tok/s")
    print()
    hdr = f"{'policy':<12} {'mem':<5} {'slots':>5} {'miss%':>6} {'miss/t':>7} {'Δmiss':>7} {'pf/t':>5} " \
          f"{'pfuse':>5} {'MB/t':>6} {'wait':>6} {'tok/s':>6}  description"
    print(hdr)
    print("-" * len(hdr))
    for m in rows:
        print(f"{m['policy']:<12} {m['budget']:<5} {m['slots_per_layer']:>5.1f} {100 * m['miss_rate']:>6.2f} "
              f"{m['misses_per_token']:>7.1f} {100 * m['delta_misses']:>+6.1f}% {m['prefetch_reads_per_token']:>5.1f} "
              f"{100 * m['prefetch_used_fraction']:>4.0f}% {m['mb_read_per_token']:>6.1f} "
              f"{m['ssd_wait_ms_per_token']:>6.2f} "
              f"{m['est_tok_s']:>6.2f}  {m['desc']}")
        if "protected_per_layer" in m:
            print(f"{'':<12} protected per layer: {' '.join(map(str, m['protected_per_layer']))}")
    print("\nwait = estimated critical-path SSD wait in ms per token; tok/s applies that difference to the base rate."
          " Both are model estimates, not measurements.")


def run_synth(args) -> int:
    header, events = synthesize(args.tokens, args.seed)
    write_trace(args.out, header, events)
    print(f"wrote {args.out}: {args.tokens} tokens, {header.n_layers} layers, {header.n_expert} experts")
    return 0


def run_dump(args) -> int:
    header, events = read_trace(args.trace)
    print(json.dumps(header.__dict__))
    for ev in events[: args.limit]:
        print("reset" if ev is None else json.dumps({"layer": ev.layer, "ids": ev.ids, "outcome": ev.outcome,
                                                     "pred": ev.pred}))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    rp = sub.add_parser("report", help="replay a trace against policies")
    rp.add_argument("trace")
    rp.add_argument("--policies", default=DEFAULT_POLICIES,
                    help="comma-separated policy names (default: %(default)s)")
    rp.add_argument("--train", help="trace that trains the per-layer allocation (default: first half)")
    rp.add_argument("--alloc-step", type=int, default=8, help="protected-slot granularity of the allocation")
    rp.add_argument("--on-time", type=float, default=1.0,
                    help="fraction of prefetch jobs that land before their layer")
    rp.add_argument("--fit-on-time", action="store_true",
                    help="fit --on-time so the replay of current reproduces the recorded misses")
    rp.add_argument("--bandwidth-gbs", type=float, default=DEFAULT_BANDWIDTH_GBS,
                    help="effective demand-read bandwidth of the wait model")
    rp.add_argument("--layer-latency-ms", type=float, default=0.0, help="fixed wait per layer step with misses")
    rp.add_argument("--calibrate-wait-ms", type=float,
                    help="measured SSD wait per token of the current policy; rescales the bandwidth to match")
    rp.add_argument("--base-tok-s", type=float, default=DEFAULT_TOKENS_PER_S,
                    help="measured rate of the current policy")
    rp.add_argument("--json", help="also write the results as JSON")
    rp.set_defaults(func=run_report)
    sp = sub.add_parser("synth", help="write a synthetic Flash Next-shaped trace")
    sp.add_argument("out")
    sp.add_argument("--tokens", type=int, default=3000)
    sp.add_argument("--seed", type=int, default=1)
    sp.set_defaults(func=run_synth)
    dp = sub.add_parser("dump", help="print trace records as JSON lines")
    dp.add_argument("trace")
    dp.add_argument("--limit", type=int, default=100)
    dp.set_defaults(func=run_dump)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
