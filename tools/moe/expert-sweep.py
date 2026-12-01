#!/usr/bin/env python3
"""Collect and analyze LLAMA_MOE_SWEEP expert traces.

collect: send labelled prompts, one at a time, to a running MoEShift server whose model
         configuration sets env.LLAMA_MOE_SWEEP, and log when each request ran.
analyze: join the sweep file with that log and report decode cache hit rates, estimated SSD
         read stalls, cold-start cost per turn and how well different warm sets predict the
         experts of the first decode steps. See docs/les/harness-hints.md.

Standard library only. The log contains labels, file names and timings, never prompt text.
"""

import argparse
from collections import Counter, defaultdict
import http.client
import json
import math
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
# English-commented repository files; a label may repeat to pool several small files.
DEFAULT_CASES = (
    ('python', 'conversion/base.py'),
    ('cpp', 'src/llama-sampler.cpp'),
    ('typescript', 'tools/ui/src/lib/stores/chat.svelte.ts'),
    ('markdown', 'docs/architecture.md'),
    ('shell', 'scripts/tool_bench.sh'),
    ('shell', 'scripts/debug-test.sh'),
    ('shell', 'scripts/sync-ggml-am.sh'),
)
TASK = ('Tool result from `cat {name}`:\n\n```\n{chunk}\n```\n\n'
        'Explain briefly what this shows, then propose one concrete improvement with a short example.')
BUCKETS = ((0, 8), (8, 16), (16, 32), (32, 64), (64, None))


# ---------------------------------------------------------------- collect

def post(port, payload, timeout):
    connection = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    try:
        connection.request('POST', '/v1/chat/completions', body=json.dumps(payload),
                           headers={'Content-Type': 'application/json'})
        response = connection.getresponse()
        body = response.read()
        if response.status != 200:
            raise ValueError(f'Server returned HTTP {response.status}; see the local server output.')
        return json.loads(body)
    finally:
        connection.close()


def chunks(text, size, count):
    lines, out, cur = text.splitlines(keepends=True), [], ''
    for line in lines:
        if len(cur) + len(line) > size and cur:
            out.append(cur)
            cur = ''
            if len(out) == count:
                break
        cur += line[:size]
    if len(cur) >= size // 4 and len(out) < count:
        out.append(cur)
    return out


def collect(args):
    if args.log.exists():
        raise ValueError(f'{args.log} exists; choose a new --log file.')
    cases = []
    for spec in args.case or [f'{label}={path}' for label, path in DEFAULT_CASES]:
        label, sep, path = spec.partition('=')
        if not sep or not label or not path:
            raise ValueError(f'--case must be LABEL=PATH, got {spec!r}')
        file = Path(path) if Path(path).is_absolute() or Path(path).exists() else ROOT / path
        parts = chunks(file.read_text(encoding='utf-8', errors='replace'), args.chars, args.chunks)
        cases.append((label, file.name, parts))
    for label in {label for label, _, _ in cases}:
        if sum(len(parts) for name, _, parts in cases if name == label) < 2:
            print(f'warning: label {label} gives fewer than two prompts; its label prediction is skipped',
                  file=sys.stderr)
    # Round-robin over labels, as an agent alternates between kinds of tool output.
    order = []
    for index in range(max(len(parts) for _, _, parts in cases)):
        order += [(label, name, index, parts[index]) for label, name, parts in cases if index < len(parts)]
    order.append(('_flush', '', 0, 'Reply with OK.'))
    with args.log.open('x', encoding='utf-8') as log:
        for number, (label, name, index, chunk) in enumerate(order):
            last = label == '_flush'
            payload = {'model': args.model, 'temperature': 0, 'seed': 42, 'stream': False,
                       'cache_prompt': False, 'max_tokens': 1 if last else args.max_tokens,
                       'chat_template_kwargs': {'enable_thinking': False},
                       'messages': [{'role': 'user', 'content':
                                     chunk if last else TASK.format(name=name, chunk=chunk)}]}
            print(f'[{number + 1}/{len(order)}] {label} {name} chunk {index}', flush=True)
            start = time.time()
            response = post(args.port, payload, args.timeout)
            end = time.time()
            record = {'label': label, 'file': name, 'chunk': index,
                      'start_ms': int(start * 1000), 'end_ms': int(end * 1000),
                      'usage': response.get('usage', {}), 'timings': response.get('timings', {})}
            log.write(json.dumps(record) + '\n')
            log.flush()
    print(f'Wrote {args.log}. Stop the server so the worker writes its last step, then run analyze.')


# ---------------------------------------------------------------- parse

def parse_ids(text):
    return [int(x) for x in text.split(',') if x]


def parse_sweep(path):
    header, steps, step = {}, [], None
    with open(path, encoding='utf-8') as fp:
        for line in fp:
            line = line.strip()
            if line.startswith('# moeshift expert sweep v2'):
                header = dict(item.split('=', 1) for item in line.split()[5:] if '=' in item)
            elif not line or line.startswith('#'):
                continue
            elif line.startswith('S '):
                fields = line.split()
                values = dict(item.split('=', 1) for item in fields[2:])
                step = {'phase': fields[1], 'step': int(values['step']), 'tokens': int(values['tokens']),
                        't': int(values['t']), 'wall_ms': int(values['wall_ms']), 'layers': {}}
                steps.append(step)
            elif line.startswith('L') and step is not None:
                fields = line.split()
                layer = {'E': [], 'P': [], 'H': {}}
                for item in fields[1:]:
                    if item.startswith(('E:', 'P:')):
                        layer[item[0]] = parse_ids(item[2:])
                    elif item.startswith('H:'):
                        layer['H'] = {int(e): int(c) for e, c in
                                      (pair.split(':') for pair in item[2:].split(',') if pair)}
                    elif '=' in item:
                        key, value = item.split('=', 1)
                        layer[key] = int(value)
                step['layers'][int(fields[0][1:])] = layer
            elif line.startswith(('L', 'P')):
                raise ValueError('This is a version 1 sweep file; rebuild MoEShift from this branch.')
    if not header:
        raise ValueError('Missing "# moeshift expert sweep v2" header.')
    return header, steps


def assign(steps, requests, slack_ms=250):
    for request in requests:
        request['steps'] = [s for s in steps
                            if request['start_ms'] - slack_ms <= s['wall_ms'] <= request['end_ms'] + slack_ms]
        request['prefill'] = [s for s in request['steps'] if s['phase'] == 'prefill']
        request['decode'] = [s for s in request['steps'] if s['phase'] == 'decode']


# ---------------------------------------------------------------- timing

def layer_gaps(step):
    """(layer, gap_us, misses) between the end of a layer's slot op and the start of the next one."""
    layers = sorted(step['layers'])
    for a, b in zip(layers, layers[1:]):
        la, lb = step['layers'][a], step['layers'][b]
        yield a, lb['ts'] - la['ti'], la['m']


def stall_model(decode_steps):
    """Median gap per layer over hit-only visits: compute and handoff without waiting on reads."""
    clean = defaultdict(list)
    for step in decode_steps:
        for layer, gap, misses in layer_gaps(step):
            if misses == 0:
                clean[layer].append(gap)
    return {layer: statistics.median(gaps) for layer, gaps in clean.items() if len(gaps) >= 5}


def step_stall_us(step, baseline):
    """Excess gap after layers that read experts: an estimate of time spent waiting on SSD reads."""
    return sum(max(0, gap - baseline[layer]) for layer, gap, misses in layer_gaps(step)
               if misses and layer in baseline)


def step_exposed_us(step):
    """Upper bound: read completion after the slot op returned, as if no GPU work overlapped it."""
    return sum(max(0, l['td'] - l['ti']) for l in step['layers'].values() if l.get('td', -1) >= 0)


def bucket_name(lo, hi):
    return f'{lo}-{hi - 1}' if hi else f'{lo}+'


# ---------------------------------------------------------------- prediction

def top(counter, capacity):
    return {e for e, _ in counter.most_common(capacity)}


def usage(steps, first):
    per_layer = defaultdict(Counter)
    for step in steps[:first]:
        for layer, values in step['layers'].items():
            per_layer[layer].update(values['E'])
    return per_layer


def recent(steps, capacity):
    """The most recently used experts per layer: what an LRU-like decode window would still hold."""
    state = defaultdict(list)
    for step in steps:
        for layer, values in step['layers'].items():
            order = state[layer]
            for e in values['E']:
                if e in order:
                    order.remove(e)
                order.append(e)
            del order[:-capacity]
    return {layer: set(order) for layer, order in state.items()}


def coverage(target, warm):
    total = hit = 0
    for layer, counts in target.items():
        chosen = warm.get(layer, set())
        total += sum(counts.values())
        hit += sum(c for e, c in counts.items() if e in chosen)
    return hit / total if total else math.nan


def cosine(a, b):
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else math.nan


def similarity(x, y):
    values = [cosine(x[layer], y[layer]) for layer in x if layer in y]
    values = [v for v in values if not math.isnan(v)]
    return statistics.mean(values) if values else math.nan


def mean(values):
    values = [v for v in values if v is not None and not math.isnan(v)]
    return statistics.mean(values) if values else math.nan


# ---------------------------------------------------------------- analyze

def analyze(args):
    header, steps = parse_sweep(args.sweep)
    requests = [json.loads(line) for line in args.log.read_text(encoding='utf-8').splitlines() if line]
    requests = [r for r in requests if r['label'] != '_flush']
    assign(steps, requests)
    requests = [r for r in requests if r['decode']]
    if not requests:
        raise ValueError('No decode steps matched the request log; check that both files are from the same run.')
    capacity = args.capacity or int(header.get('slots', 0)) or int(header.get('window', 0)) or 39
    decode_all = [s for r in requests for s in r['decode']]
    baseline = stall_model(decode_all)
    report = {'header': header, 'capacity': capacity, 'first': args.first, 'requests': []}

    # Hit rate, stall and step time by position in the reply.
    by_bucket = defaultdict(lambda: defaultdict(list))
    for r in requests:
        for k, step in enumerate(r['decode']):
            lo, hi = next(b for b in BUCKETS if k >= b[0] and (b[1] is None or k < b[1]))
            u = sum(l['u'] for l in step['layers'].values())
            m = sum(l['m'] for l in step['layers'].values())
            row = by_bucket[bucket_name(lo, hi)]
            row['hit'].append(1 - m / u if u else math.nan)
            row['miss'].append(m)
            row['stall_ms'].append(step_stall_us(step, baseline) / 1000)
            row['exposed_ms'].append(step_exposed_us(step) / 1000)
            if k + 1 < len(r['decode']):
                row['step_ms'].append((r['decode'][k + 1]['t'] - step['t']) / 1000)
    report['by_position'] = {name: {key: mean(values) for key, values in row.items()}
                             for name, row in by_bucket.items()}
    steady = report['by_position'].get(bucket_name(64, None), {})

    # Per request: prefill read waits and the decode cold start beyond the steady state.
    for r in requests:
        stalls = [step_stall_us(s, baseline) / 1000 for s in r['decode']]
        steady_stall = steady.get('stall_ms', math.nan)
        cold = sum(max(0.0, s - steady_stall) for s in stalls[:args.first]) if not math.isnan(steady_stall) else math.nan
        timings = r.get('timings', {})
        total_ms = (timings.get('prompt_ms') or 0) + (timings.get('predicted_ms') or 0)
        u = sum(l['u'] for s in r['decode'] for l in s['layers'].values())
        m = sum(l['m'] for s in r['decode'] for l in s['layers'].values())
        r['summary'] = {
            'label': r['label'], 'file': r['file'], 'chunk': r['chunk'],
            'prompt_tokens': r.get('usage', {}).get('prompt_tokens'),
            'decode_steps': len(r['decode']),
            'prompt_ms': timings.get('prompt_ms'), 'predicted_ms': timings.get('predicted_ms'),
            'prefill_read_wait_ms': sum(max(0, l.get('rd', -1)) for s in r['prefill']
                                        for l in s['layers'].values()) / 1000,
            'decode_hit_rate': 1 - m / u if u else math.nan,
            'decode_stall_ms': sum(stalls),
            'cold_excess_ms': cold,
            'cold_excess_pct': 100 * cold / total_ms if total_ms and not math.isnan(cold) else math.nan,
        }
        report['requests'].append(r['summary'])

    # Coverage of the first decode steps by candidate warm sets of `capacity` experts per layer.
    targets = [usage(r['decode'], args.first) for r in requests]
    hists = []
    for r in requests:
        hist = defaultdict(Counter)
        for step in r['prefill']:
            for layer, values in step['layers'].items():
                hist[layer].update(values['H'])
        hists.append(hist)
    cov = defaultdict(list)
    for i, r in enumerate(requests):
        target = targets[i]
        same = [targets[j] for j, o in enumerate(requests) if j != i and o['label'] == r['label']]
        other = [targets[j] for j in range(len(requests)) if j != i]

        def pooled(group):
            total = defaultdict(Counter)
            for item in group:
                for layer, counts in item.items():
                    total[layer].update(counts)
            return {layer: top(c, capacity) for layer, c in total.items()}

        last_prefill = r['prefill'][-1]['layers'] if r['prefill'] else {}
        candidates = {
            'none': {},
            'previous_turn': recent(requests[i - 1]['decode'], capacity) if i else {},
            'prefill_last_token': {layer: set(v['E']) for layer, v in last_prefill.items()},
            'prefill_histogram': {layer: top(c, capacity) for layer, c in hists[i].items()},
            'label_hint': pooled(same) if same else None,
            'global_table': pooled(other),
            'oracle': {layer: top(c, capacity) for layer, c in target.items()},
        }
        for name, warm in candidates.items():
            value = coverage(target, warm) if warm is not None else math.nan
            cov[name].append(value)
            cov[f'{name}@{r["label"]}'].append(value)
    report['coverage'] = {name: mean(values) for name, values in cov.items()}

    # Do decode experts (and prompt experts) cluster by label?
    def separability(vectors):
        within, across = [], []
        for i in range(len(requests)):
            for j in range(i + 1, len(requests)):
                s = similarity(vectors[i], vectors[j])
                (within if requests[i]['label'] == requests[j]['label'] else across).append(s)
        return {'within_label': mean(within), 'across_labels': mean(across)}
    report['similarity'] = {'decode_first_steps': separability(targets), 'prefill': separability(hists)}

    # Decision inputs, see docs/les/harness-hints.md.
    c = report['coverage']
    server_best = max(c.get('previous_turn', math.nan), c.get('prefill_histogram', math.nan))
    report['decision'] = {
        'steady_stall_share_pct': 100 * steady.get('stall_ms', math.nan) / steady.get('step_ms', math.nan)
                                  if steady.get('step_ms') else math.nan,
        'cold_excess_pct_median': statistics.median(
            [x['cold_excess_pct'] for x in report['requests'] if not math.isnan(x['cold_excess_pct'])] or [math.nan]),
        'label_hint_coverage': c.get('label_hint', math.nan),
        'best_server_only_coverage': server_best,
        'hint_gain_pp': 100 * (c.get('label_hint', math.nan) - server_best),
    }
    d = report['decision']
    if math.isnan(d['cold_excess_pct_median']) or math.isnan(d['hint_gain_pp']):
        d['verdict'] = 'insufficient data (need replies of 64+ tokens and two or more requests per label)'
    elif d['cold_excess_pct_median'] < args.min_cold_pct:
        d['verdict'] = 'no-go: the decode cold start is too small a share of a turn'
    elif d['hint_gain_pp'] < args.min_gain_pp:
        d['verdict'] = 'no-go for harness hints: server-only warm starts predict as well; build those first'
    else:
        d['verdict'] = 'go: label hints beat server-only warm starts on a material cold start'

    print_report(report)
    if args.json:
        with args.json.open('x', encoding='utf-8') as out:
            json.dump(report, out, indent=2, default=lambda v: None)
            out.write('\n')


def fmt(value, digits=1, pct=False):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return '-'
    return f'{100 * value:.{digits}f}%' if pct else f'{value:.{digits}f}'


def print_report(report):
    h = report['header']
    print(f"layers={h.get('layers')} experts={h.get('experts')} window={h.get('window')} slots={h.get('slots')} "
          f"capacity={report['capacity']} first={report['first']} requests={len(report['requests'])}\n")
    print('Decode by position in the reply (mean per token)')
    print(f"{'tokens':>8} {'hit':>7} {'misses':>7} {'stall ms':>9} {'exposed ms':>11} {'step ms':>8}")
    for lo, hi in BUCKETS:
        row = report['by_position'].get(bucket_name(lo, hi))
        if row:
            print(f"{bucket_name(lo, hi):>8} {fmt(row['hit'], pct=True):>7} {fmt(row['miss']):>7} "
                  f"{fmt(row['stall_ms'], 2):>9} {fmt(row['exposed_ms'], 2):>11} {fmt(row.get('step_ms'), 1):>8}")
    print('\nPer request')
    print(f"{'label':>10} {'prompt':>6} {'steps':>5} {'prefill ms':>10} {'read wait':>9} "
          f"{'hit':>6} {'stall ms':>8} {'cold ms':>8} {'cold %':>6}")
    for r in report['requests']:
        print(f"{r['label']:>10} {r['prompt_tokens'] or '-':>6} {r['decode_steps']:>5} {fmt(r['prompt_ms'], 0):>10} "
              f"{fmt(r['prefill_read_wait_ms'], 0):>9} {fmt(r['decode_hit_rate'], pct=True):>6} "
              f"{fmt(r['decode_stall_ms'], 0):>8} {fmt(r['cold_excess_ms'], 0):>8} {fmt(r['cold_excess_pct'], 1):>6}")
    print(f"\nCoverage of the first {report['first']} decode steps by {report['capacity']} warm experts per layer")
    for name in ('none', 'previous_turn', 'prefill_last_token', 'prefill_histogram',
                 'label_hint', 'global_table', 'oracle'):
        print(f"{name:>20} {fmt(report['coverage'].get(name), pct=True):>7}")
    labels = sorted({r['label'] for r in report['requests']})
    print('\n' + ' ' * 20 + ''.join(f'{label[:9]:>10}' for label in labels))
    for name in ('previous_turn', 'prefill_histogram', 'label_hint', 'global_table'):
        print(f'{name:>20}' + ''.join(f"{fmt(report['coverage'].get(f'{name}@{label}'), pct=True):>10}"
                                      for label in labels))
    s = report['similarity']
    print('\nMean per-layer cosine similarity of expert usage')
    for key, value in s.items():
        print(f"{key:>20} within label {fmt(value['within_label'], 3)}  across labels {fmt(value['across_labels'], 3)}")
    d = report['decision']
    print('\nDecision inputs')
    print(f"  steady-state read stall share of a decode step: {fmt(d['steady_stall_share_pct'])}%")
    print(f"  median cold-start excess per turn: {fmt(d['cold_excess_pct_median'])}% of prompt+generation time")
    print(f"  label hint coverage {fmt(d['label_hint_coverage'], pct=True)} vs best server-only "
          f"{fmt(d['best_server_only_coverage'], pct=True)}: {fmt(d['hint_gain_pp'])} pp")
    print(f"  verdict: {d['verdict']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    c = sub.add_parser('collect', help='send labelled prompts to a running server')
    c.add_argument('--model', required=True, help='configured model ID')
    c.add_argument('--port', type=int, default=8080)
    c.add_argument('--log', type=Path, required=True, help='new JSONL request log')
    c.add_argument('--case', action='append', metavar='LABEL=PATH',
                   help='labelled text file; repeat, labels may repeat (default: repository files of five kinds)')
    c.add_argument('--chunks', type=int, default=4, help='prompts per file (default 4)')
    c.add_argument('--chars', type=int, default=6000, help='characters per prompt (default 6000)')
    c.add_argument('--max-tokens', type=int, default=160, help='reply limit (default 160)')
    c.add_argument('--timeout', type=int, default=600)
    a = sub.add_parser('analyze', help='report from a sweep file and request log')
    a.add_argument('--sweep', type=Path, required=True)
    a.add_argument('--log', type=Path, required=True)
    a.add_argument('--capacity', type=int, help='warm experts per layer (default: decode slots in the sweep)')
    a.add_argument('--first', type=int, default=32, help='decode steps counted as the cold start (default 32)')
    a.add_argument('--min-cold-pct', type=float, default=5.0, help='go threshold for cold-start share (default 5)')
    a.add_argument('--min-gain-pp', type=float, default=10.0, help='go threshold for coverage gain (default 10)')
    a.add_argument('--json', type=Path, help='also write the report as JSON (new file)')
    args = parser.parse_args()
    try:
        collect(args) if args.command == 'collect' else analyze(args)
    except (OSError, ValueError, KeyError, http.client.HTTPException) as error:
        print(f'expert-sweep: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
