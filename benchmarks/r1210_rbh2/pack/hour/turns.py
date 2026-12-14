"""Index the original AgentX export by physical conversation tree and turn.

Uses ds-m64/threeviews/export.py's trace/root and first-credit pairing keys. Only
numeric metadata are retained for COMMON.md's later A/B sensitivity analysis.
"""
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path


def open_export(path):
    return (gzip.open if path.suffix == '.gz' else open)(path, 'rb')


def metric(record, key):
    item = record.get(key, {})
    value = item.get('value') if isinstance(item, dict) else item
    return value if type(value) in (int, float) and math.isfinite(value) else None


def summarize(path, t0, duration, dest):
    earliest = int(t0 * 1e9)
    cutoff = earliest + duration * 10**9
    counts = Counter()
    categories = Counter()
    digest = hashlib.sha256()
    roots = {}
    seen = set()
    first_profile = last_profile = None
    official_tokens = 0
    official_rows = 0
    with open_export(path) as stream:
        for line in stream:
            if not line.endswith(b'\n'):
                raise ValueError('Incomplete last line of original AIPerf export')
            digest.update(line)
            row = json.loads(line)
            md, metrics = row['metadata'], row.get('metrics') or {}
            phase = md.get('benchmark_phase')
            counts['records'] += 1
            if phase not in ('warmup', 'profiling'):
                continue
            counts[phase] += 1
            error = row.get('error') or md.get('error')
            if error:
                counts[phase+'_errors'] += 1
                category = error.get('type') or error.get('code') if isinstance(error,dict) else type(error).__name__
                categories[str(category or 'unspecified')] += 1
            if md.get('was_cancelled'):
                counts[phase+'_cancelled'] += 1
            # InferenceX artifacts.load_profile_records drops nonprofiling and
            # top-level error rows. Throughput uses the full exported span.
            if phase == 'profiling' and not row.get('error'):
                official_rows += 1
                for key in ('input_sequence_length','output_sequence_length'):
                    value = metric(metrics,key)
                    if value is not None:
                        official_tokens += int(value)
                st,en = md.get('request_start_ns'),md.get('request_end_ns')
                if st:
                    first_profile = min(first_profile or st, st)
                if en:
                    last_profile = max(last_profile or en, en)
            root = md.get('root_correlation_id') or md.get('x_correlation_id')
            conv, trace = md['conversation_id'], md['source_trace_id']
            if conv.split('::', 1)[0] != trace or not root:
                raise ValueError('Ambiguous export conversation/trace identity')
            tree = roots.setdefault(root, dict(trace=trace, root=root, first_credit=None,
                first_warm=None, warm_n=0, warm_peak=None, warm_keys=[], first=None, turns=[]))
            if tree['trace'] != trace:
                raise ValueError('One conversation tree matched multiple source traces')
            start = md.get('request_start_ns')
            credit = (md['session_num'], md.get('credit_issued_ns') or start)
            tree['first_credit'] = min(credit, tree['first_credit'] or credit)
            prompt, cached = metric(metrics, 'usage_prompt_tokens'), metric(metrics, 'usage_prompt_cache_read_tokens')
            if prompt is None or cached is None or not 0 <= cached <= prompt:
                cached = None
            if phase == 'warmup':
                tree['warm_n'] += 1
                tree['warm_keys'].append((conv,md['turn_index']))
                if prompt is not None:
                    tree['warm_peak'] = max(tree['warm_peak'] or 0, prompt)
                tree['first_warm'] = min(credit, tree['first_warm'] or credit)
                continue
            if start is None:
                counts['uncertain_start'] += 1
                continue
            if earliest <= start < cutoff:
                first = (start, md['session_num'], prompt, cached, conv, md['turn_index'])
                if tree['first'] is None or first[:2] < tree['first'][:2]:
                    tree['first'] = first
            if error or md.get('was_cancelled'):
                counts['error_or_cancelled'] += 1
                continue
            end, output = md.get('request_end_ns'), metric(metrics, 'usage_completion_tokens')
            if not end or prompt is None or output is None:
                counts['missing_usage_or_end'] += 1
                continue
            key = (root, conv, md['turn_index'])
            if key in seen:
                raise ValueError('Duplicate physical root/stream/turn in original export')
            seen.add(key)
            ttft = metric(metrics, 'time_to_first_token')
            ttft_unit = metrics.get('time_to_first_token', {}).get('unit')
            scales = {'s': 1., 'ms': .001, 'us': .000001, 'ns': 1e-9}
            ttft = ttft * scales[ttft_unit] if ttft is not None and ttft_unit in scales else None
            # Retain drain turns; strict window comparisons select by end time.
            tree['turns'].append((conv, md['turn_index'], start, end, prompt, output, ttft, cached))
    groups = defaultdict(list)
    for tree in roots.values():
        keys = sorted(tree.pop('warm_keys'))
        signature = hashlib.sha256(json.dumps(keys,separators=(',',':')).encode()).hexdigest() if keys else None
        tree['warm_signature'] = signature
        groups[tree['trace'], signature].append(tree)
    trees = {}
    for (trace, signature), group in groups.items():
        origin = 'W'+signature[:16]+'-' if signature else 'R'
        group.sort(key=lambda tree: tree['first_warm'] or tree['first_credit'])
        for index, tree in enumerate(group, 1):
            tree['completed_in_window'] = sum(earliest <= t[3] < cutoff for t in tree['turns'])
            trees[f'{trace}/{origin}{index:02d}'] = tree
    span = (last_profile-first_profile)/1e9 if first_profile and last_profile and last_profile>first_profile else None
    source = dict(official_record_crosscheck=dict(rows=official_rows, token_sum=official_tokens,
                  observed_duration_s=span, total_tok_s=official_tokens/span if span else None), source=str(path), sha256_uncompressed=digest.hexdigest(), counts=dict(counts),
        start_epoch=t0, end_epoch=t0 + duration, trees=len(trees), error_categories=dict(categories),
        first_with_zero_hits=sum(t['first'] is not None and t['first'][3] == 0 for t in trees.values()),
        first_with_known_hits=sum(t['first'] is not None and t['first'][3] is not None for t in trees.values()),
        warm_trees_without_first=sum(t['warm_n'] > 0 and t['first'] is None for t in trees.values()))
    part = dest.with_suffix('.part')
    with gzip.open(part, 'wt', compresslevel=2) as out:
        json.dump(dict(source=source, trees=trees), out, separators=(',', ':'), allow_nan=False)
    part.replace(dest)
    return source
