"""Request-paired, fail-closed five-factor analysis and complete media audit."""
import csv
import json
import math
from pathlib import Path
import random
import statistics
import tarfile
from collections import defaultdict

from scripts.baseline_comparison_config import configuration, audit_effective, write, sha

SCALARS = ('first_readable_seconds', 'extra_start_buffer_seconds',
    'earliest_recorded_continuous_start_seconds', 'first_to_second_seconds',
    'first_full_cpu_seconds', 'first_full_readable_seconds', 'pixel_preparation_seconds',
    'cpu_to_readable_seconds', 'necessary_audio_to_first_readable',
    'eos_to_last_readable_seconds', 'eos_to_terminal_seconds', 'end_to_end_seconds', 'rtf',
    'ffmpeg_communicate_median_seconds')
TARGETS = {'M1': ['first_readable_seconds', 'extra_start_buffer_seconds'],
    'M2-O1': ['pixel_preparation_seconds'], 'M2-O2': ['first_readable_seconds'],
    'M2-O3': ['first_full_cpu_seconds'], 'M2-O4': ['extra_start_buffer_seconds', 'first_to_second_seconds'],
    'M2-O5': ['ffmpeg_communicate_median_seconds', 'cpu_to_readable_seconds'], 'N1': ['extra_start_buffer_seconds']}


def quantile(values, q):
    values = sorted(values)
    if not values:
        return None
    at = (len(values)-1)*q
    lo = int(at)
    return values[lo] + (values[min(lo+1, len(values)-1)]-values[lo])*(at-lo)


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def distribution(values):
    if not values or not all(finite(x) for x in values):
        return None
    return dict(n=len(values), p50=quantile(values, .5), p95=quantile(values, .95),
                p99=quantile(values, .99), maximum=max(values), minimum=min(values), mean=statistics.mean(values))


def bootstrap(values):
    rng = random.Random(42)
    means = [statistics.mean(rng.choices(values, k=len(values))) for _ in range(10000)]
    return [quantile(means, .025), quantile(means, .975)]


def pair_rows(rows, comparison, fixture, expected):
    control = 'B0' if comparison == 'M1' else 'B5' if comparison == 'N1' else 'B5-minus-'+comparison[3:]
    candidate = 'N1' if comparison == 'N1' else 'B5'
    grouped = defaultdict(dict)
    issues = []
    for row in rows:
        if row.get('phase') != 'measure' or row.get('comparison_id') != comparison or row.get('fixture') != fixture:
            continue
        key, variant = row.get('pair_id'), row.get('variant')
        if key not in range(expected) or variant not in (control, candidate):
            issues.append(dict(reason='unexpected_pair_or_variant', pair_id=key, variant=variant))
            continue
        if variant in grouped[key]:
            raise ValueError(f'Duplicate pairing key: {fixture}/{comparison}/{key}/{variant}')
        grouped[key][variant] = row
    pairs = []
    for key in range(expected):
        group = grouped[key]
        if set(group) != {control, candidate}:
            issues.append(dict(reason='missing_pair', pair_id=key, present=sorted(group)))
            continue
        a, b = group[control], group[candidate]
        if any(x.get('status') != 'completed' or not x.get('effective_config_verified') for x in (a,b)):
            issues.append(dict(reason='failed_or_unverified_request', pair_id=key))
            continue
        if a.get('allocation') != b.get('allocation') or a.get('source_version') != b.get('source_version'):
            issues.append(dict(reason='pair_crosses_allocation_or_source', pair_id=key))
            continue
        pairs.append((a,b))
    return pairs, issues


def paired_effect(pairs, metric):
    if not pairs or any(not finite(r.get(metric)) for pair in pairs for r in pair):
        return dict(evidence_status='insufficient', reason='missing_nonfinite_metric')
    a, b = ([p[i][metric] for p in pairs] for i in (0,1))
    difference = [x-y for x,y in zip(a,b)]
    am, bm = statistics.median(a), statistics.median(b)
    return dict(evidence_status='complete', n=len(pairs), baseline=distribution(a), candidate=distribution(b),
        difference_of_medians=am-bm, paired_mean=statistics.mean(difference), paired_median=statistics.median(difference),
        paired_mean_bootstrap95=bootstrap(difference), wins=sum(x>0 for x in difference),
        median_relative_reduction=(am-bm)/am if am else None, paired_differences=difference,
        interval_interpretation='Exploratory request-paired percentile bootstrap; no familywise significance claim')


def strict_summary(rows):
    issues = [r.get('name') for r in rows if any(not r.get(k) or
        any(not finite(v) or v <= 0 for v in r[k]) for k in ('strict_cpu_intervals','strict_encoded_intervals'))]
    if not rows or issues:
        return dict(evidence_status='insufficient', invalid_requests=issues, cpu_fps=None,
                    cpu=None, encoded=None, realtime_passed=False)
    cpu = [v for r in rows for v in r['strict_cpu_intervals']]
    enc = [v for r in rows for v in r['strict_encoded_intervals']]
    fps = 32*len(cpu)/sum(cpu)
    return dict(evidence_status='complete', intervals=len(cpu), cpu_fps=fps,
        cpu=distribution(cpu), encoded=distribution(enc),
        realtime_passed=fps>=20 and quantile(cpu,.95)<=1.6 and quantile(enc,.95)<=1.6)


def analyze_rows(rows, expected_matrix):
    output = {}
    for comparison, expected in expected_matrix.items():
        for fixture in ('c2','human'):
            pairs, issues = pair_rows(rows, comparison, fixture, expected)
            metrics = {k:paired_effect(pairs,k) for k in SCALARS}
            if pairs:
                for metric,effect in metrics.items():
                    if effect['evidence_status']!='complete':
                        issues.append(dict(reason='missing_required_scalar',metric=metric))
            baseline = strict_summary([a for a,b in pairs])
            candidate = strict_summary([b for a,b in pairs])
            memory = {}
            for metric in ('gpu_peak_allocated_bytes','gpu_peak_reserved_bytes','gpu_allocated_end_bytes','gpu_reserved_end_bytes'):
                if pairs and all(len(r.get(metric,[]))==2 and all(finite(v) for v in r[metric]) for p in pairs for r in p):
                    memory[metric] = [dict(rank=rank,
                        baseline_max=max(a[metric][rank] for a,b in pairs)/2**30,
                        candidate_max=max(b[metric][rank] for a,b in pairs)/2**30,
                        paired_mean_increment=statistics.mean((b[metric][rank]-a[metric][rank])/2**30 for a,b in pairs)) for rank in (0,1)]
            value = dict(evidence_status='insufficient' if issues else 'complete', planned_pairs=expected,
                complete_pairs=len(pairs), issues=issues, targets=TARGETS[comparison], metrics=metrics,
                baseline_strict=baseline, candidate_strict=candidate, memory_GiB=memory)
            if baseline['evidence_status']==candidate['evidence_status']=='complete':
                differences=[statistics.mean(a['strict_cpu_intervals'])-statistics.mean(b['strict_cpu_intervals']) for a,b in pairs]
                value['strict_cpu_interval_paired_mean95'] = bootstrap(differences)
                value['cpu_fps_relative_gain'] = candidate['cpu_fps']/baseline['cpu_fps']-1
            if comparison == 'N1':
                value['adoption'] = n1_decision(value)
            output[comparison+'/'+fixture] = value
    return output


def n1_decision(group):
    m = group['metrics']; a=group['baseline_strict']; b=group['candidate_strict']
    if group['evidence_status']!='complete' or a['evidence_status']!='complete' or b['evidence_status']!='complete' or any(m[k]['evidence_status']!='complete' for k in ('extra_start_buffer_seconds','earliest_recorded_continuous_start_seconds','first_readable_seconds','end_to_end_seconds')):
        return dict(accepted=False, reason='insufficient')
    memory = group['memory_GiB'].get('gpu_peak_allocated_bytes', [])
    checks = dict(buffer=m['extra_start_buffer_seconds']['median_relative_reduction']>=.05,
        positive_ci=m['extra_start_buffer_seconds']['paired_mean_bootstrap95'][0]>0,
        continuous_start=m['earliest_recorded_continuous_start_seconds']['difference_of_medians']>=0,
        cpu=b['cpu_fps']/a['cpu_fps']>=.995,
        encoded_tail=b['encoded']['p95']-a['encoded']['p95']<=.015,
        first=m['first_readable_seconds']['median_relative_reduction']>=-.02,
        e2e=m['end_to_end_seconds']['median_relative_reduction']>=-.02,
        memory=len(memory)==2 and all(x['candidate_max']-x['baseline_max']<=1.25 for x in memory))
    return dict(accepted=False, performance_checks=checks, performance_passed=all(checks.values()),
                reason='Media/state/recovery gate must also pass before any adoption')

