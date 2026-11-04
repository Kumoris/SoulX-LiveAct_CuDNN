"""Explicit five-factor registry and evidence checks; no GPU imports."""
from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path


@dataclass(frozen=True)
class Configuration:
    name: str
    packed_pixels: bool
    replay: bool
    packet_samples: int
    drain_after_dit: int | None
    local_ffmpeg: bool

    def record(self):
        return asdict(self)


B5 = Configuration('B5', True, True, 1600, 2, True)
REGISTRY = {'B0': Configuration('B0', False, False, 3200, None, False), 'B5': B5}
FACTORS = {'O1': ('packed_pixels', False), 'O2': ('replay', False),
           'O3': ('packet_samples', 3200), 'O4': ('drain_after_dit', None),
           'O5': ('local_ffmpeg', False)}
for factor, (field, value) in FACTORS.items():
    name = 'B5-minus-' + factor
    REGISTRY[name] = replace(B5, name=name, **{field: value})
N1 = replace(B5, name='N1', drain_after_dit=1)


def configuration(name, *, allow_n1=False):
    if name == 'N1' and allow_n1:
        return N1
    if name not in REGISTRY:
        raise ValueError('Unknown or unapproved configuration: ' + str(name))
    return REGISTRY[name]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def matrix():
    return {name: config.record() for name, config in REGISTRY.items()}


def schedule(comparison, *, pairs=None):
    if comparison == 'M1':
        control, count = 'B0', 8
    elif comparison.startswith('M2-') and comparison[3:] in FACTORS:
        control, count = 'B5-minus-' + comparison[3:], 4
    elif comparison == 'N1':
        control, count = 'B5', 4
    else:
        raise ValueError('Unknown comparison')
    candidate = 'N1' if comparison == 'N1' else 'B5'
    if pairs is not None and pairs != count:
        raise ValueError('Do not change the preregistered sample count')
    rows = []
    for fixture in ('c2', 'human'):
        for pair in range(count):
            order = (control, candidate) if pair % 4 in (0, 3) else (candidate, control)
            for position, variant in enumerate(order):
                rows.append(dict(fixture=fixture, comparison_id=comparison,
                                 pair_id=pair, position=position, variant=variant))
    return rows


def validate_control(control, turn_id, *, allow_n1=False):
    required = {'turn_id', 'variant', 'phase', 'state_audit', 'probe'}
    if not required <= control.keys() or control['turn_id'] != turn_id:
        raise ValueError('Missing control fields or control belongs to another request')
    config = configuration(control['variant'], allow_n1=allow_n1)
    if control['phase'] == 'measure' and (control['state_audit'] or control['probe']):
        raise ValueError('Performance requests cannot contain state scans or ready probes')
    return config


def audit_effective(config, records, *, require_hit):
    """Validate observed behavior, not just requested switches."""
    if len(records) != 2 or sorted(r.get('rank') for r in records) != [0, 1]:
        raise ValueError('Both rank records are required')
    for record in records:
        if record['config'] != config.record():
            raise ValueError('Runtime configuration differs from registration')
        replay = record['replay']
        if replay['enabled'] != config.replay:
            raise ValueError('Replay switch differs')
        if config.replay and require_hit and (replay['hits'] != 1 or not replay['canary_verified']):
            raise ValueError('Warm replay did not hit a verified entry')
        if not config.replay and (replay['hits'] or replay['snapshot_bytes'] or record['snapshot_resident_bytes']):
            raise ValueError('Disabled replay retained a snapshot or skipped computation')
        if not record['packet_samples'] or set(record['packet_samples']) != {config.packet_samples}:
            raise ValueError('Observed audio granularity differs')
        if record['output_peak'] > 2 or record['additional_cuda_synchronizations']:
            raise ValueError('Output capacity or synchronization changed')
        completions = record['completions']
        if [x['output_block'] for x in completions] != list(range(len(completions))):
            raise ValueError('Output completion not ordered/exactly once')
        for event in record['drains']:
            if event['drained'] and event['dit_calls_completed'] != config.drain_after_dit:
                raise ValueError('Observed output boundary differs')
        if config.drain_after_dit is None and any(x['drained'] for x in record['drains']):
            raise ValueError('Original two-slot baseline used early draining')
        if config.drain_after_dit is not None and sum(x['drained'] for x in record['drains']) != max(0,len(completions)-2):
            raise ValueError('Registered fixed boundary was not used for every predecessor')
    if [(x['output_block'], x['driving_block'], x['source_eof']) for x in records[0]['completions']] != [
            (x['output_block'], x['driving_block'], x['source_eof']) for x in records[1]['completions']]:
        raise ValueError('Ranks disagree on completion/collective sequence')
    encoder = records[0]['encoder']
    if encoder['encoder_mode'] != ('optimized' if config.packed_pixels else 'baseline') or encoder['layout'] != 'packed':
        raise ValueError('Actual pixel path differs from historical O1 package')
    commands = records[0]['encoder_commands']
    if not commands:
        raise ValueError('Missing actual FFmpeg commands')
    for command in commands:
        if command['local_runtime'] != config.local_ffmpeg or command['bounded_filters'] != config.packed_pixels:
            raise ValueError('Actual FFmpeg routing differs')
        if command['binary'] != record['runtime'][('binary' if config.local_ffmpeg else 'source')]:
            raise ValueError('Wrong FFmpeg binary')
    if len(commands)!=len(records[0]['completions']):
        raise ValueError('Missing or repeated segment encode')
    return True
