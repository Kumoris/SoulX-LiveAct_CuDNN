"""Experimental wait deferral for the existing 20 FPS / tempo 1.25 path.

SoX 14.4.2 tempo.c: segment=1312, overlap=192, search=235, hop=1120.
Segment k needs at least 1400*k+310 real input samples (before pipe
buffering), and emits 1120*k samples. Thus pre-EOS output cannot exceed
4/5 of the input prefix. If that upper bound is below the window horizon,
waiting cannot complete the window: drain nonblocking and feed the next
packet. At every possible stopping boundary keep the original 10 ms drain.
No DSP, packet partition, window, or EOS code is replaced.
Source: https://github.com/chirlu/sox/blob/sox-14.4.2/src/tempo.c
"""
import ast
import inspect
import textwrap


def window_drain_wait(source, horizon, enabled):
    if not enabled:
        return .01
    if source.fps != 20 or source.preparer.factor != 1.25:
        raise ValueError('Deferred SoX drain is scoped to 20 FPS / tempo 1.25')
    # Preserve the existing first-output input marker as well as window prefixes.
    if source.first_output_input_sample is None:
        return .01
    return 0 if source.source_samples * 4 < horizon * 5 else .01


def deferred_window(original, choose):
    """Replace only the frozen window's packet drain wait argument."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
    matches = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or ast.unparse(node.func) != 'self.preparer.read_available':
            continue
        if node.args or len(node.keywords) != 1 or node.keywords[0].arg != 'wait_seconds' or ast.literal_eval(node.keywords[0].value) != .01:
            raise ValueError('Frozen PCM packet drain changed')
        node.keywords[0].value = ast.parse('_window_drain_wait(self, horizon, _drain_enabled())', mode='eval').body
        matches.append(node)
    if len(matches) != 1:
        raise ValueError('Expected one packet drain in PCM window')
    namespace = dict(original.__globals__, _window_drain_wait=window_drain_wait, _drain_enabled=choose)
    exec(compile(ast.fix_missing_locations(tree), inspect.getsourcefile(original), 'exec'), namespace)
    return namespace[original.__name__]
