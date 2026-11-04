"""Opt-in SoX I/O buffer size; preserve tempo, PCM windows and packet ordering."""
import ast
import inspect
import textwrap


def selected_buffer(mode, turn_id):
    if mode not in ('off', 'on', 'compare'):
        raise ValueError('Unknown SoX I/O buffer mode')
    enabled = mode == 'on' or mode == 'compare' and turn_id.startswith('candidate-')
    return 64 if enabled else 1024


def buffered_initializer(original, choose):
    """Change exactly the --buffer argument in the frozen constructor."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
    matches = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        if ast.unparse(node.targets[0]) != 'self.command':
            continue
        values = node.value.elts if isinstance(node.value, ast.List) else []
        if len(values) < 3 or ast.literal_eval(values[1]) != '--buffer' or ast.literal_eval(values[2]) != '1024':
            raise ValueError('Frozen SoX command changed')
        values[2] = ast.parse('_steady_buffer_argument()', mode='eval').body
        matches.append(node)
    if len(matches) != 1:
        raise ValueError('Expected one SoX buffer argument')

    def argument():
        size = choose()
        if type(size) is not int or size not in (64, 1024):
            raise ValueError('Only validated baseline/candidate buffer sizes allowed')
        return str(size)

    namespace = dict(original.__globals__, _steady_buffer_argument=argument)
    exec(compile(ast.fix_missing_locations(tree), inspect.getsourcefile(original), 'exec'), namespace)
    return namespace['__init__']
