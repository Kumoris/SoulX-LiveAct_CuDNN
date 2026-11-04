"""Bound two VAE CUDA streams across fully completed resident turns.

Only resource ownership changes. The original backend still waits, gathers,
copies, drains its per-turn executor, and synchronizes both streams at close.
"""
import ast
import inspect
import textwrap


class StreamPool:
    def __init__(self, factory):
        self.factory = factory
        self.rank = None
        self.streams = {}

    def get(self, role, rank, *, reuse):
        if role not in ('decode','copy'):
            raise ValueError('Only two VAE stream roles are supported')
        if not reuse:
            return self.factory(device=rank)
        if self.rank is not None and rank != self.rank:
            raise ValueError('A resident stream pool belongs to one GPU rank')
        self.rank = rank
        if role not in self.streams:
            self.streams[role] = self.factory(device=rank)
        return self.streams[role]

    def report(self):
        return dict(rank=self.rank, retained_streams=len(self.streams), limit=2,
                    executor_reused=False, collective_order_changed=False)


def pooled_initializer(original, stream):
    """Replace only two allocations, retaining every original wait/close rule."""
    tree=ast.parse(textwrap.dedent(inspect.getsource(original)))
    counts=dict(decode=0,copy=0)
    class Replace(ast.NodeTransformer):
        def visit_Assign(self,node):
            for role in counts:
                if ast.unparse(node)==f'self.{role}_stream = torch.cuda.Stream(device=rank)':
                    counts[role]+=1
                    node.value=ast.parse(f'_resident_stream({role!r}, rank)',mode='eval').body
                    return node
            return self.generic_visit(node)
    tree=ast.fix_missing_locations(Replace().visit(tree))
    if counts!=dict(decode=1,copy=1):raise ValueError('VAE stream allocation boundaries changed: '+str(counts))
    namespace=dict(original.__globals__,_resident_stream=stream)
    exec(compile(tree,inspect.getsourcefile(original),'exec'),namespace)
    return namespace['__init__']
