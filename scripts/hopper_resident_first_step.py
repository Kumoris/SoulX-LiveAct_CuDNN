"""Exact first-call replay on top of the packed resident output backend."""
import json
import os
from pathlib import Path

from scripts import hopper_resident_generate as resident
from scripts import hopper_resident_encoder as encoder
from model_liveact.first_step_replay import FirstStepReplay


def main():
    originals = {name:getattr(resident.Runtime,name) for name in ('start','finish')}
    state = {}

    def start(runtime,index,data,cache):
        originals['start'](runtime,index,data,cache)
        if not state:
            from model_liveact.model_memory_sp import WanModel
            torch = runtime.generator.torch
            def agree(value):
                decision = torch.tensor(int(value),dtype=torch.int32)
                runtime.generator.dist.all_reduce(decision,op=runtime.generator.dist.ReduceOp.MIN,group=runtime.group)
                return bool(decision.item())
            replay = FirstStepReplay(torch,agree)
            original_forward = WanModel.forward
            def forward(model,x,*args,**kwargs):
                if args: raise ValueError('First-step entry requires keyword conditioning')
                return replay.call(original_forward,model,x,**kwargs)
            WanModel.forward = forward
            state.update(model=WanModel,original=original_forward,replay=replay)
        mode = os.environ.get('LIVEACT_H6_FIRST_STEP','on')
        if mode not in ('on','off','compare'): raise ValueError('Unknown first-step mode')
        enabled = mode=='on' or (mode=='compare' and not runtime.turn['id'].startswith(('plain-','baseline-','packed-')))
        state['replay'].begin(cache[0],enabled=enabled)

    def finish(runtime,index):
        directory = Path(runtime.turn['directory'])
        # Write before terminal status is visible to the driver.
        (directory/f'first-step-rank-{runtime.rank}.json').write_text(
            json.dumps(state['replay'].stats,indent=2)+'\n')
        return originals['finish'](runtime,index)

    resident.Runtime.start,resident.Runtime.finish = start,finish
    try:
        encoder.main()
    finally:
        resident.Runtime.start,resident.Runtime.finish = originals['start'],originals['finish']
        if state: state['model'].forward = state['original']


if __name__ == '__main__':
    main()
