"""Final-consumer K caching, preserving projection/Norm order and FP8 stamps.

Experimental only. The outer scope is entered by the resident DiT adapter, so
no model.forward instance wrapper can shadow the class-level first-step replay.
"""
import ast
from contextlib import contextmanager
from functools import wraps
import inspect
import textwrap
import types
import torch
from torch import nn
from model_liveact import condition_cache as base
from model_liveact.hopper_condition_cache import parameter_and_buffer_stamps


class FinalKey(nn.Module):
    def __init__(self, projection, norm):
        super().__init__()
        self.projection, self.norm = projection, norm
        self.training = False

    def forward(self, value):
        return self.norm(self.projection(value))


class FinalKeyEntry(base.ProjectionEntry):
    def __call__(self, *args, **kwargs):
        self.module.training = self.module.projection.training or self.module.norm.training
        return super().__call__(*args, **kwargs)


def final_key_forward(original, consume):
    """Only replace the two entire K+Norm expressions in actual cross source."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
    found = {'self.norm_k(self.k(context))':0, 'self.norm_k_img(self.k_img(context_img))':0}
    class Replace(ast.NodeTransformer):
        def visit_Call(self, node):
            text = ast.unparse(node)
            if text in found:
                found[text] += 1
                role, arg = ('text', 'context') if text == 'self.norm_k(self.k(context))' else ('image', 'context_img')
                return ast.copy_location(ast.Call(func=ast.Name(id='_final_key',ctx=ast.Load()),
                    args=[ast.Constant(role),ast.Name(id=arg,ctx=ast.Load())],keywords=[]),node)
            return self.generic_visit(node)
    tree=ast.fix_missing_locations(Replace().visit(tree))
    if any(n != 1 for n in found.values()): raise ValueError('Cross-attention final-key source changed')
    ns=dict(original.__globals__,_final_key=consume)
    exec(compile(tree,inspect.getsourcefile(original),'exec'),ns)
    return ns[original.__name__]


class CompactConditionCache:
    def __init__(self, model, mode):
        if mode not in ('text-image','text-image-audio'):raise ValueError('Unknown compact cache policy')
        self.model,self.mode=model,mode
        self.entries=[];self.restores=[];self.task_resets=0
        self.old_stamps=base.parameter_stamps
        base.parameter_stamps=parameter_and_buffer_stamps
        def entry(name, module, channel):
            cls=FinalKeyEntry if isinstance(module,FinalKey) else base.ProjectionEntry
            value=cls(name,module,channel,model)
            self.entries.append(value)
            return value
        def wrap(name,module,channel):
            e=entry(name,module,channel)
            had='forward' in module.__dict__;old=module.__dict__.get('forward')
            self.restores.append((module,had,old))
            module.forward=e
        wrap('text_embedding',model.text_embedding,'text')
        wrap('img_emb',model.img_emb,'image')
        for i,block in enumerate(model.blocks):
            cross=block.cross_attn
            projected={role:entry(f'blocks.{i}.cross_attn.final_{role}_k',FinalKey(p,n),role)
                for role,p,n in [('text',cross.k,cross.norm_k),('image',cross.k_img,cross.norm_k_img)]}
            def consume(role,value,projected=projected):return projected[role](value)
            had='forward' in cross.__dict__;old=cross.__dict__.get('forward')
            self.restores.append((cross,had,old))
            cross.forward=types.MethodType(final_key_forward(cross.forward,consume),cross)
            wrap(f'blocks.{i}.cross_attn.v',cross.v,'text')
            wrap(f'blocks.{i}.cross_attn.v_img',cross.v_img,'image')
            if mode=='text-image-audio':
                wrap(f'blocks.{i}.audio_cross_attn.kv_linear',block.audio_cross_attn.kv_linear,'audio')
        if mode=='text-image-audio':wrap('audio_proj',model.audio_proj,'audio')

    @contextmanager
    def scope(self, kwargs):
        model=self.model
        context=kwargs.get('context');context=tuple(context) if isinstance(context,(tuple,list)) else ()
        clip,audio=kwargs.get('clip_fea'),kwargs.get('audio')
        refs=context+tuple(t for t in (clip,audio) if isinstance(t,torch.Tensor))
        stamps=tuple(base.tensor_stamp(t) for t in refs)
        tw,_,tv=parameter_and_buffer_stamps(model.text_embedding)
        iw,_,iv=parameter_and_buffer_stamps(model.img_emb)
        aw,_,av=parameter_and_buffer_stamps(model.audio_proj)
        enabled=(bool(context) and isinstance(clip,torch.Tensor) and isinstance(audio,torch.Tensor)
            and not model.training and not torch.is_grad_enabled() and all(s is not None for s in stamps) and tv and iv and av)
        value=dict(owner=model,enabled=enabled,references=refs,execution=base.execution_stamp(),
            text=(tuple(base.tensor_stamp(t) for t in context),tw,iw),image=(base.tensor_stamp(clip),iw),
            audio=(base.tensor_stamp(audio),aw,getattr(model,'audio_window',None),getattr(model,'vae_scale',None)))
        token=base._SCOPE.set(value)
        try:yield
        finally:base._SCOPE.reset(token)

    def clear(self):
        for e in self.entries:e.clear()
        self.task_resets+=1

    def report(self):
        rows=[e.report() for e in self.entries]
        return dict(mode=self.mode,task_resets=self.task_resets,operations=rows,
            **{key:sum(r[key] for r in rows) for key in ('hits','misses','bypasses','resident_entries','cached_tensor_bytes')},
            maximum_entries=len(self.entries),raw_cross_k_retained=False,
            projection_and_norm_original_order=True,fp8_weight_and_buffer_versions_tracked=True,
            model_forward_shadowed=False,query_or_self_attention_cached=False)

    def close(self):
        self.clear()
        for module,had,original in reversed(self.restores):
            if had:module.forward=original
            else:module.__dict__.pop('forward',None)
        self.restores.clear();base.parameter_stamps=self.old_stamps
