"""One bounded BF16 ConvKV input-transpose workspace; convolution unchanged.

The reference ATen convolution materializes channel-major contiguous input.
Only that exact data permutation is replaced; no fused convolution/reduction,
RoPE, cache write, or communication math is changed.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_input(X, OUT, CHANNELS:tl.constexpr, TOKENS:tl.constexpr,
                     STRIDE_C:tl.constexpr, STRIDE_T:tl.constexpr,
                     TILE:tl.constexpr):
    t=tl.program_id(0)*TILE+tl.arange(0,TILE)
    c=tl.program_id(1)*TILE+tl.arange(0,TILE)
    value=tl.load(X+t[:,None]*STRIDE_T+c[None,:]*STRIDE_C,
        mask=(t[:,None]<TOKENS)&(c[None,:]<CHANNELS),other=0)
    tl.store(OUT+c[None,:]*TOKENS+t[:,None],value,
        mask=(t[:,None]<TOKENS)&(c[None,:]<CHANNELS))


def eligible(value):
    return (not torch.is_grad_enabled() and not value.requires_grad and value.is_cuda
        and value.dtype==torch.bfloat16 and value.ndim==3 and value.shape[0]==1
        and value.shape[1]==5120 and value.shape[2]==5850
        and value.stride(1)==1 and value.stride(2)==5120)


class ConvInputWorkspace:
    def __init__(self, mode='tiled'):
        if mode not in ('copy','tiled'):raise ValueError('Unknown workspace layout method')
        self.mode=mode;self.buffer=None;self.stream=None;self.restores=[]
        self.hits=0;self.fallbacks=0;self.allocations=0

    def contiguous(self, value):
        if not eligible(value):
            self.fallbacks+=1
            return value
        stream=int(torch.cuda.current_stream(value.device).cuda_stream)
        if self.buffer is not None and (self.buffer.device!=value.device or stream!=self.stream):
            self.fallbacks+=1
            return value
        if self.buffer is None:
            self.buffer=torch.empty(value.shape,device=value.device,dtype=value.dtype)
            self.stream=stream;self.allocations+=1
        if self.mode=='copy':self.buffer.copy_(value)
        else:
            _transpose_input[(triton.cdiv(value.shape[2],32),triton.cdiv(value.shape[1],32))](
                value,self.buffer,value.shape[1],value.shape[2],value.stride(1),value.stride(2),32,num_warps=4)
        self.hits+=1
        return self.buffer

    def attach(self, model):
        for block in model.blocks:
            conv=block.self_attn.memory_proj_k
            if (conv.in_channels,conv.out_channels,conv.groups,conv.kernel_size,conv.stride,conv.padding,conv.dilation,conv.bias)!=(5120,5120,5120,(5,),(5,),(0,),(1,),None):
                raise ValueError('Only original depthwise ConvKV is supported')
            old=conv.forward;had='forward' in conv.__dict__;previous=conv.__dict__.get('forward')
            def forward(value,old=old):return old(self.contiguous(value))
            conv.forward=forward;self.restores.append((conv,had,previous))

    def report(self):
        return dict(mode=self.mode,hits=self.hits,fallbacks=self.fallbacks,allocations=self.allocations,
            resident_bytes=0 if self.buffer is None else self.buffer.numel()*self.buffer.element_size(),
            data_ptr=None if self.buffer is None else self.buffer.data_ptr(),owner_stream=self.stream,
            maximum_buffers=1,convolution_kernel_unchanged=True,kv_write_order_unchanged=True,
            lifetime='same compute stream: transpose -> original convolution consumes -> next transpose; scratch never supplied to NCCL or retained in KV')

    def close(self):
        for mod,had,old in reversed(self.restores):
            if had:mod.forward=old
            else:mod.__dict__.pop('forward',None)
        self.restores.clear();self.buffer=None;self.stream=None
