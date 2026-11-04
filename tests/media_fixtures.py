"""Generated CPU media fixtures; no private source media required."""
from pathlib import Path
import time
from types import SimpleNamespace
import numpy as np
import torch


def turn(directory):
    directory.mkdir()
    signal = (8000*np.sin(2*np.pi*220*np.arange(48000)/16000)).astype('<i2')
    (directory/'audio.pcm').write_bytes(signal.tobytes())
    return SimpleNamespace(directory=directory, queue=SimpleNamespace(cancelled=False), id='fixture', chunks=[])


def row(block=0):
    return dict(block=block, effective_frames=21, pts_start_seconds=block*1.05,
                pts_end_seconds=(block+1)*1.05, completed_at=time.monotonic(), input_snapshot={})


def tensor():
    return torch.randn((1,3,21,32,32), generator=torch.Generator().manual_seed(19),
                       dtype=torch.bfloat16).clamp(-1,1)
