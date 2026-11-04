"""Exact audio-window gather with integer indices built on the embedding device.

No projection/cache or audio values change. Used only by the isolated experiment.
"""
import threading
import torch


def gather_on_embedding_device(embedding, start, end, device):
    offsets = (torch.arange(5, device=embedding.device, dtype=torch.int64)-2)*1
    centers = torch.arange(start, end, 1, device=embedding.device, dtype=torch.int64).unsqueeze(1) + offsets.unsqueeze(0)
    centers = torch.clamp(centers, min=0, max=embedding.shape[0]-1)
    return embedding[centers][None, ...].to(device)


class DeviceAudioIndices:
    def __init__(self, original):
        self.original = original
        self.owner = threading.get_ident()
        self.enabled = False
        self.hits = self.fallbacks = 0

    def begin(self, enabled):
        if threading.get_ident() != self.owner:
            raise ValueError('Audio index switch must stay on owner thread')
        self.enabled = bool(enabled)
        self.hits = self.fallbacks = 0

    def __call__(self, embedding, start, end, device):
        supported = (self.enabled and threading.get_ident() == self.owner and
                     embedding.is_cuda and not embedding.requires_grad and
                     embedding.dtype == torch.bfloat16 and embedding.ndim == 3 and
                     tuple(embedding.shape[1:]) == (12, 768) and embedding.shape[0] > 0 and
                     type(start) is int and type(end) is int and 0 <= end-start <= 53)
        if not supported:
            self.fallbacks += int(self.enabled)
            return self.original(embedding, start, end, device)
        self.hits += 1
        return gather_on_embedding_device(embedding, start, end, device)

    def report(self):
        return dict(enabled=self.enabled, hits=self.hits, fallbacks=self.fallbacks,
                    resident_tensor_bytes=0, maximum_index_elements=53*5,
                    integer_index_dtype='int64', changes_audio_window=False)
