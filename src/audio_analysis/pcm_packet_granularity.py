"""Optional 100 ms DSP handoff, preserving one stateful SoX process and EOS.

This only changes queue aggregation. No future packets, silence, resampling,
tempo parameters, model audio windows, or total samples are synthesized.
"""
import time
from src.audio_analysis.open_pcm import TurnCancelled


def read_100ms(queue):
    deadline=time.monotonic()+queue.timeout
    packet_bytes=3200
    with queue.condition:
        while True:
            if queue.cancelled:
                raise TurnCancelled(queue.reason or 'Turn cancelled')
            while queue.packets and len(queue.pending)<packet_bytes:
                queue.pending.extend(queue.packets.popleft())
            if len(queue.pending)>=packet_bytes or queue.eos:
                size=min(packet_bytes,len(queue.pending))
                packet=bytes(queue.pending[:size])
                del queue.pending[:size]
                queue.consumed+=size//2
                eof=queue.eos and not queue.pending and not queue.packets
                queue.condition.notify_all()
                return packet,eof
            remaining=deadline-time.monotonic()
            if remaining<=0:
                queue.cancelled=True
                queue.reason='Audio packet/EOS deadline exceeded'
                queue.condition.notify_all()
                raise TurnCancelled(queue.reason)
            queue.condition.wait(min(.1,remaining))
