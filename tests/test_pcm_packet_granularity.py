import math
from pathlib import Path
import threading
import time
import types
import unittest
import wave

import numpy as np
from src.audio_analysis.open_pcm import OpenPCMQueue, OpenPreparedPCM, TurnCancelled
from src.audio_analysis.pcm_packet_granularity import read_100ms

ROOT=Path(__file__).resolve().parents[1]


class PacketGranularityTests(unittest.TestCase):
    def test_no_second_packet_or_eos_is_needed_for_a_complete_100ms_packet(self):
        queue=OpenPCMQueue();packet=bytes(3200);queue.push(packet)
        start=time.monotonic();value,eof=read_100ms(queue)
        self.assertEqual(value,packet);self.assertFalse(eof)
        self.assertLess(time.monotonic()-start,.1)
        self.assertEqual(queue.consumed,1600)

    def test_partial_packet_requires_eos_and_cancel_still_clears_everything(self):
        queue=OpenPCMQueue(timeout=.05);queue.push(bytes(1600))
        with self.assertRaises(TurnCancelled):read_100ms(queue)
        queue=OpenPCMQueue();queue.push(bytes(6400));queue.push(bytes(6400));queue.push(bytes(3210));queue.finish()
        values=[]
        while True:
            value,eof=read_100ms(queue);values.append(value)
            if eof:break
        self.assertEqual(sum(map(len,values)),16010);self.assertEqual(len(values[-1]),10)
        queue=OpenPCMQueue();queue.push(bytes(3200));queue.cancel()
        with self.assertRaises(TurnCancelled):read_100ms(queue)
        self.assertEqual(queue.report()['pending_samples'],0)

    def test_every_real_sox_window_is_exact_for_different_lengths_and_silence(self):
        # Deterministic PCM fixtures keep the real SoX test self-contained.
        samples = np.arange(232000, dtype=np.float64)
        longer = (12000*np.sin(2*np.pi*220*samples/16000)).astype('<i2').tobytes()
        c2 = longer[:320000]
        fixtures=[c2,c2[:160000],longer,bytes(96000),c2[:96000]+bytes(32000)+longer[:96000]]
        for pcm in fixtures:
            outputs=[]
            for small in (False,True):
                queue=OpenPCMQueue()
                if small:queue.read_packet=types.MethodType(read_100ms,queue)
                errors=[]
                def send():
                    try:
                        for offset in range(0,len(pcm),3200):queue.push(pcm[offset:offset+3200])
                        queue.finish()
                    except Exception as error:errors.append(error)
                thread=threading.Thread(target=send);thread.start()
                source=OpenPreparedPCM(queue,fps=20,sox=None)
                rows=[]
                try:
                    frames=math.ceil(len(pcm)/32000*20-1e-7)
                    blocks=1+math.ceil(max(0,frames-21)/32)
                    for block in range(blocks):
                        start=max(0,(block-1)*32);end=21 if block==0 else start+53
                        window,data,meta=source.window(start,end,history_seconds=4,extra_lookahead_seconds=.5)
                        bounds=window.as_dict();bounds.pop('total_prepared_samples')
                        rows.append((bounds,data,meta['input_samples_received']))
                finally:source.close();thread.join(5)
                self.assertFalse(thread.is_alive());self.assertFalse(errors)
                self.assertTrue(queue.eos);self.assertEqual(queue.consumed,len(pcm)//2)
                outputs.append(rows)
            for before,after in zip(*outputs):
                self.assertEqual(before[0],after[0])
                np.testing.assert_array_equal(before[1],after[1])
                self.assertLessEqual(after[2],before[2])


if __name__=='__main__':unittest.main()
