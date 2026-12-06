"""Exercise the portable worker's publication hook, real encoder and request cleanup."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import ast
import time
import wave

import numpy as np
from diffusers.utils import export_to_video

from scripts import hopper_resident_adapter as adapter, hopper_resident_encoder as encoder
from scripts.early_export_rgb import EarlyExportSession, PublishedChunks
from scripts.short_speech import export_hooks
from util_liveact import add_audio_to_video


class ShortSpeechTests(TestCase):
    def test_resident_export_branch_compiles(self):
        from types import ModuleType
        from model_liveact.vae_overlap import GeneratorOverlapAdapter
        path = Path(__file__).resolve().parents[1]/'generate.py'
        fn = next(n for n in ast.parse(path.read_text()).body if getattr(n, 'name', None) == 'generate')
        module = ModuleType('isolated_generator')
        module.__file__ = str(path)
        exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), 'exec'), module.__dict__)
        overlap = GeneratorOverlapAdapter(module, None)
        overlap.install()
        try:
            with export_hooks():
                tree = adapter.transform_tree(overlap.transformed_tree)
                compile(tree, str(path), 'exec')
                self.assertEqual(ast.unparse(tree).count('_reuse_rgb.export('), 1)
        finally:
            overlap.close()

    def test_both_modes_match_reference_with_real_encoder_and_mux(self):
        class Runtime:
            rank = 0
            cancelled = False
            writer = SimpleNamespace(close=lambda: None)

            def start(self, index, data, cache):
                pass

            def finish(self, index):
                pass

        gen = SimpleNamespace(export_to_video=export_to_video, add_audio_to_video=add_audio_to_video,
                              _p7_trace=lambda *args: None)
        runtime = Runtime()
        pixels = np.random.default_rng(37).integers(0, 256, (5, 720, 416, 3), dtype=np.uint8)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = root/'audio.wav'
            with wave.open(str(audio), 'wb') as wav:
                wav.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                wav.writeframes(bytes(8000))
            raw, reference = root/'raw.mp4', root/'reference.mp4'
            export_to_video(pixels.astype(np.float32)/255., str(raw), fps=20)
            add_audio_to_video(str(raw), str(audio), str(reference))
            capture = lambda payload: payload.pixels
            with patch.object(adapter, 'install', side_effect=lambda gen, ov, hooks: hooks), \
                 patch.object(encoder.PackedPayload, 'convert', capture), export_hooks():
                hooks = adapter.install(gen, None, dict(_h6_start=runtime.start, _h6_finish=runtime.finish))
                for mode in ('published', 'serial'):
                    directory = root/mode
                    directory.mkdir()
                    turn = SimpleNamespace(directory=directory, chunks=[], queue=SimpleNamespace(cancelled=False),
                                           eos_at=time.monotonic())
                    data = {'_baseline_comparison': {'variant': 'B5', 'export_mode': mode}}
                    runtime.turn = dict(data=data, directory=str(directory))
                    runtime.coordinator = SimpleNamespace(current=turn)
                    hooks['_h6_start'](0, data, {})
                    session = hooks['_reuse_rgb']
                    for block, part in enumerate((pixels[:3], pixels[3:])):
                        payload = SimpleNamespace(block=block, pixels=part)
                        self.assertIs(encoder.PackedPayload.convert(payload), part)
                        self.assertNotIn('handoff_at', session.stats['blocks'][block])
                        turn.chunks.append(dict(block=block, readable_at=time.monotonic()))
                    out = directory/'complete.mp4'
                    session.export(5, str(audio), str(out), 20)
                    hooks['_h6_finish'](0)
                    self.assertEqual(out.read_bytes(), reference.read_bytes())
                    self.assertEqual(session.stats['reused_frames'], 5)
                    self.assertFalse(session.stats['encoder_thread_alive_at_finish'])
                    if mode == 'published':
                        for chunk, record in zip(turn.chunks, session.stats['blocks']):
                            self.assertLessEqual(chunk['readable_at'], record['handoff_at'])
                            self.assertLessEqual(record['handoff_at'], record['first_frame_written'])

    def test_encoder_failure_closes_and_cancels_turn(self):
        with TemporaryDirectory() as tmp:
            closed = []
            def fail(frame):
                raise OSError('test pipe error')
            writer = SimpleNamespace(append_data=fail, close=lambda: closed.append(True))
            session = EarlyExportSession(lambda rt: True, lambda path, fps: writer)
            turn = SimpleNamespace(directory=Path(tmp), queue=SimpleNamespace(cancelled=False), eos_at=1,
                                   encode_after_publish=True)
            def cancel(reason):
                turn.queue.cancelled, turn.queue.reason = True, reason
            turn.cancel = cancel
            session.runtime = SimpleNamespace(rank=0, coordinator=SimpleNamespace(current=turn),
                writer=SimpleNamespace(close=lambda: None), cancelled=False)
            session.trace = lambda *args: None
            session.begin('on')
            turn.chunks = PublishedChunks(session.submit)
            session.capture(0, np.zeros((1, 720, 416, 3), np.uint8))
            turn.chunks.append(dict(block=0))
            session.export(1, 'audio.wav', 'final.mp4', 20)
            session.finish_turn()
            self.assertTrue(turn.queue.cancelled)
            self.assertIn('test pipe error', turn.queue.reason)
            self.assertEqual(closed, [True])
            self.assertFalse(session.blocks or session.thread)
            self.assertFalse((Path(tmp)/'final.mp4').exists())

    def test_student_manifest_and_identity_are_separate_from_original(self):
        import json
        from tools import models
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root/models.STUDENT_MODEL
            directory.mkdir(parents=True)
            file = directory/'diffusion_pytorch_model-00001-of-00001.safetensors'
            file.write_bytes(b'fixture')
            (root/'deployment').mkdir()
            with patch.object(models, 'ROOT', root):
                manifest = models.manifest_path(True)
                name = str(file.relative_to(root))
                manifest.write_text(json.dumps({'files': [{'path': name, 'size': 7, 'sha256': models.digest(file)}]}))
                with patch('sys.argv', ['models', 'verify', '--student']):
                    models.main()
                self.assertIn(name, models.verified_receipt(student=True)['identities'])
                self.assertFalse(models.receipt_path(False).exists())
                (directory/'diffusion_pytorch_model.safetensors').touch()
                with self.assertRaisesRegex(ValueError, 'file list'):
                    models.verified_receipt(student=True)
