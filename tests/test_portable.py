"""Portable orchestration and real local-runtime checks, without GPUs or weights."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import wave

from tools import benchmark, models, run
from scripts.local_ffmpeg_runtime import stage, sha


class PortableTests(unittest.TestCase):
    def test_balanced_order_and_one_factor_comparison(self):
        rows = benchmark.schedule('M1', 4)
        self.assertEqual([r['variant'] for r in rows],
            ['B0','B5','B5','B0','B5','B0','B0','B5'])
        for i in range(1,6):
            rows = benchmark.schedule(f'M2-O{i}', 2)
            self.assertEqual(set(r['variant'] for r in rows), {f'B5-minus-O{i}', 'B5'})
        with self.assertRaises(ValueError):
            benchmark.schedule('M1', 0)

    def test_environment_drops_inherited_experiments_and_pins_common_math(self):
        with patch.dict(os.environ, {'LIVEACT_GAP_DRAIN':'off', 'LIVEACT_H6_FIRST_STEP':'off'}):
            env = run.environment()
        self.assertNotIn('LIVEACT_GAP_DRAIN', env)
        self.assertNotIn('LIVEACT_H6_FIRST_STEP', env)
        self.assertEqual(env['USE_CHANNELS_LAST_3D'], '1')
        self.assertEqual(env['OMP_NUM_THREADS'], '8')

    def test_standard_audio_not_rewritten_and_duration_not_padded(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image = root/'reference.ppm'
            image.write_bytes(b'P6\n1 1\n255\n\0\0\0')
            audio = root/'audio.wav'
            with wave.open(str(audio), 'wb') as wav:
                wav.setparams((1,2,16000,0,'NONE','not compressed'))
                wav.writeframes(bytes(320000))
            case = root/'case.json'
            case.write_text(json.dumps([dict(reference_image=str(image), audio=str(audio),
                                            main_prompt='A person speaking', edits=[])]))
            prepared = run.prepare_case(case, root/'prepared')
            self.assertEqual(json.loads(prepared.read_text())[0]['audio'], str(audio))
            with wave.open(str(audio), 'wb') as wav:
                wav.setparams((1,2,16000,0,'NONE','not compressed'))
                wav.writeframes(bytes(32000))
            with self.assertRaisesRegex(ValueError, '10–15'):
                run.prepare_case(case, root/'too-short')

    def test_model_receipt_checks_manifest_and_file_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root/'deployment').mkdir()
            (root/'runs/models').mkdir(parents=True)
            (root/'weight').write_bytes(b'weights')
            (root/'deployment/model-manifest.json').write_text(json.dumps({'files':[{'path':'weight'}]}))
            record = dict(manifest_sha256=models.digest(root/'deployment/model-manifest.json'),
                          identities={'weight':models.stat_identity(root/'weight')})
            (root/'runs/models/verified.json').write_text(json.dumps(record))
            with patch.object(models, 'ROOT', root):
                self.assertEqual(models.verified_receipt(), record)
                (root/'weight').write_bytes(b'new weights')
                with self.assertRaisesRegex(ValueError, 'Model file changed'):
                    models.verified_receipt()

    def test_real_ffmpeg_relocation_preserves_dependencies_and_encoded_bytes(self):
        source = shutil.which('ffmpeg')
        self.assertIsNotNone(source)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            target = root/'runtime'
            target.mkdir()
            record = stage(source, target)
            self.assertTrue(record['files'])
            hashes = []
            for i, binary in enumerate((record['source'], record['binary'])):
                path = root/f'{i}.mp4'
                env = dict(os.environ, LD_LIBRARY_PATH=record['library_path']) if i else None
                subprocess.run([binary, '-v','error','-f','lavfi','-i','color=c=blue:s=32x32:r=20',
                    '-frames:v','3','-c:v','libx264','-threads','2','-preset','veryfast',
                    '-crf','23','-pix_fmt','yuv420p','-bf','0',str(path)],env=env,check=True)
                hashes.append(sha(path))
            self.assertEqual(hashes[0], hashes[1])

    def test_failed_run_summary_does_not_report_complete_pairs(self):
        with tempfile.TemporaryDirectory() as temporary:
            result = dict(status='failed', comparison='M1', pairs=2, rows=[])
            summary = benchmark.summarize(result, Path(temporary))
            self.assertEqual(summary['complete_pairs'], 0)
            self.assertFalse(summary['sustained_realtime_accepted'])
            self.assertEqual(summary['strict']['B5']['evidence_status'], 'insufficient')


    def test_benchmark_lifecycle_warms_switches_and_preserves_failure(self):
        from scripts.baseline_comparison_analysis import SCALARS
        instances = []
        class FakeWorker:
            def __init__(self, root, output, *args, **kwargs):
                self.output = Path(output)
                self.output.mkdir()
                self.current_variant = None
                self.calls = []
                self.closed = False
                instances.append(self)
            def complete(self, audio, variant, phase, **identity):
                self.calls.append((variant, phase))
                if fail[0] and phase == 'measure':
                    raise RuntimeError('injected worker failure')
                self.current_variant = variant
                task = self.output/f'task-{len(self.calls)}'
                task.mkdir()
                if identity.get('state_audit'):
                    for rank in (0,1):
                        (task/f'effective-config-rank-{rank}.json').write_text(json.dumps(
                            dict(kv_sha256={str(i):'same' for i in range(240)}, rng_sha256=['same','same'])))
                row = dict(identity, name=task.name, task=str(task), variant=variant, phase=phase,
                    status='completed', effective_config_verified=True,
                    full_sha256='same', chunk_sha256=['same'], strict_cpu_intervals=[1.6],
                    strict_encoded_intervals=[1.6], gpu_peak_allocated_bytes=[40*2**30]*2)
                row.update({key:1.0 for key in SCALARS})
                return row
            def close(self):
                self.closed = True
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root/'source-snapshot.json').write_text(json.dumps({'runtime_sha256':{}}))
            (root/'reference.ppm').write_bytes(b'P6\n1 1\n255\n\0\0\0')
            with wave.open(str(root/'audio.wav'),'wb') as wav:
                wav.setparams((1,2,16000,0,'NONE','not compressed'))
                wav.writeframes(bytes(320000))
            case = root/'input.json'
            case.write_text(json.dumps([dict(reference_image=str(root/'reference.ppm'),
                audio=str(root/'audio.wav'), main_prompt='A person speaking', edits=[])]))
            for injected in (False, True):
                fail = [injected]
                output = root/('failed' if injected else 'success')
                argv = ['benchmark','--input',str(case),'--output',str(output),'--pairs','2']
                with patch.object(benchmark,'ROOT',root), patch.object(benchmark,'Worker',FakeWorker), \
                     patch.object(benchmark,'audit_media',return_value={'status':'passed'}), \
                     patch('tools.models.verified_receipt',return_value={'identities':{}}), \
                     patch('scripts.local_ffmpeg_runtime.stage',return_value={'files':[]}), \
                     patch('subprocess.check_output',return_value='test-runtime'), \
                     patch('sys.argv',argv), patch.dict(os.environ,dict(os.environ)):
                    if injected:
                        with self.assertRaisesRegex(RuntimeError,'injected'):
                            benchmark.main()
                    else:
                        benchmark.main()
                self.assertTrue(instances[-1].closed)
                result = json.loads((output/'result.json').read_text())
                summary = json.loads((output/'summary.json').read_text())
                self.assertEqual(result['status'], 'failed' if injected else 'completed')
                self.assertEqual(summary['complete_pairs'], 0 if injected else 2)
                if not injected:
                    self.assertEqual([v for v,p in instances[-1].calls if p=='measure'],
                                     ['B0','B5','B5','B0'])
                    self.assertEqual(sum(p=='warmup' for v,p in instances[-1].calls),3)


if __name__ == '__main__':
    unittest.main()
