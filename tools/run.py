"""Portable environment, input preparation, import check and one-shot generation."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import wave

ROOT = Path(__file__).resolve().parents[1]


def environment():
    env = {k: v for k, v in os.environ.items() if not k.startswith('LIVEACT_')}
    env.update(PYTHONPATH=os.pathsep.join((str(ROOT), str(ROOT/'vendor/LightX2V'))),
        PATH=os.pathsep.join((str(Path(sys.executable).parent), env['PATH'])),
        PYTHONNOUSERSITE='1', PYTHONUNBUFFERED='1', PLATFORM='cuda', USE_CHANNELS_LAST_3D='1',
        TORCHDYNAMO_DISABLE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
        OMP_NUM_THREADS='8', TORCH_NCCL_ASYNC_ERROR_HANDLING='1', NCCL_DEBUG='WARN',
        LIVEACT_HOPPER_NORM_MODE='all', LIVEACT_HOPPER_VAE_MODE='overlap')
    return env


def prepare_case(input_path, output, *, min_seconds=10):
    input_path = Path(input_path).resolve()
    cases = json.loads(input_path.read_text())
    if not isinstance(cases, list) or len(cases) != 1:
        raise ValueError('Input JSON must contain exactly one image/audio case')
    case = dict(cases[0])
    for key in ('reference_image', 'audio'):
        path = Path(case[key])
        if not path.is_absolute():
            path = ROOT/path
        if not path.is_file():
            raise FileNotFoundError(str(path))
        case[key] = str(path.resolve())
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    try:
        with wave.open(case['audio']) as wav:
            ready = (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 16000)
    except (wave.Error, EOFError):
        ready = False
    if not ready:
        destination = output/'audio-mono16k.wav'
        subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-i', case['audio'],
            '-ac', '1', '-ar', '16000', '-c:a', 'pcm_s16le', str(destination)], check=True)
        case['audio'] = str(destination.resolve())
    with wave.open(case['audio']) as wav:
        seconds = wav.getnframes()/16000
    if not min_seconds <= seconds <= 15:
        raise ValueError(f'Use a {min_seconds}–15 second sample; inputs are never padded or truncated')
    from control_spec import normalize_case
    from video_timing import required_blocks, target_frame_count
    normalize_case(case, block_count=required_blocks(target_frame_count(seconds, 20)))
    path = output/'input.json'
    path.write_text(json.dumps([case], ensure_ascii=False, indent=2)+'\n')
    return path


def command(entry, input_path):
    return [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
        '--nproc_per_node=2', '-m', entry, '--ckpt_dir', str(ROOT/'models/LiveAct'),
        '--wav2vec_dir', str(ROOT/'models/chinese-wav2vec2-base'), '--input_json', str(input_path),
        '--size', '416*720', '--fps', '20', '--seed', '42', '--t5_cpu', '--dura_print',
        '--no-cudnn-benchmark', '--audio_stream_pcm', '--audio_lookahead', '0.5',
        '--audio_history', '4', '--fp8_gemm']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('imports', 'preflight', 'video'))
    parser.add_argument('--input', default='examples/input.json')
    parser.add_argument('--output', type=Path, default=ROOT/'runs/video')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.mode == 'imports':
        code = 'import torch, triton, vllm, transformers, diffusers; from lightx2v.models.video_encoders.hf.wan.vae import WanVAE; print("Runtime imports passed", torch.__version__, torch.version.cuda, torch.backends.cudnn.version())'
        return subprocess.run([sys.executable, '-c', code], cwd=ROOT, env=environment(), check=True)
    for binary in ('sox', 'ffmpeg', 'ffprobe'):
        if not shutil.which(binary):
            raise FileNotFoundError(binary+' missing from PATH')
    if args.mode == 'preflight':
        invocation = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=2',
            '-m', 'scripts.hopper_preflight', '--gpu', '--require-fp8', '--report', str(ROOT/'runs/hardware.json')]
        cwd = ROOT
    else:
        output = args.output.resolve()
        prepared = prepare_case(args.input, output)
        invocation = command('scripts.hopper_custom_generate', prepared)
        cwd = output
        if not args.dry_run:
            from tools.models import verified_receipt
            verified_receipt()
    print(json.dumps(invocation), flush=True)
    if not args.dry_run:
        subprocess.run(invocation, cwd=cwd, env=environment(), check=True)


if __name__ == '__main__':
    main()
