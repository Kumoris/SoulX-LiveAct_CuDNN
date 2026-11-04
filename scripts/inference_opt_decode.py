"""Bounded streaming CPU media audit for isolated videos up to ten minutes."""
import json
from pathlib import Path
import subprocess
import tempfile
from scripts.baseline_comparison_config import sha


def decode(path):
    with tempfile.TemporaryDirectory(prefix='liveact-inference-audit-') as tmp:
        rgb,pcm=Path(tmp)/'rgb.sha',Path(tmp)/'pcm.sha'
        subprocess.run(['ffmpeg','-v','error','-xerror','-threads','2','-i',str(path),
            '-map','0:v:0','-c:v','rawvideo','-threads:v','1','-pix_fmt','rgb24',
            '-f','hash','-hash','sha256',str(rgb),'-map','0:a:0','-c:a','pcm_s16le',
            '-ar','16000','-ac','1','-f','hash','-hash','sha256',str(pcm)],check=True,timeout=600)
        hashes={k:p.read_text().strip().split('=')[1] for k,p in [('rgb',rgb),('pcm',pcm)]}
    value=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
        '-show_entries','stream=width,height,r_frame_rate:frame=best_effort_timestamp_time',
        '-of','json',str(path)],timeout=120))
    pts=[float(f['best_effort_timestamp_time']) for f in value['frames']]
    stream=value['streams'][0]
    if (stream['width'],stream['height'],stream['r_frame_rate'])!=(416,720,'20/1'):
        raise ValueError('Unexpected video geometry/rate')
    if len(pts)>12000 or any(abs(t-i/20)>1e-6 for i,t in enumerate(pts)):
        raise ValueError('Frame limit or PTS discontinuity')
    clock=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_packets',
        '-show_entries','packet=stream_index,pts,dts,duration','-of','json',str(path)],timeout=120))['packets']
    return dict(sha256=sha(path),decoded=hashes,frames=len(pts),pts=pts,packet_timestamps=clock)
