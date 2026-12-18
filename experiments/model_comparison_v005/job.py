"""Run one owned experiment command with a deadline, logs and resource bounds."""
import argparse
from datetime import datetime, timezone
import json
import hashlib
import shutil
import os
from pathlib import Path
import signal
import subprocess
import time

import psutil

ROOT=Path(os.environ.get('CNN_SPLICE_EXPERIMENT_ROOT', 'results/model_comparison_v005'))


def main():
    """Preserve logs/state and terminate only the launched experiment process group."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--name',required=True)
    parser.add_argument('--seconds',type=int,default=1800)
    parser.add_argument('command',nargs=argparse.REMAINDER)
    args=parser.parse_args()
    if not args.command or Path(args.name).name!=args.name or args.seconds<1:
        raise ValueError('Provide a safe job name, positive timeout and command')
    directory=ROOT/'jobs'/args.name
    directory.mkdir(exist_ok=False,parents=True)
    cutoff=min(time.time()+args.seconds,datetime.fromisoformat(os.environ.get('CNN_SPLICE_DEADLINE_UTC', '2026-12-17T19:40:39+00:00')).timestamp())
    snapshot=directory/'.source'; snapshot.mkdir()
    sources=list(Path('experiments/model_comparison_v005').glob('*.py'))
    for source in sources: shutil.copy2(source,snapshot/source.name)
    state={'command':args.command,'started_utc':datetime.now(timezone.utc).isoformat(),'peak_sampled_group_rss_bytes':0,
           'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
    with (directory/'output.log').open('w') as log:
        process=subprocess.Popen(args.command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        state.update(pid=process.pid,pgid=process.pid)
        (directory/'state.json').write_text(json.dumps(state,indent=2)+'\n')
        try:
            while process.poll() is None:
                rss=0
                try:
                    parent=psutil.Process(process.pid)
                    for p in [parent]+parent.children(recursive=True):
                        try: rss+=p.memory_info().rss
                        except psutil.NoSuchProcess: pass
                except psutil.NoSuchProcess: pass
                state['peak_sampled_group_rss_bytes']=max(rss,state['peak_sampled_group_rss_bytes'])
                if time.time()>cutoff or rss>8*1024**3 or psutil.disk_usage('.').free<30*1024**3:
                    state['stop_reason']='deadline_or_resource_bound'; break
                time.sleep(1)
        finally:
            if process.poll() is None:
                try: os.killpg(process.pid,signal.SIGTERM)
                except ProcessLookupError: pass
                except PermissionError: process.terminate()
                try: process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    try: os.killpg(process.pid,signal.SIGKILL)
                    except ProcessLookupError: pass
                    except PermissionError: process.kill()
                    process.wait()
            state.update(returncode=process.returncode,finished_utc=datetime.now(timezone.utc).isoformat())
            (directory/'state.json').write_text(json.dumps(state,indent=2)+'\n')
    print(json.dumps(state),flush=True)
    raise SystemExit(process.returncode or (1 if state.get('stop_reason') else 0))


if __name__=='__main__':
    main()
