"""Serial experiment-owned process supervision with deadline/resource cleanup."""
import argparse
from datetime import datetime, timezone
import json
import hashlib
import shutil
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import psutil

ROOT=Path(os.environ.get('CNN_SPLICE_EXPERIMENT_ROOT', 'results/model_comparison_v005'))
CUTOFF=datetime.fromisoformat(os.environ.get('CNN_SPLICE_DEADLINE_UTC', '2026-12-17T19:40:39+00:00')).timestamp()-1800


def main():
    """Run only explicitly requested fits, never silently replace an existing trial."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--models',nargs='+',required=True,choices=['residual','attention','dense_residual','unet','transformer','splicebert','splicebert510'])
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    stage=ROOT/f'jobs/s{args.seed}_{"_".join(args.models)}'
    stage.mkdir(parents=True,exist_ok=False)
    for model in args.models:
        argv=[sys.executable,'-u','experiments/model_comparison_v005/train.py','--model','splicebert' if model=='splicebert510' else model,'--seed',str(args.seed)]
        if model=='splicebert510': argv+=['--input-length','510']
        snapshot=stage/f'.{model}_source'; snapshot.mkdir()
        sources=list(Path('experiments/model_comparison_v005').glob('*.py'))
        for source in sources: shutil.copy2(source,snapshot/source.name)
        state={'argv':argv,'started_utc':datetime.now(timezone.utc).isoformat(),'peak_sampled_group_rss_bytes':0,
               'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
        with (stage/f'{model}.log').open('w') as log:
            process=subprocess.Popen(argv,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            state.update(pid=process.pid,pgid=process.pid)
            (stage/f'{model}.json').write_text(json.dumps(state,indent=2)+'\n')
            try:
                while process.poll() is None:
                    rss=0
                    try:
                        parent=psutil.Process(process.pid)
                        for p in [parent]+parent.children(recursive=True):
                            try: rss+=p.memory_info().rss
                            except psutil.NoSuchProcess: pass
                    except psutil.NoSuchProcess:
                        pass
                    state['peak_sampled_group_rss_bytes']=max(rss,state['peak_sampled_group_rss_bytes'])
                    if time.time()>=CUTOFF or rss>8*1024**3 or psutil.disk_usage('.').free<30*1024**3:
                        state['stop_reason']='deadline_or_resource_bound'
                        break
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
                (stage/f'{model}.json').write_text(json.dumps(state,indent=2)+'\n')
            print(json.dumps(state),flush=True)
            if state.get('stop_reason'):
                break


if __name__=='__main__':
    main()
