"""Bound an owned local process group by invocation clock and resources."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time

import psutil

ROOT = Path('results/standard_residual_v007')


def run(name, argv, seconds, heavy=True):
    clock = json.loads((ROOT/'clock.json').read_text())
    cutoff = clock['heavy_stop_epoch'] if heavy else clock['deadline_epoch']
    wall_remaining = cutoff-time.time()
    mono_remaining = clock['remaining_at_record']-(clock['deadline_epoch']-cutoff)-(time.monotonic()-clock['recorded_monotonic'])
    budget = min(seconds, wall_remaining, mono_remaining)
    if budget <= 0:
        raise RuntimeError('Invocation deadline exhausted')
    out = ROOT/'jobs'/name
    out.mkdir(parents=True, exist_ok=False)
    state = dict(argv=argv, started_epoch=time.time(), budget_seconds=budget, peak_group_rss=0)
    stop = False
    def interrupted(signum, frame):
        nonlocal stop
        stop = True
    old = {s: signal.signal(s, interrupted) for s in (signal.SIGTERM, signal.SIGINT)}
    p = None
    guard = None
    try:
        with (out/'output.log').open('w') as log:
            p = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            state.update(pid=p.pid, pgid=p.pid)
            if Path('/usr/bin/caffeinate').exists():
                guard = subprocess.Popen(['/usr/bin/caffeinate', '-i', '-w', str(p.pid)], start_new_session=True)
                state['guard_pid'] = guard.pid
            began = time.monotonic()
            while p.poll() is None:
                rss = 0
                try:
                    parent = psutil.Process(p.pid)
                    for child in [parent]+parent.children(recursive=True):
                        try:
                            rss += child.memory_info().rss
                        except psutil.NoSuchProcess:
                            pass
                except psutil.NoSuchProcess:
                    pass
                state['peak_group_rss'] = max(state['peak_group_rss'], rss)
                state['elapsed_seconds'] = time.monotonic()-began
                (out/'state.json').write_text(json.dumps(state, indent=2)+'\n')
                if stop or time.time() >= cutoff or time.monotonic()-began >= budget or rss > 6*1024**3 or psutil.disk_usage('.').free < 30*1024**3:
                    state['stop_reason'] = 'interruption' if stop else 'time_or_resource_bound'
                    break
                time.sleep(1)
    finally:
        if p is not None:
            # Clean the group even if its leader exited before a descendant.
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
            state['returncode'] = p.returncode
        if guard is not None:
            guard.terminate()
            guard.wait(timeout=5)
        state['finished_epoch'] = time.time()
        state['complete'] = p is not None and p.returncode == 0 and 'stop_reason' not in state
        (out/'state.json').write_text(json.dumps(state, indent=2)+'\n')
        for s, handler in old.items():
            signal.signal(s, handler)
    return state


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seconds', type=float, required=True)
    parser.add_argument('--final', action='store_true')
    parser.add_argument('name')
    parser.add_argument('argv', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    state = run(args.name, args.argv, args.seconds, not args.final)
    print(json.dumps(state), flush=True)
    raise SystemExit(0 if state['complete'] else 1)
