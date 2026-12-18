"""Experiment-local bounded command runner; no dependencies beyond stdlib."""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / 'results/residual_replication_v004'
CUTOFF = dt.datetime.fromisoformat('2026-12-17T14:20:44+00:00').timestamp()


def atomic(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n' if not isinstance(value, str) else value)
    os.replace(temp, path)


def group_rows(pgid):
    rows = subprocess.check_output(['ps', '-axo', 'pid=,pgid=,rss=,stat='], text=True)
    return [(int(p), int(r)*1024, state) for line in rows.splitlines()
            for p, g, r, state in [line.split()] if int(g) == pgid]


def stop_group(process):
    # The leader may already have exited while grandchildren remain alive.
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            break
        if sig == signal.SIGTERM:
            until = time.monotonic() + 5
            while time.monotonic() < until:
                process.poll()
                if not any(not state.startswith('Z') for _, _, state in group_rows(process.pid)):
                    break
                time.sleep(.1)
    process.wait(timeout=5)


def run(command, directory, seconds, interval=2):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    state = {'command': command, 'started_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
             'status': 'starting', 'rss_limit_bytes': 6*1024**3, 'timeout_seconds': seconds,
             'owned_pgid': None, 'peak_sampled_aggregate_rss_bytes': 0, 'sampled_pids': []}
    reason = None
    process = None
    last_disk = -float('inf')
    try:
        with (directory/'output.log').open('x') as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            state.update(status='running', owned_pgid=process.pid, pid=process.pid)
            atomic(directory/'state.json', state)
            manifest = json.loads((HERE/'manifest.json').read_text())
            manifest.setdefault('owned_jobs', []).append(dict(state, state_path=str(directory/'state.json')))
            manifest.setdefault('commands', []).append(command)
            atomic(HERE/'manifest.json', manifest)
            while True:
                rows = group_rows(process.pid)
                rss = sum(r for _, r, _ in rows)
                state['sampled_pids'] = sorted(set(state['sampled_pids']) | {p for p, _, _ in rows})
                state['peak_sampled_aggregate_rss_bytes'] = max(rss, state['peak_sampled_aggregate_rss_bytes'])
                elapsed = time.monotonic()-started
                state['seconds'] = elapsed
                if rss > 6*1024**3: reason = 'aggregate RSS limit'
                if elapsed >= seconds: reason = 'timeout'
                if time.time() >= CUTOFF: reason = 'finalization cutoff'
                if elapsed-last_disk >= 30:
                    size = sum(p.stat().st_size for root in (HERE, RESULTS) if root.exists()
                               for p in root.rglob('*') if p.is_file())
                    state.update(artifact_bytes=size, free_disk_bytes=shutil.disk_usage(HERE).free)
                    if size > 6*1024**3: reason = 'artifact limit'
                    if state['free_disk_bytes'] < 20*1024**3: reason = 'disk free limit'
                    last_disk = elapsed
                atomic(directory/'state.json', state)
                if reason or process.poll() is not None: break
                time.sleep(interval)
    except BaseException as error:
        reason = f'{type(error).__name__}: {error}'
        raise
    finally:
        if process is not None:
            stop_group(process)
            state.update(returncode=process.returncode, seconds=time.monotonic()-started,
                         stop_reason=reason, status='limited' if reason else ('completed' if process.returncode == 0 else 'failed'),
                         surviving_owned_pids=[p for p, _, s in group_rows(process.pid) if not s.startswith('Z')])
            atomic(directory/'state.json', state)
            manifest = json.loads((HERE/'manifest.json').read_text())
            manifest['owned_jobs'] = [j for j in manifest.get('owned_jobs', [])
                                      if j['owned_pgid'] != process.pid]
            manifest.setdefault('completed_jobs', []).append(dict(state, state_path=str(directory/'state.json')))
            atomic(HERE/'manifest.json', manifest)
    return state


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    p.add_argument('--seconds', type=float, required=True)
    p.add_argument('command', nargs=argparse.REMAINDER)
    a = p.parse_args()
    result = run(a.command, a.directory, a.seconds)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['status'] == 'completed' and not result['surviving_owned_pids'] else 1)
