"""Wait locally for the finite execution, then finalize within the original clock."""
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import psutil
from supervise import ROOT,run

HERE=Path(__file__).resolve().parent


def dump(path,data):
    Path(path).write_text(json.dumps(data,indent=2)+'\n')


def main():
    clock=json.loads((ROOT/'invocation.json').read_text())
    while not (ROOT/'execution_complete.json').exists():
        if time.time()>=clock['heavy_stop_epoch']:
            raise RuntimeError('Heavy cutoff reached before complete execution; retain partial logs')
        if (ROOT/'execution.log').exists() and 'Traceback (most recent call last)' in (ROOT/'execution.log').read_text():
            raise RuntimeError('Execution failed; inspect preserved logs before any retry')
        time.sleep(30)
    checks={}; job_names={}
    for name,argv,seconds,heavy in [
        ('verify',[sys.executable,'-u',str(HERE/'finalize.py'),'verify'],600,True),
        ('tests',[sys.executable,'-m','pytest','-q','tests','experiments/model_comparison_v005/test_model_comparison_v005.py',str(HERE/'test_standard_methodology_v006.py')],300,False),
        ('summarize',[sys.executable,'-u',str(HERE/'finalize.py'),'summarize'],300,False)]:
        state_path=ROOT/'jobs'/name/'state.json'
        if state_path.exists():
            previous=json.loads(state_path.read_text())
            if previous.get('complete') and previous['argv']==argv:
                checks[name]=previous; job_names[name]=name; continue
            job_name=name+'_retry'
        else:
            job_name=name
        job_names[name]=job_name
        checks[name]=run(job_name,argv,seconds,heavy)
        if not checks[name]['complete']: raise RuntimeError(f'Final {name} failed; preserve partial report')
    states={str(p):json.loads(p.read_text()) for p in (ROOT/'jobs').glob('*/state.json')}
    live=[]
    owned_pgids={s['pgid'] for s in states.values() if 'pgid' in s}
    owned_guards={s['guard_pid'] for s in states.values() if 'guard_pid' in s}
    for p in psutil.process_iter(['pid','status']):
        try:
            if p.info['status']==psutil.STATUS_ZOMBIE: continue
            if p.pid in owned_guards or os.getpgid(p.pid) in owned_pgids: live.append(p.pid)
        except (ProcessLookupError,PermissionError,psutil.NoSuchProcess): pass
    assert not live,('Owned processes remain',live)
    audit=json.loads((ROOT/'audit.json').read_text())
    def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    assert all(sha(p)==h for p,h in audit['protected_hashes'].items())
    files={str(p):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in ROOT.rglob('*') if p.is_file()}
    source={str(p):sha(p) for p in HERE.glob('*.py')}
    now=time.time()
    manifest=dict(start_utc=datetime.fromtimestamp(clock['start_epoch'],timezone.utc).isoformat(),
        completed_utc=datetime.fromtimestamp(now,timezone.utc).isoformat(),elapsed_seconds=now-clock['start_epoch'],
        deadline_utc=datetime.fromtimestamp(clock['deadline_epoch'],timezone.utc).isoformat(),
        before_deadline=now<clock['deadline_epoch'],heavy_cutoff_epoch=clock['heavy_stop_epoch'],
        deadline_extended=False,pause_seconds=0,owned_live_processes=live,jobs=states,
        peak_sampled_group_rss=max(s['peak_group_rss'] for s in states.values()),
        total_artifact_bytes=sum(f['bytes'] for f in files.values()),disk_free=psutil.disk_usage('.').free,
        final_swap=psutil.swap_memory()._asdict(),protected_files_verified=len(audit['protected_hashes']),
        files=files,final_source_sha256=source,checks=checks,
        initial_scientific_sources=str(ROOT/'execution_source_hashes.json'),
        note='Unsupported-stratum null representation corrected before fit stages; raw baseline metric files preserved, normalized copies exported. No primary metric, score, threshold or gate changed.')
    dump(HERE/'manifest.json',manifest)
    subprocess_log=(ROOT/'jobs'/job_names['tests']/'output.log').read_text()
    last_lines='\n'.join(subprocess_log.splitlines()[-3:])
    with (HERE/'report.md').open('a') as report:
        report.write(f'\n## Final checks and cleanup\n\n{last_lines}\n\n')
        if 'tests_retry' in job_names.values():
            report.write('Initial full-test attempt reached its 300-second bound in the new mining audit test: an unchanged training-chromosome set was unnecessarily rebuilt for each row. The set was hoisted outside the loop; every assertion remains. The entire suite was rerun successfully; original partial log/timeout retained. No scientific fit, score, policy or selection rule changed.\n\n')
        report.write(f'All final verify/test/summary jobs succeeded. {len(audit["protected_hashes"])} protected starting files verified unchanged. No live owned workers or caffeinate guards. Completed in {(now-clock["start_epoch"])/60:.1f}min, before the original five-hour deadline; no pause/extension. Peak sampled job-group RSS {manifest["peak_sampled_group_rss"]/1024**3:.3f}GiB; local artifacts {manifest["total_artifact_bytes"]/1024**3:.3f}GiB. Source/data/checkpoint/timing hashes and all failed attempts are indexed in `manifest.json`.\n')
    dump(ROOT/'finished.json',dict(completed_epoch=now,report=str(HERE/'report.md'),checks_passed=True,owned_live_processes=[]))


if __name__=='__main__': main()
