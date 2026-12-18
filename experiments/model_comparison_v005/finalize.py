"""One-shot final identities/resource/job ledger, after experiment workers stop."""
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess

import psutil

from prepare import ROOT
from train_cnn import file_sha256
import summarize

HERE=Path(__file__).resolve().parent


def live_owned_jobs(states):
    """Do not confuse a reused PID with an experiment-owned process."""
    live=[]
    for path,state in states:
        pid=state.get('pid')
        if not pid: continue
        try:
            process=psutil.Process(pid)
            began=datetime.fromisoformat(state['started_utc']).timestamp()
            if abs(process.create_time()-began)<15 and process.status()!=psutil.STATUS_ZOMBIE:
                live.append({'pid':pid,'state':str(path),'command':process.cmdline()})
        except psutil.NoSuchProcess: pass
        except psutil.AccessDenied:
            live.append({'pid':pid,'state':str(path),'command':'ownership check denied'})
    return live


def main():
    """Preserve all failures/partials and verify the protected starting sources."""
    initial=json.loads((HERE/'initial.json').read_text())
    authorization_path=HERE/'completion_authorization.json'
    authorization=json.loads(authorization_path.read_text()) if authorization_path.exists() else None
    deadline=authorization['authorized_completion_ceiling_utc'] if authorization else initial['deadline_utc']
    changed=[path for path,expected in initial['source_sha256'].items()
             if not Path(path).exists() or file_sha256(path)!=expected]
    assert not changed, f'Protected source changed: {changed}'
    states=[]
    for path in ROOT.rglob('*.json'):
        if any(part.startswith('.') for part in path.parts): continue
        try: state=json.loads(path.read_text())
        except ValueError: continue
        if isinstance(state,dict) and 'pid' in state and 'started_utc' in state:
            states.append((path,state))
    live=live_owned_jobs(states)
    assert not live, f'Experiment workers still live: {live}'
    # Early provenance recorded the anchor batch argument for dense scans, not N=1.
    for path in (ROOT/'scans').glob('*/*/provenance.json'):
        metadata=ROOT/'trials'/path.parents[1].name/'artifact/metadata.json'
        value=json.loads(path.read_text())
        if metadata.exists() and json.loads(metadata.read_text())['length'] is None and value.get('batch_size')==128:
            original=path.with_name('provenance_original_batch_argument.json')
            if not original.exists(): original.write_bytes(path.read_bytes())
            value.update(batch_size=1,anchor_batch_argument=128,
                         batch_label_correction='Dense execution was N=1 per chunk; original incorrectly repeated the anchor batch argument. No scores/thresholds changed.')
            path.write_text(json.dumps(value,indent=2)+'\n')
    summarize.main()
    files=[]; total=0
    for path in sorted(ROOT.rglob('*')):
        if not path.is_file(): continue
        total+=path.stat().st_size
        if '.optional' in path.parts or '__pycache__' in path.parts: continue
        files.append({'path':str(path),'bytes':path.stat().st_size,'sha256':file_sha256(path)})
    (HERE/'artifact_index.json').write_text(json.dumps(files,indent=2)+'\n')
    trials=[]
    for trial_root in (ROOT/'trials',ROOT/'full_matched/trials'):
        for path in sorted(trial_root.glob('*/result.json')):
            value=json.loads(path.read_text()); value['trial']=str(path.parent.relative_to(ROOT)); trials.append(value)
    failures=[{'path':str(p),'failure':json.loads(p.read_text())} for folder in (ROOT/'trials',ROOT/'full_matched/trials') for p in folder.glob('*/failure.json')]
    incomplete=[{'trial':str(p.parent.relative_to(ROOT)),'configuration':json.loads(p.read_text()),
                 'completed_epoch_history':summarize.table(p.with_name('history.csv')),
                 'checkpoint':str(p.with_name('best.pt')) if p.with_name('best.pt').exists() else None}
                for folder in (ROOT/'trials',ROOT/'full_matched/trials') for p in folder.glob('*/config.json') if not p.with_name('result.json').exists()]
    selection=json.loads((ROOT/'selection_manifest.json').read_text())
    reporting_changes={p:{'frozen':expected,'final':file_sha256(p)} for p,expected in selection['source_sha256'].items() if file_sha256(p)!=expected}
    assert all(Path(p).name in ('finalize.py','summarize.py') for p in reporting_changes), 'Scientific code changed after selection'
    now=datetime.now(timezone.utc)
    elapsed=(now-datetime.fromisoformat(initial['started_utc'].replace('Z','+00:00'))).total_seconds()
    peak=max((s.get('peak_sampled_group_rss_bytes',0) for _,s in states),default=0)
    record={'started_utc':initial['started_utc'],'finished_utc':now.isoformat(),'deadline_utc':deadline,
            'original_deadline_utc':initial['deadline_utc'],'completion_authorization':authorization,
            'reporting_only_source_changes_after_selection':reporting_changes,
            'elapsed_seconds_to_finalization':elapsed,'coordinator':'single agent; serial accelerator scheduling',
            'git_head':initial['git_head'],'git_status_final':subprocess.check_output(['git','status','--porcelain'],text=True),
            'protected_source_files_verified':len(initial['source_sha256']),'changed_protected_sources':changed,
            'source_sha256':{str(p):file_sha256(p) for p in HERE.iterdir() if p.suffix in ('.py','.sh')},
            'full_matched_selection_sha256':file_sha256(ROOT/'full_matched/selection_manifest.json') if (ROOT/'full_matched/selection_manifest.json').exists() else None,
            'selection_manifest_sha256':file_sha256(ROOT/'selection_manifest.json') if (ROOT/'selection_manifest.json').exists() else None,
            'data_manifest_sha256':file_sha256(ROOT/'data/manifest.json'),
            'completed_trials':trials,'incomplete_trials':incomplete,'failed_fits':failures,'jobs':[dict(state_path=str(p),**s) for p,s in states],
            'live_owned_workers':live,'new_output_bytes_including_optional_dependencies':total,
            'max_sampled_job_process_tree_rss_bytes':peak,'memory_caveat':'RSS is not isolated GPU memory; MPS is unified; sampling misses transients.',
            'final_memory':psutil.virtual_memory()._asdict(),'final_swap':psutil.swap_memory()._asdict(),
            'final_disk':psutil.disk_usage('.')._asdict(),
            'uploads':False,'paid_compute':False,'production_defaults_promoted':False}
    (HERE/'manifest.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    assert now<=datetime.fromisoformat(deadline.replace('Z','+00:00')), 'Authorized completion ceiling exceeded'
    print(json.dumps({'completed_fits':len(trials),'failed_fits':len(failures),'elapsed_seconds':elapsed,
                      'output_bytes':total,'live_owned_workers':live,'protected_sources_unchanged':True}),flush=True)


if __name__=='__main__':
    main()
