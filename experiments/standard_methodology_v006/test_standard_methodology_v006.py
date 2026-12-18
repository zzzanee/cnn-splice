"""Small checks for v006 thresholds, safeguards, roles and owned-job timeouts."""
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from common import PANELS, thresholds, class_metrics, gate
import numpy as np
import pytest


def test_threshold_ties_and_recall():
    y=np.array([1,0,1,0],bool); score=np.array([.9,.8,.7,.1])
    policy=thresholds(y,score)
    assert policy['balanced']==.7
    assert policy['recall70']==.7 and policy['recall95']==.7
    for profile,t in policy.items():
        if profile!='balanced': assert y[score>=t].sum()/y.sum() >= int(profile[6:])/100
    with pytest.raises(ValueError): thresholds(np.zeros(4,bool),score)
    row=class_metrics(np.zeros(2,bool),np.array([.9,.1]),.5,1000)
    assert row['recall'] is None and row['ap'] is None and row['f1'] is None and row['precision'] is None
    assert row['unmatched_per_genomic_kb']==1


def test_panels_and_unmatched_safeguard():
    intervals=[(a,b) for regions in PANELS.values() for a,b in regions]
    assert all(b<c or d<a for i,(a,b) in enumerate(intervals) for c,d in intervals[i+1:])
    c=[dict(label=l,stratum='all',profile='balanced',ap=.7,f1=.7,recall=.8,unmatched=0) for l in ('donor','acceptor')]
    a=[dict(r,ap=.8,f1=.8,unmatched=1) for r in c]
    assert not gate(c,a)['pass_gate']
    assert gate(c,[dict(r,ap=.8,f1=.8) for r in c])['pass_gate']


def test_supervisor_timeout_and_success(tmp_path,monkeypatch):
    spec=importlib.util.spec_from_file_location('v006_supervisor',HERE/'supervise.py')
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    monkeypatch.setattr(mod,'ROOT',tmp_path)
    now=time.time()
    (tmp_path/'invocation.json').write_text(json.dumps(dict(heavy_stop_epoch=now+40,deadline_epoch=now+50,
        recorded_epoch=now,recorded_monotonic=time.monotonic())))
    ok=mod.run('ok',[sys.executable,'-c','print("ok")'],5)
    assert ok['complete']
    bad=mod.run('timeout',[sys.executable,'-c',
        'import signal,time,subprocess,sys; signal.signal(signal.SIGTERM,signal.SIG_IGN); subprocess.Popen([sys.executable,"-c","import time; time.sleep(30)"]); print("partial",flush=True); time.sleep(30)'],.5)
    assert not bad['complete'] and bad['stop_reason']=='time_or_resource_bound'
    assert 'partial' in (tmp_path/'jobs/timeout/output.log').read_text()
    with pytest.raises(ProcessLookupError): os.killpg(bad['pgid'],0)
    with pytest.raises(FileExistsError): mod.run('ok',[sys.executable,'-c','pass'],5)


def test_frozen_local_mining_and_training_artifacts():
    from common import ROOT, OLD, genome, truth_set, digest, file_sha256
    from scan_cnn import canonical_motifs,anchored_window
    import pandas as pd
    from collections import Counter
    if not (ROOT/'mining/manifest.json').exists(): pytest.skip('Local completed mining artifacts unavailable')
    original=pd.read_csv(ROOT/'train.csv'); mined=pd.read_csv(ROOT/'train_mined.csv')
    replacements=pd.read_csv(ROOT/'mining/replacements.csv')
    assert len(original)==len(mined)
    assert original.loc[original.label.ne('none')].equals(mined.loc[mined.label.ne('none')])
    assert original.label.value_counts().equals(mined.label.value_counts())
    assert original.negative_type.value_counts().equals(mined.negative_type.value_counts())
    seqs=genome(); truth=truth_set(); old_motifs=Counter(); new_motifs=Counter()
    validation_hashes={digest(s) for s in pd.read_csv(ROOT/'validation.csv').sequence}
    forbidden={bytes(h) for h in np.load(ROOT/'forbidden_panel_hashes.npy')}
    prior_hashes={digest(s) for s in original.sequence}; new_hashes=set(); train_chroms=set(original.chrom)
    for replacement in replacements.itertuples():
        i=int(replacement.row_index); a=original.loc[i]; b=mined.loc[i]
        assert a.negative_type==b.negative_type=='background'
        assert b.chrom in train_chroms and b.chrom!='NC_003284.9'
        assert b.sequence==anchored_window(seqs[b.chrom],int(b.position),b.strand,160)
        assert all((b.chrom,b.strand,int(b.position),l) not in truth for l in ('donor','acceptor'))
        h=digest(b.sequence)
        assert h not in prior_hashes and h not in new_hashes and h not in validation_hashes and h not in forbidden
        new_hashes.add(h)
        old_motifs[canonical_motifs(seqs[a.chrom],int(a.position),a.strand)]+=1
        new_motifs[canonical_motifs(seqs[b.chrom],int(b.position),b.strand)]+=1
    assert old_motifs==new_motifs
    assert replacements.groupby(['chrom','region']).size().max()<=1000
    assert len(replacements)<=original.label.eq('none').sum()*.25
    for trial in (ROOT/'trials').glob('*'):
        result_path=trial/'result.json'
        if not result_path.exists(): continue
        result=json.loads(result_path.read_text())
        assert result['epochs_completed']==12 and len(list(trial.glob('epoch_*.pt')))==12
        assert result['training_examples_seen']==12*len(original)
        config=json.loads((trial/'config.json').read_text())
        assert config['validation_sha256']==file_sha256(ROOT/'validation.csv')
        assert config['test_evaluated'] is False
