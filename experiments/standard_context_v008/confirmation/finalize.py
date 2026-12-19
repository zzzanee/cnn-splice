"""Hash verification and paired-seed descriptive reporting; no best-seed selection."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import statistics
import time
import psutil
from run import ROOT,HERE,PARENT,BASE,r


def summarize_deltas(pairs,key):
    values=[p[key] for p in pairs]
    return dict(mean=statistics.mean(values),sample_sd=statistics.stdev(values) if len(values)>1 else None,values=values)


def check():
    values=summarize_deltas([dict(gain=-1.),dict(gain=1.),dict(gain=3.)],'gain')
    assert values==dict(mean=1.,sample_sd=2.,values=[-1.,1.,3.])
    assert summarize_deltas([dict(gain=.2)],'gain')['sample_sd'] is None
    print('Paired summary self-check passed',flush=True)


def verify():
    audit=json.loads((ROOT/'audit.json').read_text())
    for p,h in audit['protected_hashes'].items():assert r.file_sha256(p)==h,(p,'protected prior artifact changed')
    for p,h in json.loads((ROOT/'execution_source_hashes.json').read_text()).items():assert r.file_sha256(BASE/p)==h,(p,'unrecorded source change')
    selection=json.loads((ROOT/'selection.json').read_text());checks={};r.torch.set_num_threads(1)
    for trial in selection['assessment_trials']:
        folder=ROOT/f'trials/{trial}';ev=ROOT/f'evaluations/{trial}'
        config=json.loads((folder/'config.json').read_text());result=json.loads((folder/'result.json').read_text())
        history=json.loads((folder/'history.json').read_text())
        assert result['status']=='complete' and result['epochs_completed']==12 and len(history)==12
        assert result['updates']==25536 and result['training_examples_seen']==3267300
        assert result['train_rows']==272275 and result['validation_rows']==69898
        assert result['selected_epoch']==max(history,key=lambda row:row['window_f1'])['epoch']
        for split in ('train','validation'):assert config[split+'_sha256']==audit['cohorts'][split]['sha256']==r.file_sha256(ROOT/f'{split}.csv')
        assert r.file_sha256(folder/'artifact/model.ts')==selection['artifact_hashes'][trial]
        assert r.file_sha256(ev/'policy.json')==selection['policy_hashes'][trial]
        assert r.file_sha256(ev/'select_metrics.json')==selection['selection_metrics_hashes'][trial]
        model=r.Backbone(context=config.get('context','none')).eval()
        model.load_state_dict(r.torch.load(folder/'artifact/weights.pt',weights_only=True,map_location='cpu'))
        scripted,_=r.load(folder/'artifact')
        r.torch.manual_seed(909);sample=r.torch.randn(5,4,320)
        with r.torch.inference_mode():
            expected=model(sample);assert r.torch.equal(expected,scripted(sample))
            actual=scripted.to('mps')(sample.to('mps')).cpu()
            assert r.torch.allclose(expected,actual,atol=2e-4,rtol=2e-4)
        policy=json.loads((ev/'policy.json').read_text())['thresholds']
        for role in r.inherited.PANELS:
            arrays=r.concat([dict(r.np.load(ev/f'{role}_{j}.npz')) for j in range(3)])
            shared=dict(r.np.load(ROOT/f'{role}_shared_keys.npz'))
            for key in ('position','strand','truth','canonical'):assert r.np.array_equal(arrays[key],shared[key]),(trial,role,key)
            assert len(arrays['truth'])==1200000
            if role=='tune':assert r.calibrate(arrays)==policy
        checks[trial]=dict(complete=True,epochs=12,updates=25536,cpu_parity='exact',mps_max_error=float((actual-expected).abs().max()),matched_arrays=True)
    r.dump(ROOT/'verification.json',dict(completed_epoch=time.time(),protected_files=len(audit['protected_hashes']),trials=checks))
    print('Verified',len(checks),'complete artifacts and',len(audit['protected_hashes']),'protected files',flush=True)


def diagnostics():
    spec=importlib.util.spec_from_file_location('v008_continuation_diagnostics',PARENT/'diagnostics.py')
    diagnostic=importlib.util.module_from_spec(spec);spec.loader.exec_module(diagnostic)
    diagnostic.ROOT=ROOT;diagnostic.HERE=HERE;diagnostic.main()


def summarize():
    selection=json.loads((ROOT/'selection.json').read_text());trials=selection['assessment_trials'];summaries={};records=[];regional=[]
    for trial in trials:
        ev=ROOT/f'evaluations/{trial}';folder=ROOT/f'trials/{trial}'
        summaries[trial]=dict(config=json.loads((folder/'config.json').read_text()),budget=json.loads((folder/'result.json').read_text()),
            policy=json.loads((ev/'policy.json').read_text()),timing=json.loads((ev/'timing.json').read_text()),
            model_sha256=r.file_sha256(folder/'artifact/model.ts'),artifact=str(folder/'artifact'),
            coverage={role:json.loads((ev/f'{role}_coverage.json').read_text()) for role in r.inherited.PANELS})
        for role in r.inherited.PANELS:
            records.extend(dict(trial=trial,role=role,**row) for row in r.metrics(trial,role))
            for region in range(3):regional.extend(dict(trial=trial,role=role,region=region,**row) for row in r.metrics(trial,role,region))
    paired={};aggregate={}
    for variant in ('attention','pool'):
        pairs=[]
        for seed in (42,73,101):
            control=f'control_s{seed}_e12';candidate=f'{variant}_s{seed}_e12';row=dict(seed=seed,control=control,candidate=candidate)
            for role in ('select','assessment'):
                cm={v['label']:v for v in r.metrics(control,role) if v['stratum']=='all' and v['profile']=='balanced'}
                am={v['label']:v for v in r.metrics(candidate,role) if v['stratum']=='all' and v['profile']=='balanced'}
                row[role]=dict(r.comparison(control,candidate,role),per_class={l:{key:am[l][key]-cm[l][key] for key in ('ap','precision','recall','f1','unmatched','unmatched_per_genomic_kb')} for l in r.inherited.LABELS})
            row['latency_pass']=summaries[candidate]['timing']['measurements']['10000']['median_seconds']<=5
            pairs.append(row)
        paired[variant]=pairs
        aggregate[variant]={role:{key:summarize_deltas([p[role] for p in pairs],key) for key in ('mean_ap_gain','mean_f1_gain')} for role in ('select','assessment')}
        aggregate[variant]['per_class_assessment']={l:{key:summarize_deltas([p['assessment']['per_class'][l] for p in pairs],key) for key in ('ap','recall','f1','unmatched_per_genomic_kb')} for l in r.inherited.LABELS}
        aggregate[variant]['all_seed_gates_pass']=all(p['select']['pass_gate'] and p['assessment']['pass_gate'] and p['latency_pass'] for p in pairs)
    # Original seed42 failure is preserved, not averaged away or relabeled a pass.
    assert not any(a['all_seed_gates_pass'] for a in aggregate.values())
    decision='Retain inherited v006 mined32 no-attention residual for v009; exploratory repeats do not override original failed safeguards'
    recipe=json.loads((PARENT/'recipe.json').read_text());recipe.update(continuation_decision=decision,continuation_results=str(HERE/'results.json'))
    r.dump(HERE/'recipe.json',recipe)
    r.pd.DataFrame(records).to_csv(HERE/'results.csv',index=False);r.pd.DataFrame(regional).to_csv(HERE/'regional_results.csv',index=False)
    r.dump(HERE/'results.json',dict(decision=decision,exploratory=True,original_results_sha256=r.file_sha256(PARENT/'results.json'),paired=paired,aggregate=aggregate,trials=summaries,selection=selection,roles=r.inherited.PANELS))
    jobs={str(p.relative_to(ROOT)):json.loads(p.read_text()) for p in (ROOT/'jobs').glob('*/state.json')};groups={s['pgid'] for s in jobs.values()};guards={s['guard_pid'] for s in jobs.values() if 'guard_pid' in s};live=[]
    for process in psutil.process_iter(['pid','status']):
        try:
            if process.info['status']!=psutil.STATUS_ZOMBIE and (process.pid in guards or os.getpgid(process.pid) in groups):live.append(process.pid)
        except (ProcessLookupError,PermissionError,psutil.NoSuchProcess):pass
    assert not live,live
    clock=json.loads((ROOT/'clock.json').read_text());now=time.time();audit=json.loads((ROOT/'audit.json').read_text())
    files={str(p.relative_to(BASE)):dict(bytes=p.stat().st_size,sha256=r.file_sha256(p)) for p in ROOT.rglob('*') if p.is_file()}
    manifest=dict(start_epoch=clock['start_epoch'],continuation_start_epoch=audit['continuation_started_epoch'],finished_epoch=now,deadline_utc=clock['deadline_utc'],before_original_deadline=now<clock['deadline_epoch'],original_clock_preserved=True,
        continuation_elapsed_seconds=now-audit['continuation_started_epoch'],total_invocation_elapsed_seconds=now-clock['start_epoch'],verification=json.loads((ROOT/'verification.json').read_text()),owned_live_processes=live,jobs=jobs,files=files,
        source_hashes=r.source_hashes(),peak_group_rss=max(s['peak_group_rss'] for s in jobs.values()),swap=psutil.swap_memory()._asdict())
    r.dump(HERE/'manifest.json',manifest)
    lines=['# v008 — exploratory paired-seed continuation','',f'**{decision}.**','',
      'The user requested continuing both rejected candidates after seed42 outcomes. This prospectively allocated seeds73/101 for control, attention and pooling, overriding only the earlier stopping rule. It is an outcome-informed extension on already exposed development panels, not independent confirmation. Original v008 results/report/recipe and all inherited files are unchanged. No locked test access/default changes.','',
      '## Matched full-budget fits','',
      'Nine complete fits across seeds42/73/101 (six new; three seed42 fits hash-verified/reused). Same272,275 train/69,898 sampled-validation rows,320nt/32 channels/dilations1,2,4,8,16,32/anchor+mean, CE, capped mined background, Adam.001/batch128/12 epochs, shuffle42, float32 native MPS, one CPU thread. Attention: signed offsets-64..64/four heads; pooling: radius64 local mean plus32->32 residual projection. No variants, extended budgets or threshold changes. Each seed has its own matched control.','',
      'Train I–IV; sampled validation X; three200kb X panels per tune/selection/assessment role. Tune-only per-class maximumF1/highest-threshold ties and recall70/80/90/95; frozen model/policy hashes before new assessment. Identical position/strand/truth/motif arrays asserted across every fit/role;1,200,000 eligible strand-positions per role/class. All roles are exposed development.','',
      '## Paired gains (candidate minus same-seed control)','',
      '| Candidate | Seed | Selection mean AP / F1 delta | Selection gate | Assessment mean AP / F1 delta | Assessment gate |','|---|---:|---|---|---|---|']
    for variant,pairs in paired.items():
        for p in pairs:lines.append(f"| {variant} | {p['seed']} | {p['select']['mean_ap_gain']:+.5f} / {p['select']['mean_f1_gain']:+.5f} | {p['select']['pass_gate']} | {p['assessment']['mean_ap_gain']:+.5f} / {p['assessment']['mean_f1_gain']:+.5f} | {p['assessment']['pass_gate']} |")
    lines+=['','### Across-seed mean and sample SD','']
    for variant,a in aggregate.items():
        for role in ('select','assessment'):
            ap=a[role]['mean_ap_gain'];f=a[role]['mean_f1_gain'];lines.append(f"- {variant} {role}: meanAP delta {ap['mean']:+.5f}, sampleSD {ap['sample_sd']:.5f}; meanF1 delta {f['mean']:+.5f}, sampleSD {f['sample_sd']:.5f}.")
    lines+=['','### Per-seed assessment metrics (balanced tune-frozen policy)','',
      '| Trial | AP D/A | P D/A | R D/A | F1 D/A | Unmatched/kb D/A | Warm10kb s |','|---|---|---|---|---|---|---:|']
    for trial,s in summaries.items():
        rows={v['label']:v for v in r.metrics(trial,'assessment') if v['stratum']=='all' and v['profile']=='balanced'}
        def values(key):return '/'.join(f'{rows[l][key]:.4f}' for l in r.inherited.LABELS)
        lines.append(f"| {trial} | {values('ap')} | {values('precision')} | {values('recall')} | {values('f1')} | {values('unmatched_per_genomic_kb')} | {s['timing']['measurements']['10000']['median_seconds']:.3f} |")
    lines+=['','## Safeguards and interpretation','',
      'Unchanged gates: meanAP OR meanF1 gain>=.01, each-class AP/F1/recall loss<=.02, each-class/pooled unmatched increase<=10%, each-region/class F1 loss<=.03, identical coverage, warm10kb MPS median<=5s. Report every seed; averaging cannot erase a failing seed and no best-seed promotion.','']
    for variant,pairs in paired.items():
        for p in pairs:
            for role in ('select','assessment'):lines.append(f"- {variant} seed{p['seed']} {role}: {', '.join(p[role]['failures']) or 'all predictive gates pass'}.")
    lines+=['','results.json includes per-seed per-class deltas and across-seed mean/sampleSD, gates, actual budgets, selected checkpoints, exact policies/thresholds, raw native latency repetitions, coverage and hashes. results.csv/regional_results.csv include AP/P/R/F1/achieved recall, all five profiles, motifs, eligible/reference counts and annotation-unmatched/genomic kb. Recall_diagnostics.csv compares precision at comparable achieved recall (descriptive PR points, never assessment-calibrated deployment policies). Length_diagnostics.csv and unmatched_examples.csv show counts/length/region/high-confidence annotation discrepancies for every fit. Canonical/noncanonical truth unchanged: assessment629+5 donors/626+2 acceptors; the noncanonical strata are too small for robust conclusions. Unsupported strata remain unavailable, not zero. Annotation-unmatched calls are not verified biological errors.','',
      'Native Apple M3/16GiB, float32 MPS, batch128. Complete warm requests include validation, encoding, both strands, scoring, motifs, coverage and all five call lists; one warmup and three synchronized repetitions, medians. Separate load/first warmup, process/import startup excluded. NativeMPS is not browser WebGPU. Cropped10kb scores19,362/20,000 positions; cropped1kb1,362/2,000; query ends unscored, not negative. Full-reference coverage is not substituted with cropped timing coverage.','',
      '## Budgets, integrity and handoff','']
    for trial,s in summaries.items():
        b=s['budget'];lines.append(f"- {trial}:12 complete epochs/{b['updates']:,} updates/{b['training_examples_seen']:,} presentations; selected epoch{b['selected_epoch']}; fit/export{b['training_seconds']:.1f}s; `{s['artifact']}`.")
    lines+=['',f"Verified {len(manifest['verification']['trials'])} complete artifacts/reloads and {manifest['verification']['protected_files']} protected files. No live owned workers/guards. Continuation elapsed {manifest['continuation_elapsed_seconds']/60:.1f}min; total since original invocation {manifest['total_invocation_elapsed_seconds']/3600:.2f}h. User waived five-hour cutoff; original conservative clock retained without resetting start or extending deadline ({clock['deadline_utc']}); finished before it: {manifest['before_original_deadline']}. Peak sampled groupRSS {manifest['peak_group_rss']/1024**3:.3f}GiB, not isolated accelerator peak. Thermal/power uncontrolled; initial host swap was1.565GiB. Actual jobs/failures/resource observations retained in manifest.",'',
      'Exact v009 handoff: confirmation/recipe.json preserves the original recommended v006 artifact/policy identities. No automatic promotion or v009 execution. If a weaker pattern is interesting, treat it as a future prospectively specified study, not justification to retune on these outcomes.','',
      'Reference provider provenance and annotation completeness remain incomplete; exact-context separation is not homology independence. No untouched test/cross-species/ONNX/browser validation. These are only three paired development seeds, not a population-level significance claim.','',
      'Reproduction requires retained local inputs and a fresh output root; never overwrite this run or reset its clock: run.py prepare; execute.py; finalize.py verify; finalize.py diagnostics; focused tests; finalize.py summarize. Execute uses unchanged scoped supervisor/timeouts and incremental checkpoints/status. Manifest records exact argv, bounds and hashes.']
    tests=ROOT/'jobs/final_tests/output.log'
    if tests.exists():lines+=['','Tests: '+next((line for line in reversed(tests.read_text().splitlines()) if 'passed' in line or 'failed' in line),'see retained log')]
    (HERE/'report.md').write_text('\n'.join(lines)+'\n');print(json.dumps(aggregate),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['check','verify','diagnostics','summarize']);args=p.parse_args();r.torch.set_num_threads(1);globals()[args.command]()
