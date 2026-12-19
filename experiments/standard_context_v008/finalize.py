"""Verify retained inputs and export a concise, hash-bound v009 handoff."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import statistics
import time
import psutil
from study import ROOT,HERE,BASE,PRIOR,r
from context import Context,load


def primary(trial,role,stratum='all'):
    return {row['label']:row for row in r.metrics(trial,role) if row['stratum']==stratum and row['profile']=='balanced'}


def verify():
    audit=json.loads((ROOT/'audit.json').read_text())
    for path,expected in audit['protected_hashes'].items():assert r.file_sha256(path)==expected,(path,'protected input changed')
    for split in ('train','validation'):assert r.file_sha256(ROOT/f'{split}.csv')==audit['cohorts'][split]['sha256']
    sources=json.loads((ROOT/'execution_source_hashes.json').read_text())
    revision=json.loads((ROOT/'diagnostic_source_freeze.json').read_text())['changes']
    correction=json.loads((ROOT/'diagnostics_correction.json').read_text())
    for path,expected in sources.items():
        if path in revision:
            assert expected==revision[path]['initial'];expected=revision[path]['current']
        if path in correction['original_hashes']:
            assert expected==correction['original_hashes'][path];expected=correction['revised_hashes'][path]
        assert r.file_sha256(BASE/path)==expected,(path,'source changed during fits')
    for path,row in revision.items():
        expected=row['current']
        if path in correction['original_hashes']:
            assert expected==correction['original_hashes'][path];expected=correction['revised_hashes'][path]
        assert r.file_sha256(BASE/path)==expected
    selection=json.loads((ROOT/'selection.json').read_text())
    for trial,h in selection['artifact_hashes'].items():
        assert r.file_sha256(ROOT/f'trials/{trial}/artifact/model.ts')==h
        assert r.file_sha256(ROOT/f'evaluations/{trial}/policy.json')==selection['policy_hashes'][trial]
        assert r.file_sha256(ROOT/f'evaluations/{trial}/select_metrics.json')==selection['selection_metrics_hashes'][trial]
    checks={};r.torch.set_num_threads(1)
    for trial in selection['assessment_trials']:
        folder=ROOT/f'trials/{trial}';config=json.loads((folder/'config.json').read_text());result=json.loads((folder/'result.json').read_text())
        assert result['status']=='complete' and result['epochs_completed']==12 and result['updates']==25536
        assert result['training_examples_seen']==272275*12
        assert config['train_sha256']==audit['cohorts']['train']['sha256'] and config['validation_sha256']==audit['cohorts']['validation']['sha256']
        history=json.loads((folder/'history.json').read_text());assert len(history)==12
        assert max(history,key=lambda row:row['window_f1'])['epoch']==result['selected_epoch']
        mode=config.get('context','none');model=Context(context=mode).eval()
        model.load_state_dict(r.torch.load(folder/'artifact/weights.pt',weights_only=True,map_location='cpu'))
        scripted,info=load(folder/'artifact')
        r.torch.manual_seed(909);sample=r.torch.randn(5,4,320)
        with r.torch.inference_mode():
            expected=model(sample);assert r.torch.equal(expected,scripted(sample))
            actual=scripted.to('mps')(sample.to('mps')).cpu()
            assert r.torch.allclose(expected,actual,atol=2e-4,rtol=2e-4)
        for role in ('tune','select','assessment'):
            shared=dict(r.np.load(ROOT/f'{role}_shared_keys.npz'))
            arrays=r.concat([dict(r.np.load(ROOT/f'evaluations/{trial}/{role}_{j}.npz')) for j in range(3)])
            for key in ('position','strand','truth','canonical'):assert r.np.array_equal(arrays[key],shared[key]),(trial,role,key)
            assert len(arrays['truth'])==1200000
            policy=json.loads((ROOT/f'evaluations/{trial}/policy.json').read_text())
            assert policy['model_sha256']==r.file_sha256(folder/'artifact/model.ts')
            if role=='tune':assert r.calibrate(arrays)==policy['thresholds']
            del arrays
        checks[trial]=dict(complete_epochs=12,updates=25536,selected_epoch=result['selected_epoch'],cpu_parity='exact',mps_max_logit_error=float((actual-expected).abs().max()),matched_roles=True)
    r.dump(ROOT/'verification.json',dict(completed_epoch=time.time(),protected_files=len(audit['protected_hashes']),trials=checks))
    print('Verified',len(checks),'complete/reloaded artifacts and',len(audit['protected_hashes']),'protected files',flush=True)


def summarize():
    selection=json.loads((ROOT/'selection.json').read_text());trials=selection['assessment_trials'];candidate=selection['candidate']
    summaries={};records=[];paired=[]
    for trial in trials:
        folder=ROOT/f'trials/{trial}';ev=ROOT/f'evaluations/{trial}'
        for role in ('tune','select','assessment'):records.extend(dict(trial=trial,role=role,**row) for row in r.metrics(trial,role))
        summaries[trial]=dict(config=json.loads((folder/'config.json').read_text()),budget=json.loads((folder/'result.json').read_text()),
            select=primary(trial,'select'),assessment=primary(trial,'assessment'),canonical_assessment=primary(trial,'assessment','canonical'),
            policy=json.loads((ev/'policy.json').read_text()),timing=json.loads((ev/'timing.json').read_text()),
            coverage={role:json.loads((ev/f'{role}_coverage.json').read_text()) for role in ('tune','select','assessment')},
            artifact=str(folder/'artifact'),model_sha256=r.file_sha256(folder/'artifact/model.ts'))
    r.pd.DataFrame(records).to_csv(HERE/'results.csv',index=False)
    if candidate:
        name=candidate.split('_s')[0]
        for seed in (42,73,101):
            control=f'control_s{seed}_e12';other=f'{name}_s{seed}_e12'
            if control in summaries and other in summaries:
                paired.append(dict(seed=seed,control=control,candidate=other,selection=r.comparison(control,other),assessment=r.comparison(control,other,'assessment'),
                    per_class={l:{k:summaries[other]['assessment'][l][k]-summaries[control]['assessment'][l][k] for k in ('ap','precision','recall','f1','unmatched_per_genomic_kb')} for l in r.inherited.LABELS}))
    promote=len(paired)==3 and all(p['selection']['pass_gate'] and p['assessment']['pass_gate'] for p in paired) and all(summaries[p['candidate']]['timing']['measurements']['10000']['median_seconds']<=5 for p in paired)
    decision=f'Nominate {candidate.split("_s")[0]} radius64 on the retained residual for v009; no default change' if promote else 'Retain inherited v006 mined32 no-attention residual for v009; no architecture promotion'
    recipe=json.loads((BASE/'experiments/standard_residual_v007/recipe.json').read_text())
    recipe.update(stage='standard_context_v008',decision=decision,architecture_promoted=promote,default_changed=False,paired_confirmation=paired,
                  context='none',attention_radius=None,heads=None,matched_screen_control=str(ROOT/'trials/control_s42_e12/artifact'))
    if promote:
        chosen=summaries[candidate];recipe.update(chosen['config']);recipe.update(recommended_artifact=chosen['artifact'],recommended_model_sha256=chosen['model_sha256'],
            recommended_calibration_policy=str(ROOT/f'evaluations/{candidate}/policy.json'),training_data=str(ROOT/'train.csv'),validation_data=str(ROOT/'validation.csv'),
            training_data_sha256=chosen['config']['train_sha256'],validation_data_sha256=chosen['config']['validation_sha256'],attention_radius=64,heads=4 if recipe['context']=='attention' else None)
    r.dump(HERE/'recipe.json',recipe)
    variability={key:dict(mean=statistics.mean(p['assessment'][key] for p in paired),sample_sd=statistics.stdev(p['assessment'][key] for p in paired) if len(paired)>1 else None) for key in ('mean_ap_gain','mean_f1_gain')} if paired else {}
    preflight=json.loads((ROOT/'preflight.json').read_text());diagnostics=json.loads((HERE/'diagnostics.json').read_text())
    assessment_gates={trial:r.comparison('control_s42_e12',trial,'assessment') for trial in selection['trials'] if trial!='control_s42_e12'}
    r.dump(HERE/'results.json',dict(stage='standard_context_v008',decision=decision,selection=selection,assessment_gates=assessment_gates,
        paired_confirmation=paired,paired_variability=variability,trials=summaries,preflight=preflight,
        diagnostics='diagnostics.json',inherited_recipe_sha256=r.file_sha256(BASE/'experiments/standard_residual_v007/recipe.json'),
        roles=r.inherited.PANELS,cohorts=json.loads((ROOT/'audit.json').read_text())['cohorts']))
    jobs={str(p.relative_to(ROOT)):json.loads(p.read_text()) for p in (ROOT/'jobs').glob('*/state.json')}
    groups={v['pgid'] for v in jobs.values() if 'pgid' in v};guards={v['guard_pid'] for v in jobs.values() if 'guard_pid' in v};live=[]
    for process in psutil.process_iter(['pid','status']):
        try:
            if process.info['status']!=psutil.STATUS_ZOMBIE and (process.pid in guards or os.getpgid(process.pid) in groups):live.append(process.pid)
        except (ProcessLookupError,PermissionError,psutil.NoSuchProcess):pass
    assert not live,('owned worker/guard remains',live)
    clock=json.loads((ROOT/'clock.json').read_text());now=time.time()
    files={str(p.relative_to(BASE)):dict(bytes=p.stat().st_size,sha256=r.file_sha256(p)) for p in ROOT.rglob('*') if p.is_file()}
    manifest=dict(start_utc=clock['start_utc'],deadline_utc=clock['deadline_utc'],heavy_stop_utc=datetime.fromtimestamp(clock['heavy_stop_epoch'],timezone.utc).isoformat(),
        completed_utc=datetime.fromtimestamp(now,timezone.utc).isoformat(),elapsed_seconds=now-clock['start_epoch'],before_deadline=now<clock['deadline_epoch'],
        deadline_extended=False,owned_live_processes=live,jobs=jobs,files=files,source_hashes=r.source_hashes(),verification=json.loads((ROOT/'verification.json').read_text()),
        peak_sampled_group_rss=max(v['peak_group_rss'] for v in jobs.values()),disk_free=psutil.disk_usage('.').free,swap=psutil.swap_memory()._asdict(),
        time_authorization_update=json.loads((ROOT/'time_authorization_update.json').read_text()),
        failures=['Initial focused tests exposed TorchScript string-branch pruning; fixed to boolean constants before fits.','Initial driver import resolved historical supervise module; reordered import before fits.','Length diagnostic initially assumed mRNA-only; corrected to inherited manifest supported feature types. No predictive data or outcomes changed.']+[name for name,v in jobs.items() if not v['complete']])
    r.dump(HERE/'manifest.json',manifest)
    lines=['# v008 — Standard attention and context','',f'**Decision: {decision}.**','',
      'Only v008 executed. No defaults, inherited data/weights/policies or locked test outcomes changed/opened. All outcomes below are exposed development evidence, not independent test.','',
      '## Inheritance and matched design','',
      'v007 retained the v006 mined32 control because larger-context evidence lacked paired confirmation. We used that exact320nt/32-channel/dilations1,2,4,8,16,32/anchor+mean backbone, not its unpromoted1280nt screen. New candidates: historical-compatible anchor-only signed-offset radius64/four-head attention; efficient radius64 local mean with32->32 residual projection. Same head/global mean; no motif gating.','',
      'Verified/reused v007 seed42 control fit, calibration, scores and timing (same272,275 train/69,898 sampled-validation rows and12-epoch recipe). New fits use matched rows/budgets/shuffle42, CE, Adam.001, batch128, float32 MPS, checkpoint sampled-window macro-F1/earliest tie. Native real1280nt rows are center-cropped320 identically. Train I–IV; sampled validation X; each continuous role uses three nonoverlapping200kb X regions. Exact320-context exclusions, full-reference eligibility and reference identities inherited/hash-verified; every position/strand/truth/motif array matched. No homology-independence claim.','',
      'Historical v005 canonical-only results lost .0600 donor/.0388 acceptor recall. Reused v006 diagnostics calibrate that old residual/attention pair on the same tune panel: attention AP .8238/.7542 vs .7738/.7080; balanced achieved recall .7350/.7675 vs .7429/.6990. At recall90 profiles achieved .8975/.8838 vs .8896/.8917, precision .4863/.4367 vs .4519/.3335. Thus the old recall deficit depends on calibration/panel and is not proof of intrinsic inferiority; AP is threshold-invariant. These old, differently trained fits are diagnostic, never substitutes for matched mined-cohort retraining.','',
      '## Native preflight','',
      '| Model | Parameters | Warm10kb median s | 1kb scored fraction |','|---|---:|---:|---:|']
    for name,v in preflight['variants'].items():lines.append(f"| {name} | {v['parameters']} | {v['timing']['10000']['median_seconds']:.3f} | {v['timing']['1000']['coverage_fraction']:.4f} |")
    lines+=['','Complete scans include validation/encoding, both strands, scores, motifs, coverage and all five profile call lists; one warmup then three synchronized repetitions, raw samples retained. Apple M3/16GiB, float32 native MPS, batch128, one CPU thread; no concurrent heavy jobs. Load/first warmup separate; process/import startup not measured. MPS is not browser WebGPU.','',
      'Signed offsets -64..+64 include anchor160 and boundaries96:225 in transcript orientation. Exact state/output equality with historical attention and no-attention controls, gradients, CPU scripting,319/320/321nt boundaries, ambiguity masks and supervisor timeout checked before fits; trained CPU TorchScript/MPS reload parity verified afterward. Anchor convolutional RF259; global-mean head depends on entire320nt input.','',
      '## Continuous results','']
    def table(role):
        lines.extend([f'### {role} (balanced tune-frozen policy)','', '| Trial | AP D/A | P D/A | R D/A | F1 D/A | Unmatched/kb D/A | Warm10kb s |','|---|---|---|---|---|---|---:|'])
        for trial,s in summaries.items():
            rows=s[role]
            def values(k):return '/'.join(f'{rows[l][k]:.4f}' for l in r.inherited.LABELS)
            lines.append(f"| {trial} | {values('ap')} | {values('precision')} | {values('recall')} | {values('f1')} | {values('unmatched_per_genomic_kb')} | {s['timing']['measurements']['10000']['median_seconds']:.3f} |")
    table('select');table('assessment')
    lines+=['','### Frozen gates','', 'Minimum useful mean AP OR F1 gain .01; each-class AP/F1/recall loss<=.02; each-class/pooled unmatched increase<=10%; each-region/class F1 loss<=.03; identical coverage and absolute warm10kb MPS median<=5s. No pooled gain overrides safeguards. Calibration only on tune: maximumF1/highest-threshold tie plus highest feasible recall70/80/90/95. No assessment retuning.','']
    for trial,g in selection['gates'].items():lines.append(f"- {trial}: {'PASS' if g['pass_gate'] else 'FAIL'}, meanAP delta {g['mean_ap_gain']:+.5f}, meanF1 delta {g['mean_f1_gain']:+.5f}; {', '.join(g['failures']) or 'no safeguard failures'}.")
    for trial,g in assessment_gates.items():lines.append(f"- Frozen assessment {trial}: {'PASS' if g['pass_gate'] else 'FAIL'}, meanAP delta {g['mean_ap_gain']:+.5f}, meanF1 delta {g['mean_f1_gain']:+.5f}; {', '.join(g['failures']) or 'no safeguard failures'}.")
    lines+=['','### Paired confirmation','']
    if paired:
        for p in paired:lines.append(f"- seed{p['seed']}: assessment meanAP delta {p['assessment']['mean_ap_gain']:+.5f}, meanF1 delta {p['assessment']['mean_f1_gain']:+.5f}; selection/assessment gates {p['selection']['pass_gate']}/{p['assessment']['pass_gate']}. Per-class deltas in results.json.")
        lines.append('Paired mean/sampleSD: '+json.dumps(variability)+'.')
    else:lines.append('No qualifying candidate; no independent paired repeats. Seed42 screens are not reproducible promotion evidence.')
    lines+=['','## Motifs, achieved recall, lengths and regions','',
      'All site/stratum/profile thresholds, AP/P/R/F1/achieved recall, unmatched/genomic kb, eligible positions and reference counts: results.csv/results.json and local per-region metric files. Fixed-recall PR points at70/80/90/95% in recall_diagnostics.csv compare ranking at comparable achieved recall for each region and canonical/all-site strata. These use outcomes descriptively and are NOT deployment calibration thresholds or selection rules. Compare achieved recall rather than nominal profile names.','']
    for trial,s in summaries.items():
        for label in r.inherited.LABELS:
            allrow=s['assessment'][label];canon=s['canonical_assessment'][label]
            non=next(row for row in records if row['trial']==trial and row['role']=='assessment' and row['label']==label and row['stratum']=='noncanonical' and row['profile']=='balanced')
            lines.append(f"- {trial} {label}: assessment eligible {allrow['eligible_positions']:,}, truth {allrow['reference_sites']}, canonical truth {canon['reference_sites']}, noncanonical truth {non['reference_sites']}; canonical AP {canon['ap']}, canonical P/R {canon['precision']}/{canon['recall']}; canonical/noncanonical unmatched {canon['unmatched']}/{non['unmatched']}; noncanonical TP/recall {non['tp']}/{non['recall']}.")
    lines+=['','### Matched achieved-recall ranking diagnostics (assessment, all eligible positions)','',
      '| Trial | Class | Target | Achieved recall | Precision |','|---|---|---:|---:|---:|']
    for point in diagnostics['recall_points']:
        if point['role']=='assessment' and point['region'] is None and point['stratum']=='all' and point['target'] in (.8,.9) and point['trial'] in selection['trials'] and point['precision'] is not None:
            lines.append(f"| {point['trial']} | {point['label']} | {point['target']:.2f} | {point['achieved_recall']:.4f} | {point['precision']:.4f} |")
    lines+=['','### Length-stratum recall (assessment, balanced policy)','',
      '| Trial | Class | Length | Bin nt | Truth count | Recall |','|---|---|---|---|---:|---:|']
    for row in diagnostics['length_strata']:
        if row['role']=='assessment' and row['profile']=='balanced' and row['trial'] in selection['trials']:
            lines.append(f"| {row['trial']} | {row['label']} | {row['kind']} | {row['bucket']} | {row['reference_sites']} | {row['recall']:.4f} |")
    lines+=['','### Regions (assessment, balanced policy)','',
      '| Trial | Region | Class | Truth count | AP | P | R | Unmatched |','|---|---:|---|---:|---:|---:|---:|---:|']
    for trial in selection['trials']:
        for region in range(3):
            for row in r.metrics(trial,'assessment',region):
                if row['stratum']=='all' and row['profile']=='balanced':
                    lines.append(f"| {trial} | {region} | {row['label']} | {row['reference_sites']} | {row['ap']:.4f} | {row['precision']:.4f} | {row['recall']:.4f} | {row['unmatched']} |")
    lines+=['','### High-confidence annotation-unmatched calls','']
    for trial in selection['trials']:
        arrays=r.concat([dict(r.np.load(ROOT/f'evaluations/{trial}/assessment_{j}.npz')) for j in range(3)])
        for i,label in enumerate(r.inherited.LABELS):
            mask=~arrays['truth'][:,i] & (arrays['scores'][:,i]>=.99)
            distances=[row['nearest_same_class_panel_truth_distance'] for row in diagnostics['high_confidence_unmatched'] if row['trial']==trial and row['role']=='assessment' and row['label']==label]
            near=sum(distance is not None and distance<=10 for distance in distances)
            lines.append(f"- {trial} {label}: score>=.99 annotation-unmatched {int(mask.sum())} (canonical {int((mask & arrays['canonical'][:,i]).sum())}, noncanonical {int((mask & ~arrays['canonical'][:,i]).sum())}); among top{len(distances)} balanced unmatched, {near} are within10nt of same-class panel truth. No biological error classification.")
        del arrays
    lines+=['','All supported noncanonical strata are shown; absent truth gives unavailable AP/recall, not zero. Assessment has only5 noncanonical donors/2 acceptors, too few for robust subgroup conclusions. Pooling canonical AP gains remain visible without noncanonical suppression, but do not override failed unmatched-call safeguards. Canonical-only AP/P/R above distinguish ranking gains from suppressing noncanonical unmatched calls. length_diagnostics.csv contains per-class, per-profile intron/exon recall with counts (shortest compatible supported-transcript annotated length, one vote/site); negative-site length is undefined so no misleading length-stratified precision. Intron bins<100/100–999/>=1000nt; adjacent exon<100/100–299/>=300nt. All truth sites must map to explicit strand-aware exon gaps in the inherited supported transcript feature types. Per-region metrics and fixed-recall diagnostics expose region heterogeneity.','',
      'unmatched_examples.csv retains top20 balanced annotation-unmatched calls/class/model/role, coordinates, strand, scores, canonical motif flag and distance to nearest same-class truth within these panels. These are high-confidence annotation discrepancies, not verified biological errors; no claim of annotation completeness or manual biological validation.','',
      '## Budgets and coverage','']
    for trial,s in summaries.items():
        b=s['budget'];lines.append(f"- {trial}:12 complete epochs/{b['updates']:,} updates/{b['training_examples_seen']:,} presentations; selected epoch{b['selected_epoch']}; fit/export {b['training_seconds']:.1f}s; artifact `{s['artifact']}`{' (verified v007 reuse)' if trial=='control_s42_e12' else ''}.")
    lines+=['','Full-reference quality is1,200,000 identical eligible strand-positions per role/class, with native coverage and reference-site counts retained. Cropped10kb query scores19,362/20,000 positions (96.81%);638 query-end positions are unscored, not negative. Cropped1kb scores1,362/2,000 (68.10%). No artificial reference flanks or coverage substitution.','',
      '## Skips, limitations and exact v009 handoff','']
    lines.extend(f'- {key}: {value}.' for key,value in selection['skipped'].items())
    lines+=['- No global Transformer/radius/head sweep, dependency installation, ONNX/browser/CPU timing, cross-species validation or test access. TorchScript export/reload supports plausible native export, not verified browser/ONNX compatibility.',
      '- Reference provider/release provenance remains incomplete; FASTA/GFF identities and coordinate semantics are hash-bound. Development regions were preselected, not random genome-wide; all roles already exposed. Exact-context guards are not homology control. Annotation-unmatched is not biologically false.',
      '',f"Use `experiments/standard_context_v008/recipe.json`: {decision}. Representative seed42 fixed prospectively, not selected by best seed. Retention preserves the original v006 model `{recipe['recommended_artifact']}` and policy `{recipe['recommended_calibration_policy']}` exactly. No automatic promotion. v009 must establish/audit an untouched test before opening outcomes; historical V is development. Do not execute v009 automatically.",'',
      '## Reproduction, checks and clock','',
      'Run from repository root using existing local dependencies and retained artifacts. A fresh invocation needs its own root/clock; never overwrite this run, rerun preparation into these links, or reset this clock. Local ignored data/weights are required; a clone alone is insufficient.','',
      '```sh','python experiments/standard_context_v008/supervise.py --seconds 300 prepare python -u experiments/standard_context_v008/study.py prepare',
      'python experiments/standard_context_v008/supervise.py --seconds 240 preflight python -u experiments/standard_context_v008/study.py preflight',
      'python -u experiments/standard_context_v008/execute.py',
      'python experiments/standard_context_v008/supervise.py --final --seconds 300 verify python experiments/standard_context_v008/finalize.py verify',
      'python experiments/standard_context_v008/supervise.py --final --seconds 300 diagnostics python experiments/standard_context_v008/diagnostics.py',
      'python experiments/standard_context_v008/supervise.py --final --seconds 300 tests python -m pytest -q tests experiments/model_comparison_v005/test_model_comparison_v005.py experiments/standard_methodology_v006/test_standard_methodology_v006.py experiments/standard_residual_v007/test_standard_residual_v007.py experiments/standard_context_v008/test_standard_context_v008.py',
      'python experiments/standard_context_v008/finalize.py summarize','```','',
      'Manifest indexes exact source/input/checkpoint/policy/timing hashes, job argv/timeouts/actual budgets/status and failure logs. Initial focused tests found unsupported TorchScript string-constant pruning: corrected to boolean constants before any fit. Initial driver import collided with inherited supervise module: reordered imports before any fit. Both failed attempts retained; neither is a scientific fit. Descriptive diagnostics/tests were added before the first new fit completed; supplemental freeze records that source addition, with no training/calibration/selection changes. The first length diagnostic exposed an mRNA-only assumption inconsistent with inherited broader transcript truth; corrected to the exact manifest feature types and added a strand-aware noncoding-transcript regression fixture. This reporting-only correction and original failed diagnostic are retained/hash-recorded; no truth, model, score, policy or selection changed.','',
      f"Verified {len(manifest['verification']['trials'])} complete/reloaded artifacts and {manifest['verification']['protected_files']} protected files unchanged. No owned workers/caffeinate guards remain. Peak sampled group RSS {manifest['peak_sampled_group_rss']/1024**3:.3f}GiB (not isolated accelerator peak); thermal/power uncontrolled. Elapsed {manifest['elapsed_seconds']/60:.1f}min; deadline {clock['deadline_utc']}; heavy cutoff {manifest['heavy_stop_utc']}; finished before deadline {manifest['before_deadline']}. User subsequently waived the five-hour documentation cutoff; the original conservative clock/job bounds were retained because no extension was needed. No pause/extension used."]
    tests=ROOT/'jobs/final_tests_retry/output.log'
    if tests.exists():lines.extend(['','Final tests: '+next((line for line in reversed(tests.read_text().splitlines()) if 'passed' in line or 'failed' in line),'see retained output.log')])
    (HERE/'report.md').write_text('\n'.join(lines)+'\n')
    print(decision,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['verify','summarize']);args=parser.parse_args()
    globals()[args.command]()
