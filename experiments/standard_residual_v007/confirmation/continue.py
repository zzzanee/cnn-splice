"""Frozen v007 confirmation; reuse the fitter, scanner and bounded supervisor."""
import argparse
from datetime import datetime,timezone
import importlib.util
import json
import os
from pathlib import Path
import signal
import statistics
import sys
import time

HERE=Path(__file__).resolve().parent
STAGE=HERE.parent
BASE=STAGE.parents[1]
sys.path.insert(0,str(STAGE))
import run as study
supervisor_spec=importlib.util.spec_from_file_location('v007_confirmation_supervisor',STAGE/'supervise.py')
supervise=importlib.util.module_from_spec(supervisor_spec)
supervisor_spec.loader.exec_module(supervise)
from backbone import load
import psutil

OLD=study.ROOT
ROOT=BASE/'results/standard_residual_v007_confirmation'
study.ROOT=ROOT
supervise.ROOT=ROOT
dump=study.dump
sha=study.file_sha256
CANDIDATE='context1280'


def remaining(final=False):
    c=json.loads((ROOT/'clock.json').read_text());reserve=0 if final else 1500
    return min(c['deadline_epoch']-reserve-time.time(),c['remaining_at_record']-reserve-(time.monotonic()-c['recorded_monotonic']))


def source_hashes():
    paths=list(HERE.glob('*.py'))+[HERE/'plan.md']+list(STAGE.glob('*.py'))
    return {str(p.relative_to(BASE)):sha(p) for p in paths}


def setup():
    assert not (ROOT/'setup.json').exists(),'Fresh continuation only; no automatic restart/reset'
    protected={str(p):sha(p) for directory in (OLD,study.PREVIOUS) for p in directory.rglob('*') if p.is_file() and p.suffix!='.pyc'}
    protected.update({str(p):sha(p) for p in STAGE.iterdir() if p.is_file()})
    for p in (study.inherited.FASTA,study.inherited.GFF):protected[str(p)]=sha(p)
    audit=json.loads((OLD/'audit.json').read_text())
    for p,h in audit['protected_hashes'].items():assert sha(p)==h,(p,'inherited identity changed')
    for split in ('train','validation'):assert sha(OLD/f'{split}.csv')==audit['cohorts'][split]['sha256']
    for name in ('train.csv','validation.csv','audit.json','tune_shared_keys.npz','select_shared_keys.npz','assessment_shared_keys.npz'):
        (ROOT/name).symlink_to(OLD/name)
    for kind in ('trials','evaluations'):
        (ROOT/kind).mkdir()
        for name in ('control_s42_e12','context1280_s42_e12'):
            (ROOT/kind/name).symlink_to(OLD/kind/name,target_is_directory=True)
    prior=json.loads((OLD/'selection.json').read_text())
    for trial in ('control_s42_e12','context1280_s42_e12'):
        assert sha(OLD/f'trials/{trial}/artifact/model.ts')==prior['artifact_hashes'][trial]
        assert sha(OLD/f'evaluations/{trial}/policy.json')==prior['policy_hashes'][trial]
    frozen=dict(created_epoch=time.time(),sources=source_hashes(),protected=protected,
                plan_sha256=sha(HERE/'plan.md'),cohorts=audit['cohorts'],prior_selection=prior,
                candidate=CANDIDATE,larger_budget_epochs=18,repeat_epochs=12,repeat_seeds=[73,101])
    dump(ROOT/'setup.json',frozen)
    print('setup protected',len(protected),'files',flush=True)


def preflight():
    study.torch.set_num_threads(1);assert study.torch.backends.mps.is_available()
    results={}
    for name in ('control',CANDIDATE):
        trial=f'{name}_s42_e12';t=time.monotonic();model,info=load(OLD/f'trials/{trial}/artifact','mps')
        load_seconds=time.monotonic()-t
        policy=json.loads((OLD/f'evaluations/{trial}/policy.json').read_text())['thresholds']
        results[name]=dict(load_seconds=load_seconds,measurements=study.benchmark(model,info,policy),
                           parameters=info['parameters'],anchor_receptive_field=info['anchor_receptive_field'],
                           input_bases=info['length'],head='anchor+mean')
        del model;study.torch.mps.empty_cache()
    dump(ROOT/'preflight.json',dict(hardware='Apple M3,16GiB',backend='MPS',precision='float32',batch_size=128,cpu_threads=1,models=results))
    assert results[CANDIDATE]['measurements']['10000']['median_seconds']<=5,'Candidate exceeds deployment budget'
    print('preflight seconds',{n:r['measurements']['10000']['median_seconds'] for n,r in results.items()},flush=True)


def job(name,mode,extra=(),seconds=None,final=False):
    state=supervise.run(name,[sys.executable,'-u',str(HERE/'continue.py'),mode,*map(str,extra)],
                        seconds if seconds is not None else remaining(final),heavy=not final)
    if not state['complete']:raise RuntimeError('Incomplete job '+name+'; preserve status/log/checkpoints')
    return state


def trial_pair(seed,epochs):
    trials=[f'{name}_s{seed}_e{epochs}' for name in ('control',CANDIDATE)]
    for name,trial in zip(('control',CANDIDATE),trials):
        job('fit_'+trial,'fit',(name,seed,epochs))
        job('measure_'+trial,'measure',(trial,),seconds=min(1200,remaining()))
    comparison=study.comparison(*trials)
    previous=json.loads((ROOT/'pairs.json').read_text()) if (ROOT/'pairs.json').exists() else []
    pair=dict(seed=seed,epochs=epochs,control=trials[0],candidate=trials[1],selection=comparison)
    previous.append(pair);dump(ROOT/'pairs.json',previous)
    # Freeze role-specific policy/artifact/selection hashes before opening assessment.
    selection=json.loads((ROOT/'selection.json').read_text()) if (ROOT/'selection.json').exists() else dict(assessment_trials=[],artifact_hashes={},policy_hashes={},selection_metrics_hashes={})
    for trial in trials:
        selection['assessment_trials'].append(trial)
        selection['artifact_hashes'][trial]=sha(ROOT/f'trials/{trial}/artifact/model.ts')
        selection['policy_hashes'][trial]=sha(ROOT/f'evaluations/{trial}/policy.json')
        selection['selection_metrics_hashes'][trial]=sha(ROOT/f'evaluations/{trial}/select_metrics.json')
    selection['last_frozen_epoch']=time.time();dump(ROOT/'selection.json',selection)
    dump(ROOT/f'frozen_pair_s{seed}_e{epochs}.json',selection)
    for trial in trials:job('assess_'+trial,'assess',(trial,),seconds=min(900,remaining()))
    pair['assessment']=study.comparison(*trials,role='assessment')
    previous[-1]=pair;dump(ROOT/'pairs.json',previous)
    print('pair',seed,epochs,json.dumps(pair),flush=True)
    return pair


def verify():
    frozen=json.loads((ROOT/'setup.json').read_text())
    for path,h in frozen['protected'].items():assert sha(path)==h,(path,'prior work changed')
    for path,h in frozen['sources'].items():assert sha(BASE/path)==h,(path,'frozen source changed')
    selection=json.loads((ROOT/'selection.json').read_text())
    verified={}
    for trial in selection['assessment_trials']:
        out=ROOT/'trials'/trial;result=json.loads((out/'result.json').read_text());config=json.loads((out/'config.json').read_text())
        assert result['epochs_completed']==config['epochs'] and result['status']=='complete'
        assert result['updates']==((result['train_rows']+127)//128)*config['epochs']
        assert sha(out/'artifact/model.ts')==selection['artifact_hashes'][trial]
        assert sha(ROOT/f'evaluations/{trial}/policy.json')==selection['policy_hashes'][trial]
        assert sha(ROOT/f'evaluations/{trial}/select_metrics.json')==selection['selection_metrics_hashes'][trial]
        model,info=load(out/'artifact');assert info['config']['selected_epoch']==result['selected_epoch'];del model
        verified[trial]=result
    dump(ROOT/'verification.json',dict(completed_epoch=time.time(),prior_files_verified=len(frozen['protected']),trials=verified))
    print('verified',len(verified),'new fits;',len(frozen['protected']),'protected files',flush=True)


def balanced(trial,role):
    return {r['label']:r for r in study.metrics(trial,role) if r['stratum']=='all' and r['profile']=='balanced'}


def decision(pairs,timings):
    repeats=[p for p in pairs if p['epochs']==12]
    larger=[p for p in pairs if p['epochs']==18 and p['seed']==42]
    if {p['seed'] for p in repeats}!={42,73,101} or len(larger)!=1:return False
    if not all(p['selection']['pass_gate'] and p['assessment']['pass_gate'] for p in pairs):return False
    if not all(p['assessment']['mean_ap_gain']>0 and p['assessment']['mean_f1_gain']>0 for p in repeats):return False
    return all(timings[p['candidate']]<=5 for p in pairs)


def summarize():
    frozen=json.loads((ROOT/'setup.json').read_text());clock=json.loads((ROOT/'clock.json').read_text())
    pairs=json.loads((ROOT/'pairs.json').read_text());original=dict(seed=42,epochs=12,control='control_s42_e12',candidate='context1280_s42_e12',
        selection=study.comparison('control_s42_e12','context1280_s42_e12'),assessment=study.comparison('control_s42_e12','context1280_s42_e12','assessment'),reused=True)
    pairs=[original]+pairs
    trials=list(dict.fromkeys(t for p in pairs for t in (p['control'],p['candidate'])))
    summaries={};rows=[]
    for trial in trials:
        out=ROOT/'trials'/trial;ev=ROOT/'evaluations'/trial
        summaries[trial]=dict(config=json.loads((out/'config.json').read_text()),budget=json.loads((out/'result.json').read_text()),
            policy=json.loads((ev/'policy.json').read_text()),timing=json.loads((ev/'timing.json').read_text()),
            selection=balanced(trial,'select'),assessment=balanced(trial,'assessment'),
            coverage={role:json.loads((ev/f'{role}_coverage.json').read_text()) for role in ('tune','select','assessment')},
            artifact=str((out/'artifact').resolve()),model_sha256=sha(out/'artifact/model.ts'))
        for role in ('tune','select','assessment'):
            rows.extend(dict(trial=trial,role=role,**r) for r in study.metrics(trial,role))
    timings={trial:s['timing']['measurements']['10000']['median_seconds'] for trial,s in summaries.items()}
    advance=decision(pairs,timings)
    recommendation='Support32-channel1280nt/RF1027 anchor+mean backbone, replicated12epoch recipe for v008; defaults unchanged' if advance else 'Retain inherited v00632-channel320nt control for v008; no architecture promotion'
    repeats=[p for p in pairs if p['epochs']==12]
    variability={}
    for key in ('mean_ap_gain','mean_f1_gain'):
        gains=[p['assessment'][key] for p in repeats]
        variability[key]=dict(paired_gains=gains,mean=statistics.mean(gains),sample_sd=statistics.stdev(gains) if len(gains)>1 else None)
    result=dict(decision=recommendation,architecture_supported=advance,pairs=pairs,paired12epoch_variability=variability,
        trials=summaries,cohorts=frozen['cohorts'],limits=['development only; assessment previously exposed in seed42','18epoch budget only seed42; repeats12epochs','not independent biological validation','1280nt minimum query length'],
        allocation=json.loads((ROOT/'allocation.json').read_text()))
    dump(HERE/'results.json',result);study.pd.DataFrame(rows).to_csv(HERE/'results.csv',index=False)
    recipe=json.loads((STAGE/'recipe.json').read_text())
    recipe.update(decision=recommendation,architecture_promoted=advance,stage='standard_residual_v007_confirmation',default_changed=False)
    if advance:
        representative=summaries['context1280_s42_e12'];cfg=study.PRESETS[CANDIDATE]
        recipe.update(radius=640,input_bases=1280,channels=32,dilations=cfg['dilations'],head=cfg['head'],epochs=12,
            training_seeds_evaluated=[42,73,101],representative_seed=42,representative_seed_rule='fixed prospectively, not best-seed selection',
            recommended_artifact=representative['artifact'],recommended_model_sha256=representative['model_sha256'],
            recommended_calibration_policy=str((ROOT/'evaluations/context1280_s42_e12/policy.json').resolve()),
            training_data=str((ROOT/'train.csv').resolve()),validation_data=str((ROOT/'validation.csv').resolve()),
            training_data_sha256=frozen['cohorts']['train']['sha256'],validation_data_sha256=frozen['cohorts']['validation']['sha256'],
            matched_confirmation_epochs=18,matched_confirmation_seed=42,anchor_receptive_field=1027)
    dump(HERE/'recipe.json',recipe)
    states={str(p.relative_to(ROOT)):json.loads(p.read_text()) for p in (ROOT/'jobs').glob('*/state.json')}
    pgids={s['pgid'] for s in states.values() if 'pgid' in s};guards={s['guard_pid'] for s in states.values() if 'guard_pid' in s};live=[]
    for p in psutil.process_iter(['pid','status']):
        try:
            if p.info['status']!=psutil.STATUS_ZOMBIE and (p.pid in guards or os.getpgid(p.pid) in pgids):live.append(p.pid)
        except (ProcessLookupError,PermissionError,psutil.NoSuchProcess):pass
    assert not live,('owned workers/guards remain',live)
    now=time.time();verification=json.loads((ROOT/'verification.json').read_text())
    files={str(p.relative_to(ROOT)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in ROOT.rglob('*') if p.is_file() and not p.is_symlink()}
    manifest=dict(clock=clock,completed_epoch=now,elapsed_seconds=now-clock['start_epoch'],before_deadline=remaining(final=True)>0,
        original_clock_unchanged=json.loads((OLD/'clock.json').read_text()),sources=source_hashes(),files=files,jobs=states,
        owned_live_processes=live,verification=verification,peak_sampled_group_rss=max(s['peak_group_rss'] for s in states.values()),
        disk_free=psutil.disk_usage('.').free,swap=psutil.swap_memory()._asdict())
    dump(HERE/'manifest.json',manifest)
    lines=['# v007 — Authorized confirmation continuation','',f'**Decision: {recommendation}.**','',
        'The user explicitly authorized a separate additional five-hour budget. The completed original v007 report/decision, datasets, artifacts, thresholds and clock remain unchanged. Only v007 continued; no defaults changed, v008 executed or locked test outcomes opened.','',
        '## Prospective design and budget','',
        'Candidate frozen from the original selection:32 channels,1280nt, dilations1/2/4/8/16/32/64/128, anchor RF1027, anchor+mean. Matched control:32 channels,320nt, six dilations1/2/4/8/16/32, RF259. Global mean logits use the full input, not only anchor RF. Same272275 training and69898 sampled-validation rows, real FASTA flanks, exact1-based strand-aware anchors and inherited panel eligibility. Train I–IV, checkpoint validation X, separate tune/select/assessment X panels. All are exposed development; no untouched biological assessment is claimed.','',
        'Before new outcomes, the new plan replaced24epoch confirmation with18epochs (50% above screening) at seed42, reserving time for both matched12epoch repeats73/101.18epoch results are not pooled with12epoch replicates. Original seed42/12epoch results are reused under verified identities, not retrained or best-seed selected. This budget adjustment was computational, not outcome-based.','',
        'Inherited CE, Adam.001, batch128, float32 MPS, shuffle42, one CPU thread; earliest maximum sampled-window validation macro-F1 checkpoint. All epochs retained.18epoch selection alone controls repeat allocation; assessment outcomes cannot change that frozen allocation rule, and both repeats run once allocated. No architecture, threshold or checkpoint tuning from assessment. Tune-only per-class maxF1 with highest-threshold tie and recall70/80/90/95 highest feasible thresholds, frozen before each pair assessment.','',
        '## Full-reference assessment','',
        '| Epochs | Seed | Model | Donor AP | Acceptor AP | Donor P/R/F1 | Acceptor P/R/F1 | Unmatched/kb D/A | MPS10kb s |',
        '|---:|---:|---|---:|---:|---|---|---|---:|']
    for p in pairs:
        for name in ('control','candidate'):
            trial=p[name];r=summaries[trial]['assessment'];d,a=r['donor'],r['acceptor']
            lines.append(f"| {p['epochs']} | {p['seed']} | {trial.split('_s')[0]} | {d['ap']:.4f} | {a['ap']:.4f} | {d['precision']:.4f}/{d['recall']:.4f}/{d['f1']:.4f} | {a['precision']:.4f}/{a['recall']:.4f}/{a['f1']:.4f} | {d['unmatched_per_genomic_kb']:.3f}/{a['unmatched_per_genomic_kb']:.3f} | {timings[trial]:.3f} |")
    lines.extend(['','## Paired gates and variability',''])
    for p in pairs:
        for role in ('selection','assessment'):
            g=p[role];lines.append(f"- {p['epochs']}epochs/seed{p['seed']} {role}: AP gain{g['mean_ap_gain']:+.5f}, F1 gain{g['mean_f1_gain']:+.5f}; {'PASS' if g['pass_gate'] else 'FAIL: '+', '.join(g['failures'])}.")
    lines.append('\n12epoch paired assessment variability: '+json.dumps(variability))
    lines.extend(['','Minimum useful mean AP OR F1 gain.01; neither class AP/F1/recall loss>.02; each-class/pooled annotation-unmatched increase<=10%; no regional class F1 loss>.03. All three12epoch seed pairs and the18epoch pair must pass selection AND assessment, repeat mean AP/F1 gains positive, and every measured candidate warm10kb median<=5s. Pooled gains cannot override any safeguard.','',
        '## Budgets, timing and coverage',''])
    for trial,s in summaries.items():
        b=s['budget'];lines.append(f"- {trial}: {b['epochs_completed']} complete epochs, {b['updates']} updates, {b['training_examples_seen']} presentations, {b['training_seconds']:.1f}s fit/export; selected epoch{b['selected_epoch']}; `{s['artifact']}`.")
    lines.extend(['','Native Apple M3,16GiB unified memory; float32 MPS, batch128, one CPU thread.1/10kb complete cropped both-strand scans include validation, encoding, scoring, motifs/coverage and all five profile call lists. One warmup,3 synchronized repetitions, median statistic. Raw timings, load time, first warmup, query coverage/end losses saved in results.json; process/import startup not separately timed. MPS is not WebGPU.1280nt cannot score a1kb query;10kb cropped coverage is87.21% (2558 strand-end positions unscored), versus96.81% for320nt (638 end positions). Full-reference assessment uses matching complete contexts; unscored is not negative.','',
        'Per-class thresholds, achieved recall, AP/P/R/F1, annotation-unmatched/genomic kb, eligible positions, reference-site counts, supported motif strata, all roles and local regional metrics are retained in results.csv/results.json and evaluation files. Unsupported strata are null, not zero. Annotation-unmatched is not verified biological error. Native/reference coverage is separate from cropped timing. No motif gating, probability calibration or assessment retuning.','',
        '## Handoff and limitations','',f'Exact next-stage config: `{HERE.relative_to(BASE)}/recipe.json`. {recommendation}.',
        'When supported, the recommendation is the replicated12epoch recipe and fixed seed42 artifact/policy, not a best-seed or18epoch artifact.18epoch robustness is confirmed only on seed42. Random-seed repeats are not independent biological evidence; X regions were already exposed in development, and prior seed42 assessment was known before this continuation. Reference-release provenance remains incomplete, exact-context guards are not homology separation, and annotation completeness remains unverified. No untouched test, cross-species evaluation, browser/CPU/50kb timing, new variants, ONNX installation or deployment.','',
        '## Reproduction','', 'Actual argv/timeouts/statuses/hashes are in manifest.json. With a fresh separately authorized run clock/root and retained local data:',
        '```sh','python experiments/standard_residual_v007/confirmation/continue.py execute','```',
        'Do not rerun into these completed paths or reset either recorded deadline. Large ignored local data/weights are required; a clone alone is insufficient.','',
        '## Clock, tests and cleanup','',
        f"Start{clock['start_utc']}; deadline{clock['deadline_utc']}; heavy stop{datetime.fromtimestamp(clock['heavy_stop_epoch'],timezone.utc).isoformat()}. Elapsed{manifest['elapsed_seconds']/60:.1f}min; before deadline:{manifest['before_deadline']}. {verification['prior_files_verified']} prior files verified unchanged; {len(verification['trials'])} new complete fits reload/hash/update budgets verified. No live owned workers or caffeinate guards. Peak sampled group RSS{manifest['peak_sampled_group_rss']/1024**3:.3f}GiB (not isolated accelerator peak memory). Original clock unchanged; this new budget was explicitly user-authorized, not an automatic extension.",
        '', 'Final tests: '+ '; '.join((ROOT/'jobs/final_tests/output.log').read_text().splitlines()[-3:])])
    (HERE/'report.md').write_text('\n'.join(lines)+'\n')
    dump(ROOT/'finished.json',dict(completed_epoch=time.time(),decision=recommendation,owned_live_processes=[]))
    print(recommendation,'elapsed_minutes',round(manifest['elapsed_seconds']/60,1),flush=True)


def execute():
    setup();job('preflight','preflight',seconds=180)
    # Complete larger-budget evidence first; do not spend the window on new variants.
    larger=trial_pair(42,18)
    allocated=larger['selection']['pass_gate']
    pair_estimate=(sum(json.loads((ROOT/f'trials/{name}_s42_e18/result.json').read_text())['training_seconds'] for name in ('control',CANDIDATE))*2/3+900)
    allocation=dict(frozen_epoch=time.time(),based_only_on18epoch_selection=allocated,remaining_seconds=remaining(),
        estimate_per12epoch_pair_seconds=pair_estimate,repeat_seeds=[],reason='18epoch selection fails safeguards')
    if allocated and remaining()>=2*pair_estimate+300:
        allocation.update(repeat_seeds=[73,101],reason='both full matched12epoch repeats projected to finish with evaluation')
    elif allocated:allocation['reason']='both full matched12epoch pairs no longer fit measured remaining budget; retain control'
    dump(ROOT/'allocation.json',allocation)
    for seed in allocation['repeat_seeds']:trial_pair(seed,12)
    job('verify','verify',seconds=300,final=True)
    tests=['-m','pytest','-q','tests','experiments/model_comparison_v005/test_model_comparison_v005.py',
           'experiments/standard_methodology_v006/test_standard_methodology_v006.py',str(STAGE/'test_standard_residual_v007.py'),str(HERE/'test_confirmation.py')]
    state=supervise.run('final_tests',[sys.executable,*tests],min(360,remaining(final=True)-120),heavy=False)
    if not state['complete']:raise RuntimeError('Final tests incomplete')
    def expired(signum,frame):raise TimeoutError('Final summary bound exhausted')
    signal.signal(signal.SIGALRM,expired);signal.alarm(max(1,int(min(300,remaining(final=True)))))
    summarize();signal.alarm(0)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['execute','preflight','fit','measure','assess','verify']);p.add_argument('extra',nargs='*');a=p.parse_args()
    study.torch.set_num_threads(1)
    try:
        if a.mode=='fit':study.fit(a.extra[0],int(a.extra[1]),int(a.extra[2]))
        elif a.mode in ('measure','assess'):study.measure(a.extra[0],('assessment',) if a.mode=='assess' else ('tune','select'))
        else:globals()[a.mode]()
    except BaseException as error:
        if a.mode=='execute':
            dump(ROOT/'failed.json',dict(epoch=time.time(),error=repr(error)))
            (HERE/'report.md').write_text('# v007 confirmation partial\n\nRetain v006 control; continuation incomplete. See results/standard_residual_v007_confirmation/failed.json and preserved jobs/checkpoints. No interrupted fit counted as complete.\n\n'+repr(error)+'\n')
        raise
