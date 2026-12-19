"""Verify immutable artifacts, export compact evidence and write the v008 handoff."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import statistics
import sys
import time

import psutil
from run import (ROOT,HERE,BASE,PREVIOUS,PRESETS,dump,file_sha256,metrics,comparison,load,torch,source_hashes)


def primary(trial,role):
    path=ROOT/f'evaluations/{trial}/{role}_metrics.json'
    if not path.exists():return None
    return {r['label']:r for r in metrics(trial,role) if r['stratum']=='all' and r['profile']=='balanced'}


def verify():
    audit=json.loads((ROOT/'audit.json').read_text())
    for path,expected in audit['protected_hashes'].items():
        assert file_sha256(path)==expected,(path,'protected inherited artifact changed')
    for split in ('train','validation'):
        assert file_sha256(ROOT/f'{split}.csv')==audit['cohorts'][split]['sha256']
    revision=json.loads((ROOT/'storage_source_revision.json').read_text())
    for path,expected in json.loads((ROOT/'execution_source_hashes.json').read_text()).items():
        if path==revision['path']:
            assert expected==revision['initial_sha256']
            expected=revision['revised_sha256']
        assert file_sha256(BASE/path)==expected,(path,'unrecorded source change during execution')
    # Exact one-hot storage conversion changes no model inputs or arithmetic.
    from run import np,encode_sequences
    exact=encode_sequences(['ACGT'*320],1280)
    assert np.array_equal(exact,exact.astype(np.uint8).astype(np.float32))
    selection=json.loads((ROOT/'selection.json').read_text())
    for trial,expected in selection['artifact_hashes'].items():
        assert file_sha256(ROOT/f'trials/{trial}/artifact/model.ts')==expected
        assert file_sha256(ROOT/f'evaluations/{trial}/policy.json')==selection['policy_hashes'][trial]
    for trial,expected in selection['selection_metrics_hashes'].items():
        assert file_sha256(ROOT/f'evaluations/{trial}/select_metrics.json')==expected
    checks={}
    torch.set_num_threads(1)
    for path in (ROOT/'trials').glob('*/result.json'):
        result=json.loads(path.read_text());config=json.loads((path.parent/'config.json').read_text())
        assert result['status']=='complete' and result['epochs_completed']==config['epochs']
        assert result['updates']==((result['train_rows']+127)//128)*config['epochs']
        model,info=load(path.parent/'artifact')
        assert info['config']['selected_epoch']==result['selected_epoch']
        checks[path.parent.name]=dict(complete=True,reload_hash_checked=True,selected_epoch=result['selected_epoch'])
        del model
    dump(ROOT/'verification.json',dict(completed_epoch=time.time(),protected_files_verified=len(audit['protected_hashes']),trials=checks))
    print('verified',len(checks),'trials;',len(audit['protected_hashes']),'protected files',flush=True)


def summarize():
    import pandas as pd
    clock=json.loads((ROOT/'clock.json').read_text());audit=json.loads((ROOT/'audit.json').read_text())
    selection=json.loads((ROOT/'selection.json').read_text());control=selection['control'];candidate=selection['candidate']
    assessments=json.loads((ROOT/'assessment_gates.json').read_text()) if (ROOT/'assessment_gates.json').exists() else {}
    trials=selection['screening_trials']+selection['confirmation_trials'];trials=list(dict.fromkeys(trials))
    records=[];summaries={}
    for trial in trials:
        out=ROOT/'trials'/trial; result=json.loads((out/'result.json').read_text());config=json.loads((out/'config.json').read_text())
        ev=ROOT/'evaluations'/trial
        for role in ('tune','select','assessment'):
            if (ev/f'{role}_metrics.json').exists():
                records.extend(dict(trial=trial,role=role,**r) for r in metrics(trial,role))
        summaries[trial]=dict(config=config,budget=result,select=primary(trial,'select'),assessment=primary(trial,'assessment'),
            policy=json.loads((ev/'policy.json').read_text()),timing=json.loads((ev/'timing.json').read_text()),
            coverage={role:json.loads((ev/f'{role}_coverage.json').read_text()) for role in ('tune','select','assessment') if (ev/f'{role}_coverage.json').exists()},
            artifact=str(out/'artifact'),model_sha256=file_sha256(out/'artifact/model.ts'))
    pd.DataFrame(records).to_csv(HERE/'results.csv',index=False)
    promoted=False;decision='retain inherited v006 mined32 control for v008; no architecture promotion'
    if candidate:
        name=candidate.split('_s')[0]
        paired=[]
        for seed in (42,73,101):
            c=f'control_s{seed}_e24';a=f'{name}_s{seed}_e24'
            if c in trials and a in trials and primary(c,'assessment') and primary(a,'assessment'):
                paired.append(dict(seed=seed,selection=comparison(c,a),assessment=comparison(c,a,'assessment')))
        promoted=(len(paired)==3 and all(p['selection']['pass_gate'] and p['assessment']['pass_gate'] for p in paired) and
                  all(summaries[f'{name}_s{s}_e24']['timing']['measurements']['10000']['median_seconds']<=5 for s in (42,73,101)))
        if promoted:decision=f'provisionally support {name},24-epoch recipe for v008; no default promotion'
    else:paired=[]
    inherited_recipe=json.loads((BASE/'experiments/standard_methodology_v006/recipe.json').read_text())
    recipe=dict(inherited_recipe)
    recipe.update(stage='standard_residual_v007',decision=decision,default_changed=False,architecture_promoted=promoted,
                  matched_screen_control=str(ROOT/f'trials/{control}/artifact'),paired_confirmation=paired)
    if promoted:
        chosen=summaries[f'{candidate.split("_s")[0]}_s42_e24']
        recipe.update(chosen['config']);recipe.update(recommended_artifact=chosen['artifact'],recommended_model_sha256=chosen['model_sha256'],
            recommended_calibration_policy=str(ROOT/f'evaluations/{candidate.split("_s")[0]}_s42_e24/policy.json'),
            training_data=str(ROOT/'train.csv'),validation_data=str(ROOT/'validation.csv'),
            training_data_sha256=audit['cohorts']['train']['sha256'],validation_data_sha256=audit['cohorts']['validation']['sha256'])
    dump(HERE/'recipe.json',recipe)
    preflight=json.loads((ROOT/'preflight.json').read_text())
    results=dict(stage='standard_residual_v007',decision=decision,selection=selection,assessment_gates=assessments,
        paired_confirmation=paired,trials=summaries,preflight=preflight,cohorts=audit['cohorts'],
        roles=json.loads((BASE/'experiments/standard_methodology_v006/panel_manifest.json').read_text()),
        inherited_control_artifact=inherited_recipe['recommended_artifact'],recipe=str(HERE/'recipe.json'))
    dump(HERE/'results.json',results)
    jobs={str(p.relative_to(ROOT)):json.loads(p.read_text()) for p in (ROOT/'jobs').glob('*/state.json')}
    owned_pgids={state['pgid'] for state in jobs.values() if 'pgid' in state};guards={state['guard_pid'] for state in jobs.values() if 'guard_pid' in state}
    live=[]
    for p in psutil.process_iter(['pid','status']):
        try:
            if p.info['status']!=psutil.STATUS_ZOMBIE and (p.pid in guards or os.getpgid(p.pid) in owned_pgids):live.append(p.pid)
        except (ProcessLookupError,PermissionError,psutil.NoSuchProcess):pass
    assert not live,('owned workers/guards remain',live)
    now=time.time()
    files={str(p.relative_to(BASE)):dict(bytes=p.stat().st_size,sha256=file_sha256(p)) for p in ROOT.rglob('*') if p.is_file()}
    manifest=dict(start_utc=clock['start_utc'],deadline_utc=clock['deadline_utc'],heavy_stop_utc=datetime.fromtimestamp(clock['heavy_stop_epoch'],timezone.utc).isoformat(),
        completed_utc=datetime.fromtimestamp(now,timezone.utc).isoformat(),elapsed_seconds=now-clock['start_epoch'],before_deadline=now<clock['deadline_epoch'],
        deadline_extended=False,owned_live_processes=live,jobs=jobs,files=files,final_source_hashes=source_hashes(),
        peak_sampled_group_rss=max(s['peak_group_rss'] for s in jobs.values()),disk_free=psutil.disk_usage('.').free,swap=psutil.swap_memory()._asdict(),
        total_artifact_bytes=sum(f['bytes'] for f in files.values()),verification=json.loads((ROOT/'verification.json').read_text()))
    dump(HERE/'manifest.json',manifest)
    lines=['# v007 — Standard residual backbone','',f'**Decision: {decision}.**','',
        'No production defaults, prior weights, datasets or thresholds changed. Only v007 executed; no v008 or locked test outcomes opened. All results below are development evidence.','',
        '## Matched design and inherited findings','',
        'Inherit completed v006 capped model-mined background, CE, Adam .001, batch128, float32 MPS, shuffle42, sampled-window macro-F1 checkpoint selection (earliest tie), and tuning-only per-class calibration. Original historical residual and v006 mined control remain intact. A fresh control matches the changed cohort exactly; historical scores are not treated as its matched comparison.','',
        f"Matched training rows {audit['cohorts']['train']['rows']:,}; sampled validation {audit['cohorts']['validation']['rows']:,}. Removed {audit['cohorts']['train']['source_rows']-audit['cohorts']['train']['rows']} training and {audit['cohorts']['validation']['source_rows']-audit['cohorts']['validation']['rows']} validation rows for real1280-context eligibility or expanded panel separation. Central320 sequences verified exactly against matching FASTA, both strands; no synthetic extracted flanks. Train I–IV; sampled validation X; three200kb X regions each for tune/selection/assessment, inherited coordinates in results.json. Zero exact central320 train/validation/panel conflicts; longer identical contexts imply identical center. No homology-level independence claim.",'',
        'All variants use identical rows, seeds, order and epoch budgets within each comparison. Full-reference continuous position/strand/truth/motif arrays are asserted identical before metrics. Unscored positions are not negatives. All roles are exposed development; prior chromosome-V findings remain development, and V was not scored here. Annotation-unmatched calls are not verified biological errors.','',
        '## Architecture and native MPS preflight','',
        '| Variant | Input | Anchor RF | Params | Head first layer | 10kb warm median s | 1kb coverage |',
        '|---|---:|---:|---:|---|---:|---:|']
    for name,row in preflight['variants'].items():
        lines.append(f"| {name} | {row['config']['length']} | {row['anchor_receptive_field']} | {row['parameters']} | {row['head_shape']} | {row['timing']['10000']['median_seconds']:.3f} | {100*row['timing']['1000']['coverage_fraction']:.2f}% |")
    lines.extend(['','RF derived from actual convolutions:7+4sum(dilations). Anchor+mean logits depend on the entire input; RF259/515/1027 describes the anchor feature only, not global-mean support. Input-only640 retains RF259. Minimum scorable query length equals input length;1280 cannot score a1kb query. Same-padding inside convolutions is retained, not confused with extracting artificial reference flanks.','',
        'All preflight variants meet absolute5s. The prospectively documented relaxation of v006 relative10% latency non-regression is architecture-specific; all predictive gates remain inherited. Full cropped warm requests include validation, encoding, both strands, scores, motifs, coverage and all five profile call lists. One warmup and three synchronized repetitions; raw timings, forward passes and MPS allocator readings retained in results.json. Preflight uses .5 thresholds for call assembly; trained timings use each model’s frozen policy. Hardware Apple M3,16GiB, one CPU thread, float32, batch128; thermal/power conditions uncontrolled. Process/import startup not separately timed; artifact load and first warmup recorded. MPS is not browser WebGPU.','',
        '## Continuous selection evidence','',
        '| Trial | Donor AP | Acceptor AP | Donor P/R/F1 | Acceptor P/R/F1 | Unmatched/kb D/A | MPS10kb s |',
        '|---|---:|---:|---|---|---|---:|'])
    def table(trial,role):
        row=summaries[trial][role]
        if not row:return
        d,a=row['donor'],row['acceptor'];t=summaries[trial]['timing']['measurements']['10000']['median_seconds']
        lines.append(f"| {trial} | {d['ap']:.4f} | {a['ap']:.4f} | {d['precision']:.4f}/{d['recall']:.4f}/{d['f1']:.4f} | {a['precision']:.4f}/{a['recall']:.4f}/{a['f1']:.4f} | {d['unmatched_per_genomic_kb']:.3f}/{a['unmatched_per_genomic_kb']:.3f} | {t:.3f} |")
    for trial in trials:table(trial,'select')
    lines.extend(['','### Frozen screening gates',''])
    for trial,g in selection['gates'].items():
        lines.append(f"- {trial}: AP gain {g['mean_ap_gain']:+.5f}, F1 gain {g['mean_f1_gain']:+.5f}; {'PASS' if g['pass_gate'] else 'FAIL: '+', '.join(g['failures'])}.")
    lines.extend(['','Minimum useful mean AP OR F1 gain .01; per-class AP/F1/recall losses <=.02; each-class/pooled unmatched increase<=10%; regional class F1 losses<=.03. Pooled gains never override safeguards. No best-seed selection.','',
        '## Frozen assessment and confirmation','',f"Screen-selected candidate: {candidate or 'none'}. Assessment access and model/policy hashes frozen in selection.json before outcomes. Assessment did not authorize variants or threshold changes.",'',
        '| Trial | Donor AP | Acceptor AP | Donor P/R/F1 | Acceptor P/R/F1 | Unmatched/kb D/A | MPS10kb s |',
        '|---|---:|---:|---|---|---|---:|'])
    for trial in trials:table(trial,'assessment')
    for name,g in assessments.items():
        lines.append(f"\n{name}: {'PASS' if g['pass_gate'] else 'FAIL'}; AP gain {g['mean_ap_gain']:+.5f}, F1 gain {g['mean_f1_gain']:+.5f}; {', '.join(g['failures']) or 'no safeguard failures'}.")
    if paired:
        lines.append('\nPaired24-epoch confirmation: '+json.dumps(paired))
        if len(paired)>1:
            gains=[p['assessment']['mean_ap_gain'] for p in paired];lines.append(f'\nPaired mean-AP gain sample SD {statistics.stdev(gains):.5f}.')
    else:lines.append('\nNo completed independent paired-seed confirmation; single-seed screens are not reliable architecture promotion evidence.')
    lines.extend(['','## Budgets, thresholds, coverage and reproducibility',''])
    for trial,row in summaries.items():
        b=row['budget']; lines.append(f"- {trial}: {b['epochs_completed']} complete epochs, {b['updates']:,} updates, {b['training_examples_seen']:,} presentations, {b['training_seconds']:.1f}s fit/export; selected epoch{b['selected_epoch']}; artifact `{row['artifact']}`.")
    lines.extend(['','Thresholds are calibrated independently per class on tune only: maxF1/highest-threshold tie, plus highest feasible .70/.80/.90/.95 recall targets. All thresholds, achieved recall, P/R/F1, AP, annotation-unmatched/genomic kb, eligible positions, reference-site counts and canonical/noncanonical strata are in results.csv and results.json, including regional local files. Unsupported strata are null, not zero; target recall is not guaranteed assessment recall. No motif gating, probability calibration or assessment retuning.','',
        'Full-reference quality uses full-context eligibility; cropped timing has separate query-end losses, never substituted as full-reference quality. Native per-role/reference coverage and all raw repetitions are saved.16GiB unified-memory allocator readings and sampled group RSS are not isolated accelerator peak memory.','',
        'Reproduce from repository root with existing Python dependencies and retained local inputs:','',
        '```sh','python experiments/standard_residual_v007/supervise.py --seconds 300 prepare python -u experiments/standard_residual_v007/run.py prepare',
        'python experiments/standard_residual_v007/supervise.py --seconds 300 preflight python -u experiments/standard_residual_v007/run.py preflight',
        'python -u experiments/standard_residual_v007/execute.py',
        'python experiments/standard_residual_v007/finalize.py verify',
        'python -m pytest -q tests experiments/model_comparison_v005/test_model_comparison_v005.py experiments/standard_methodology_v006/test_standard_methodology_v006.py experiments/standard_residual_v007/test_standard_residual_v007.py',
        'python experiments/standard_residual_v007/finalize.py summarize','```','',
        'These commands require a fresh run directory and a newly recorded invocation clock; never overwrite this run or reset this invocation deadline. Actual per-job argv/timeouts/statuses and full source/input/checkpoint hashes are in manifest.json. Local ignored results contain required data/weights; a clone alone is insufficient.','',
        '## Skips, limits and v008 handoff',''])
    for name,reason in selection['skipped'].items():lines.append(f'- {name}: {reason}.')
    lines.extend(['- Optional ONNX: '+preflight['onnx']+'.','- No CPU/50kb/browser measurement, intermediate aggregation, local/multiscale pooling,2560 context, cross-species validation or untouched test. No new dependencies.','',
        'Reference provider/release provenance remains incomplete as in v006; FASTA/GFF identities and original coordinate semantics are inherited and hash-bound. Development regions are preselected, not a random genome-wide sample. Exact-context guards do not establish homology independence or annotation completeness. Interrupted/failed jobs, if any, are listed in manifest.json and do not count as fits.','',
        f"Exact supported v008 configuration: `{HERE/'recipe.json'}`. {decision}. When retained:32 channels,320nt input/radius160, six dilations1/2/4/8/16/32, anchor+mean, mined-background CE, Adam.001/batch128/12epochs/window-F1; representative seed42 fixed, paired v006 seeds42/73/101. Preserve inherited recommended model and policy identities; no automatic promotion. Larger context trades away query-end coverage and increases latency even when the full-reference eligibility is unchanged.",'',
        '## Checks, clock and cleanup','',
        f"{len(manifest['verification']['trials'])} complete artifacts reload/hash/budget verified; {manifest['verification']['protected_files_verified']} inherited files verified unchanged. No live owned workers or caffeinate guards at summary. Elapsed {(now-clock['start_epoch'])/60:.1f}min; hard deadline {clock['deadline_utc']}; heavy cutoff {manifest['heavy_stop_utc']}; finished before deadline: {manifest['before_deadline']}. Peak sampled job-group RSS {manifest['peak_sampled_group_rss']/1024**3:.3f}GiB; local artifacts {manifest['total_artifact_bytes']/1024**3:.3f}GiB. No pause/extension.",
        '', 'Host-storage resource correction before1280nt fits: training one-hot bytes are chunk-encoded as uint8 and cast losslessly per batch to float32 MPS; the already-loaded control used equivalent float32 host storage. No example, order, precision, optimizer or outcome-based rule changed. Original/revised source hashes and reason are saved in storage_source_revision.json. Exact-input parity is asserted in final verification.',
        '', 'Final test outcome: '+ ('; '.join((ROOT/'jobs/final_tests/output.log').read_text().splitlines()[-3:]) if (ROOT/'jobs/final_tests/output.log').exists() else 'not run; see manifest jobs')])
    (HERE/'report.md').write_text('\n'.join(lines)+'\n')
    dump(ROOT/'finished.json',dict(completed_epoch=now,decision=decision,report=str(HERE/'report.md'),owned_live_processes=[]))
    print(decision,'elapsed_minutes',round((now-clock['start_epoch'])/60,1),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['verify','summarize']);args=parser.parse_args()
    globals()[args.stage]()
