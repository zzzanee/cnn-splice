"""Supplementary acceptance review, independent checks and exact v010 handoff."""
import importlib.util
import json
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('v009b_review_study',HERE/'study.py')
s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)
spec=importlib.util.spec_from_file_location('v009b_review_diagnostics',HERE/'diagnostics.py')
d=importlib.util.module_from_spec(spec);spec.loader.exec_module(d)
c,np,pd,v,ROOT=s.c,s.np,s.pd,s.v,s.ROOT


def analyze():
    m=s.check();policies,selection=s.frozen_policies()
    summary=json.loads((HERE/'diagnostics_summary.json').read_text())
    evaluations={seed:json.loads((ROOT/f'evaluation_s{seed}.json').read_text()) for seed in v.SEEDS}
    gates=[g for data in evaluations.values() for g in data['gates']]
    primary=[r for data in evaluations.values() for r in data['rows'] if r['role']!='tune' and r['length']==10000 and r['region'] is None and r['stratum']=='all' and r['branch']=='routed']
    pd.DataFrame(primary).to_csv(HERE/'primary_comparisons.csv',index=False)
    pd.DataFrame(gates).to_csv(HERE/'all_gates.csv',index=False)
    # Threshold variability is on logit scale too: raw thresholds cluster near one.
    thresholds=pd.read_csv(HERE/'thresholds.csv');threshold_stats=[]
    for fit,procedure in (('pooled_tune','baseline'),('single_tune_region','single_region_diagnostic'),('leave_one_region_out','baseline')):
        a=thresholds[(thresholds.fit==fit)&(thresholds.procedure==procedure)&(thresholds.profile=='balanced')]
        for (model,label),z in a.groupby(['model','label']):
            logit=np.log(z.threshold/(1-z.threshold))
            threshold_stats.append(dict(fit=fit,model=model,label=label,count=len(z),minimum=float(z.threshold.min()),maximum=float(z.threshold.max()),
                                        sd=float(z.threshold.std()),logit_sd=float(logit.std())))
    sensitivity=pd.read_csv(ROOT/'diagnostics_operating_sensitivity.csv');sensitivity_stats=[]
    sensitivity=sensitivity[(sensitivity.length==10000)&(sensitivity.profile=='balanced')&(sensitivity.cohort.isin(['native_short','native_long']))]
    keys=['seed','role','region','model','cohort','label']
    baseline=sensitivity[sensitivity.logit_shift==0].set_index(keys)
    for (role,model,label,shift),z in sensitivity[sensitivity.logit_shift!=0].groupby(['role','model','label','logit_shift']):
        changes=[float(r.recall-baseline.loc[tuple(r[k] for k in keys),'recall']) for _,r in z.iterrows()]
        sensitivity_stats.append(dict(role=role,model=model,label=label,logit_shift=float(shift),regions_times_seeds=len(changes),
                                      mean_recall_delta=float(np.mean(changes)),min_recall_delta=min(changes),max_recall_delta=max(changes)))
    error=pd.read_csv(HERE/'error_summary.csv');error_stats=[]
    for (role,model,cohort,label),z in error[error.length==10000].groupby(['role','model','cohort','label']):
        weights=z.eligible_positions
        error_stats.append(dict(role=role,model=model,cohort=cohort,label=label,eligible_positions=int(weights.sum()),annotated=int(z.annotated.sum()),
                                region_weighted_ece20=float(np.average(z.ece20,weights=weights)),
                                region_weighted_brier=float(np.average(z.brier,weights=weights)),
                                annotation_prevalence=float(z.annotated.sum()/weights.sum())))
    pooled=[];full_reference=[]
    for seed in v.SEEDS:
        entries=m['paths'][str(seed)]
        for role in ('select','assessment'):
            aa=[v.arrays(entries['matched'],role,j) for j in range(3)];bb=[v.arrays(entries['long'],role,j) for j in range(3)]
            for label_index,label in enumerate(c.LABELS):
                long_truth=[];short_scores=[];long_scores=[]
                for j,(start,_) in enumerate(c.PANELS[role]):
                    _,mask=s.masks(aa[j],start,10000)
                    long_truth.append(aa[j]['truth'][mask,label_index]);short_scores.append(aa[j]['scores'][mask,label_index]);long_scores.append(bb[j]['scores'][mask,label_index])
                y=np.concatenate(long_truth);scores={'matched':np.concatenate(short_scores),'long':np.concatenate(long_scores)}
                for model,values in scores.items():
                    points,q=d.pr_points(y,values,600000)
                    pooled.extend(dict(seed=seed,role=role,label=label,model=model,cohort='identical_long_eligible',region=None,ap=float(c.average_precision_score(y,values)),**p) for p in points)
                    if seed==101:
                        np.savez_compressed(ROOT/f'pr_curves/pooled_s101_{role}_{model}_{label}.npz',**q)
                if seed==101:
                    for model,parts in (('matched',aa),('long',bb)):
                        yfull=np.concatenate([a['truth'][:,label_index] for a in parts]);scoresfull=np.concatenate([a['scores'][:,label_index] for a in parts])
                        full_reference.append(dict(seed=seed,role=role,model=model,label=label,ap=float(c.average_precision_score(yfull,scoresfull)),
                            **s.operating(yfull,scoresfull,v.policy(entries[model])['balanced'][label])))
    pd.DataFrame(pooled).to_csv(HERE/'pooled_matched_pr.csv',index=False)
    pd.DataFrame(threshold_stats).to_csv(HERE/'threshold_stability.csv',index=False)
    pd.DataFrame(sensitivity_stats).to_csv(HERE/'sensitivity_summary.csv',index=False)
    pd.DataFrame(error_stats).to_csv(HERE/'reliability_summary.csv',index=False)
    selected=selection['chosen_procedure'];chosen=[g for g in gates if g['procedure']==selected and g['mandatory']]
    stats=[r for r in summary['paired_variability'] if r['procedure']==selected and r['category'] in ('A','B')]
    original_timing=json.loads((s.PARENT/'timing.json').read_text())
    latency=original_timing['scanners']['hybrid']['lengths']['10000']['median_seconds']
    # No runtime shortcut for a revised selected policy: only unchanged baseline is reused.
    assert selected=='baseline','A revised selected policy requires a new complete-request timing job'
    for seed,entries in m['paths'].items():
        for model,entry in entries.items():assert policies[seed][model][selected]==v.policy(entry)
    if all(g['pass_gate'] for g in chosen) and all(r['mean_f1']>0 and r['mean_long_ap']>0 for r in stats) and latency<=5:
        classification='ADVANCE'
    elif all(g['pass_gate'] for g in chosen if g['category']=='A') and all(r['mean_f1']>=.01 and r['mean_long_ap']>0 for r in stats):
        classification='ACCEPTED WITH REVISIONS'
    else:classification='RETAIN'
    result=dict(stage='standard_hybrid_v009b',classification=classification,selected_calibration=selected,original_v009_verdict='retain (unchanged)',
                original_observations=summary['original_A_gate_counts'],all_gates=gates,paired_variability=summary['paired_variability'],
                region_bootstrap=summary['region_bootstrap'],threshold_stability=threshold_stats,sensitivity=sensitivity_stats,reliability=error_stats,
                seed101_full_reference=full_reference,seed101_verified_counts=summary['seed101_verified'],
                chosen_mandatory_failures=[g for g in chosen if not g['pass_gate']],
                latency=dict(reused_identity_verified=True,median_seconds=latency,path=str(s.PARENT/'timing.json'),sha256=c.file_sha256(s.PARENT/'timing.json'),
                             reason='Scanner, models, selected thresholds and call assembly are byte-/value-identical; no changed implementation'),
                policy_selection_sha256=c.file_sha256(HERE/'policy_selection.json'),
                caveats=['Outcome-informed exposed development, not confirmation','Only3 tuning/selection/assessment regions per role','Seed repeats are not biological independence',
                         'Raw softmax not calibrated biological probability','Annotation-unmatched not verified biological errors','Alternatives not deployment selected; no native timing claim for changed policies'])
    c.dump(HERE/'results.json',result)
    print(classification,'chosen',selected,'mandatory',sum(g['pass_gate'] for g in chosen),'/',len(chosen),flush=True)


def verify():
    m=s.check();policies,selection=s.frozen_policies()
    for file in ('diagnostics_sources.json','review_sources.json'):
        for p,h in json.loads((HERE/file).read_text())['hashes'].items():assert c.file_sha256(p)==h
    reproduced=0
    for seed,entries in m['paths'].items():
        for model,entry in entries.items():
            data=[v.arrays(entry,'tune',j) for j in range(3)]
            fits={label:s.fit_thresholds([(a['truth'][:,i],a['scores'][:,i]) for a in data]) for i,label in enumerate(c.LABELS)}
            for procedure in s.PROCEDURES:
                disk=json.loads((ROOT/f'policies/{procedure}/{model}_s{seed}.json').read_text())
                assert disk['fit_role']=='tune only' and disk['model_sha256']==entry['model_sha256']
                assert disk['thresholds']==policies[seed][model][procedure]
                for label in c.LABELS:assert disk['thresholds']['balanced'][label]==fits[label][procedure]
                for profile in v.PROFILES[1:]:assert disk['thresholds'][profile]==v.policy(entry)[profile]
                reproduced+=1
    covered=[]
    for seed in v.SEEDS:
        dataset=json.loads((ROOT/f'evaluation_s{seed}.json').read_text());assert dataset['baseline_exactly_reproduced']
        for role in v.ROLES:
            for n in v.LENGTHS:
                expected=3*(200000//n)*2*(n-319)
                for scanner in s.SCANNERS:
                    rows=[r for r in dataset['rows'] if r['procedure']=='baseline' and r['role']==role and r['length']==n and r['region'] is None and r['scanner']==scanner and r['label']=='donor' and r['stratum']=='all' and r['profile']=='balanced']
                    routed=next(r for r in rows if r['branch']=='routed');short=next(r for r in rows if r['branch']=='short');long=next(r for r in rows if r['branch']=='long')
                    assert routed['eligible_positions']==expected==short['eligible_positions']+long['eligible_positions']
                covered.append(dict(seed=seed,role=role,length=n,eligible_positions=expected))
    jobs={p.parent.name:json.loads(p.read_text()) for p in (ROOT/'jobs').glob('*/state.json')}
    freeze=selection['frozen_epoch']
    assert all(j['started_epoch']>freeze for name,j in jobs.items() if name.startswith('evaluate'))
    assert all(j['complete'] for name,j in jobs.items() if name not in ('verify','regression-tests'))
    if 'regression-tests' in jobs:
        failed_log=(ROOT/'jobs/regression-tests/output.log').read_text()
        assert jobs['regression-tests']['returncode']==1 and "cannot import name 'r' from 'study'" in failed_log and '1 failed, 262 passed' in failed_log
    # Reuse original real-model parity/reloads after verifying all source/data/policy hashes.
    parent_checks=json.loads((s.PARENT/'final_checks.json').read_text());assert parent_checks['passed']
    original_count=0
    for p,h in m['protected_hashes'].items():assert c.file_sha256(p)==h,(p,'original changed');original_count+=1
    import os,psutil
    alive=[]
    for job in jobs.values():
        if job.get('pid')==os.getpid():continue
        for key in ('pid','guard_pid'):
            if key in job and psutil.pid_exists(job[key]):alive.append(job[key])
    assert not alive
    c.dump(HERE/'verification.json',dict(passed=True,epoch=time.time(),original_files_verified_unchanged=original_count,
        reproduced_policy_files=reproduced,policy_choice_frozen_before_evaluation=True,all_recall_profiles_preserved=True,
        covered=covered,no_duplicate_or_missing_predictions=True,original_parity_reused_with_verified_identities=True,
        reused_real_model_boundary_fixtures=len(parent_checks['fixtures']),reused_cpu_mps_reloads=len(parent_checks['reloads']),
        owned_prior_processes_alive=alive,locked_test_accessed=False,training=False,defaults_changed=False,v010_started=False))
    print('verified',original_count,'original files unchanged;',reproduced,'policies reproduced',flush=True)


def finish():
    result=json.loads((HERE/'results.json').read_text());m=s.check();policies,selection=s.frozen_policies()
    verified=json.loads((HERE/'verification.json').read_text());assert verified['passed']
    jobs={p.parent.name:json.loads(p.read_text()) for p in (ROOT/'jobs').glob('*/state.json')}
    assert all(j['complete'] for name,j in jobs.items() if name!='regression-tests')
    import psutil
    alive=[j[k] for j in jobs.values() for k in ('pid','guard_pid') if k in j and psutil.pid_exists(j[k])];assert not alive
    clock=json.loads((HERE/'clock.json').read_text());elapsed=time.time()-(clock['deadline_epoch']-7200)
    assert time.time()<clock['deadline_epoch']
    legacy=(ROOT/'jobs/regression-isolated/output.log').read_text().splitlines()[-1]
    supplement=(ROOT/'jobs/supplementary-isolated/output.log').read_text().splitlines()[-1]
    last=legacy+'; supplementary: '+supplement
    result.update(elapsed_seconds=elapsed,deadline_utc=clock['deadline_utc'],finished_before_deadline=True,
                  peak_sampled_group_rss=max(j['peak_group_rss'] for j in jobs.values()),owned_processes_alive=alive,
                  final_tests=last,jobs=jobs,original_files_verified_unchanged=verified['original_files_verified_unchanged'])
    c.dump(HERE/'results.json',result)
    parent_recipe=json.loads((s.PARENT/'recipe.json').read_text());incumbent=parent_recipe['incumbent']
    challenger=dict(name='v006-short/v007-long exact-context hybrid',representative_seed=42,promoted=False,
        per_seed={seed:{name:dict(artifact=entry['artifact'],model_sha256=entry['model_sha256'],policy_path=str(Path(entry['evaluation'])/'policy.json'),
                                  policy_sha256=entry['policy_sha256'],thresholds=v.policy(entry)) for name,entry in entries.items()} for seed,entries in m['paths'].items()},
        route='Exact transcript-oriented ACGT1280 if eligible, otherwise ACGT320, otherwise end/ambiguity; no padding/filter/confidence cutoff',
        calibration='Original per-branch/per-class pooled tune max-F1; unchanged recall70/80/90/95 profiles',
        strongest_exploratory_policy='region_plateau005 passed all36 supplementary A/B predictive gates but failed16 tune-LORO unmatched safeguards; NOT selected or promoted')
    amendments=[
        'Use v009b continuation/recipe.json together with immutable v009 recipe; keep v006 supported and the exact baseline hybrid as primary research benchmark.',
        'Make A actual hybrid vs v006 and B matched hybrid vs matched short mandatory; keep C cross-cohort short differences diagnostic, not an unrelated routing veto.',
        'Freeze one tune-only procedure equivalently for candidate/control/branches before selection; retain original max-F1 unless prospective calibration evidence justifies replacement. Do not adopt plateau005 from these known outcomes.',
        'Report seed101 acceptor recall/precision and region0 contributions explicitly; ranking/operating-point evidence is not independent validation.',
        'Keep the planned fixed-input1280 RF259 vs RF1027 contrast, incumbent fallback, common crops and all numerical safeguards; add a frozen single-scale hybrid benchmark and calibration-transfer diagnostics.']
    recipe=dict(stage='standard_hybrid_v009b',classification=result['classification'],decision='retain',
        parent_stage='standard_hybrid_v009',parent_recipe_path=str((s.PARENT/'recipe.json').relative_to(s.BASE)),
        parent_recipe_sha256=c.file_sha256(s.PARENT/'recipe.json'),original_v009_verdict_unchanged=True,
        supported_incumbent=incumbent,strongest_research_challenger=challenger,
        recommended_calibration=dict(procedure='baseline',description='Original pooled tune per-class/branch max-F1; no revised calibration selected',
                                     selection_path=str(HERE/'policy_selection.json'),selection_sha256=c.file_sha256(HERE/'policy_selection.json'),
                                     candidate_policy_files_sha256=selection['policy_files_sha256']),
        recommended_comparisons=dict(A='mandatory actual hybrid vs v006',B='mandatory v007 matched hybrid vs v007 short',C='informative cross-cohort diagnostic only'),
        original_v010_plan_needs_amendment=True,proposed_amendments_for_user_review=amendments,plan_sheets_modified=False,
        additional_calibration_research_warranted='Yes, with additional prospectively separated development regions or external development cohorts; no further rescue search on these same exposed panels.',
        architectural_priority='Fixed1280 input original RF259 vs extended RF1027, same rows/order/budget/head; distinguish longer input/global-mean support from wider anchor field and depth/parameter confounding.',
        v010_should_proceed='May proceed as a separately authorized architecture research study after user review of amendments; not a promotion and not automatically started.',
        data_roles=dict(calibration='Only3 exposed tune X panels; LORO selects method',selection='Exposed select X reporting frozen procedures',assessment='Exposed assessment X reporting only, not procedure selection',locked_test='Not accessed'),
        artifact_manifest_path=str(HERE/'manifest.json'),artifact_manifest_sha256=c.file_sha256(HERE/'manifest.json'),
        results_path=str(HERE/'results.json'),results_sha256=c.file_sha256(HERE/'results.json'),
        reproduction='See continuation/README.md; requires fresh separately authorized root/clock and retained local artifacts',
        limitations=result['caveats'],next_stage='v010',next_stage_started=False,production_default_changed=False,public_deployment_authorized=False)
    c.dump(HERE/'recipe.json',recipe)
    write_report(result,selection,verified,incumbent,amendments)
    c.dump(HERE/'completion.json',dict(classification=result['classification'],elapsed_seconds=elapsed,deadline_utc=clock['deadline_utc'],
        finished_before_deadline=True,owned_processes_alive=alive,original_files_verified_unchanged=verified['original_files_verified_unchanged'],
        final_tests=last,output_sha256={name:c.file_sha256(HERE/name) for name in ('report.md','recipe.json','results.json','verification.json')},v010_started=False))
    print(result['classification'],'elapsed',round(elapsed/60,2),'minutes;',last,flush=True)


def write_report(result,selection,verified,incumbent,amendments):
    summary=json.loads((HERE/'diagnostics_summary.json').read_text());primary=pd.read_csv(HERE/'primary_comparisons.csv')
    def stat(proc,role,cat):return next(r for r in result['paired_variability'] if r['procedure']==proc and r['role']==role and r['category']==cat)
    lines=['# v009b — Hybrid calibration, stability and acceptance review','',
        f'## Final supplementary classification: {result["classification"]}','',
        '**v006 remains the supported incumbent; the unchanged hybrid is the primary research challenger. Original v009 rejection, artifacts, policies and numerical acceptance rules are unchanged. v010 was not executed.**','',
        'This separately authorized continuation is outcome-informed exploratory development. Original v007/v009 selection/assessment and recall90 observations were known before this plan. No independent confirmation, biological validation or deployment authorization is claimed. No training, architecture change, locked-test access or production change occurred.','',
        '## 1. Independent audit and legitimate comparisons','',
        'All original saved metrics, counts, AP and gate outcomes were independently reconstructed from the nine hash-verified model score sets, on identical strand-aware1/2/10kb crops. Baseline reproduction is exact across all three seeds, selection/assessment, regions, classes, branches, motifs and five profiles. Original reference/context/coordinate checks, real cropped-inference parity and9 CPU/MPS reloads were reused only after identities were verified.','',
        '| Question | Legitimate inference | Supplementary role | Baseline predictive gates |',
        '|---|---|---|---:|',
        '| A: actual hybrid vs actual v006 | Scanner-level deployment comparison; short/long cohorts differ | Mandatory |18/18 PASS |',
        '| B: v007 matched hybrid vs v007 short | Matched context/backbone comparison; input, depth and parameter count remain confounded | Mandatory |17/18 PASS |',
        '| C: actual hybrid vs v007 short | Cross-cohort scanner diagnosis, not isolated routing/architecture effect | Descriptive, not independent veto | All original failures preserved below |','',
        'At1kb both hybrids execute only their own short models: actual hybrid==v006; matched hybrid==v007 short, exact scores/calls/eligibility. Therefore the C1kb failures are pre-existing differences between trained short scanners, not harmful long routing. Excluding C as a veto does NOT remove B seed10110kb acceptor recall failure. Original v009 used C as mandatory and retained v006; that original frozen outcome is not rewritten.','',
        '| Original claim | Independently verified |',
        '|---|---|',
        f'| Mean assessment10kb F1 gain vs v006 | {stat("baseline","assessment","A")["mean_f1"]:+.8f} = +4.2602 percentage points |',
        f'| Annotation-unmatched reduction vs v006 | {stat("baseline","assessment","A")["unmatched_reduction"]:.8%}; pooled class/seed counts, not verified biological errors |',
        '| Positive seed gains | +.0388084, +.0487540, +.0402425 |',
        '| Short scanning coverage | Identical;1/2/10kb=68.10%/84.05%/96.81% of requested strand-positions |',
        f'| Complete warm native MPS10kb median | {result["latency"]["median_seconds"]:.6f}s, identity-verified original measurement reused |',
        '| Incumbent gates |9/9 selection +9/9 assessment across all seeds/crop lengths |','',
        '### Known unfavorable C comparisons (not discarded)','']
    for g in result['all_gates']:
        if g['procedure']=='baseline' and g['category']=='C' and not g['pass_gate']:
            lines.append(f'- Seed{g["seed"]} {g["role"]} {g["length"]}nt: '+', '.join(g['failures'])+'.')
    lines += ['', '## 2. Prospective calibration review, with tune-only choice','',
        'Exactly three new transparent procedures were frozen before new comparisons: equal-region macro-F1, lowest threshold within.005 macro-F1 of optimum (plateau005), and minimax regional F1. Thresholds remain per model/seed/class/branch. All use ONLY the same three full-reference tune panels. Recall70/80/90/95 thresholds remain unchanged. No seed-specific exception, probability rescaling or routing change.','',
        'All full-tune and leave-one-tune-region-out policies were saved/hashed before selection/assessment evaluation. Procedure choice used heldout tuning regions only. Eligibility required per-artifact/class recall/F1/unmatched safeguards and regional F1 safeguards; if within.002 mean heldout F1 of the best eligible procedure, prefer the simpler original procedure. Assessment never chose or revised a policy.','',
        '| Procedure | Mean heldout tune F1 | Stability eligibility | Chosen? |',
        '|---|---:|---|---|']
    for r in selection['procedure_scores']:
        reason='PASS' if r['eligible'] else f'FAIL ({len(r["failures"])} checks; '+('unmatched budgets' if r['procedure']=='region_plateau005' else 'unmatched/recall')+')'
        lines.append(f'| {r["procedure"]} | {r["mean_heldout_f1"]:.8f} | {reason} | {r["procedure"]==selection["chosen_procedure"]} |')
    lines += ['', '**Selected calibration remains the original pooled max-F1.** Macro-region F1 improved LORO mean only+.00001715, well inside the frozen.002 simplicity tolerance. Plateau005 increased annotation-unmatched counts by>10% in16 of18 artifact/class pooled LORO checks. Minimax also failed stability checks. Three tune regions do not justify replacing max-F1 with a robustly demonstrated alternative.','',
        '### Original versus revised frozen predictive outcomes','',
        'All candidates were frozen before replay; these results are reporting, not a second selection step. “A/B passed” counts18 checks/category over both roles,3 seeds and3 crop lengths. Alternative-policy timings were NOT measured or claimed; no alternative was selected for promotion.','',
        '| Calibration | A passed | B passed | Assessment A mean F1 gain ±seed SD | Assessment B mean F1 gain ±seed SD | A unmatched reduction |',
        '|---|---:|---:|---:|---:|---:|']
    for proc in s.PROCEDURES:
        aa=[g for g in result['all_gates'] if g['procedure']==proc and g['category']=='A'];bb=[g for g in result['all_gates'] if g['procedure']==proc and g['category']=='B']
        a,b=stat(proc,'assessment','A'),stat(proc,'assessment','B')
        lines.append(f'| {proc} | {sum(g["pass_gate"] for g in aa)}/18 | {sum(g["pass_gate"] for g in bb)}/18 | {a["mean_f1"]:+.5f} ±{a["sd_f1"]:.5f} | {b["mean_f1"]:+.5f} ±{b["sd_f1"]:.5f} | {a["unmatched_reduction"]:.2%} |')
    lines += ['', 'Plateau005 passes all36 A/B predictive checks on the exposed selection/assessment panels. This is interesting but does not override its predeclared tune-transfer failures or the frozen tune-only selection. Adopting it because this table passes would be precisely the outcome-based rescue this continuation prohibits. Original/recommended-calibration predictive results are unchanged.','',
        '### All primary individual seed comparisons','',
        '| Procedure | Seed | Role | A mean F1 delta | B mean F1 delta | A/B10kb status |',
        '|---|---:|---|---:|---:|---|']
    for proc in s.PROCEDURES:
        for seed in v.SEEDS:
            for role in ('select','assessment'):
                get=lambda cat:next(g for g in result['all_gates'] if g['procedure']==proc and g['seed']==seed and g['role']==role and g['length']==10000 and g['category']==cat)
                a,b=get('A'),get('B');status='PASS/PASS' if a['pass_gate'] and b['pass_gate'] else ' / '.join('PASS' if g['pass_gate'] else ', '.join(g['failures']) for g in (a,b))
                lines.append(f'| {proc} | {seed} | {role} | {a["mean_f1_gain"]:+.5f} | {b["mean_f1_gain"]:+.5f} | {status} |')
    lines += ['', 'Every per-class/profile P/R/F1, TP/unmatched, eligible/all-site recall and exclusion count is in primary_comparisons.csv and results/continuation/metrics_s*.csv. Branch AP uses identical positions only; no incompatible score pooling. All regional/shorter-length/motif results, including unfavorable alternatives and C, remain in all_gates.csv, gates_s*.json and large per-seed evaluations.','',
        '### Mandatory supplementary failed safeguards','']
    for proc in s.PROCEDURES:
        failures=[g for g in result['all_gates'] if g['procedure']==proc and g['mandatory'] and not g['pass_gate']]
        if not failures:lines.append(f'- {proc}: no A/B predictive gate failure (tune eligibility and timing remain separate).')
        for g in failures:lines.append(f'- {proc}, seed{g["seed"]} {g["role"]} {g["length"]}nt {g["category"]}: '+', '.join(g['failures'])+'.')
    lines += ['', '## 3. Seed101: ranking gains, unstable operating point and regional transfer','',
        'Verified exact selection acceptor counts on568 short-eligible annotations: matched balanced control473TP/157 unmatched; matched balanced hybrid451/94; matched recall90 hybrid474/122. Balanced hybrid precision improves.75079→.82752 and F1.78965→.81042, but recall.83275→.79401 (−3.873 points) violates the two-point safeguard. This B failure remains mandatory. Actual hybrid recall is449/568=.79049 versus matched control, a C diagnostic loss4.225 points.','',
        'The same-direction full-reference v007 finding is reproduced independently from unchanged original predictions:','',
        '| Role | Model | Class | Full-reference AP | TP / annotations | Recall | Unmatched |',
        '|---|---|---|---:|---|---:|---:|']
    for r in result['seed101_full_reference']:
        if r['label']=='acceptor':lines.append(f'| {r["role"]} | {r["model"]} | acceptor | {r["ap"]:.5f} | {r["tp"]}/{r["reference_sites"]} | {r["recall"]:.5f} | {r["unmatched"]} |')
    lines += ['', 'On the SAME10kb long-eligible selection anchors, acceptor AP improves.857999→.911425. Regional AP improves in all three regions (.886773→.923141, .859472→.923622, .831951→.885469). At the matched short long-branch budget of141 unmatched, the long PR curve can recover451/514=.87743 versus short428/514=.83268; the diagnostic threshold is.955978, not the deployed.976035. This is outcome-derived descriptive evidence, NOT a calibrated policy. Long ranking is better, not intrinsically worse on these panels.','',
        'On the complete matched route, the22 lost balanced acceptors split by region:−17,+1,−6. Region0 recall.89080→.79310 (−9.77 points) despite F1.81365→.81657; region1 recall improves.005; region2 drops.03093. Global F1 alone conceals this recall/precision tradeoff. The cause is consistent with different tune max-F1 operating points plus heterogeneous regional transfer; it is not explained away as only a C methodology issue. It is explained diagnostically, not solved as stable calibration or proven as a causal architectural mechanism.','',
        '### Same-profile comparison, not “hybrid recall90 vs control balanced” promotion','',
        '| Profile | Matched short TP/unmatched | Matched hybrid TP/unmatched | Short recall | Hybrid recall |',
        '|---|---|---|---:|---:|']
    for profile in v.PROFILES:
        def get(scanner):return primary[(primary.seed==101)&(primary.procedure=='baseline')&(primary.role=='select')&(primary.scanner==scanner)&(primary.label=='acceptor')&(primary.profile==profile)].iloc[0]
        a,b=get('matched'),get('matched_hybrid')
        lines.append(f'| {profile} | {a.tp}/{a.unmatched} | {b.tp}/{b.unmatched} | {a.recall:.5f} | {b.recall:.5f} |')
    lines += ['', 'Recall90 recovers one more acceptor than balanced control with35 fewer unmatched, but that is a CROSS-PROFILE diagnostic. At the SAME recall90 profile, short recall.87148 vs hybrid.83451 still differs by3.70 points, so simply adopting that name does not establish calibrated recall equivalence. Fixed nominal targets do not guarantee achieved recall after regional/crop transfer.','',
        '## 4. Calibration stability, sensitivity and uncertainty','',
        'Thresholds.csv records every seed/class/branch/profile pooled, single-region and leave-one-region-out fit. Tune_region_transfer.csv applies each single-region tune policy to every other tune region. All-profile class/branch/region/crop operating values and logit-threshold perturbations±.10/±.25 are retained in results/continuation/diagnostics_operating_sensitivity.csv. PR points at comparable achieved recall and unmatched budgets are in pr.csv, pooled_matched_pr.csv and matched_budget_diagnostics.csv; full primary10kb curves are compressed under pr_curves/. Diagnostic thresholds never enter selection.','',
        '| Branch model | Class | Pooled-tune thresholds across seeds | Seed logit SD | Single-region logit SD (9fits) |',
        '|---|---|---|---:|---:|']
    for model in ('incumbent','matched','long'):
        for label in c.LABELS:
            get=lambda fit:next(r for r in result['threshold_stability'] if r['fit']==fit and r['model']==model and r['label']==label)
            a,b=get('pooled_tune'),get('single_tune_region')
            lines.append(f'| {model} | {label} | {a["minimum"]:.6f}–{a["maximum"]:.6f} | {a["logit_sd"]:.4f} | {b["logit_sd"]:.4f} |')
    lines += ['', 'Acceptor recall is a recurring failing operating metric, but threshold variability is NOT uniformly greater for acceptors: long donor single-region logit SD.5142 exceeds acceptor.2484; matched donor.3915 exceeds acceptor.3133. A−.25 threshold-logit shift changes long selection recall by mean+.02922 donor/+.03414 acceptor, but assessment by+.02136/+.01587. Thus acceptor-specific fragility is regional/operating-point dependent, not a universal raw-threshold instability law.','',
        '### Region-aware uncertainty for baseline mean paired10kb F1','',
        '| Role | Comparison | Mean gain | Descriptive region-block2.5–97.5% interval |',
        '|---|---|---:|---|']
    for r in result['region_bootstrap']:
        if r['procedure']=='baseline' and r['category'] in ('A','B'):
            lines.append(f'| {r["role"]} | {r["category"]} | {r["mean_f1_delta"]:+.5f} | {r["descriptive_lower"]:+.5f} to {r["descriptive_upper"]:+.5f} |')
    lines += ['', 'These enumerate27 ordered resamples of the THREE200kb region blocks, shared across seeds. They do not treat millions of adjacent anchors or seed repeats as independent biological observations. With only three already-exposed blocks, the intervals are descriptive and cannot certify robust genome-wide calibration.','',
        '### Reliability and raw score interpretation','',
        'Reliability_seed101.svg and20-bin reliability/count tables provide annotation-relative diagrams; high-score tails≥.9/.99/.999 and positive/unmatched quantiles are in score_distributions.csv. Mean raw score is NOT calibrated biological splice probability. ECE is dominated by enormous negative-site counts; Brier/ECE can disagree with AP/F1 and cannot substitute for recall/unmatched safeguards. Annotation completeness remains uncertain. Compare only matching cohorts when interpreting calibration errors.','',
        '| Assessment10kb common-long cohort | Class | Positions across seeds | Annotated | Region-weighted ECE20 | Brier |',
        '|---|---|---:|---:|---:|---:|']
    for model,cohort in (('matched','long_matched'),('long','native_long')):
        for label in c.LABELS:
            r=next(r for r in result['reliability'] if r['role']=='assessment' and r['model']==model and r['cohort']==cohort and r['label']==label)
            lines.append(f'| {model} | {label} | {r["eligible_positions"]:,} | {r["annotated"]} | {r["region_weighted_ece20"]:.6f} | {r["region_weighted_brier"]:.6f} |')
    lines += ['', '## 5. Verification, cost, limits and v010 handoff','',
        f'{verified["original_files_verified_unchanged"]} original v009/inherited files verified unchanged;36 supplementary policy files independently refitted from tune and reloaded exactly. All original recall-profile thresholds remain unchanged. Policy-selection timestamp precedes every new selection/assessment evaluation. Exact strand-aware mask union tests, array-key checks, cohort duplicate assertions and expected routed/branch count checks establish no duplicate or missing eligible predictions. Original direct-inference fixtures remain hash-bound and valid.','',
        f'Complete-request native cost reused: warm10kb median{result["latency"]["median_seconds"]:.6f}s on Apple M3/16GiB, float32 MPS,batch128,one CPU thread; original warmup+3 synchronized repetitions,1/2/10kb and both cold model loads/memory remain in parent timing.json. Selected thresholds, scanner and call assembly are unchanged, so no expensive rerun was needed. Supplementary calibration/replay/diagnostic execution is not inference latency. Peak sampled supplementary job-group RSS{result["peak_sampled_group_rss"]/1024**3:.3f}GiB, not accelerator-isolated peak. No native runtime claim for alternative calibrated calls.','',
        f'**Supported incumbent:** `{incumbent["artifact"]}`, model SHA256 `{incumbent["model_sha256"]}`, policy `{incumbent["policy_path"]}`, SHA256 `{incumbent["policy_sha256"]}`.','',
        '**Primary research challenger:** unchanged exact-context actual hybrid, v006320 fallback + v0071280, original separate max-F1 policies; seed42 representative, all42/73/101 artifact/policy paths/hashes in recipe.json. Matched hybrid remains the B scientific control. Plateau005 is an unselected calibration diagnostic, not an approved replacement despite passing36 predictive checks.','',
        '**Recommended calibration:** retain original per-class/branch pooled tune max-F1 and existing recall profiles. Additional calibration research is warranted with additional prospectively separated DEVELOPMENT regions/cohorts, not another rescue loop on these same three exposed tune blocks. No untouched test should be used for calibration.','',
        '**Recommended comparison methodology:** A/B mandatory; C always reported as diagnostic, never an unrelated cross-cohort routing veto. All numerical safeguards remain. Architecture improvement, scanner improvement, calibration improvement and independent validation are different claims. This work supports scanner/matched predictive improvements and an operating-point explanation, NOT proven robust calibration improvement or independent validation.','',
        '**v010 needs user-reviewed amendments (no plan sheets edited):**','']
    lines += [f'{i+1}. {text}' for i,text in enumerate(amendments)]
    lines += ['', 'Priority architecture question stays the existing fixed-input1280 RF259 versus RF1027 contrast, with identical rows/order/budget/head and the short fallback; distinguish longer input/global mean from wider anchor field, depth and parameter confounding. v010 may proceed as a separately authorized research study after review of these amendments, using v006 supported and the hybrid benchmark. It is NOT started here, and no hybrid promotion is implied.','',
        'Limits: all roles and motivating outcomes are exposed; only three regions/role, incomplete reference-release provenance, exact-context rather than homology independence, incomplete annotations, three seeds not independent biology, native MPS not WebGPU/browser. No new training, dependencies, architecture, default changes, locked-test access, deployment, commits/pushes or other version execution. All original C and adverse candidate results are retained.','',
        f'Actual elapsed{result["elapsed_seconds"]/60:.2f}min of the separately authorized120min cap; deadline{result["deadline_utc"]}; heavy cutoff01:13:25Z preserved; final25min reserve never consumed. Finished before deadline. Owned workers/guards remaining:0. No deadline reset/extension. One combined regression run failed because legacy v008 diagnostics imports a generic `study` module and pytest put this continuation ahead of it on sys.path. Original source/tests were not changed: running the legacy258 and supplementary5 tests in separate processes passed. The failed combined log/state and pre-isolation reporting-source freeze are preserved. All scientific/calibration/evaluation jobs completed; no interrupted fits. Final tests: **{result["final_tests"]}**. Reproduction/output index: README.md.']
    (HERE/'report.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    s.torch.set_num_threads(1)
    {'analyze':analyze,'verify':verify,'finish':finish}[sys.argv[1]]()
