"""Bounded verification and reporting; never change fitted artifacts or policies."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
spec=importlib.util.spec_from_file_location('v009_final_run',HERE/'run.py')
v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)
c,np,torch,ROOT,BASE=v.c,v.np,v.torch,v.ROOT,v.BASE


def freeze_checks():
    c.dump(HERE/'final_checks_sources.json',dict(created_epoch=time.time(),
        scope='Supplemental outcome-independent metric regression, real-model boundary/ambiguity and reload/immutability checks; no routing/policy/gate changes',
        hashes={str(p):c.file_sha256(p) for p in [HERE/'finalize.py',HERE/'test_metrics_v009.py']}))


def verify():
    m=v.check_frozen()
    supplementary=json.loads((HERE/'final_checks_sources.json').read_text())
    for p,h in supplementary['hashes'].items():assert c.file_sha256(p)==h
    reloads=[]
    for seed,entries in m['paths'].items():
        for name,entry in entries.items():
            artifact=Path(entry['artifact'])
            trial=artifact.parent
            result=json.loads((trial/'result.json').read_text())
            assert result['status']=='complete' and result['epochs_completed']==12
            config=json.loads((trial/'config.json').read_text())
            assert config['seed']==int(seed) and config['epochs']==12
            cpu=v.load(entry,'cpu');native=v.load(entry,'mps')
            length=1280 if name=='long' else 320
            x=torch.from_numpy(c.encode_sequences(['ACGT'*(length//4)],length))
            with torch.inference_mode():
                a=cpu(x);b=native(x.to('mps')).cpu()
            assert torch.allclose(a,b,atol=2e-4,rtol=2e-4)
            reloads.append(dict(seed=int(seed),branch=name,epochs_completed=12,
                                max_cpu_mps_logit_error=float((a-b).abs().max()),
                                train_rows=result.get('train_rows'),validation_rows=result.get('validation_rows'),
                                result_sha256=c.file_sha256(trial/'result.json'),config_sha256=c.file_sha256(trial/'config.json')))
            del cpu,native;torch.mps.empty_cache()
    entries=m['paths']['42'];models={'short':v.load(entries['incumbent']),'long':v.load(entries['long'])}
    policies={'short':v.policy(entries['incumbent']),'long':v.policy(entries['long'])}
    rng=np.random.default_rng(9009);base=''.join(rng.choice(list('ACGT'),2000))
    texts={str(n):base[:n] for n in (319,320,321,1000,1279,1280,1281,2000)}
    texts['ambiguity_long_only']=base[:300]+'N'+base[301:]
    texts['reverse_ambiguity']=v.reverse_complement(texts['ambiguity_long_only'])
    fixtures=[]
    for name,text in texts.items():
        frame,calls,cov=v.request(models,policies,text)
        short,_=c.scan(models['short'],{'length':320,'grid':1},text,device='mps')
        long,_=c.scan(models['long'],{'length':1280,'grid':1},text,device='mps')
        assert np.array_equal(frame[['strand','position']],short[['strand','position']])
        lookup={(r.strand,r.position):(r.score_donor,r.score_acceptor) for r in long.itertuples()}
        expected=short[['score_donor','score_acceptor']].to_numpy(dtype=float).copy()
        flags=np.array([(r.strand,r.position) in lookup for r in short.itertuples()],bool)
        for i,r in enumerate(short.itertuples()):
            if flags[i]:expected[i]=lookup[r.strand,r.position]
        assert np.array_equal(frame.branch.eq('long'),flags)
        actual=frame[['score_donor','score_acceptor']].to_numpy(dtype=float)
        assert np.allclose(actual,expected,atol=2e-4,rtol=2e-4)
        for profile in v.PROFILES:
            th=np.array([[policies['long' if f else 'short'][profile][l] for l in c.LABELS] for f in flags]).reshape(-1,2)
            assert np.array_equal(actual>=th,expected>=th)
        if name=='1000':
            only,only_calls,only_cov=v.request(models,policies,text,use_long=False)
            assert frame.equals(only) and calls==only_calls and cov==only_cov
        np.savez_compressed(ROOT/f'boundary_{name}.npz',position=frame.position.to_numpy(),strand=frame.strand.eq('-').to_numpy(),
                            long=flags,direct_scores=actual,independent_routed_scores=expected)
        fixtures.append(dict(name=name,query=text,query_sha256=c.digest(text).hex(),length=len(text),
            scored=len(frame),executed_windows=cov['executed_windows'],exact_calls=True,
            max_score_error=float(np.max(np.abs(actual-expected))) if len(frame) else 0))
    unchanged=0
    for p,h in m['protected_hashes'].items():
        assert c.file_sha256(p)==h,(p,'prior work changed');unchanged+=1
    import psutil
    owned_alive=[]
    jobs=[]
    for p in (ROOT/'jobs').glob('*/state.json'):
        job=json.loads(p.read_text());jobs.append(job)
        if job.get('pid') == __import__('os').getpid(): continue
        for k in ('pid','guard_pid'):
            if k in job and psutil.pid_exists(job[k]):owned_alive.append(job[k])
    assert not owned_alive,owned_alive
    c.dump(HERE/'final_checks.json',dict(passed=True,verified_epoch=time.time(),reloads=reloads,fixtures=fixtures,
        prior_files_verified_unchanged=unchanged,owned_prior_workers_or_guards_alive=owned_alive,
        note='Current supervised verification job/guard are cleaned by the supervisor on exit'))
    print('verified',len(reloads),'reloads,',len(fixtures),'real-model fixtures,',unchanged,'prior files unchanged',flush=True)


def summarize():
    m=v.check_frozen();seeds={seed:json.loads((ROOT/f'seed{seed}.json').read_text()) for seed in v.SEEDS}
    timing=json.loads((ROOT/'timing.json').read_text());parity=json.loads((ROOT/'parity.json').read_text())
    checks=json.loads((HERE/'final_checks.json').read_text());assert checks['passed']
    clock=json.loads((HERE/'clock.json').read_text())
    jobs={p.parent.name:json.loads(p.read_text()) for p in (ROOT/'jobs').glob('*/state.json')}
    assert all(j['complete'] for name,j in jobs.items() if name not in ('focused-tests','focused-tests-fixed','verify'))
    import psutil
    alive=[j[k] for j in jobs.values() for k in ('pid','guard_pid') if k in j and psutil.pid_exists(j[k])]
    assert not alive,alive
    def row(seed,role,n,name,label,branch='routed'):
        return next(r for r in seeds[seed]['metrics'] if r['role']==role and r['length']==n and r['region'] is None and r['scanner']==name and r['label']==label and r['branch']==branch and r['profile']=='balanced' and r['stratum']=='all')
    variability=[]
    for role in ('select','assessment'):
        for control,candidate in (('incumbent','hybrid'),('matched','matched_hybrid'),('matched','hybrid')):
            for key in ('mean_f1_gain','mean_long_branch_ap_gain'):
                values=[next(g[key] for g in seeds[s]['gates'] if g['role']==role and g['length']==10000 and g['control']==control and g['candidate']==candidate) for s in v.SEEDS]
                variability.append(dict(role=role,control=control,candidate=candidate,metric=key,paired_deltas=values,
                                        mean=float(np.mean(values)),sample_sd=float(np.std(values,ddof=1))))
    latency=timing['scanners']['hybrid']['lengths']['10000']['median_seconds']
    eligible=all(s['quality_eligible'] for s in seeds.values()) and latency<=5 and all(x['mean']>0 for x in variability)
    assert not eligible, 'This finalizer documents the observed rejection, never silently promotes'
    elapsed=time.time()-(clock['deadline_epoch']-10800)
    completed=dict(decision='retain',stage='standard_hybrid_v009',quality_eligible=False,latency_gate_pass=latency<=5,
                   seeds={str(k):dict(quality_eligible=d['quality_eligible'],gates=d['gates'],routing=d['routing']) for k,d in seeds.items()},
                   paired_variability=variability,timing=timing,parity_fixtures=len(parity['fixtures']),
                   parity_max_score_error=max(f['max_score_error'] for f in parity['fixtures']),
                   elapsed_seconds=elapsed,deadline_utc=clock['deadline_utc'],finished_before_deadline=time.time()<clock['deadline_epoch'],
                   peak_sampled_job_group_rss=max(j['peak_group_rss'] for j in jobs.values()),jobs=jobs,
                   prior_files_verified_unchanged=checks['prior_files_verified_unchanged'],owned_alive=alive,
                   locked_test_accessed=False,training_performed=False,defaults_changed=False,next_stage_started=False)
    c.dump(HERE/'results.json',completed)
    parent=BASE/'experiments/standard_context_v008/recipe.json'
    incumbent=m['paths']['42']['incumbent']
    recipe=dict(stage='standard_hybrid_v009',decision='retain',status='completed rejection; supported fallback verified',
        parent_stage='standard_context_v008',parent_recipe_path=str(parent.relative_to(v.BASE)),parent_recipe_sha256=c.file_sha256(parent),
        incumbent=dict(artifact=incumbent['artifact'],model_sha256=incumbent['model_sha256'],
                       policy_path=str(Path(incumbent['evaluation'])/'policy.json'),policy_sha256=incumbent['policy_sha256'],
                       representative_seed=42,route='Exact transcript-oriented ACGT320 only; otherwise unscored end/ambiguity; both strands',
                       thresholds=incumbent['thresholds']),
        per_seed_artifacts=m['paths'],
        research_only_lead=dict(short='v006 mined32/window',long='v007 context1280/12epoch',
            route='At each transcript-oriented anchor use exact real ACGT1280 if eligible, else exact real ACGT320, else unscored end/ambiguity. Own per-branch frozen thresholds. No motif/confidence switch.',
            promoted=False,reason='Frozen matched-control per-class/short-crop safeguards fail despite positive F1 and native latency',
            measured_warm10kb_median_seconds=latency,verified_fixtures=str(ROOT),
            remaining_question='Can a prospectively justified context policy preserve matched-control acceptor recall across seeds and short-crop safeguards without assessment retuning? Existing long-context ranking/precision evidence remains valid development evidence.'),
        data_roles=dict(train='Inherited I-IV fits only; no training this stage',checkpoint_validation='Inherited sampled X',
                        calibration='Inherited tune X policies, frozen unchanged',selection='Exposed select X fixed crops',
                        assessment='Exposed assessment X fixed crops; not independent biological test',locked_test='Not accessed; v014 only'),
        settings=dict(profiles=list(v.PROFILES),crop_offsets=m['crop_offsets'],panels=m['panels'],batch_size=128,
                      backend='native Apple M3 MPS',precision='float32',cpu_threads=1,no_padding=True,no_confidence_cutoff=True),
        reproduction_command='See experiments/standard_hybrid_v009/README.md; use a fresh authorized clock/root, never overwrite this completed run',
        manifest_path='experiments/standard_hybrid_v009/manifest.json',manifest_sha256=c.file_sha256(HERE/'manifest.json'),
        results_path='experiments/standard_hybrid_v009/results.json',results_sha256=c.file_sha256(HERE/'results.json'),
        limitations=['All X and prior seed42 hybrid replay exposed','Seeds are not biological independence','v006/v007 cross-cohort scanner comparison, not architecture isolation',
                     'Incomplete provider/release provenance; no homology independence','Annotation-unmatched not verified biological errors',
                     'No WebGPU/ONNX/browser or locked-test evidence','Native timing measured representative seed42 only; rejection decided by quality'],
        next_stage='v010',next_stage_started=False,default_changed=False,automatic_promotion=False)
    c.dump(HERE/'recipe.json',recipe)
    lines=['# v009 — Standard hybrid scanning','',
        '**Decision: retain the exact v006 mined32 320nt scanner. Hybrid is research-only; no promotion/default change. v010 was not started.**','',
        'The complete frozen replay study reused all three 12-epoch seed pairs without training or locked-test access. The v008 continuation was stopped/incomplete, so it does not supersede the retained handoff. Shared v014-only test access overrides stale earlier recipe language. Prior seed42 hybrid X-panel replay and all current X outcomes are exposed development, not independent test.','',
        '## Frozen route and integrity','',
        'Transcript-oriented anchor j uses real exact ACGT [j−640:j+640] when eligible, otherwise [j−160:j+160], otherwise an explicit end/ambiguity exclusion. No padding, averaging, motif filtering or confidence cutoff. Only assigned windows execute, once per anchor. Every call keeps original 1-based strand-aware position, branch and own tune-frozen per-class/profile threshold (balanced/recall70/80/90/95).','',
        'Each 200kb X panel is tiled at offsets 0,L,2L,… for L=1/2/10kb; all contenders/seeds share offsets. Full-reference diagnostics are separate. Every saved position, strand, truth, motif and real320/1280 context was checked against hash-bound reference/annotation/panel masks, across all roles and nine artifact-policy pairs. Model, weights, policies, scores, parent recipes and code are frozen in manifest.json. No inherited data/policy/model changed.','',
        f'Direct cropped MPS inference agrees exactly with replay on all scores/calls for {len(parity["fixtures"])} 10kb fixtures (both short controls × select/assessment × three regions; maximum probability error {completed["parity_max_score_error"]}). Boundary/ambiguity fixtures independently compare direct routed inference with existing standalone scanners, including319/320/321 and1279/1280/1281nt, reverse strands, long-only ambiguity, exact boundaries, no duplicates and exact1kb short-only behavior. {len(checks["reloads"])} artifacts CPU/MPS reloaded; {len(checks["fixtures"])} real-model boundary fixtures retained alongside synthetic unit tests. Unscored never means negative.','',
        '## Balanced primary10kb results','',
        'Hybrid = v006 short + v007 long. Matched hybrid = v007 short + v007 long. v006/v007 are different training cohorts: comparisons involving v006 are scanner comparisons, not isolated architectural effects. AP is reported only within branches on identical positions; incompatible scores are never pooled for AP.','',
        '| Seed | Role | Scanner | Donor P/R/F1 | Acceptor P/R/F1 | Unmatched/kb D/A |',
        '|---:|---|---|---|---|---|']
    for seed in v.SEEDS:
        for role in ('select','assessment'):
            for name in ('incumbent','matched','hybrid','matched_hybrid'):
                d,a=[row(seed,role,10000,name,l) for l in c.LABELS]
                lines.append(f'| {seed} | {role} | {name} | {d["precision"]:.4f}/{d["recall"]:.4f}/{d["f1"]:.4f} | {a["precision"]:.4f}/{a["recall"]:.4f}/{a["f1"]:.4f} | {d["unmatched_per_genomic_kb"]:.4f}/{a["unmatched_per_genomic_kb"]:.4f} |')
    lines += ['', '### Frozen gates and paired variability','',
        'Primary10kb requires mean F1 gain≥.01 on both selection/assessment per pair. Safeguards: no class F1/eligible recall loss>.02, branch class AP loss>.02, regional class F1 loss>.03, class/pooled unmatched increase>10%, or lost short coverage; safeguards also apply to1/2kb. Across-seed mean F1/long-branch AP deltas must be positive. Absolute native warm10kb median≤5s. No rule/threshold was changed after outcomes.','',
        '| Seed | Role | Comparison | Mean10kb F1 delta | Long-branch mean AP delta |10kb gate |',
        '|---:|---|---|---:|---:|---|']
    for seed,d in seeds.items():
        for g in d['gates']:
            if g['length']==10000:
                lines.append(f'| {seed} | {g["role"]} | {g["candidate"]} vs {g["control"]} | {g["mean_f1_gain"]:+.5f} | {g["mean_long_branch_ap_gain"]:+.5f} | {"PASS" if g["pass_gate"] else "; ".join(g["failures"])} |')
    lines += ['', 'All10kb hybrid-v006 incumbent comparisons pass, and all three assessment matched-hybrid comparisons pass. However the matched control is also mandatory. Seed101 selection acceptor recall falls473/568=.83275 →451/568=.79401 for matched hybrid (−.03873); actual hybrid recovers449/568=.79049 (−.04225 vs matched control). Improved precision/F1/AP cannot override this2-point safeguard.','',
        'Additional actual-hybrid vs matched-control failures: seed73 1kb select donor/acceptor/pooled unmatched,1kb assessment donor/pooled unmatched and region0 donor F1;2kb donor unmatched on both roles;10kb select short-fallback acceptor AP. Seed101 1kb class recall/acceptor F1/regional safeguards and2kb acceptor recall. At1kb the actual hybrid is EXACTLY its v006 short branch; these cross-cohort differences are not effects of long routing. Matched hybrid is likewise exactly v007 short at1kb. This distinction does not erase the required matched10kb seed101 failure.','',
        'Seed42 passed all gates, so both preallocated repeats were evaluated using saved scores. No extra candidate, fit, cutoff or retuning was attempted. Rejection stops development here.','',
        '| Role | Comparison | Mean paired F1 delta ± sample SD | Mean paired long-branch AP delta ± sample SD |',
        '|---|---|---:|---:|']
    for role in ('select','assessment'):
        for control,candidate in (('incumbent','hybrid'),('matched','matched_hybrid')):
            f=next(x for x in variability if x['role']==role and x['control']==control and x['candidate']==candidate and x['metric']=='mean_f1_gain')
            a=next(x for x in variability if x['role']==role and x['control']==control and x['candidate']==candidate and x['metric']=='mean_long_branch_ap_gain')
            lines.append(f'| {role} | {candidate} vs {control} | {f["mean"]:+.5f} ± {f["sample_sd"]:.5f} | {a["mean"]:+.5f} ± {a["sample_sd"]:.5f} |')
    lines += ['', '## Coverage, annotations, motifs and lengths','',
        '| Crop | Eligible strand-positions per600kb role | Long / short assigned | Short coverage | Long-only coverage |',
        '|---:|---:|---:|---:|---:|']
    for n in v.LENGTHS:
        routing=[r for r in seeds[42]['routing'] if r['role']=='assessment' and r['length']==n]
        eligible=sum(r['short_eligible'] for r in routing);long=sum(r['long'] for r in routing)
        lines.append(f'| {n} | {eligible:,} | {long:,} / {eligible-long:,} | {eligible/1200000:.2%} | {long/1200000:.2%} |')
    lines += ['', 'Long-only counts describe native coverage, not a matched baseline. No hybrid loses any short-eligible position. Query ends are excluded, not negatives; real development crops contain no ambiguous context, while explicit ambiguity fixtures verify fallback behavior.','',
        '| Seed | Assessment crop | Scanner | Eligible annotations D/A | All annotations D/A | Recall-all D/A |',
        '|---:|---:|---|---|---|---|']
    for seed in v.SEEDS:
        for n in v.LENGTHS:
            for name in ('incumbent','hybrid','long_only'):
                d,a=[row(seed,'assessment',n,name,l) for l in c.LABELS]
                rd='unavailable' if d['recall_all_annotated'] is None else f'{d["recall_all_annotated"]:.4f}'
                ra='unavailable' if a['recall_all_annotated'] is None else f'{a["recall_all_annotated"]:.4f}'
                lines.append(f'| {seed} | {n} | {name} | {d["reference_sites"]}/{a["reference_sites"]} | {d["all_annotated_sites"]}/{a["all_annotated_sites"]} | {rd}/{ra} |')
    lines += ['', 'Per-class/profile branch AP, P/R/F1, achieved recall, annotation counts/exclusions, canonical/noncanonical strata, branch-specific thresholds, regions and unmatched/genomic kb: seed*_metrics.csv and results/standard_hybrid_v009/seed*.json. Unsupported strata are null, not zero. Length counts/recall by intron<100/100–999/≥1000 and adjacent exon<100/100–299/≥300: seed*_lengths.csv; shortest compatible supported-transcript length, one vote/site. Negative-site length is undefined, so no misleading length-stratified precision is assigned. Full-reference diagnostics in seed*.json retain donor/acceptor AP and all frozen profile metrics, separate from cropped decisions. Annotation-unmatched calls are annotation discrepancies, not verified biological errors.','',
        '## Actual complete-request costs','',
        'Apple M3,16GiB unified memory, float32 native MPS, batch128, one CPU thread. Complete validation/routing, encoding only assigned windows, both strands, scoring, motifs, coverage/exclusion records and all five profile call lists. One warmup plus three synchronized repetitions; median statistic. Combined request measured directly, NOT a sum of standalone timings. Representative seed42 only.','',
        '| Scanner | Crop | Warm median s | Raw repetitions s | First warmup s | Executed short/long windows |',
        '|---|---:|---:|---|---:|---|']
    for scanner,s in timing['scanners'].items():
        for n,t in s['lengths'].items():
            e=t['coverage']['executed_windows']
            samples=', '.join(f'{x:.4f}' for x in t['seconds'])
            lines.append(f'| {scanner} | {n} | {t["median_seconds"]:.4f} | {samples} | {t["warmup_seconds"]:.4f} | {e["short"]}/{e["long"]} |')
    hybrid=timing['scanners']['hybrid']
    lines += ['', f'Hybrid cold artifact loads: short {hybrid["loads"]["short"]["seconds"]:.4f}s, long {hybrid["loads"]["long"]["seconds"]:.4f}s; filesystem cache not flushed. Imports/process startup excluded. Loading does not claim a cold10kb inference time; per-length first warmups are shown. Allocator after both loads: {hybrid["loads"]["long"]["mps_current_allocated_bytes"]:,} current / {hybrid["loads"]["long"]["mps_driver_allocated_bytes"]:,} driver bytes. Per-request allocator readings, raw timings and load costs in timing.json. Peak sampled owned-job group RSS {completed["peak_sampled_job_group_rss"]/1024**3:.3f}GiB, not isolated accelerator peak memory. Thermal/power conditions uncontrolled; native MPS is not WebGPU.','',
        '## Exact v010 handoff and remaining context question','',
        f'Retain model `{incumbent["artifact"]}` / SHA256 `{incumbent["model_sha256"]}` and policy `{Path(incumbent["evaluation"])/"policy.json"}` / SHA256 `{incumbent["policy_sha256"]}`. Representative seed42 fixed prospectively. Exact per-seed artifacts/policies/thresholds, route, source hashes and costs are in recipe.json/manifest.json; no weights copied. No default changed or automatic promotion. v010 is only a handoff target, not executed.','',
        'The failed routed gate must not erase v007 long-context evidence: across its three12-epoch assessment pairs, standalone matched mean AP gain+.04267 and mean F1 gain+.05645; its seed101 selection acceptor recall safeguard also failed. Current long-branch AP and routed F1 gains remain positive across seeds and10kb meets native latency with short coverage preserved. Remaining question: can a prospectively justified context policy preserve matched-control acceptor recall and shorter-crop safeguards across seeds without assessment-driven threshold/cutoff tuning? No such rescue was attempted.','',
        '## Limits, failures, clock and cleanup','',
        'All X roles and prior seed42 replay are exposed; repeated seeds are not biological independence. Reference provider/release provenance and annotation completeness remain incomplete; exact-context checks are not homology separation. No locked-test access, training, new dependencies, browser/ONNX/export work, architecture sweep, deployment, commit/push or v010 execution. No isolated architecture claim across v006/v007 cohorts.','',
        'Two pre-freeze test attempts failed: a shared-module import-name collision (fixed with explicit path loading) and a PyTorch CPU segmentation fault with default multithreading (fixed by enforcing the already-planned one CPU thread). Original job logs/statuses retained. The first supplemental verification hit an empty319nt dataframe object-dtype limitation in its comparison helper; explicit float arrays fixed the helper, and the failed attempt/initial supplemental freeze were preserved. The first report generation also exposed a missing local BASE alias; corrected only in this reporting helper, with its failure and prior source freeze preserved. No scanner, policy, score, gate or quality result changed. No fit or quality evaluation was interrupted. All subsequent jobs completed within individual and absolute bounds. Supplemental outcome-independent metric/real-boundary verification sources are separately hash-frozen; inference, thresholds, gate rules and original freeze unchanged.','',
        f'Invocation start {clock["invocation_start_utc"]}; absolute deadline {clock["deadline_utc"]}; heavy cutoff epoch {clock["heavy_stop_epoch"]} (25min reserve). Actual elapsed {elapsed/60:.1f}min; finished before deadline {completed["finished_before_deadline"]}. {checks["prior_files_verified_unchanged"]} prior scientific/source files verified unchanged. Owned worker/guard processes remaining:0. No clock extension/reset. Tests and cleanup summaries: final_checks.json, results.json and results/standard_hybrid_v009/jobs/.','',
        'Reproduction and output index: README.md. Large ignored local weights/data and original reference files are required; clone alone is insufficient.']
    (HERE/'report.md').write_text('\n'.join(lines)+'\n')
    print('retained v006; report and recipe written; elapsed minutes',round(elapsed/60,2),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    action=sys.argv[1]
    {'freeze-checks':freeze_checks,'verify':verify,'summarize':summarize}[action]()
