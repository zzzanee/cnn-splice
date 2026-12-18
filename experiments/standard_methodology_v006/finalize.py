"""Bounded reload verification, complete-request latency, evidence and handoff."""
import argparse
import gc
import platform
import psutil
import subprocess
from common import *
from run import artifact_for,read_metrics,checked_audit


def request(model,info,sequence,policy):
    scores,coverage=scan(model,info,sequence,'query',device='mps')
    calls=[]
    for profile,classes in policy.items():
        for label,t in classes.items():
            if t is None: continue
            for row in scores.loc[scores[f'score_{label}'].ge(t)].itertuples():
                calls.append(dict(chrom=row.chrom,strand=row.strand,position=int(row.position),label=label,
                                  profile=profile,score=float(getattr(row,f'score_{label}'))))
    return calls,coverage


def verify_and_time():
    audit=checked_audit()
    assert file_sha256(FASTA)==audit['reference']['fasta_sha256']
    assert file_sha256(GFF)==audit['reference']['annotation_sha256']
    selection=json.loads((ROOT/'selection.json').read_text())
    assert selection['assessment_opened']
    sequence=next(str(r.seq).upper() for r in SeqIO.parse(FASTA,'fasta') if r.id==CHROM)[2000000:2010000]
    rows=[]
    for name in selection['assessment_models']:
        artifact=artifact_for(name)
        began=time.perf_counter(); model,info=load_artifact(artifact,'mps'); synchronize('mps')
        load_seconds=time.perf_counter()-began
        policy=json.loads((ROOT/f'evaluations/{name}/policy.json').read_text())['thresholds']
        eager=make_model(info['name']).eval()
        eager.load_state_dict(torch.load(artifact/'weights.pt',map_location='cpu',weights_only=True))
        scripted,_=load_artifact(artifact,'cpu')
        x=torch.from_numpy(encode_sequences([sequence[i:i+320] for i in (0,111,900)],320))
        with torch.inference_mode():
            truth=eager(x); cpu=scripted(x); mps=model(x.to('mps')).cpu()
        assert torch.equal(truth,cpu)
        assert torch.allclose(truth,mps,atol=2e-4,rtol=2e-4)
        warm=time.perf_counter(); request(model,info,sequence,policy); synchronize('mps')
        warmup_seconds=time.perf_counter()-warm
        repetitions=[]
        for repeat in range(3):
            synchronize('mps'); began=time.perf_counter()
            calls,coverage=request(model,info,sequence,policy)
            synchronize('mps'); repetitions.append(time.perf_counter()-began)
        rows.append(dict(name=name,repetitions_seconds=repetitions,median_seconds=float(np.median(repetitions)),
            model_load_seconds=load_seconds,first_complete_warmup_seconds=warmup_seconds,
            cpu_weights_script_max_logit_error=float((truth-cpu).abs().max()),
            cpu_mps_max_logit_error=float((truth-mps).abs().max()),coverage=coverage,call_count=len(calls),
            query_sha256=digest(sequence).hex(),query=f'{CHROM}:2000001-2010000 cropped',
            backend='native Apple MPS',precision='float32',batch_size=128,cpu_threads=1,
            includes='validation, uppercasing, encoding, both strands, scoring, motifs, coverage and all five profile call lists',
            excludes='model loading, process/import startup, reference lookup, disk IO; no score cache',
            model_sha256=file_sha256(artifact/'model.ts')))
        dump(ROOT/'timing.json',dict(hardware='Apple M3 MacBook Air, 16GiB unified RAM',platform=platform.platform(),
            request_length=10000,warmups=1,repetitions=3,rows=rows))
        print(name,rows[-1]['median_seconds'],flush=True)
        del model,eager,scripted; gc.collect(); torch.mps.empty_cache()


def metric_text(name,role='assessment'):
    rows=[r for r in read_metrics(name,role) if r['profile']=='balanced' and r['stratum']=='all']
    return rows


def summarize():
    # Preserve raw baseline files; unsupported strata are unavailable, not zero.
    for path in (ROOT/'evaluations').glob('*/*_metrics.json'):
        if '_normalized_' in path.name: continue
        rows=json.loads(path.read_text())
        for row in rows:
            if row['reference_sites']==0:
                for metric in ('precision','recall','f1','ap'): row[metric]=None
        dump(path.with_name(path.stem.replace('_metrics','_normalized_metrics')+'.json'),rows)
    audit=json.loads((ROOT/'audit.json').read_text()); selection=json.loads((ROOT/'selection.json').read_text())
    timings=json.loads((ROOT/'timing.json').read_text())
    candidate=selection['candidate']; final_gates=json.loads((ROOT/'assessment_gates.json').read_text())
    confirmed=False
    recommendation='retain residual/radius160 architecture and existing defaults; no new recipe promoted'
    reasons=[]; matched=[]
    if candidate is None: reasons.append('No seed42 candidate passed every frozen selection gate; optional paired fits correctly skipped.')
    else:
        if selection['replication_status']!='paired seeds73/101 complete': reasons.append('Both paired confirmation seeds were not completed.')
        required=[candidate]+[f'{selection["candidate_recipe"]}_s{s}_{selection["candidate_selector"]}' for s in (73,101)]
        matched=[]
        for name in required:
            seed=int(name.split('_s')[1].split('_')[0]); control=f'ce_s{seed}_window'
            if name not in selection['assessment_models']: continue
            matched.append(dict(candidate=name,control=control,**gate(read_metrics(control,'assessment'),read_metrics(name,'assessment'),
                [(read_metrics(control,'assessment',j),read_metrics(name,'assessment',j)) for j in range(3)])))
        dump(ROOT/'paired_confirmation.json',matched)
        timing={r['name']:r['median_seconds'] for r in timings['rows']}
        confirmed=len(matched)==3 and all(r['pass_gate'] for r in matched)
        confirmed=confirmed and all(timing[r['candidate']]<=5 and timing[r['candidate']]<=timing[r['control']]*1.10 for r in matched)
        if confirmed: recommendation=f'provisional development recipe: {selection["candidate_recipe"]}, {selection["candidate_selector"]} checkpoint selector; no default changed'
        else: reasons.append('Prespecified paired assessment/timing safeguards did not establish advancement.')
    protected={p:(file_sha256(p)==h) for p,h in audit['protected_hashes'].items()}
    assert all(protected.values()),'Pre-existing user work changed'
    rows=[]
    for name in selection['assessment_models']:
        for role in ('tune','select','assessment'):
            for row in read_metrics(name,role): rows.append(dict(model=name,role=role,**row))
    pd.DataFrame(rows).to_csv(BASE/'experiments/standard_methodology_v006/results.csv',index=False)
    compact=dict(decision=recommendation,promoted=confirmed,candidate=candidate,reasons=reasons,
        selection=selection,assessment_gates_vs_seed42_control=final_gates,paired_confirmation=matched,timing=timings,
        panels=audit['panels'],cohorts=audit['cohorts'],protected_files_verified=len(protected))
    dump(BASE/'experiments/standard_methodology_v006/results.json',compact)
    recipe=dict(status='provisional development recommendation' if confirmed else 'retained control; no newly recommended training recipe',
        architecture='residual',radius=160,input_bases=320,channels=32,dilations=[1,2,4,8,16,32],head='anchor+mean',
        optimizer='Adam',learning_rate=.001,batch_size=128,epochs=12,shuffle_seed=42,
        training_seeds_evaluated=[s for s in (42,73,101) if (ROOT/f'trials/ce_s{s}/result.json').exists()],
        loss='focal' if confirmed and selection['candidate_recipe']=='focal' else 'cross_entropy',
        focal_gamma=2.0 if confirmed and selection['candidate_recipe']=='focal' else None,
        sampling='capped_model_mined_background' if confirmed and selection['candidate_recipe']=='mined' else 'historical_negative_categories',
        checkpoint_selector=selection['candidate_selector'] if confirmed else 'sampled-window macro F1',
        candidate_unpromoted=candidate if not confirmed else None,
        calibration='Per class maximum F1; higher threshold wins ties; separate recall70/80/90/95 highest feasible thresholds, tune only.',
        representative_seed=42,representative_seed_rule='fixed prospectively, not best-seed selection',
        recommended_artifact=str(artifact_for(candidate)) if confirmed else audit['models']['residual']['artifact'],
        recommended_model_sha256=file_sha256(artifact_for(candidate)/'model.ts') if confirmed else file_sha256(Path(audit['models']['residual']['artifact'])/'model.ts'),
        recommended_calibration_policy=str(ROOT/f'evaluations/{candidate}/policy.json') if confirmed else str(ROOT/'evaluations/historical_residual/policy.json'),
        training_data=str(ROOT/('train_mined.csv' if confirmed and selection['candidate_recipe']=='mined' else 'train.csv')),
        training_data_sha256=file_sha256(ROOT/('train_mined.csv' if confirmed and selection['candidate_recipe']=='mined' else 'train.csv')),
        validation_data=str(ROOT/'validation.csv'),validation_data_sha256=file_sha256(ROOT/'validation.csv'),
        mining_manifest=str(ROOT/'mining/manifest.json') if confirmed and selection['candidate_recipe']=='mined' else None,
        original_control_artifact=audit['models']['residual']['artifact'],
        study_control_artifact=str(ROOT/'trials/ce_s42/window'),
        study_control_policy=str(ROOT/'evaluations/ce_s42_window/policy.json'),
        control_data_note='New matched study removes 52 train rows and 8146 sampled-validation rows for panel separation. This is not an exact historical-control reproduction.',
        locked_test='No untouched test established. No V outcomes opened. v009 only may open a newly established locked test.')
    dump(BASE/'experiments/standard_methodology_v006/recipe.json',recipe)
    panel_manifest=dict(reference=audit['reference'],coordinate_contract='1-based inclusive, original strand; donor/acceptor first/last intronic base in transcript orientation; zero-base match tolerance',
        chromosome=CHROM,panels=audit['panels'],roles='train I-IV; sampled validation X minus continuous panels/context; tune/select/assessment X disjoint; all development',
        checkpoint_screen='first50000 bases of each select region',eligibility_artifacts={str(p):file_sha256(p) for p in (ROOT/'panels').glob('*.npz')},
        annotation_unmatched='not verified biological errors',untouched_test=audit['untouched_test'],source_audit_sha256=file_sha256(ROOT/'audit.json'))
    dump(BASE/'experiments/standard_methodology_v006/panel_manifest.json',panel_manifest)
    deadline=json.loads((ROOT/'invocation.json').read_text())
    elapsed=time.time()-deadline['start_epoch']
    lines=['# v006 — Standard methodology','',f'**Decision: {recommendation}.**','']+reasons+['',
        '## Study design','',
        'No architecture, default, production code, old dataset, old threshold or old artifact changed. Only v006 ran. Matching WBcel235 FASTA/GFF hashes and complete supported truth verified. Provider/release provenance remains incomplete. All evidence is development evidence, not independent test. Historical models used sampled X for checkpoint choice; the new fits withhold all continuous panels plus context from sampled validation. New matched cohorts are 272,286 train / 69,986 sampled validation rows. The historical model comparison is diagnostic, not matched to these new fits.',
        '', '## Assessment results','',
        '| Model/procedure | Donor AP | Acceptor AP | Donor P/R/F1 | Acceptor P/R/F1 | Unmatched/kb D/A | MPS10kb s |',
        '|---|---:|---:|---|---|---|---:|']
    time_map={r['name']:r['median_seconds'] for r in timings['rows']}
    for name in selection['assessment_models']:
        d,a=metric_text(name)
        fmt=lambda r:'/'.join('NA' if r[k] is None else f'{r[k]:.4f}' for k in ('precision','recall','f1'))
        lines.append(f'| {name} | {d["ap"]:.4f} | {a["ap"]:.4f} | {fmt(d)} | {fmt(a)} | {d["unmatched_per_genomic_kb"]:.3f}/{a["unmatched_per_genomic_kb"]:.3f} | {time_map[name]:.3f} |')
    lines += ['', 'AP and annotation-relative P/R/F1 use exhaustive full-reference-context scores; thresholds come from tune only. Every model is evaluated on identical positions. Full per-region, profile, motif and reference coverage evidence is in `results.csv` and local evaluation files. Unsupported noncanonical strata remain null.',
        '', '## Calibration transfer','',
        'Three nonoverlapping 200kb regions per role: tune 799 donors/793 acceptors; selection 597/594; assessment 634/628. Each role has 1,200,000 eligible strand-positions/class; full native coverage, zero ambiguity/end loss and zero cross-role exact-context exclusions. Gene density spans 22.5–43 overlapping genes/100kb; introns range 40–20,089nt across panels. Panel coordinate/data-role manifest is `panel_manifest.json`.',
        '', '| Model | Frozen target | Threshold D/A | Achieved assessment recall D/A | Precision D/A | Unmatched/kb D/A |',
        '|---|---|---|---|---|---|']
    for name in selection['assessment_models']:
        metrics=read_metrics(name,'assessment')
        for profile in ('balanced','recall70','recall80','recall90','recall95'):
            d,a=[next(r for r in metrics if r['label']==l and r['stratum']=='all' and r['profile']==profile) for l in LABELS]
            pair=lambda key: '/'.join('NA' if r[key] is None else f'{r[key]:.4f}' for r in (d,a))
            lines.append(f'| {name} | {profile} | {pair("threshold")} | {pair("recall")} | {pair("precision")} | {pair("unmatched_per_genomic_kb")} |')
    lines += ['', 'Targets are calibration targets, not guaranteed transferred recall. These frozen profiles must be compared with their achieved recall; a precision gain at lower achieved recall is not a matched-recall ranking gain. Changing thresholds does not change AP. No assessment threshold retuning or motif gating occurred.',
        '', '## Checkpoint choice and training ablations','']
    for trial in sorted((ROOT/'trials').iterdir()):
        if not (trial/'result.json').exists(): continue
        result=json.loads((trial/'result.json').read_text()); history=json.loads((trial/'history.json').read_text())
        w,c=result['selected_epochs']['window'],result['selected_epochs']['continuous']
        lines.append(f'- {trial.name}: 12/12 epochs, {result["updates"]} updates, {result["training_examples_seen"]:,} presentations, {result["training_seconds"]:.1f}s; window epoch{w}, continuous epoch{c}. Screen mean AP {history[w-1]["mean_ap"]:.4f} → {history[c-1]["mean_ap"]:.4f}. All epoch weights retained.')
    mining=json.loads((ROOT/'mining/manifest.json').read_text())
    lines += ['',f'Mining replaced {mining["replacement_count"]:,} of {mining["training_none_count"]:,} training none rows, background category only. Existing hard-GT/AG categories and all row/label/category counts preserved; replacement background motif counts exactly match removed background motif counts. Maximum100 replacements/10kb and1000/100kb region, <=600/strand/region. Ranking uses the verified historical residual on I–IV only. Complete supported donor AND acceptor anchors, full-context ambiguity, existing sequences, validation sequences and panel-context identities are excluded. Composition/near-site distances and annotation uncertainty: `results/standard_methodology_v006/mining/manifest.json`. This is a capped background-only mining screen, not an exhaustive hard-negative search or a repeat of failed near-boundary quotas.',
        '', 'Frozen selection gates:', '', '```json',json.dumps(selection['comparisons'],indent=2),'```','',
        f'Replication allocation: {selection["replication_status"]}. Assessment did not alter that choice. Per-class safeguards, regional F1 and each-class/pooled unmatched gates cannot be overridden by pooled AP/F1 gains. No best-seed selection.',
        '', '### Results across paired seeds','',
        ('| Candidate | Matched control | Mean AP gain | Mean F1 gain | Gate |\n|---|---|---:|---:|---|\n'+
         '\n'.join(f'| {r["candidate"]} | {r["control"]} | {r["mean_ap_gain"]:+.5f} | {r["mean_f1_gain"]:+.5f} | {r["pass_gate"]}: {", ".join(r["failures"])} |' for r in matched)
         if matched else 'No paired repeat was warranted/completed; no independent-seed variability claim.'),
        ('Paired mean-AP gain sample SD: '+f'{np.std([r["mean_ap_gain"] for r in matched],ddof=1):.5f}; '+
         'paired mean-F1 gain sample SD: '+f'{np.std([r["mean_f1_gain"] for r in matched],ddof=1):.5f}.' if len(matched)>1 else ''),
        '', '## Scan time, checks and limitations','',
        'Native Apple M3 MPS, float32, batch128, one CPU thread. Complete cropped10kb both-strand requests include validation/encoding/scoring/motifs/coverage/all five profile call lists; one complete warmup then three synchronized repetitions. Medians and all raw timings, load time and first warmup saved in `results.json` and local `timing.json`. Import/process startup was not separately measured. Cropped query coverage19,362/20,000 strand-positions (96.81%);638 query-end positions are unscored, not negative. Full-reference quality above uses complete context and must not be substituted for crop quality. No mandatory CPU or browser/WebGPU target was inferred. Reload checks compare eager weights vs CPU script exactly and MPS logits with tolerance2e-4.',
        '', 'First preparation attempt exited with SIGSEGV before scoring while loading a CPU TorchScript artifact with default thread settings under Python3.14. The preserved attempt is incomplete, not a fit. Retry set the prescribed one CPU thread and completed. No fit restarts or overwritten results. All failed attempt logs retained. Other user applications remained running; thermal/power conditions uncontrolled. Sampled group RSS is not isolated device memory and can miss peaks. Final resource/clock/process evidence: `manifest.json`.',
        '', 'No untouched independent test, homology control beyond exact320-context guards, annotation-completeness validation, probability calibration, cross-species test, browser benchmark or deployment claim. Three preselected regions per role improve site counts but are not a random genome-wide sample. Fixed12-epoch trajectories compare offline selectors, not continuous-AP early stopping. Historical v003/v004 quota failure conclusions are retained, not reinterpreted.',
        '', '## Reproduction and next steps','',
        'Use `recipe.json`, `panel_manifest.json`, frozen local `evaluations/*/policy.json`, `results.csv` and this report. Exact job argv, source/input/model hashes, status and checkpoint paths are indexed in `manifest.json`. Local large binaries/data remain under ignored `results/standard_methodology_v006/`; a clone alone is insufficient. Existing recommendations/defaults remain untouched. v007 was not started.',
        '',f'Elapsed at summary: {elapsed/60:.1f}min. Hard UTC deadline05:00:44Z; heavy stop04:35:44Z. Final tests and cleanup are recorded separately below/in manifest. No pause or extension used.']
    (BASE/'experiments/standard_methodology_v006/report.md').write_text('\n'.join(lines)+'\n')
    dump(BASE/'experiments/standard_methodology_v006/summary_status.json',dict(recommendation=recommendation,elapsed_seconds=elapsed,remaining_seconds=deadline['deadline_epoch']-time.time()))
    print(recommendation,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('stage',choices=['verify','summarize']); args=parser.parse_args()
    torch.set_num_threads(1)
    if args.stage=='verify': verify_and_time()
    else: summarize()
