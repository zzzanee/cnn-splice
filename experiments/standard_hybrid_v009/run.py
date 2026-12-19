"""Frozen v009 replay, direct parity and actual combined-request measurements."""
import argparse
from collections import defaultdict
import gc
import importlib.util
import json
from pathlib import Path
import platform
import sys
import time

from hybrid import BASE, PROFILES, c, np, pd, torch, request, routes, reverse_complement, canonical_motifs

HERE = Path(__file__).resolve().parent
ROOT = BASE/'results/standard_hybrid_v009'
SEEDS = (42, 73, 101)
LENGTHS = (1000, 2000, 10000)
ROLES = ('tune', 'select', 'assessment')


def source_paths():
    paths = {}
    for seed in SEEDS:
        v7 = 'standard_residual_v007' if seed == 42 else 'standard_residual_v007_confirmation'
        paths[str(seed)] = {}
        for name, stage, trial, artifact in (
            ('incumbent', 'standard_methodology_v006', f'mined_s{seed}_window', f'trials/mined_s{seed}/window'),
            ('matched', v7, f'control_s{seed}_e12', f'trials/control_s{seed}_e12/artifact'),
            ('long', v7, f'context1280_s{seed}_e12', f'trials/context1280_s{seed}_e12/artifact')):
            root = BASE/'results'/stage
            paths[str(seed)][name] = dict(artifact=str(root/artifact), evaluation=str(root/'evaluations'/trial))
    return paths


def read_manifest():
    return json.loads((HERE/'manifest.json').read_text())


def check_frozen():
    m = read_manifest()
    for p, h in m['frozen_hashes'].items():
        assert c.file_sha256(p) == h, (p, 'frozen identity changed')
    return m


def sequence():
    from Bio import SeqIO
    return next(str(r.seq).upper() for r in SeqIO.parse(c.FASTA, 'fasta') if r.id == c.CHROM)


def arrays(entry, role, region):
    with np.load(Path(entry['evaluation'])/f'{role}_{region}.npz') as z:
        return {k: z[k] for k in z.files}


def policy(entry):
    return json.loads((Path(entry['evaluation'])/'policy.json').read_text())['thresholds']


def load(entry, device='mps'):
    artifact = Path(entry['artifact'])
    info = json.loads((artifact/'metadata.json').read_text())
    assert c.file_sha256(artifact/'model.ts') == info['model_sha256']
    return torch.jit.load(str(artifact/'model.ts'), map_location=device).eval()


def prepare():
    assert not (HERE/'manifest.json').exists(), 'Never overwrite completed freeze'
    paths = source_paths()
    panel = BASE/'experiments/standard_methodology_v006/panel_manifest.json'
    pm = json.loads(panel.read_text())
    assert c.file_sha256(c.FASTA) == pm['reference']['fasta_sha256']
    assert c.file_sha256(c.GFF) == pm['reference']['annotation_sha256']
    frozen = [c.FASTA, c.GFF, panel, c.OLD/'data/sites.csv', HERE/'plan.md', HERE/'clock.json']
    frozen += list(HERE.glob('*.py'))
    frozen += [BASE/'experiments/model_comparison_v005/scanner.py', BASE/'experiments/standard_methodology_v006/common.py', BASE/'scripts/scan_cnn.py', BASE/'scripts/train_cnn.py']
    parents = [BASE/f'experiments/{s}/recipe.json' for s in ('standard_methodology_v006', 'standard_context_v008', 'standard_residual_v007/confirmation')]
    frozen += parents
    frozen += [BASE/'experiments/standard_context_v008/confirmation/report.md']
    for seed, entries in paths.items():
        for name, entry in entries.items():
            artifact, evaluation = Path(entry['artifact']), Path(entry['evaluation'])
            metadata = json.loads((artifact/'metadata.json').read_text())
            pol = json.loads((evaluation/'policy.json').read_text())
            assert c.file_sha256(artifact/'model.ts') == metadata['model_sha256'] == pol['model_sha256']
            assert c.file_sha256(artifact/'weights.pt') == metadata['weights_sha256']
            assert metadata['length'] == (1280 if name == 'long' else 320)
            assert tuple(pol['thresholds']) == PROFILES
            for p, h in pol.get('panel_hashes', pol.get('calibration_panel_hashes', {})).items():
                assert c.file_sha256(p) == h
            entry.update(model_sha256=metadata['model_sha256'], policy_sha256=c.file_sha256(evaluation/'policy.json'),
                         config=metadata['config'], thresholds=pol['thresholds'])
            frozen += [artifact/f for f in ('metadata.json', 'model.ts', 'weights.pt')]
            frozen += [evaluation/'policy.json']
            frozen += [evaluation/f'{role}_{j}.npz' for role in ROLES for j in range(3)]
    # Preserve prior dirty/untracked work and all scientific artifacts, excluding bytecode/log churn.
    protected = {}
    for stage in ('standard_methodology_v006', 'standard_residual_v007', 'standard_residual_v007_confirmation', 'standard_context_v008'):
        for area in ('experiments', 'results'):
            for p in (BASE/area/stage).rglob('*'):
                if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.json', '.md', '.py', '.csv', '.npz', '.npy', '.pt', '.ts'):
                    protected[str(p)] = c.file_sha256(p)
    manifest = dict(stage='standard_hybrid_v009', created_epoch=time.time(), paths=paths,
                    frozen_hashes={str(p): c.file_sha256(p) for p in frozen}, protected_hashes=protected,
                    parent_recipe_hashes={str(p): c.file_sha256(p) for p in parents},
                    panels=c.PANELS, crop_offsets={str(n): list(range(0, 200000, n)) for n in LENGTHS},
                    profiles=PROFILES, prior_exposure='All X panels and prior seed42 hybrid replay exposed exploration',
                    v008_continuation='Stopped by user, incomplete; no superseding handoff',
                    locked_test='No outcomes opened; shared v014-only rule supersedes stale recipes')
    c.dump(HERE/'manifest.json', manifest)
    # Verify every frozen score's coordinate/truth/motif/context alignment without inspecting quality.
    seq = sequence(); truth = c.truth_set(); checks = []
    for role in ROLES:
        for j, (start, end) in enumerate(c.PANELS[role]):
            reference = arrays(paths['42']['incumbent'], role, j)
            p = reference['position']; minus = reference['strand']
            expected_p = np.tile(np.arange(start, end+1), 2)
            expected_s = np.repeat([False, True], 200000)
            assert np.array_equal(p, expected_p) and np.array_equal(minus, expected_s)
            expected_truth = np.array([[(c.CHROM, '-' if s else '+', int(v), l) in truth for l in c.LABELS] for s, v in zip(minus, p)], bool)
            expected_motif = np.array([canonical_motifs(seq, int(v), '-' if s else '+') for s, v in zip(minus, p)], bool)
            assert np.array_equal(reference['truth'], expected_truth)
            assert np.array_equal(reference['canonical'], expected_motif)
            native = np.load(c.ROOT/f'panels/{role}_{j}.npz')
            assert native['keep'].all(), 'Unexpected exclusions: explicitly join before replay'
            for seed, entries in paths.items():
                for name, entry in entries.items():
                    a = arrays(entry, role, j)
                    for key in ('position', 'strand', 'truth', 'canonical'):
                        assert np.array_equal(a[key], reference[key]), (seed, name, role, j, key)
                    assert a['scores'].shape == (400000, 2) and np.isfinite(a['scores']).all()
            # Check both exact transcript-oriented contexts at every panel anchor.
            for strand, oriented in (('+', seq), ('-', reverse_complement(seq))):
                lo, hi = (start-1, end) if strand == '+' else (len(seq)-end, len(seq)-start+1)
                for radius in (160, 640):
                    text = oriented[lo-radius:hi+radius]
                    assert c.eligible(text, radius)[radius:radius+hi-lo].all()
            checks.append(dict(role=role, region=j, positions=len(p), truth_verified=True, motifs_verified=True, real_contexts_verified=[320,1280]))
            print('aligned', role, j, flush=True)
    c.dump(ROOT/'alignment.json', dict(checks=checks, passed=True))
    print('freeze complete', len(manifest['frozen_hashes']), 'inputs;', len(protected), 'protected files', flush=True)


def crop_arrays(a, start, n):
    """Replay exact strand-aware query-end eligibility, preserving original keys."""
    offset = a['position']-start
    oriented = np.where(a['strand'], n-1-offset, offset)
    inside = (offset >= 0) & (offset < n)
    short = inside & (oriented >= 160) & (oriented <= n-160)
    long = inside & (oriented >= 640) & (oriented <= n-640)
    return short, long


def parity():
    m = check_frozen(); entries = m['paths']['42']; seq = sequence(); fixtures = []
    for short_name in ('incumbent', 'matched'):
        models = {'short': load(entries[short_name]), 'long': load(entries['long'])}
        policies = {'short': policy(entries[short_name]), 'long': policy(entries['long'])}
        for role in ('select', 'assessment'):
            for j, (panel_start, _) in enumerate(c.PANELS[role]):
                n = 10000; start = panel_start; text = seq[start-1:start-1+n]
                a = arrays(entries[short_name], role, j); b = arrays(entries['long'], role, j)
                short, long = crop_arrays(a, start, n); ids = np.flatnonzero(short)
                expected = a['scores'][ids].copy(); expected[long[ids]] = b['scores'][ids[long[ids]]]
                frame, calls, cov = request(models, policies, text)
                assert np.array_equal(frame.position.to_numpy()+start-1, a['position'][ids])
                assert np.array_equal(frame.strand.eq('-').to_numpy(), a['strand'][ids])
                assert np.array_equal(frame.branch.eq('long').to_numpy(), long[ids])
                assert np.array_equal(frame[['donor_canonical','acceptor_canonical']].to_numpy(), a['canonical'][ids])
                actual = frame[['score_donor','score_acceptor']].to_numpy()
                error = float(np.max(np.abs(actual-expected)))
                assert np.allclose(actual, expected, atol=2e-4, rtol=2e-4), error
                for profile in PROFILES:
                    thresholds = np.array([[policies['long' if flag else 'short'][profile][label] for label in c.LABELS] for flag in long[ids]])
                    assert np.array_equal(actual >= thresholds, expected >= thresholds), (short_name, role, j, profile, 'call mismatch')
                keys = [(r['strand'], r['position'], r['label'], r['profile']) for r in calls]
                assert len(keys) == len(set(keys))
                fixture = dict(short=short_name, role=role, region=j, start=start, length=n, max_score_error=error,
                               query_sha256=c.digest(text).hex(), coverage=cov, exact_all_profile_calls=True)
                fixtures.append(fixture)
                np.savez_compressed(ROOT/f'parity_{short_name}_{role}_{j}.npz', position=a['position'][ids], strand=a['strand'][ids],
                                    truth=a['truth'][ids], canonical=a['canonical'][ids], long=long[ids], replay_scores=expected, direct_scores=actual)
                c.dump(ROOT/'parity.json', dict(passed=False, fixtures=fixtures))
                print('parity', short_name, role, j, error, flush=True)
        del models; gc.collect(); torch.mps.empty_cache()
    c.dump(ROOT/'parity.json', dict(passed=True, fixtures=fixtures))


def metric_rows(a, long, short_policy, long_policy, bases, all_truth, hybrid=True):
    """AP is branch-only. Calls use each branch's own frozen thresholds."""
    rows = []
    for branch in ('routed', 'short', 'long'):
        mask = np.ones(len(long), bool) if branch == 'routed' else long == (branch == 'long')
        for i, label in enumerate(c.LABELS):
            for stratum in ('all', 'canonical', 'noncanonical'):
                keep = mask.copy()
                if stratum != 'all': keep &= a['canonical'][:,i] == (stratum == 'canonical')
                y, score = a['truth'][keep,i], a['scores'][keep,i]
                for profile in PROFILES:
                    th = np.where(long[keep] & hybrid, long_policy[profile][label], short_policy[profile][label])
                    call = score >= th
                    tp = int((call & y).sum()); fp = int((call & ~y).sum()); positives = int(y.sum())
                    # No incompatible score pooling for AP, including single-branch baseline labels.
                    ap = float(c.average_precision_score(y, score)) if branch != 'routed' and 0 < positives < len(y) else None
                    total = int(all_truth[i]) if stratum == 'all' and branch == 'routed' else None
                    rows.append(dict(branch=branch, label=label, stratum=stratum, profile=profile,
                        precision=tp/(tp+fp) if positives and tp+fp else None,
                        recall=tp/positives if positives else None, f1=2*tp/(tp+fp+positives) if positives else None,
                        ap=ap, tp=tp, unmatched=fp, unmatched_per_genomic_kb=fp/(bases/1000),
                        eligible_positions=len(y), reference_sites=positives, all_annotated_sites=total,
                        recall_all_annotated=tp/total if total else None,
                        excluded_annotations=total-positives if total is not None else None))
    return rows


def routed_gate(control, candidate, length, regional):
    failures = []
    def pick(rows, label, branch='routed'):
        return next(r for r in rows if r['label'] == label and r['branch'] == branch and r['profile'] == 'balanced' and r['stratum'] == 'all')
    cs = {l: pick(control,l) for l in c.LABELS}; hs = {l: pick(candidate,l) for l in c.LABELS}
    delta = sum(hs[l]['f1']-cs[l]['f1'] for l in c.LABELS)/2
    if length == 10000 and delta < .01: failures.append('minimum routed mean F1 gain')
    ap_delta = []
    for l in c.LABELS:
        assert hs[l]['eligible_positions'] == cs[l]['eligible_positions']
        for k in ('f1', 'recall'):
            if hs[l][k] < cs[l][k]-.02: failures.append(f'{l} {k} safeguard')
        if hs[l]['unmatched'] > cs[l]['unmatched']*1.10: failures.append(f'{l} unmatched limit')
        for branch in ('short', 'long'):
            cr, hr = pick(control,l,branch), pick(candidate,l,branch)
            if cr['ap'] is not None and hr['ap'] is not None:
                if hr['ap'] < cr['ap']-.02: failures.append(f'{branch} {l} AP safeguard')
                if branch == 'long': ap_delta.append(hr['ap']-cr['ap'])
    if sum(hs[l]['unmatched'] for l in c.LABELS) > 1.1*sum(cs[l]['unmatched'] for l in c.LABELS): failures.append('pooled unmatched limit')
    for region, (cr, hr) in enumerate(regional):
        for l in c.LABELS:
            cv, hv = pick(cr,l)['f1'], pick(hr,l)['f1']
            if cv is None or hv is None or hv < cv-.03: failures.append(f'region{region} {l} F1 safeguard')
    return dict(pass_gate=not failures, failures=failures, mean_f1_gain=delta,
                mean_long_branch_ap_gain=float(np.mean(ap_delta)) if ap_delta else None)


def length_map():
    # Reuse the existing annotation parser, including its supported-transcript semantics.
    path = BASE/'experiments/standard_context_v008/diagnostics.py'
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location('v009_length_diagnostics', path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.site_lengths(), mod.length_bin


def screen(seed):
    m = check_frozen()
    assert json.loads((ROOT/'parity.json').read_text())['passed']
    assert json.loads((ROOT/'alignment.json').read_text())['passed']
    if seed != 42:
        assert json.loads((ROOT/'seed42.json').read_text())['quality_eligible'], 'Stop after decisive screen failure'
    entries = m['paths'][str(seed)]; lengths, bucket = length_map()
    metrics, gates, length_rows, routing = [], [], [], []
    full_reference = {}
    for role in ('select', 'assessment'):
        by_length = {n: defaultdict(list) for n in LENGTHS}
        region_metrics = {n: defaultdict(list) for n in LENGTHS}
        all_by_length = {n: np.zeros(2, np.int64) for n in LENGTHS}
        for j, (panel_start, _) in enumerate(c.PANELS[role]):
            original = {name: arrays(entry, role, j) for name, entry in entries.items()}
            full_reference[f'{role}_{j}'] = {name: c.evaluate(a, policy(entries[name]), 200000) for name,a in original.items()}
            for n in LENGTHS:
                parts = defaultdict(list); total = np.zeros(2, np.int64); route_counts = defaultdict(int)
                for offset in m['crop_offsets'][str(n)]:
                    start = panel_start+offset
                    short, long = crop_arrays(original['incumbent'], start, n)
                    ids = np.flatnonzero(short); long = long[ids]
                    inside = (original['incumbent']['position'] >= start) & (original['incumbent']['position'] < start+n)
                    total += original['incumbent']['truth'][inside].sum(0)
                    route_counts['requested'] += int(inside.sum()); route_counts['short_eligible'] += len(ids)
                    route_counts['long'] += int(long.sum()); route_counts['short_fallback'] += int((~long).sum())
                    for name in ('incumbent', 'matched', 'hybrid', 'matched_hybrid', 'long_only'):
                        source = 'matched' if name in ('matched','matched_hybrid') else 'incumbent'
                        a = {k: v[ids].copy() for k, v in original[source].items()}
                        if name in ('hybrid', 'matched_hybrid'):
                            a['scores'][long] = original['long']['scores'][ids[long]]
                        if name == 'long_only':
                            a = {k: v[ids[long]].copy() for k,v in original['long'].items()}
                            a['long'] = np.ones(int(long.sum()),bool)
                        else: a['long'] = long.copy()
                        parts[name].append(a)
                all_by_length[n] += total
                routing.append(dict(seed=seed,role=role,region=j,length=n,all_annotations=total.tolist(),
                                    **route_counts, long_share=route_counts['long']/route_counts['short_eligible']))
                for name, values in parts.items():
                    a = c.concat(values); by_length[n][name].append(a)
                    source = 'matched' if name in ('matched','matched_hybrid') else 'incumbent'
                    rows = metric_rows(a, a['long'], policy(entries[source]), policy(entries['long']), 200000, total,
                                       hybrid=name in ('hybrid','matched_hybrid','long_only'))
                    region_metrics[n][name].append(rows)
                    metrics.extend(dict(seed=seed,role=role,region=j,length=n,scanner=name,**r) for r in rows)
        for n in LENGTHS:
            combined = {}
            for name, values in by_length[n].items():
                a = c.concat(values)
                source = 'matched' if name in ('matched','matched_hybrid') else 'incumbent'
                rows = metric_rows(a, a['long'], policy(entries[source]), policy(entries['long']), 600000,
                                   all_by_length[n], hybrid=name in ('hybrid','matched_hybrid','long_only'))
                combined[name] = rows
                metrics.extend(dict(seed=seed,role=role,region=None,length=n,scanner=name,**r) for r in rows)
                groups = defaultdict(list)
                for i, label in enumerate(c.LABELS):
                    for index in np.flatnonzero(a['truth'][:,i]):
                        key = (bool(a['strand'][index]), int(a['position'][index]), label)
                        assert key in lengths
                        for kind, value in lengths[key].items(): groups[i,label,kind,bucket(kind,value)].append(index)
                for (i,label,kind,bin_name), ids in groups.items():
                    for profile in PROFILES:
                        th = np.where(a['long'][ids] & (name in ('hybrid','matched_hybrid','long_only')),
                                      policy(entries['long'])[profile][label], policy(entries[source])[profile][label])
                        tp = int((a['scores'][ids,i] >= th).sum())
                        length_rows.append(dict(seed=seed,role=role,length=n,scanner=name,label=label,kind=kind,bucket=bin_name,
                                                profile=profile,reference_sites=len(ids),tp=tp,recall=tp/len(ids)))
            for control, candidate in (('incumbent','hybrid'), ('matched','matched_hybrid'), ('matched','hybrid')):
                g = routed_gate(combined[control], combined[candidate], n,
                                list(zip(region_metrics[n][control], region_metrics[n][candidate])))
                gates.append(dict(seed=seed,role=role,length=n,control=control,candidate=candidate,**g))
                print('gate',seed,role,n,control,candidate,g,flush=True)
        c.dump(ROOT/f'seed{seed}_incremental.json',dict(metrics=metrics,gates=gates,routing=routing))
    eligible = all(g['pass_gate'] for g in gates)
    result = dict(seed=seed, quality_eligible=eligible, gates=gates, metrics=metrics, routing=routing,
                  length_strata=length_rows, full_reference_diagnostics=full_reference)
    c.dump(ROOT/f'seed{seed}.json', result)
    pd.DataFrame(metrics).to_csv(HERE/f'seed{seed}_metrics.csv',index=False)
    pd.DataFrame(length_rows).to_csv(HERE/f'seed{seed}_lengths.csv',index=False)
    c.dump(HERE/f'seed{seed}_gates.json',dict(quality_eligible=eligible,gates=gates,routing=routing))
    print('seed',seed,'quality eligible',eligible,flush=True)


def timing():
    m = check_frozen(); entries = m['paths']['42']; text = sequence()[4000000:4010000]
    assert torch.backends.mps.is_available()
    result = dict(hardware=platform.platform(), chip='Apple M3', unified_memory_bytes=17179869184,
                  torch=torch.__version__, backend='native MPS', precision='float32',batch_size=128,cpu_threads=1,
                  process_import_startup='not measured',scanners={})
    for scanner in ('hybrid', 'incumbent'):
        gc.collect(); torch.mps.empty_cache()
        before = torch.mps.current_allocated_memory(); loads = {}; models = {}
        for branch, name in (('short', 'incumbent'), ('long','long')):
            if scanner == 'incumbent' and branch == 'long': continue
            c.synchronize('mps'); began=time.monotonic(); models[branch]=load(entries[name]); c.synchronize('mps')
            loads[branch]=dict(seconds=time.monotonic()-began, mps_current_allocated_bytes=torch.mps.current_allocated_memory(),
                               mps_driver_allocated_bytes=torch.mps.driver_allocated_memory())
        policies={'short':policy(entries['incumbent']),'long':policy(entries['long'])}
        record=dict(loads=loads,baseline_mps_bytes=before,lengths={})
        for n in LENGTHS:
            samples=[]; counts=[]
            for repetition in range(4):
                c.synchronize('mps'); began=time.monotonic()
                frame,calls,cov=request(models,policies,text[:n],use_long=scanner=='hybrid')
                c.synchronize('mps'); seconds=time.monotonic()-began
                if repetition==0: warmup=seconds
                else: samples.append(seconds);counts.append(len(calls))
            record['lengths'][str(n)]=dict(warmup_seconds=warmup,seconds=samples,median_seconds=float(np.median(samples)),
                 call_counts=counts,coverage={k:v for k,v in cov.items() if k!='excluded'},
                 mps_current_allocated_bytes=torch.mps.current_allocated_memory(),mps_driver_allocated_bytes=torch.mps.driver_allocated_memory())
            print('timing',scanner,n,record['lengths'][str(n)]['median_seconds'],flush=True)
        result['scanners'][scanner]=record
        c.dump(ROOT/'timing.json',result)
        del models;gc.collect();torch.mps.empty_cache()
    c.dump(HERE/'timing.json',result)


if __name__ == '__main__':
    torch.set_num_threads(1)
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','parity','screen','timing']);p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    if a.action=='screen':screen(a.seed)
    else:globals()[a.action]()
