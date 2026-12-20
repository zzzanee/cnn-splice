"""Bounded F01 replay; historical code and output paths are read-only."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path.insert(0, str(HERE))
from metrics import ranking
spec = importlib.util.spec_from_file_location('foundation_v009b', BASE/'experiments/standard_hybrid_v009/continuation/study.py')
s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)
v, c, np, pd = s.v, s.c, s.np, s.pd
ROOT = BASE/'results/foundation_evaluation'


def dump(path, value):
    c.dump(path, value)


def verify():
    start = time.time()
    m = s.manifest()
    hashes = {}
    for path in (v.HERE/'manifest.json', s.HERE/'manifest.json'):
        mm = json.loads(path.read_text())
        for key in ('frozen_hashes', 'source_hashes', 'protected_hashes'):
            for p, h in mm.get(key, {}).items():
                if p in hashes:
                    assert hashes[p] == h, ('contradictory historical identity', p)
                hashes[p] = h
    # A completed continuation also binds original reports/results and all development evidence.
    for path in (v.HERE/'recipe.json', s.HERE/'recipe.json'):
        r = json.loads(path.read_text())
        for key in ('parent_recipe', 'artifact_manifest', 'manifest', 'results'):
            pp = r.get(key+'_path'); hh = r.get(key+'_sha256')
            if pp and hh:
                assert c.file_sha256(pp) == hh, pp
        assert r['decision'] == 'retain'
    for p, h in hashes.items():
        assert c.file_sha256(p) == h, ('historical artifact changed', p)
    for entries in m['paths'].values():
        for name, entry in entries.items():
            artifact = Path(entry['artifact']); evaluation = Path(entry['evaluation'])
            meta = json.loads((artifact/'metadata.json').read_text())
            assert c.file_sha256(artifact/'weights.pt') == meta['weights_sha256']
            assert c.file_sha256(artifact/'model.ts') == entry['model_sha256'] == meta['model_sha256']
            assert c.file_sha256(evaluation/'policy.json') == entry['policy_sha256']
            for role in v.ROLES:
                for j in range(3):
                    a = v.arrays(entry, role, j)
                    ref = v.arrays(m['paths']['42']['incumbent'], role, j)
                    for key in ('position', 'strand', 'truth', 'canonical'):
                        assert np.array_equal(a[key], ref[key]), (name, role, j, key)
                    assert a['scores'].shape == (400000, 2) and np.isfinite(a['scores']).all()
    evidence = [v.HERE/'report.md', v.HERE/'recipe.json', s.HERE/'report.md', s.HERE/'recipe.json',
                s.HERE/'policy_selection.json', s.HERE/'threshold_stability.csv', s.HERE/'region_bootstrap.csv',
                s.HERE/'matched_budget_diagnostics.csv', v.HERE/'timing.json', v.ROOT/'alignment.json']
    evidence += list(s.HERE.glob('*.csv'))
    evidence += [s.ROOT/f'evaluation_s{seed}.json' for seed in v.SEEDS]
    hashes.update({str(p): c.file_sha256(p) for p in evidence})
    dump(HERE/'verification.json', dict(passed=True, verified_files=len(hashes), elapsed_seconds=time.time()-start,
         data_roles=m['panels'], locked_test_opened=False, hashes=hashes))
    print('verified', len(hashes), 'files', round(time.time()-start, 2), 'seconds', flush=True)


def check_verification():
    verified = json.loads((HERE/'verification.json').read_text())
    assert verified['passed']
    for p, h in verified['hashes'].items():
        assert c.file_sha256(p) == h, p
    return s.manifest()


def rank_rows(a, meta, cohorts):
    out = []
    for cohort, mask in cohorts.items():
        for i, label in enumerate(c.LABELS):
            for stratum in ('all', 'canonical', 'noncanonical'):
                keep = mask.copy()
                if stratum != 'all':
                    keep &= a['canonical'][:, i] == (stratum == 'canonical')
                out.append(dict(**meta, cohort=cohort, label=label, stratum=stratum,
                    **ranking(a['truth'][:, i], a['scores'][:, i], a['position'], a['strand'], keep)))
    return out


def replay():
    m = check_verification(); ranks = []; operating = []; primary = []
    for seed in v.SEEDS:
        entries = m['paths'][str(seed)]
        historical = json.loads((v.ROOT/f'seed{seed}.json').read_text())['metrics']
        lookup = {tuple(r[k] for k in ('role','length','region','scanner','branch','label','stratum','profile')): r for r in historical}
        for role in v.ROLES:
            combined = {name: [] for name in entries}
            counts = {name: [] for name in s.SCANNERS}
            for region, (start, _) in enumerate(c.PANELS[role]):
                original = {name: v.arrays(e, role, region) for name, e in entries.items()}
                short, long = s.masks(original['incumbent'], start, 10000)
                for name, a in original.items():
                    meta = dict(seed=seed,role=role,region=region,model=name)
                    cohorts = {'full_reference': np.ones(len(short),bool)}
                    if name == 'long': cohorts['long10kb'] = long
                    else: cohorts.update(short10kb=short,long10kb=long,fallback10kb=short&~long)
                    ranks.extend(rank_rows(a, meta, cohorts))
                    combined[name].append({**a, 'short': short, 'long': long})
                for scanner in s.SCANNERS:
                    a = s.cohort(original, start, 10000, scanner)
                    source = 'matched' if scanner in ('matched','matched_hybrid') else 'incumbent'
                    policies = dict(short=v.policy(entries[source]),long=v.policy(entries['long']))
                    rows = s.metrics(a, policies, 200000, original[source]['truth'].sum(0), scanner.endswith('hybrid'), s.rankings(a))
                    counts[scanner].append(rows)
                    for r in rows:
                        if role != 'tune':
                            key=(role,10000,region,scanner,r['branch'],r['label'],r['stratum'],r['profile'])
                            old=lookup[key]
                            for k in ('tp','unmatched','reference_sites','eligible_positions','precision','recall','f1','ap'):
                                assert r[k] == old[k], (seed,key,k,r[k],old[k])
                        operating.append(dict(seed=seed,role=role,length=10000,region=region,scanner=scanner,**r))
                    if seed == 101 and role == 'select' and scanner in ('matched','matched_hybrid'):
                        r=next(r for r in rows if r['branch']=='routed' and r['label']=='acceptor' and r['stratum']=='all' and r['profile']=='balanced')
                        primary.append(dict(region=region,scanner=scanner,**r))
            for name, parts in combined.items():
                a = c.concat(parts)
                cohorts={'full_reference':np.ones(len(a['short']),bool)}
                if name == 'long': cohorts['long10kb']=a['long']
                else: cohorts.update(short10kb=a['short'],long10kb=a['long'],fallback10kb=a['short']&~a['long'])
                ranks.extend(rank_rows(a,dict(seed=seed,role=role,region='pooled',model=name),cohorts))
            pd.DataFrame(ranks).to_csv(HERE/'ranking.csv',index=False)
            pd.DataFrame(operating).to_csv(HERE/'operating10kb.csv',index=False)
            dump(ROOT/'status.json',dict(last_seed=seed,last_role=role,ranking_rows=len(ranks),operating_rows=len(operating)))
            print('replayed',seed,role,flush=True)
    p=pd.DataFrame(primary)
    for name, expected in [('matched',(473,157)),('matched_hybrid',(451,94))]:
        rows=p[p.scanner==name]
        assert (int(rows.tp.sum()),int(rows.unmatched.sum()))==expected
        assert int(rows.reference_sites.sum())==568
    deltas=[int(p[(p.region==j)&(p.scanner=='matched_hybrid')].tp.iloc[0]-p[(p.region==j)&(p.scanner=='matched')].tp.iloc[0]) for j in range(3)]
    assert deltas==[-17,1,-6],deltas
    dump(HERE/'primary_reproduction.json',dict(passed=True,control_tp=473,hybrid_tp=451,annotations=568,
        control_unmatched=157,hybrid_unmatched=94,regional_tp_deltas=deltas,rows=primary))
    # Reuse the entire hash-verified historical all-length/profile scorecard, including adverse findings.
    frames=[]
    for seed in v.SEEDS:
        frame=pd.read_csv(s.ROOT/f'metrics_s{seed}.csv')
        frames.append(frame[frame.procedure=='baseline'])
    pd.concat(frames,ignore_index=True).to_csv(HERE/'frozen_scorecard.csv',index=False)
    print('primary exact; all10kb regional metrics exactly reproduced',flush=True)


def stability():
    df=pd.read_csv(HERE/'operating10kb.csv')
    df=df[(df.branch=='routed')&(df.stratum=='all')&(df.profile=='balanced')]
    out=[]
    for role in v.ROLES:
        for category,control,candidate in s.COMPARISONS:
            for seed in v.SEEDS:
                for omit in (None,0,1,2):
                    dd=df[(df.role==role)&(df.seed==seed)]
                    if omit is not None: dd=dd[dd.region!=omit]
                    for label in c.LABELS:
                        vals={}
                        for name in (control,candidate):
                            z=dd[(dd.scanner==name)&(dd.label==label)]
                            tp,fp,n=(int(z[k].sum()) for k in ('tp','unmatched','reference_sites'))
                            vals[name]=dict(tp=tp,unmatched=fp,reference_sites=n,recall=tp/n,f1=2*tp/(tp+fp+n))
                        out.append(dict(role=role,category=category,seed=seed,omitted_region=omit,label=label,
                            f1_delta=vals[candidate]['f1']-vals[control]['f1'],recall_delta=vals[candidate]['recall']-vals[control]['recall'],
                            control=vals[control],candidate=vals[candidate]))
    dump(HERE/'paired_stability.json',out)
    pd.DataFrame([{k:v for k,v in r.items() if k not in ('control','candidate')} for r in out]).to_csv(HERE/'paired_stability.csv',index=False)


if __name__ == '__main__':
    s.torch.set_num_threads(1)
    p=argparse.ArgumentParser();p.add_argument('action',choices=['verify','replay','stability']);a=p.parse_args()
    globals()[a.action]()
