"""Verify audit conservation, inherited identities and unchanged retained artifacts."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

BASE=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def main():
    results=json.loads((HERE/'audit_results.json').read_text())
    for p,h in results['inputs_sha256'].items(): assert sha(BASE/p)==h,p
    for name in ('train','train_mined','validation'):
        counts=Counter(); contexts=set(); n=0
        with (BASE/f'results/standard_methodology_v006/{name}.csv').open() as f:
            for r in csv.DictReader(f):
                counts[r['label']]+=1; contexts.add(r['sequence']); n+=1
        s=results[name]
        assert n==s['rows'] and dict(counts)==s['labels'] and len(contexts)==s['unique_contexts']
        assert sum(r['rows'] for r in s['motif_counts'])==n
        assert s['conflicting_context_groups']==s['conflicting_physical_anchors']==s['reference_window_mismatches']==0
    errors=json.loads((HERE/'systematic_disagreements.json').read_text())
    ids=[(r['role'],r['region'],r['label'],r['group'],r['position'],r['strand']) for r in errors]
    assert len(ids)==len(set(ids))
    assessment=[r for r in errors if r['role']=='assessment']
    assert Counter(r['group'] for r in assessment)==dict(shared_miss=114,shared_unmatched=100)
    assert all(r['model_input_bases']==320 for r in errors)
    assert all(not r['exact_training_context_matches']['320'] for r in errors)
    parent=json.loads((BASE/'experiments/foundation_errors/recipe.json').read_text())
    checked={}
    for a in parent['per_seed_artifacts'].values():
        for p,h in [(Path(a['artifact'])/'model.ts',a['model_sha256']),(a['policy_path'],a['policy_sha256'])]:
            assert sha(p)==h,p
            checked[str(p)]=h
    for stage in ('foundation_evaluation','foundation_errors'):
        completion=json.loads((BASE/f'experiments/{stage}/completion.json').read_text())
        for p,h in completion['output_sha256'].items(): assert sha(p)==h,p
    out=dict(passed=True,independent_csv_counts=True,conservation=True,parent_outputs_unchanged=True,
             retained_artifacts_sha256=checked,source_sha256={str(p.relative_to(BASE)):sha(p) for p in HERE.glob('*.py')},
             limitations='Counts/identity verification, not independent biological or homology validation')
    (HERE/'verification.json').write_text(json.dumps(out,indent=2)+'\n')
    print('F03 independent count/identity verification passed')


if __name__=='__main__':main()
