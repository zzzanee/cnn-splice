"""Independent sequence-contamination check; no held-out model inference."""
from common import *


def main():
    manifest=json.loads((ROOT/'mining/manifest.json').read_text())
    parent=json.loads((OLD/'data/manifest.json').read_text())
    mother=BASE/'results/architecture_comparison_v001/windows_w160.csv'
    assert file_sha256(mother)==parent['inputs'][str(mother.relative_to(BASE))]
    frame=pd.read_csv(mother)
    test=frame[frame.chrom.isin(parent['historical_provenance']['split_assignments']['test'])]
    test_hashes={digest(s) for s in test.sequence}
    del frame
    from scan_cnn import anchored_window
    seqs=genome(); truth=truth_set(); positive_hashes=set()
    for chrom,strand,position,label in truth:
        if chrom not in seqs: continue
        context=anchored_window(seqs[chrom],int(position),strand,160)
        if context is not None and set(context)<=set('ACGT'): positive_hashes.add(digest(context))
    mined=pd.read_csv(ROOT/'train_mined.csv'); replacements=pd.read_csv(ROOT/'mining/replacements.csv')
    forbidden=test_hashes|positive_hashes
    conflicts=[]
    for index in replacements.row_index:
        row=mined.loc[int(index)]; h=digest(row.sequence)
        if h in forbidden: conflicts.append(dict(row_index=int(index),test_context=h in test_hashes,positive_context=h in positive_hashes))
    dump(ROOT/'mining/independent_contamination_audit.json',dict(test_rows_read_only_for_sequence_guard=len(test),
        test_scored=False,all_supported_positive_context_hashes=len(positive_hashes),mined_rows_checked=len(replacements),
        conflicts=conflicts,train_mined_sha256=file_sha256(ROOT/'train_mined.csv'),
        note='No V outcome/score/threshold opened; raw sequences only for predeclared overlap guards.'))
    assert not conflicts,('Mined sequences require exclusion before fitting',conflicts)
    print('mining independent exact-context audit passed',flush=True)


if __name__=='__main__': main()
