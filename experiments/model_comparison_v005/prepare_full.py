"""Conditional matched full-cohort CNN follow-up, using the existing root contract."""
import json
from pathlib import Path
import shutil

import pandas as pd

from prepare import ROOT,OLD,FASTA,PANELS
from train_cnn import file_sha256,validate_dataset,split_by_chromosome


def main():
    """Freeze identical full CNN cohorts before either additional fit starts."""
    parent=json.loads((ROOT/'data/manifest.json').read_text())
    source=OLD/'windows_w160.csv'
    assert file_sha256(source)==parent['inputs'][str(source)]
    assert file_sha256(FASTA)==parent['inputs'][str(FASTA)]
    frame=pd.read_csv(source); validate_dataset(frame)
    sites=pd.read_csv(ROOT/'data/sites.csv')
    truth=pd.MultiIndex.from_frame(sites[['chrom','strand','position']])
    coordinates=pd.MultiIndex.from_frame(frame[['chrom','strand','position']])
    excluded=frame.label.eq('none') & coordinates.isin(truth)
    assert int(excluded.sum())==8, 'Historical annotation-overlap audit changed'
    full_root=ROOT/'full_matched'
    out=full_root/'data'; out.mkdir(parents=True,exist_ok=False)
    frame.loc[excluded].to_csv(out/'excluded_historical_none.csv',index=False)
    retained=frame.loc[~excluded].copy()
    holdouts=parent['historical_provenance']['split_assignments']
    parts=split_by_chromosome(retained,holdouts['test'],holdouts['validation'])
    assert sum(map(len,parts.values()))==len(retained)
    for split in ('train','validation'):
        table=parts[split]
        assert not table.label.eq('none').to_numpy()[pd.MultiIndex.from_frame(table[['chrom','strand','position']]).isin(truth)].any()
        table.to_csv(out/f'anchored_{split}.csv',index=False)
    shutil.copy2(ROOT/'data/sites.csv',out/'sites.csv')
    counts={name:{'examples':len(table),'labels':table.label.value_counts().to_dict()} for name,table in parts.items()}
    manifest={'cohort':'Matched full historical320-base mother cohort, excluding eight none/complete-annotation conflicts',
              'parent_data_manifest_sha256':file_sha256(ROOT/'data/manifest.json'),
              'full_followup_plan_sha256':file_sha256('experiments/model_comparison_v005/midpoint.md'),
              'historical_provenance':parent['historical_provenance'],
              'reference_provenance':parent['reference_provenance'],'panels':PANELS,
              'inputs':parent['inputs'],'anchored_counts':counts,
              'coordinate_context_mismatches':0,'context_verification':'Inherited all-row FASTA equality from hash-identical parent mother cohort',
              'removed_none_rows':int(excluded.sum()),'negative_resampling':False,'positive_relabeling':False,
              'test_scored':False,'policy':'Same immutable examples/order/labels for residual and attention; inherited coordinate/exact320-sequence guards; no homology guarantee.',
              'outputs':{str(path):file_sha256(path) for path in out.iterdir() if path.is_file()}}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'root':str(full_root),'counts':counts,'excluded_none':int(excluded.sum()),
                      'manifest_sha256':file_sha256(out/'manifest.json')},indent=2),flush=True)


if __name__=='__main__':
    main()
