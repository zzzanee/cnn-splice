#!/usr/bin/env python3
"""Export compact evidence and apply the frozen numerical gates, without tuning."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import statistics


def read_csv(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def number(row, key):
    return float(row[key]) if row[key] not in ('', None) else None


def gates(baseline, candidate, regional_baseline, regional_candidate, repeat=False):
    """Frozen primary and regional safety gates. Null primary metrics block."""
    fields = ('f1_all_annotated', 'recall_all_annotated', 'precision')
    issues = []
    for label in ('donor','acceptor'):
        a=baseline[label]; c=candidate[label]
        if any(number(r,k) is None for r in (a,c) for k in fields):
            issues.append(f'{label}: undefined primary metric'); continue
        if number(c,'f1_all_annotated') < number(a,'f1_all_annotated')-.005-1e-12:
            issues.append(f'{label}: F1 loss >.005')
        if number(c,'recall_all_annotated') < number(a,'recall_all_annotated')-.01-1e-12:
            issues.append(f'{label}: recall loss >.01')
        if number(c,'false_positives_per_genomic_mb') > number(a,'false_positives_per_genomic_mb')*1.1+1e-12:
            issues.append(f'{label}: unmatched/Mb increase >10%')
    defined = all(number(r,'f1_all_annotated') is not None for r in [*baseline.values(),*candidate.values()])
    gain = statistics.mean(number(candidate[k],'f1_all_annotated')-number(baseline[k],'f1_all_annotated') for k in baseline) if defined else None
    if gain is None or (gain <= 0 if repeat else gain < .01-1e-12):
        issues.append('mean F1 gain below required minimum')
    if sum(number(c,'false_positives_per_genomic_mb') for c in candidate.values()) > 1.1*sum(number(a,'false_positives_per_genomic_mb') for a in baseline.values())+1e-12:
        issues.append('pooled unmatched/Mb increase >10%')
    for key,a in regional_baseline.items():
        c=regional_candidate[key]
        if number(c,'f1_all_annotated') is None or number(a,'f1_all_annotated') is None:
            issues.append(f'{key}: undefined regional F1')
        elif number(c,'f1_all_annotated') < number(a,'f1_all_annotated')-.03-1e-12:
            issues.append(f'{key}: regional F1 loss >.03')
    return {'mean_f1_gain':gain,'passes':not issues,'failures':issues}


def main(root, out):
    out.mkdir(parents=True,exist_ok=False)
    # Copy compact evidence, never scores, DNA, datasets or binary weights.
    for name in ('resources.json','cohort_check.json','commands.jsonl','frozen_choice.json',
                 'assessment_manifest.json','timing.json','completed.json','repeat_incomplete.json',
                 'legacy_parity.json','process_identity.json'):
        if (root/name).exists(): shutil.copyfile(root/name,out/name)
    for filename in ('windows.sampling.json','manifest.json'):
        shutil.copyfile(root/'prepared/c_briggsae/CGC2'/filename,out/filename)
    for path in root.glob('*_execution.json'): shutil.copyfile(path,out/path.name)
    for path in root.glob('*_epoch_selection.json'): shutil.copyfile(path,out/path.name)
    entries=json.loads((root/'assessment_manifest.json').read_text())
    rows=[]; regional=[]; models=[]; data={}; regions={}; summary=[]
    for entry in entries:
        name=f"{entry['kind']}_s{entry['seed']}"
        source=root/'assessment'/name
        metrics=read_csv(source/'metrics.csv'); reg=read_csv(source/'regional_metrics.csv')
        rows.extend(dict(r,candidate=name) for r in metrics)
        regional.extend(dict(r,candidate=name) for r in reg)
        data[name]={r['label']:r for r in metrics if r['stratum']=='all'}
        regions[name]={(r['region_start'],r['label']):r for r in reg if r['stratum']=='all'}
        bundle=Path(entry['bundle']); metadata=json.loads((bundle/'metadata.json').read_text())
        models.append(dict(entry,metadata=str(bundle/'metadata.json'),
                           model_sha256=metadata['artifact_sha256'],
                           metadata_sha256=hashlib.file_digest(open(bundle/'metadata.json','rb'),'sha256').hexdigest(),
                           threshold_sha256=hashlib.file_digest(open(entry['thresholds'],'rb'),'sha256').hexdigest()))
        target=out/name; target.mkdir()
        shutil.copyfile(entry['thresholds'],target/'thresholds.json')
        shutil.copyfile(bundle/'metadata.json',target/'metadata.json')
        shutil.copyfile(source/'runtime.json',target/'assessment_runtime.json')
        history=bundle/'training_history.csv'
        if history.exists(): shutil.copyfile(history,target/'training_history.csv')
        for r in data[name].values():
            summary.append(dict(candidate=name,label=r['label'],precision=number(r,'precision'),
                                recall=number(r,'recall_all_annotated'),f1=number(r,'f1_all_annotated'),
                                unmatched_per_mb=number(r,'false_positives_per_genomic_mb')))
    for filename,values in [('metrics.csv',rows),('regional_metrics.csv',regional),('summary.csv',summary)]:
        with (out/filename).open('w',newline='') as handle:
            writer=csv.DictWriter(handle,list(values[0])); writer.writeheader(); writer.writerows(values)
    verdict={}
    for name,candidate in data.items():
        if name.startswith('baseline'): continue
        seed=int(name.rsplit('s',1)[1]); ref=f'baseline_s{seed}'
        verdict[name]=gates(data[ref],candidate,regions[ref],regions[name],repeat=seed==73)
    (out/'gates.json').write_text(json.dumps(verdict,indent=2)+'\n')
    (out/'models.json').write_text(json.dumps(models,indent=2)+'\n')
    for name,values in data.items():
        print(name,'mean F1',statistics.mean(number(r,'f1_all_annotated') for r in values.values()))
    print(json.dumps(verdict,indent=2))
    # Timing gates remain explicit: the runner records first triplicates only.
    # A repeated >10% slowdown cannot be waived by this quality-only exporter.
    index={str(p):{'bytes':p.stat().st_size,'sha256':hashlib.file_digest(open(p,'rb'),'sha256').hexdigest()}
           for p in root.rglob('*') if p.is_file()}
    (out/'artifact_index.json').write_text(json.dumps(index,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path); parser.add_argument('output',type=Path)
    args=parser.parse_args(); main(args.root,args.output)
