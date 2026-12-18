"""Export compact, null-safe evidence from completed and incomplete local trials."""
import json
import math
from pathlib import Path
from datetime import datetime,timezone

import numpy as np
import pandas as pd

from prepare import ROOT,PANELS
from train_cnn import file_sha256

HERE=Path(__file__).resolve().parent
NAMES={'residual_s42':'Residual control','attention_s42':'Residual + local attention',
       'dense_residual_s42':'Dense residual','unet_s42':'1D U-Net','splicebert_s42':'SpliceBERT frozen /320',
       'transformer_s42':'DNA Transformer','splicebert510_s42':'SpliceBERT frozen /510 (supplement)'}


def clean(value):
    """Convert missing/nonfinite metrics to JSON null, never invented zeros."""
    if isinstance(value,dict): return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return [clean(v) for v in value]
    if isinstance(value,np.generic): value=value.item()
    if isinstance(value,float) and not math.isfinite(value): return None
    return value


def table(path):
    """Read a completed metric table; absent measurements remain unavailable."""
    return clean(pd.read_csv(path).to_dict('records')) if path.exists() else None


def number(value,digits=4):
    """Format missing values visibly rather than claiming a zero measurement."""
    return 'null' if value is None else f'{value:.{digits}f}'


def main():
    """Write one primary row per required model plus the authorized510 supplement."""
    records=[]
    entries=[(ROOT,trial,name) for trial,name in NAMES.items()]
    for trial,name in [('residual_s42','Residual / full matched'),('attention_s42','Local attention / full interrupted'),('attention_retry_s42','Local attention / full recovery retry')]:
        if (ROOT/f'full_matched/trials/{trial}').exists(): entries.append((ROOT/'full_matched',trial,name))
    for run_root,trial_name,name in entries:
        trial=run_root/'trials'/trial_name
        trial_key=trial_name if run_root==ROOT else 'full_matched/'+trial_name
        if not (trial/'result.json').exists():
            records.append({'trial':trial_key,'name':name,'status':'Real-data screen incomplete' if trial.exists() else 'Implemented/synthetic-only',
                            'configuration':json.loads((trial/'config.json').read_text()) if (trial/'config.json').exists() else None,
                            'partial_history':table(trial/'history.csv'),'saved_checkpoint':str(trial/'best.pt') if (trial/'best.pt').exists() else None})
            continue
        result=json.loads((trial/'result.json').read_text())
        config=json.loads((trial/'config.json').read_text())
        artifact=trial/'artifact'
        info=json.loads((artifact/'metadata.json').read_text())
        panels={}
        for panel in PANELS:
            path=run_root/f'scans/{trial_name}/{panel}'
            panels[panel]={'metrics':table(path/'metrics.csv'),'average_precision':table(path/'average_precision.csv'),
                           'provenance':json.loads((path/'provenance.json').read_text()) if (path/'provenance.json').exists() else None}
        timings={}
        for device in ('cpu','mps'):
            path=run_root/f'timings/{trial_name}_{device}.json'
            timings[device]=json.loads(path.read_text()) if path.exists() else None
        final_complete=all((run_root/f'scans/{trial_name}/assessment/{filename}').exists() for filename in ('metrics.csv','average_precision.csv','provenance.json'))
        records.append({'trial':trial_key,'name':name,'required':run_root==ROOT and trial_name!='splicebert510_s42',
                        'evaluation_root':str(run_root),'cohort_group':'screen' if run_root==ROOT else 'full matched',
                        'status':'Finalist evaluated' if final_complete else 'Real-data screen complete',
                        'fit':result,'configuration':config,'artifact':str(artifact),
                        'artifact_identity':{p.name:file_sha256(p) for p in artifact.iterdir() if p.is_file()},
                        'input_bases':config['input_bases'],'dense_scored_core':config['scored_core'],'grid':info['grid'],'halo':info['halo'],
                        'validation_diagnostic_scope':'dense chunk scored positions' if info['length'] is None else 'sampled anchored windows' if run_root==ROOT else 'full-cohort anchored windows',
                        'validation_diagnostic_per_class':table(trial/'validation_per_class.csv'),
                        'validation_policy':json.loads((run_root/f'scans/{trial_name}/tune/thresholds.json').read_text()) if (run_root/f'scans/{trial_name}/tune/thresholds.json').exists() else None,
                        'continuous':panels,'timings':timings})
    repeats=[]
    for path in sorted((ROOT/'trials').glob('*/result.json')):
        if path.parent.name in NAMES: continue
        repeats.append({'trial':path.parent.name,'result':json.loads(path.read_text()),
                        'configuration':json.loads(path.with_name('config.json').read_text()),
                        'validation_per_class':table(path.with_name('validation_per_class.csv')),
                        'continuous_selection':table(ROOT/f'scans/{path.parent.name}/select/metrics.csv')})
    payload=clean({'generated_utc':datetime.now(timezone.utc).isoformat(),'models':records,'additional_seeds':repeats,
                   'selection':json.loads((ROOT/'selection_manifest.json').read_text()) if (ROOT/'selection_manifest.json').exists() else None,
                   'data_manifest':json.loads((ROOT/'data/manifest.json').read_text()),
                   'full_matched_manifest':json.loads((ROOT/'full_matched/data/manifest.json').read_text()) if (ROOT/'full_matched/data/manifest.json').exists() else None,
                   'full_matched_selection':json.loads((ROOT/'full_matched/selection_manifest.json').read_text()) if (ROOT/'full_matched/selection_manifest.json').exists() else None,
                   'long510_manifest':json.loads((ROOT/'data_long510/manifest.json').read_text()) if (ROOT/'data_long510/manifest.json').exists() else None})
    (HERE/'results.json').write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    flat=[]
    for record in records:
        row={k:record.get(k) for k in ('trial','name','required','status','cohort_group','input_bases','dense_scored_core','grid','halo','artifact','validation_diagnostic_scope')}
        for key in ('seed','batch_size','device','cpu_threads','optimizer','learning_rate'):
            row[key]=record.get('configuration',{}).get(key)
        row['dtype']='float32'
        for diagnostic in record.get('validation_diagnostic_per_class') or []:
            row[f'diagnostic_{diagnostic["class"]}_AP']=diagnostic['average_precision']
        fit=record.get('fit',{})
        for key in ('parameters','trainable_parameters','epochs_completed','best_epoch','updates','training_examples_seen','training_scored_bases_seen','training_seconds','cache_seconds','validation_macro_f1'):
            row[key]=fit.get(key)
        for panel in ('select','assessment'):
            details=record.get('continuous',{}).get(panel,{})
            provenance=details.get('provenance') or {}
            for key,value in (provenance.get('coverage') or {}).items(): row[f'{panel}_coverage_{key}']=value
            for metric in details.get('metrics') or []:
                if metric['stratum']=='all':
                    prefix=panel if metric['profile']=='balanced' else panel+'_r90'
                    for key in ('threshold','precision','recall_all_annotated','f1_all_annotated','unmatched_per_genomic_kb','annotated','scorable_annotated'):
                        row[f'{prefix}_{metric["label"]}_{key}']=metric[key]
            for ap in details.get('average_precision') or []:
                if ap['stratum']=='all': row[f'{panel}_{ap["label"]}_AP']=ap['exhaustive_average_precision']
        for device in ('cpu','mps'):
            timing=record.get('timings',{}).get(device) or {}
            for query in timing.get('queries',[]):
                length=query['length']; row[f'{device}_{length}_seconds']=query.get('median_seconds')
                row[f'{device}_{length}_scored_strand_positions']=(query.get('coverage') or {}).get('scored_strand_positions')
        flat.append(clean(row))
    pd.DataFrame(flat).to_csv(HERE/'results.csv',index=False)
    lines=['# Measured model table','',
           'Status refers to this study, not biological validation. Original matched screens,510 supplement and full-cohort follow-up are separate budgets; compare full residual only with full attention. `null` means unavailable.', '',
           '| Model | Status | Params / trainable | Validation diagnostic F1 | Selection AP D / A | Selection F1 D / A | Final AP D / A | Final F1 D / A | MPS10kb s | CPU10kb s |',
           '|---|---|---:|---:|---|---|---|---|---:|---:|']
    for r in flat:
        def pair(prefix,suffix): return ' / '.join(number(r.get(f'{prefix}_{label}_{suffix}')) for label in ('donor','acceptor'))
        lines.append('| '+' | '.join([r['name'],r['status'],f"{r.get('parameters') if r.get('parameters') is not None else 'null'} / {r.get('trainable_parameters') if r.get('trainable_parameters') is not None else 'null'}",number(r.get('validation_macro_f1')),
            pair('select','AP'),pair('select','f1_all_annotated'),pair('assessment','AP'),pair('assessment','f1_all_annotated'),
            number(r.get('mps_10000_seconds'),3),number(r.get('cpu_10000_seconds'),3)])+' |')
    lines+=['','Diagnostic F1 for the dense pair is over65,536 natural-prevalence scored positions, not the12,000 balanced sampled-window validation rows. Do not compare those diagnostic columns as equal tasks.',
            'Final assessment is previously exposed chromosome-V development data. AP is exhaustive over eligible strand-positions; P/FP are annotation-relative. Full thresholds,90%-recall results, strata, coverage, timings and paths are in results.json / results.csv.','']
    (HERE/'measured_table.md').write_text('\n'.join(lines))
    assert len(records)>=7 and all(r.get('fit',{}).get('updates',0)>0 for r in records if r['status'] in ('Real-data screen complete','Finalist evaluated'))
    assert all(r.get('fit',{}).get('validation_examples_or_positions',0)>0 for r in records if r['status'] in ('Real-data screen complete','Finalist evaluated'))
    print('wrote results.json, results.csv, measured_table.md',flush=True)


if __name__=='__main__':
    main()
