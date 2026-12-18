"""Saved-artifact interval evaluation, exhaustive AP and pre-assessment freezing."""
import argparse
from contextlib import closing
from datetime import datetime, timezone
import json
import hashlib
from pathlib import Path
import time

from Bio import SeqIO
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
import torch

from models import load_artifact
from scanner import scan
from prepare import ROOT, FASTA, PANELS
from train import synchronize
from train_cnn import file_sha256
from scan_cnn import Interval, peak_process_memory_mib
import evaluate_intervals as legacy


class Sink:
    """Discard per-call CSVs while reusing the existing exact-coordinate evaluator."""
    def writerow(self,row):
        pass


def identities(path):
    """Hash checkpoint and contract together, not just a trial name."""
    return {str(p):file_sha256(p) for p in Path(path).iterdir() if p.is_file()}


def average_precisions(scores,sites):
    """Calculate exhaustive AP over eligible strand-positions, not sampled windows."""
    rows=[]
    keys=list(zip(scores.chrom,scores.strand,scores.position))
    for label in ('donor','acceptor'):
        truth=np.fromiter(((*k,label) in sites for k in keys),dtype=bool,count=len(keys))
        for stratum in ('all','canonical','noncanonical'):
            mask=np.ones(len(truth),dtype=bool) if stratum=='all' else scores[f'{label}_canonical'].eq(stratum=='canonical').to_numpy()
            y=truth[mask]
            rows.append({'label':label,'stratum':stratum,'exhaustive_average_precision':float(average_precision_score(y,scores[f'score_{label}'].to_numpy()[mask])) if 0<int(y.sum())<len(y) else None,
                         'shared_eligible_strand_positions':int(mask.sum()),'eligible_reference_sites':int(y.sum())})
    return rows


def panel(trial,name,device):
    """Evaluate one fixed panel through a checked saved experimental artifact."""
    destination=ROOT/f'scans/{trial.name}/{name}'
    destination.mkdir(parents=True,exist_ok=False)
    model,info=load_artifact(trial/'artifact',device)
    data_manifest=json.loads((ROOT/'data/manifest.json').read_text())
    assert info['config']['data_manifest_sha256']==file_sha256(ROOT/'data/manifest.json')
    if info['length']==510:
        assert info['config']['long_context_manifest_sha256']==file_sha256(ROOT/'data_long510/manifest.json')
    assert file_sha256(FASTA)==data_manifest['inputs'][str(FASTA)]
    assert file_sha256(ROOT/'data/sites.csv')==data_manifest['outputs'][str(ROOT/'data/sites.csv')]
    chrom,start,end=PANELS[name]
    role='test' if name=='assessment' else 'validation'
    assert chrom in data_manifest['historical_provenance']['split_assignments'][role]
    intervals=[Interval(chrom,start,end,s) for s in ('+','-')]
    with closing(SeqIO.index(str(FASTA),'fasta')) as genome:
        radius=(info['length'] or 320)//2
        sites,input_counts=legacy.read_reference_sites(ROOT/'data/sites.csv',intervals,genome,radius)
        sequence=str(genome[chrom].seq).upper()
    began=time.monotonic()
    scores,coverage=scan(model,info,sequence,chrom,start,end,device)
    synchronize(device)
    seconds=time.monotonic()-began
    scores['interval_id']=np.where(scores.strand.eq('+'),1,2)
    scores['donor_candidate']=1; scores['acceptor_candidate']=1
    scores['donor_canonical']=scores.donor_canonical.astype(int)
    scores['acceptor_canonical']=scores.acceptor_canonical.astype(int)
    scores.to_csv(destination/'scores.csv',index=False)
    summary={'requested_genomic_bases':end-start+1,'requested_strand_bases':2*(end-start+1),
             'scorable_strand_bases':len(scores),'fraction_scorable_sent_to_cnn':1.,
             'scan_seconds':seconds,'peak_process_rss_mib':peak_process_memory_mib()}
    if name=='tune':
        policy=legacy.select_strategy_thresholds(destination/'scores.csv',sites,.90,.90)
        policy={'balanced':policy['balanced'],'sensitive':policy['sensitive'],
                '_contract':'cnn-splice-experimental-thresholds-v1',
                '_model_sha256':file_sha256(trial/'artifact/model.ts'),
                '_metadata_sha256':file_sha256(trial/'artifact/metadata.json')}
        (destination/'thresholds.json').write_text(json.dumps(policy,indent=2)+'\n')
    else:
        from scan import load_policy
        policy=load_policy(destination.parent/'tune/thresholds.json',trial/'artifact')
    metrics=[]
    for profile in ('balanced','sensitive'):
        for row in legacy.assess_predictions(destination/'scores.csv',sites,policy[profile],'exhaustive',profile,summary,Sink(),Sink()):
            row['unmatched_per_genomic_kb']=row['false_positives_per_genomic_mb']/1000 if row['false_positives_per_genomic_mb'] is not None else None
            row.update(model=trial.name,panel=name)
            metrics.append(row)
    pd.DataFrame(metrics).to_csv(destination/'metrics.csv',index=False)
    pd.DataFrame(average_precisions(scores,sites)).to_csv(destination/'average_precision.csv',index=False)
    (destination/'provenance.json').write_text(json.dumps({'panel':PANELS[name],'context':f'full original reference record; {2*radius}-base eligibility',
                     'coverage':coverage,'input_site_counts':input_counts,'summary':summary,
                     'artifact_identity':identities(trial/'artifact'),'threshold_sha256':file_sha256(destination.parent/'tune/thresholds.json'),
                     'prior_exposure':'Previously consulted development chromosome, not independent test',
                     'device':str(device),'batch_size':128 if info['length'] else 1,'anchor_batch_argument':128,'dense_core':1024,'cpu_threads':1},indent=2)+'\n')
    print(trial.name,name,seconds,coverage,flush=True)


def freeze(trials):
    """Freeze all candidate artifacts, tuning policies, ranking and assessment inputs."""
    rows=[]
    shared_positions={}
    for panel_name in ('tune','select'):
        digests={}
        for trial in trials:
            positions=pd.read_csv(ROOT/f'scans/{trial.name}/{panel_name}/scores.csv',usecols=['chrom','strand','position'])
            digests[trial.name]=hashlib.sha256(positions.to_csv(index=False).encode()).hexdigest()
        assert len(set(digests.values()))==1, 'Native policies differ: shared-position analysis required before comparative selection'
        shared_positions[panel_name]=digests
    for trial in trials:
        result=json.loads((trial/'result.json').read_text())
        metrics=pd.read_csv(ROOT/f'scans/{trial.name}/select/metrics.csv')
        m=metrics[(metrics.profile=='balanced')&(metrics.stratum=='all')].set_index('label')
        row={'trial':trial.name,'artifact':str(trial/'artifact'),'artifact_identity':identities(trial/'artifact'),
             'config':json.loads((trial/'config.json').read_text()),'result':result,
             'thresholds':str(ROOT/f'scans/{trial.name}/tune/thresholds.json'),
             'threshold_sha256':file_sha256(ROOT/f'scans/{trial.name}/tune/thresholds.json'),
             'mean_selection_f1':float(m.f1_all_annotated.mean()),
             'class_selection_f1':m.f1_all_annotated.to_dict(),'class_selection_recall':m.recall_all_annotated.to_dict()}
        rows.append(row)
    baseline=next(r for r in rows if r['trial']=='residual_s42')
    eligible=[r for r in rows if r['result']['seed']==42 and r['trial']!='residual_s42' and all(r['class_selection_f1'][label]>=baseline['class_selection_f1'][label]-.02 for label in ('donor','acceptor'))]
    strongest=max(eligible,key=lambda r:r['mean_selection_f1'])['trial'] if eligible else None
    for row in rows:
        row['higher_compute_validation_quality_gate']=bool(row['mean_selection_f1']>=baseline['mean_selection_f1']+.01 and
            all(row['class_selection_recall'][label]>=baseline['class_selection_recall'][label]-.02 for label in ('donor','acceptor')))
        timing=ROOT/f'timings/{row["trial"]}_mps.json'
        row['mps_timing_identity']={str(timing):file_sha256(timing)} if timing.exists() else None
    qualified=[r['trial'] for r in sorted(eligible,key=lambda r:-r['mean_selection_f1']) if r['higher_compute_validation_quality_gate']]
    midpoint=Path('experiments/model_comparison_v005/midpoint.md')
    selection={'frozen_utc':datetime.now(timezone.utc).isoformat(),'representative_seed':42,'candidates':rows,
               'shared_eligible_position_sha256':shared_positions,
               'strongest_eligible_candidate':strongest,'option_quality_qualified_candidates':qualified,
               'strongest_option_candidate':qualified[0] if qualified else None,'ranking':'validation selection mean balanced F1; neither class loss >.02',
               'assessment':PANELS['assessment'],'assessment_status':'frozen development assessment, prior exposure',
               'data_manifest_sha256':file_sha256(ROOT/'data/manifest.json'),'plan_sha256':file_sha256('experiments/model_comparison_v005/plan.md'),
               'amendment_sha256':file_sha256('experiments/model_comparison_v005/amendment_510.md'),
               'midpoint_sha256':file_sha256(midpoint) if midpoint.exists() else None,
               'source_sha256':{str(p):file_sha256(p) for p in Path('experiments/model_comparison_v005').iterdir() if p.suffix in ('.py','.sh')}}
    with (ROOT/'selection_manifest.json').open('x') as handle:
        json.dump(selection,handle,indent=2); handle.write('\n')
    print('frozen',strongest,flush=True)


def main():
    """Never assess before a hash-verified manifest; never tune on assessment."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['validation','freeze','assessment'],required=True)
    parser.add_argument('--trials',nargs='*')
    parser.add_argument('--device',default='mps',choices=['mps','cpu'])
    args=parser.parse_args()
    torch.set_num_threads(1)
    trials=[p.parent for p in sorted((ROOT/'trials').glob('*/result.json'))]
    if args.trials:
        if not set(args.trials)<={p.name for p in trials}: raise ValueError('Requested trial is not a completed screen')
        trials=[p for p in trials if p.name in args.trials]
    if args.stage=='validation':
        for trial in trials:
            for name in ('tune','select'):
                panel(trial,name,args.device)
    elif args.stage=='freeze':
        freeze(trials)
    else:
        selection=json.loads((ROOT/'selection_manifest.json').read_text())
        assert file_sha256(ROOT/'data/manifest.json')==selection['data_manifest_sha256']
        assert PANELS['assessment']==selection['assessment']
        assert file_sha256('experiments/model_comparison_v005/plan.md')==selection['plan_sha256']
        assert file_sha256('experiments/model_comparison_v005/amendment_510.md')==selection['amendment_sha256']
        if selection.get('midpoint_sha256'):
            assert file_sha256('experiments/model_comparison_v005/midpoint.md')==selection['midpoint_sha256']
        assert all(file_sha256(path)==value for path,value in selection['source_sha256'].items())
        if args.trials and not set(args.trials)<={r['trial'] for r in selection['candidates']}:
            raise ValueError('Requested trial was not frozen for assessment')
        for row in selection['candidates']:
            trial=ROOT/'trials'/row['trial']
            if args.trials and trial.name not in args.trials:
                continue
            assert json.loads((trial/'config.json').read_text())==row['config']
            assert identities(trial/'artifact')==row['artifact_identity']
            assert file_sha256(row['thresholds'])==row['threshold_sha256']
            panel(trial,'assessment',args.device)


if __name__=='__main__':
    main()
