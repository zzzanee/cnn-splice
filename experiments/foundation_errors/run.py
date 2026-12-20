"""F02 tune-only score averaging and shared-error replay."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]
sys.path.insert(0,str(HERE))
from diagnostic import aligned_mean, query_masks, overlap_counts
spec=importlib.util.spec_from_file_location('f02_f01',BASE/'experiments/foundation_evaluation/run.py')
f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)
s,c,v,np,pd=f.s,f.c,f.v,f.np,f.pd
ROOT=BASE/'results/foundation_errors'
MEMBERS=('42','73','101','mean3')
LENGTHS=(0,1000,2000,10000)


def check_parent():
    p=BASE/'experiments/foundation_evaluation'
    completed=json.loads((p/'completion.json').read_text())
    assert completed['completed'] and completed['within_deadline']
    for path,h in completed['output_sha256'].items():assert c.file_sha256(path)==h,path
    r=json.loads((p/'recipe.json').read_text())
    assert r['decision']=='retain' and r['status']=='completed'
    return f.check_verification()


def members(m,role,region):
    arrays=[v.arrays(m['paths'][str(seed)]['incumbent'],role,region) for seed in v.SEEDS]
    return dict(zip(MEMBERS,arrays+[aligned_mean(arrays)]))


def calibrate():
    m=check_parent()
    assert not (HERE/'policy_freeze.json').exists(),'Never overwrite completed tune freeze'
    parts=[members(m,'tune',j)['mean3'] for j in range(3)]
    policy=c.calibrate(c.concat(parts))
    path=ROOT/'ensemble_policy.json'
    c.dump(path,dict(stage='foundation_errors',procedure='unchanged per-class pooled tune max-F1/highest-threshold tie and existing recall targets',
        members=list(v.SEEDS),weights=[1/3]*3,thresholds=policy,calibration_role='tune',calibration_panels=c.PANELS['tune'],
        parent_recipe_sha256=c.file_sha256(f.HERE/'recipe.json'),created_epoch=time.time(),
        source_scores={str(Path(m['paths'][str(seed)]['incumbent']['evaluation'])/f'tune_{j}.npz'):
            c.file_sha256(Path(m['paths'][str(seed)]['incumbent']['evaluation'])/f'tune_{j}.npz') for seed in v.SEEDS for j in range(3)}))
    source=[HERE/'run.py',HERE/'diagnostic.py',HERE/'test_diagnostic.py',HERE/'plan.md']
    c.dump(HERE/'policy_freeze.json',dict(created_epoch=time.time(),policy_path=str(path),policy_sha256=c.file_sha256(path),
        source_sha256={str(p):c.file_sha256(p) for p in source},parent_recipe_sha256=c.file_sha256(f.HERE/'recipe.json')))
    print('tune policy frozen',policy,flush=True)


def frozen():
    m=check_parent();freeze=json.loads((HERE/'policy_freeze.json').read_text())
    assert c.file_sha256(freeze['policy_path'])==freeze['policy_sha256']
    for p,h in freeze['source_sha256'].items():assert c.file_sha256(p)==h,p
    policies={str(seed):v.policy(m['paths'][str(seed)]['incumbent']) for seed in v.SEEDS}
    policies['mean3']=json.loads(Path(freeze['policy_path']).read_text())['thresholds']
    return m,policies,freeze


def metric_rows(a,policy,meta,bases,totals):
    rows=[]
    for i,label in enumerate(c.LABELS):
        for stratum in ('all','canonical','noncanonical'):
            keep=np.ones(len(a['position']),bool) if stratum=='all' else a['canonical'][:,i]==(stratum=='canonical')
            ranking=f.ranking(a['truth'][:,i],a['scores'][:,i],a['position'],a['strand'],keep)
            for profile in v.PROFILES:
                op=s.operating(a['truth'][keep,i],a['scores'][keep,i],policy[profile][label])
                if not op['reference_sites']:
                    op['precision']=None
                total=int(totals[i]) if stratum=='all' else None
                rows.append(dict(**meta,label=label,stratum=stratum,profile=profile,ap=ranking['ap'],
                    top_k_hits=ranking['top_k_hits'],top_k_hit_rate=ranking['top_k_hit_rate'],**op,
                    unmatched_per_genomic_kb=op['unmatched']/(bases/1000),requested_strand_positions=2*bases,
                    reference_coverage=len(a['position'])/(2*bases),all_annotated_sites=total,
                    recall_all_annotated=op['tp']/total if total else None,
                    excluded_annotations=total-op['reference_sites'] if total is not None else None))
    return rows


def evaluate():
    m,policies,freeze=frozen();rows=[]
    c.dump(ROOT/'evaluation_started.json',dict(started_epoch=time.time(),policy_freeze_epoch=freeze['created_epoch'],policy_sha256=freeze['policy_sha256']))
    for role in v.ROLES:
        parts={length:{name:[] for name in MEMBERS} for length in LENGTHS};totals=np.zeros(2,dtype=int)
        for region,(start,_) in enumerate(c.PANELS[role]):
            mm=members(m,role,region);totals+=mm['42']['truth'].sum(0)
            for length in LENGTHS:
                for name,a in mm.items():
                    keep=np.ones(len(a['position']),bool) if length==0 else query_masks(a['position'],a['strand'],start,length)[0]
                    aa={k:val[keep] for k,val in a.items()};parts[length][name].append(aa)
                    rows.extend(metric_rows(aa,policies[name],dict(role=role,region=region,length=length,model=name),200000,a['truth'].sum(0)))
        for length in LENGTHS:
            for name,pp in parts[length].items():
                a=c.concat(pp)
                rows.extend(metric_rows(a,policies[name],dict(role=role,region='pooled',length=length,model=name),600000,totals))
        pd.DataFrame(rows).to_csv(HERE/'scorecard.csv',index=False)
        c.dump(ROOT/'evaluation_status.json',dict(last_role=role,rows=len(rows),policy_sha256=freeze['policy_sha256']))
        print('ensemble evaluated',role,len(rows),flush=True)
    df=pd.DataFrame(rows);base=df[(df.region=='pooled')&(df.stratum=='all')]
    comparison=[]
    for (role,length,label,profile),group in base.groupby(['role','length','label','profile']):
        mean=group[group.model=='mean3'].iloc[0]
        for control in ('42','73','101','member_metric_mean'):
            controls=group[group.model.isin(['42','73','101'])]
            ctrl=controls.mean(numeric_only=True) if control=='member_metric_mean' else group[group.model==control].iloc[0]
            comparison.append(dict(role=role,length=length,label=label,profile=profile,control=control,
                **{k+'_delta':float(mean[k]-ctrl[k]) for k in ('ap','top_k_hit_rate','precision','recall','f1','tp','unmatched')}))
    pd.DataFrame(comparison).to_csv(HERE/'comparisons.csv',index=False)


def errors():
    m,policies,freeze=frozen();rows=[];examples=[]
    for role in v.ROLES:
        for region,(start,_) in enumerate(c.PANELS[role]):
            mm=members(m,role,region);a=mm['42']
            for length in (1000,2000,10000):
                short,long,distance=query_masks(a['position'],a['strand'],start,length)
                for i,label in enumerate(c.LABELS):
                    calls=np.stack([mm[str(seed)]['scores'][:,i]>=policies[str(seed)]['balanced'][label] for seed in v.SEEDS],axis=1)
                    y=a['truth'][:,i];canonical=a['canonical'][:,i]
                    groups=[('all','all','all',np.ones(len(y),bool))]
                    for motif,mo in [('canonical',canonical),('noncanonical',~canonical)]:
                        for context,co in [('unscored_short',~short),('short_only',short&~long),('long_eligible',long)]:
                            for end,ee in [('<160',distance<160),('160-639',(distance>=160)&(distance<640)),('>=640',distance>=640)]:
                                groups.append((motif,context,end,mo&co&ee))
                    for motif,context,end,keep in groups:
                        if not keep.any():continue
                        counts=overlap_counts(y[keep],calls[keep],short[keep])
                        rows.append(dict(role=role,region=region,length=length,label=label,motif=motif,context=context,
                            distance_to_half_open_query_boundary=end,**counts))
                    if length==10000:
                        scores=np.stack([mm[str(seed)]['scores'][:,i] for seed in v.SEEDS],axis=1)
                        support=calls.sum(1)
                        for group,keep in [('shared_high_confidence_unmatched',short&~y&(support==3)&(scores.min(1)>=.99)),
                                           ('seed_discordant',short&(support>0)&(support<3)&(scores.max(1)>=.99))]:
                            ids=np.flatnonzero(keep)
                            order=np.lexsort((a['strand'][ids],a['position'][ids],-scores[ids].max(1)))[:20]
                            for idx in ids[order]:
                                examples.append(dict(role=role,region=region,label=label,group=group,position=int(a['position'][idx]),
                                    strand='-' if a['strand'][idx] else '+',annotated=bool(y[idx]),canonical=bool(canonical[idx]),
                                    distance_to_half_open_query_boundary=int(distance[idx]),context='long_eligible' if long[idx] else 'short_only',
                                    calling_seeds=int(support[idx]),**{f'score_s{seed}':float(scores[idx,j]) for j,seed in enumerate(v.SEEDS)}))
            c.dump(HERE/'overlap.json',rows)
            pd.DataFrame(examples).to_csv(HERE/'high_confidence_examples.csv',index=False)
            c.dump(ROOT/'error_status.json',dict(last_role=role,last_region=region,rows=len(rows),examples=len(examples)))
            print('error overlap',role,region,flush=True)
    flat=[]
    for r in rows:
        scalar={k:v for k,v in r.items() if not isinstance(v,list)}
        for group in ('annotation_by_recovered_seeds','unmatched_by_calling_seeds'):
            denom=sum(r[group])
            for n,count in enumerate(r[group]):
                flat.append(dict(**scalar,group=group,seeds=n,count=count,denominator=denom,rate=count/denom if denom else None))
    pd.DataFrame(flat).to_csv(HERE/'overlap.csv',index=False)


if __name__=='__main__':
    s.torch.set_num_threads(1)
    p=argparse.ArgumentParser();p.add_argument('action',choices=['calibrate','evaluate','errors']);a=p.parse_args()
    globals()[a.action]()
