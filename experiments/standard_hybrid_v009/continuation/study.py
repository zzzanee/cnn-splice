"""v009b: tune-only calibration freeze, then frozen replay with A/B mandatory."""
import argparse
from collections import defaultdict
import importlib.util
import json
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
PARENT=HERE.parent
sys.path.insert(0,str(PARENT))
spec=importlib.util.spec_from_file_location('v009b_parent_run',PARENT/'run.py')
v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)
c,np,pd,torch=v.c,v.np,v.pd,v.torch
BASE=v.BASE
ROOT=BASE/'results/standard_hybrid_v009/continuation'
PROCEDURES=('baseline','region_macro_f1','region_plateau005','region_minimax_f1')
SCANNERS=('incumbent','matched','hybrid','matched_hybrid')
COMPARISONS=(('A','incumbent','hybrid'),('B','matched','matched_hybrid'),('C','matched','hybrid'))


def manifest():return json.loads((HERE/'manifest.json').read_text())


def check():
    m=manifest()
    for p,h in m['source_hashes'].items():assert c.file_sha256(p)==h,(p,'source changed')
    v.check_frozen()
    return m


def prepare():
    assert not (HERE/'manifest.json').exists(),'Never overwrite this freeze'
    parent=v.check_frozen()
    completion=json.loads((PARENT/'completion.json').read_text())
    for name,h in completion['final_output_sha256'].items():assert c.file_sha256(PARENT/name)==h
    protected={}
    for directory in (PARENT,v.ROOT):
        for p in directory.rglob('*'):
            if p.is_file() and 'continuation' not in p.relative_to(directory).parts and '__pycache__' not in p.parts:
                protected[str(p)]=c.file_sha256(p)
    protected.update(parent['protected_hashes'])
    sources=list(HERE.glob('*.py'))+[HERE/'plan.md',HERE/'clock.json']
    c.dump(HERE/'manifest.json',dict(stage='standard_hybrid_v009b',created_epoch=time.time(),
        parent_manifest_sha256=c.file_sha256(PARENT/'manifest.json'),parent_recipe_sha256=c.file_sha256(PARENT/'recipe.json'),
        source_hashes={str(p):c.file_sha256(p) for p in sources},protected_hashes=protected,
        paths=parent['paths'],procedures=PROCEDURES,panels=parent['panels'],crop_offsets=parent['crop_offsets'],
        original_exposure='Known v007/v009 development outcomes; outcome-informed exploratory continuation',
        mandatory_comparisons=['A','B'],diagnostic_comparisons=['C']))
    print('verified/frozen',len(protected),'original files',flush=True)


def operating(y,score,threshold):
    y=np.asarray(y,bool);score=np.asarray(score)
    call=score>=threshold;tp=int(np.sum(call&y));fp=int(np.sum(call&~y));n=int(y.sum())
    return dict(tp=tp,unmatched=fp,reference_sites=n,eligible_positions=len(y),
                precision=tp/(tp+fp) if tp+fp else None,recall=tp/n if n else None,
                f1=2*tp/(tp+fp+n) if n else None,threshold=float(threshold))


def fit_thresholds(parts):
    """Three transparent region-aware balanced rules; tune inputs only."""
    scores=np.concatenate([x[1] for x in parts]);truth=np.concatenate([x[0] for x in parts])
    region=np.concatenate([np.full(len(x[0]),i,dtype=np.uint8) for i,x in enumerate(parts)])
    assert len(parts)>0 and all(np.any(y) for y,_ in parts)
    order=np.argsort(-scores,kind='stable');s=scores[order];y=truth[order];r=region[order]
    ends=np.flatnonzero(np.r_[s[:-1]!=s[1:],True]);thresholds=s[ends]
    f=[]
    for i,(yy,_) in enumerate(parts):
        tp=np.cumsum((r==i)&y,dtype=np.int64)[ends]
        pred=np.cumsum(r==i,dtype=np.int64)[ends]
        f.append(2*tp/(pred+int(yy.sum())))
    f=np.stack(f);macro=f.mean(0);worst=f.min(0)
    best=np.flatnonzero(macro==macro.max())[0]
    plateau=np.flatnonzero(macro>=macro.max()-.005)[-1]
    valid=worst==worst.max();best_mean=macro[valid].max()
    minimax=np.flatnonzero(valid&(macro==best_mean))[0]
    # Reproduce sklearn's exact maximum-F1/highest-threshold tie rule for baseline.
    base=c.thresholds(truth,scores)['balanced']
    return dict(baseline=base,region_macro_f1=float(thresholds[best]),
                region_plateau005=float(thresholds[plateau]),region_minimax_f1=float(thresholds[minimax]))


def calibrate():
    m=check();assert not (HERE/'policy_selection.json').exists(),'No refitting after evaluation'
    policies={};fold_rows=[];threshold_rows=[];region_transfer=[]
    for seed,entries in m['paths'].items():
        policies[seed]={}
        for name,entry in entries.items():
            data=[v.arrays(entry,'tune',j) for j in range(3)]
            inherited=v.policy(entry);policies[seed][name]={}
            fits={label:fit_thresholds([(a['truth'][:,i],a['scores'][:,i]) for a in data]) for i,label in enumerate(c.LABELS)}
            for i,label in enumerate(c.LABELS):
                assert fits[label]['baseline']==inherited['balanced'][label],(seed,name,label,'baseline mismatch')
            for procedure in PROCEDURES:
                pol=json.loads(json.dumps(inherited))
                for label in c.LABELS:pol['balanced'][label]=fits[label][procedure]
                policies[seed][name][procedure]=pol
                destination=ROOT/f'policies/{procedure}/{name}_s{seed}.json'
                c.dump(destination,dict(procedure=procedure,seed=int(seed),branch=name,thresholds=pol,
                    model_sha256=entry['model_sha256'],fit_role='tune only',original_policy_sha256=entry['policy_sha256'],
                    calibration_panel_hashes={str(Path(entry['evaluation'])/f'tune_{j}.npz'):c.file_sha256(Path(entry['evaluation'])/f'tune_{j}.npz') for j in range(3)}))
                for profile in v.PROFILES:
                    for label in c.LABELS:threshold_rows.append(dict(seed=int(seed),model=name,procedure=procedure,profile=profile,label=label,fit='pooled_tune',region=None,threshold=pol[profile][label]))
            for held in range(3):
                train=[a for j,a in enumerate(data) if j!=held]
                for i,label in enumerate(c.LABELS):
                    fitted=fit_thresholds([(a['truth'][:,i],a['scores'][:,i]) for a in train])
                    for procedure,threshold in fitted.items():
                        row=dict(seed=int(seed),model=name,label=label,procedure=procedure,heldout_region=held,
                                 **operating(data[held]['truth'][:,i],data[held]['scores'][:,i],threshold))
                        fold_rows.append(row)
                        threshold_rows.append(dict(seed=int(seed),model=name,procedure=procedure,profile='balanced',label=label,fit='leave_one_region_out',region=held,threshold=threshold))
            for source,a in enumerate(data):
                for i,label in enumerate(c.LABELS):
                    single=c.thresholds(a['truth'][:,i],a['scores'][:,i])
                    for profile,threshold in single.items():
                        threshold_rows.append(dict(seed=int(seed),model=name,procedure='single_region_diagnostic',profile=profile,label=label,fit='single_tune_region',region=source,threshold=threshold))
                        for target,b in enumerate(data):region_transfer.append(dict(seed=int(seed),model=name,label=label,source_region=source,target_region=target,profile=profile,**operating(b['truth'][:,i],b['scores'][:,i],threshold)))
            c.dump(ROOT/'calibration_incremental.json',dict(policies=policies,fold_rows=fold_rows))
            print('calibrated',seed,name,flush=True)
    def aggregate(rows):
        tp=sum(r['tp'] for r in rows);fp=sum(r['unmatched'] for r in rows);n=sum(r['reference_sites'] for r in rows)
        return dict(tp=tp,unmatched=fp,reference_sites=n,recall=tp/n,f1=2*tp/(tp+fp+n))
    selection=[]
    for procedure in PROCEDURES:
        failures=[];held=[r for r in fold_rows if r['procedure']==procedure]
        for seed in v.SEEDS:
            for name in ('incumbent','matched','long'):
                for label in c.LABELS:
                    select=lambda p:[r for r in fold_rows if r['seed']==seed and r['model']==name and r['label']==label and r['procedure']==p]
                    rows=select(procedure);baseline=select('baseline');a,b=aggregate(rows),aggregate(baseline)
                    for k in ('f1','recall'):
                        if a[k]<b[k]-.02:failures.append(f'{seed}/{name}/{label} pooled {k}')
                    if a['unmatched']>b['unmatched']*1.10:failures.append(f'{seed}/{name}/{label} pooled unmatched')
                    for ar,br in zip(rows,baseline):
                        assert ar['heldout_region']==br['heldout_region']
                        if ar['f1']<br['f1']-.03:failures.append(f'{seed}/{name}/{label}/region{ar["heldout_region"]} F1')
        selection.append(dict(procedure=procedure,eligible=not failures,failures=failures,mean_heldout_f1=float(np.mean([r['f1'] for r in held]))))
    eligible=[r for r in selection if r['eligible']];best=max(r['mean_heldout_f1'] for r in eligible)
    chosen=next(p for p in PROCEDURES if any(r['procedure']==p and r['eligible'] and r['mean_heldout_f1']>=best-.002 for r in selection))
    files={str(p):c.file_sha256(p) for p in (ROOT/'policies').rglob('*.json')}
    c.dump(HERE/'policy_selection.json',dict(frozen_epoch=time.time(),selection_data='tune LORO only; no new select/assessment evaluation yet',
        chosen_procedure=chosen,procedure_scores=selection,policy_files_sha256=files))
    c.dump(ROOT/'calibration.json',dict(policies=policies,fold_rows=fold_rows,thresholds=threshold_rows,region_transfer=region_transfer))
    pd.DataFrame(threshold_rows).to_csv(HERE/'thresholds.csv',index=False)
    pd.DataFrame(fold_rows).to_csv(HERE/'tune_loro.csv',index=False)
    pd.DataFrame(region_transfer).to_csv(HERE/'tune_region_transfer.csv',index=False)
    print('TUNE-ONLY CHOSEN',chosen,'scores',selection,flush=True)


def frozen_policies():
    selection=json.loads((HERE/'policy_selection.json').read_text())
    for p,h in selection['policy_files_sha256'].items():assert c.file_sha256(p)==h,(p,'policy freeze changed')
    return json.loads((ROOT/'calibration.json').read_text())['policies'],selection


def masks(a,start,n):
    offset=(a['position']-start)%n
    j=np.where(a['strand'],n-1-offset,offset)
    short=(j>=160)&(j<=n-160);long=(j>=640)&(j<=n-640)
    assert np.all(~long|short)
    return short,long


def cohort(original,start,n,scanner):
    source='matched' if scanner in ('matched','matched_hybrid') else 'incumbent'
    short,long=masks(original[source],start,n);ids=np.flatnonzero(short)
    a={k:val[ids] for k,val in original[source].items()};a['long']=long[ids]
    if scanner in ('hybrid','matched_hybrid'):
        a['scores']=a['scores'].copy();a['scores'][a['long']]=original['long']['scores'][ids[a['long']]]
    assert len(a['position'])==len(set(zip(a['strand'],a['position'])))
    return a


def rankings(a):
    out={}
    for branch in ('routed','short','long'):
        for i,label in enumerate(c.LABELS):
            for stratum in ('all','canonical','noncanonical'):
                keep=np.ones(len(a['long']),bool) if branch=='routed' else a['long']==(branch=='long')
                if stratum!='all':keep&=a['canonical'][:,i]==(stratum=='canonical')
                y=a['truth'][keep,i]
                out[branch,label,stratum]=float(c.average_precision_score(y,a['scores'][keep,i])) if branch!='routed' and 0<int(y.sum())<len(y) else None
    return out


def metrics(a,policies,bases,totals,hybrid,ap):
    rows=[]
    for branch in ('routed','short','long'):
        for i,label in enumerate(c.LABELS):
            for stratum in ('all','canonical','noncanonical'):
                keep=np.ones(len(a['long']),bool) if branch=='routed' else a['long']==(branch=='long')
                if stratum!='all':keep&=a['canonical'][:,i]==(stratum=='canonical')
                y=a['truth'][keep,i];s=a['scores'][keep,i];flags=a['long'][keep]&hybrid
                for profile in v.PROFILES:
                    threshold=np.where(flags,policies['long'][profile][label],policies['short'][profile][label])
                    calls=s>=threshold;tp=int((calls&y).sum());fp=int((calls&~y).sum());truth=int(y.sum())
                    total=totals[i] if stratum=='all' and branch=='routed' else None
                    rows.append(dict(branch=branch,label=label,stratum=stratum,profile=profile,ap=ap[branch,label,stratum],
                        precision=tp/(tp+fp) if truth and tp+fp else None,recall=tp/truth if truth else None,
                        f1=2*tp/(tp+fp+truth) if truth else None,tp=tp,unmatched=fp,reference_sites=truth,eligible_positions=len(y),
                        unmatched_per_genomic_kb=fp/(bases/1000),all_annotated_sites=int(total) if total is not None else None,
                        recall_all_annotated=tp/total if total else None,excluded_annotations=int(total-truth) if total is not None else None))
    return rows


def evaluate(seed):
    m=check();policies,selection=frozen_policies();entries=m['paths'][str(seed)];pol=policies[str(seed)]
    rows=[];gates=[];audit=[];region_summaries=[]
    inherited=json.loads((v.ROOT/f'seed{seed}.json').read_text())
    old={(r['role'],r['length'],r['region'],r['scanner'],r['branch'],r['label'],r['stratum'],r['profile']):r for r in inherited['metrics']}
    for role in v.ROLES:
        parts={n:defaultdict(list) for n in v.LENGTHS};regional={n:defaultdict(list) for n in v.LENGTHS}
        for j,(start,_) in enumerate(c.PANELS[role]):
            original={name:v.arrays(entry,role,j) for name,entry in entries.items()}
            for name in entries:
                for key in ('position','strand','truth','canonical'):assert np.array_equal(original[name][key],original['incumbent'][key])
            total=original['incumbent']['truth'].sum(0)
            for n in v.LENGTHS:
                for scanner in SCANNERS:
                    a=cohort(original,start,n,scanner);parts[n][scanner].append(a);ap=rankings(a)
                    source='matched' if scanner in ('matched','matched_hybrid') else 'incumbent'
                    for procedure in PROCEDURES:
                        ps={'short':pol[source][procedure],'long':pol['long'][procedure]}
                        mr=metrics(a,ps,200000,total,scanner in ('hybrid','matched_hybrid'),ap)
                        regional[n][scanner,procedure].append(mr)
                        rows.extend(dict(seed=seed,role=role,length=n,region=j,scanner=scanner,procedure=procedure,**r) for r in mr)
                if n==1000:
                    for left,right in (('incumbent','hybrid'),('matched','matched_hybrid')):
                        x,y=parts[n][left][-1],parts[n][right][-1]
                        assert np.array_equal(x['scores'],y['scores']) and not x['long'].any()
        for n in v.LENGTHS:
            combined={}
            total=np.sum([v.arrays(entries['incumbent'],role,j)['truth'].sum(0) for j in range(3)],axis=0)
            for scanner,values in parts[n].items():
                a=c.concat(values);ap=rankings(a);source='matched' if scanner in ('matched','matched_hybrid') else 'incumbent'
                for procedure in PROCEDURES:
                    ps={'short':pol[source][procedure],'long':pol['long'][procedure]}
                    mr=metrics(a,ps,600000,total,scanner in ('hybrid','matched_hybrid'),ap)
                    combined[scanner,procedure]=mr
                    rows.extend(dict(seed=seed,role=role,length=n,region=None,scanner=scanner,procedure=procedure,**r) for r in mr)
            if role!='tune':
                for procedure in PROCEDURES:
                    for category,control,candidate in COMPARISONS:
                        g=v.routed_gate(combined[control,procedure],combined[candidate,procedure],n,
                                        list(zip(regional[n][control,procedure],regional[n][candidate,procedure])))
                        gates.append(dict(seed=seed,role=role,length=n,procedure=procedure,category=category,
                                          mandatory=category in ('A','B'),control=control,candidate=candidate,**g))
        c.dump(ROOT/f'evaluation_s{seed}_status.json',dict(completed_roles=list(v.ROLES[:v.ROLES.index(role)+1]),rows=len(rows),gates=len(gates)))
        print('evaluated',seed,role,'rows',len(rows),flush=True)
    for r in rows:
        if r['procedure']=='baseline' and r['role']!='tune':
            key=tuple(r[k] for k in ('role','length','region','scanner','branch','label','stratum','profile'));previous=old[key]
            for k in ('tp','unmatched','reference_sites','eligible_positions','recall','precision','f1','ap'):
                x,y=r[k],previous[k]
                assert (x is None and y is None) or (x is not None and y is not None and abs(x-y)<1e-12),(key,k,x,y)
    for g in gates:
        if g['procedure']=='baseline':
            previous=next(x for x in inherited['gates'] if all(x[k]==g[k] for k in ('role','length','control','candidate')))
            assert g['failures']==previous['failures'] and g['pass_gate']==previous['pass_gate']
    c.dump(ROOT/f'evaluation_s{seed}.json',dict(seed=seed,rows=rows,gates=gates,baseline_exactly_reproduced=True,
        selected_procedure=selection['chosen_procedure'],frozen_policy_selection_sha256=c.file_sha256(HERE/'policy_selection.json')))
    pd.DataFrame(rows).to_csv(ROOT/f'metrics_s{seed}.csv',index=False)
    c.dump(HERE/f'gates_s{seed}.json',dict(seed=seed,gates=gates,baseline_exactly_reproduced=True))
    print('seed complete',seed,'baseline exact',flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','calibrate','evaluate']);p.add_argument('--seed',type=int,default=42);a=p.parse_args()
    if a.action=='evaluate':evaluate(a.seed)
    else:globals()[a.action]()
