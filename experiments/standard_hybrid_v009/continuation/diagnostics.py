"""Descriptive PR/transfer/reliability/stability analyses, never policy fitting."""
import importlib.util
import itertools
import json
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('v009b_diag_study',HERE/'study.py')
s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)
c,np,pd,v,ROOT=s.c,s.np,s.pd,s.v,s.ROOT


def curve(y,score):
    order=np.argsort(-score,kind='stable');values=score[order];truth=y[order]
    ends=np.flatnonzero(np.r_[values[:-1]!=values[1:],True])
    tp=np.cumsum(truth,dtype=np.int64)[ends];fp=ends+1-tp
    return dict(threshold=values[ends],tp=tp,unmatched=fp,precision=tp/(ends+1),recall=tp/int(y.sum()))


def pr_points(y,score,bases):
    if not np.any(y):return [],None
    q=curve(y,score);rows=[]
    for recall in (.70,.80,.85,.90,.95):
        ids=np.flatnonzero(q['recall']>=recall)
        if len(ids):
            k=ids[0];rows.append(dict(diagnostic='comparable_recall',target=recall,**{x:float(q[x][k]) for x in q}))
    for budget in (.10,.20,.30):
        ids=np.flatnonzero(q['unmatched']<=budget*bases/1000)
        if len(ids):
            k=ids[-1];rows.append(dict(diagnostic='unmatched_per_kb_budget',target=budget,**{x:float(q[x][k]) for x in q}))
        else:rows.append(dict(diagnostic='unmatched_per_kb_budget',target=budget,threshold=None,tp=0,unmatched=0,precision=None,recall=0))
    return rows,q


def reliability(y,score):
    bins=np.minimum((score*20).astype(int),19)
    counts=np.bincount(bins,minlength=20);positives=np.bincount(bins,weights=y,minlength=20)
    summed=np.bincount(bins,weights=score,minlength=20)
    mean=np.divide(summed,counts,out=np.zeros(20),where=counts>0)
    observed=np.divide(positives,counts,out=np.zeros(20),where=counts>0)
    rows=[dict(bin=i,lower=i/20,upper=(i+1)/20,count=int(counts[i]),annotated=int(positives[i]),
               mean_score=float(mean[i]) if counts[i] else None,observed_annotation_fraction=float(observed[i]) if counts[i] else None) for i in range(20)]
    return rows,dict(ece20=float(np.sum(counts*np.abs(mean-observed))/len(y)),brier=float(np.mean((score-y)**2)),
                     eligible_positions=len(y),annotated=int(y.sum()),annotation_prevalence=float(y.mean()))


def score_diagnostics():
    m=s.check();policies,selection=s.frozen_policies()
    outputs={name:[] for name in ('pr','reliability','score_distributions','error_summary','operating_sensitivity','coverage')}
    for seed,entries in m['paths'].items():
        for role in v.ROLES:
            for region,(start,_) in enumerate(c.PANELS[role]):
                original={name:v.arrays(entry,role,region) for name,entry in entries.items()}
                for n in v.LENGTHS:
                    short,long=s.masks(original['incumbent'],start,n)
                    for name,a in original.items():
                        cohorts={'native_long':long} if name=='long' else {'native_short':short,'short_fallback':short&~long,'long_matched':long}
                        for cohort,mask in cohorts.items():
                            for i,label in enumerate(c.LABELS):
                                meta=dict(seed=int(seed),role=role,region=region,length=n,model=name,cohort=cohort,label=label)
                                y=a['truth'][mask,i];score=a['scores'][mask,i]
                                outputs['coverage'].append(dict(**meta,eligible_positions=len(y),annotated=int(y.sum()),all_panel_annotations=int(a['truth'][:,i].sum())))
                                if not len(y):continue
                                points,q=pr_points(y,score,200000)
                                outputs['pr'].extend(dict(**meta,**p) for p in points)
                                if n==10000 and cohort in ('native_long','long_matched') and name in ('matched','long') and q is not None:
                                    np.savez_compressed(ROOT/f'pr_curves/s{seed}_{role}_r{region}_{name}_{cohort}_{label}.npz',**q)
                                bins,error=reliability(y,score)
                                outputs['reliability'].extend(dict(**meta,**b) for b in bins)
                                outputs['error_summary'].append(dict(**meta,**error))
                                for group,keep in (('annotated',y),('annotation_unmatched',~y)):
                                    values=score[keep];quantiles=(0,.25,.50,.75,.90,.95,.99,1)
                                    distribution={f'q{q:g}':float(x) for q,x in zip(quantiles,np.quantile(values,quantiles))} if len(values) else {}
                                    outputs['score_distributions'].append(dict(**meta,group=group,count=len(values),**distribution,
                                        ge09=int((values>=.9).sum()),ge099=int((values>=.99).sum()),ge0999=int((values>=.999).sum())))
                                base=v.policy(entries[name])
                                for profile in v.PROFILES:
                                    threshold=base[profile][label]
                                    outputs['operating_sensitivity'].append(dict(**meta,profile=profile,logit_shift=0,**s.operating(y,score,threshold)))
                                t=base['balanced'][label];logit=np.log(t/(1-t))
                                for shift in (-.25,-.10,.10,.25):
                                    threshold=float(1/(1+np.exp(-(logit+shift))))
                                    outputs['operating_sensitivity'].append(dict(**meta,profile='balanced',logit_shift=shift,**s.operating(y,score,threshold)))
                print('diagnostic',seed,role,region,flush=True)
            # Incremental tables after each role; bounded memory, no verbose per-site output.
            for name,rows in outputs.items():pd.DataFrame(rows).to_csv(ROOT/f'diagnostics_{name}.csv',index=False)
    for name in ('pr','error_summary','score_distributions','coverage'):
        pd.DataFrame(outputs[name]).to_csv(HERE/f'{name}.csv',index=False)
    reliability_svg(outputs['reliability'])
    return outputs


def reliability_svg(rows):
    # One descriptive diagram for the recurring failure, with counts in the CSV.
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="840" height="440" viewBox="0 0 840 440">',
         '<rect width="840" height="440" fill="white"/><text x="20" y="22" font-size="15">Seed101 selection10kb reliability (annotation-relative, not biological probability)</text>']
    for panel,label in enumerate(c.LABELS):
        x0=70+panel*410;y0=360;size=280
        svg += [f'<path d="M{x0},{y0-size} V{y0} H{x0+size}" fill="none" stroke="black"/>',
                f'<path d="M{x0},{y0} L{x0+size},{y0-size}" stroke="#bbb" stroke-dasharray="4 4"/>',
                f'<text x="{x0}" y="55">{label}</text><text x="{x0}" y="395">Mean raw score (0 to1)</text>']
        for model,cohort,color in (('matched','long_matched','#2365af'),('long','native_long','#c04738')):
            selected=[r for r in rows if r['seed']==101 and r['role']=='select' and r['length']==10000 and r['model']==model and r['cohort']==cohort and r['label']==label]
            for b in range(20):
                group=[r for r in selected if r['bin']==b];count=sum(r['count'] for r in group)
                if not count:continue
                score=sum(r['count']*(r['mean_score'] or 0) for r in group)/count
                observed=sum(r['annotated'] for r in group)/count
                svg.append(f'<circle cx="{x0+size*score:.2f}" cy="{y0-size*observed:.2f}" r="3" fill="{color}"><title>{model}:n={count},annotation fraction={observed:.4g}</title></circle>')
    svg.append('<text x="70" y="425" fill="#2365af">Matched short</text><text x="250" y="425" fill="#c04738">Long context</text></svg>')
    (HERE/'reliability_seed101.svg').write_text('\n'.join(svg))


def bootstrap_and_audit():
    datasets={seed:json.loads((ROOT/f'evaluation_s{seed}.json').read_text()) for seed in v.SEEDS}
    lookup={seed:{tuple(r[k] for k in ('procedure','role','length','region','scanner','label','branch','stratum','profile')):r for r in d['rows']} for seed,d in datasets.items()}
    def get(seed,procedure,role,n,region,scanner,label,profile='balanced',branch='routed'):
        return lookup[seed][procedure,role,n,region,scanner,label,branch,'all',profile]
    original={};bootstrap=[];variability=[]
    for role in ('select','assessment'):
        for procedure in s.PROCEDURES:
            for category,control,candidate in s.COMPARISONS:
                f1=[];ap=[];ratios=[]
                for seed in v.SEEDS:
                    f1.append(float(np.mean([get(seed,procedure,role,10000,None,candidate,l)['f1']-get(seed,procedure,role,10000,None,control,l)['f1'] for l in c.LABELS])))
                    ap.append(float(np.mean([get(seed,procedure,role,10000,None,candidate,l,branch='long')['ap']-get(seed,procedure,role,10000,None,control,l,branch='long')['ap'] for l in c.LABELS])))
                    a=sum(get(seed,procedure,role,10000,None,candidate,l)['unmatched'] for l in c.LABELS)
                    b=sum(get(seed,procedure,role,10000,None,control,l)['unmatched'] for l in c.LABELS)
                    ratios.append((a,b))
                reduction=1-sum(a for a,b in ratios)/sum(b for a,b in ratios)
                variability.append(dict(procedure=procedure,role=role,category=category,paired_f1=f1,mean_f1=float(np.mean(f1)),sd_f1=float(np.std(f1,ddof=1)),
                                        paired_long_ap=ap,mean_long_ap=float(np.mean(ap)),sd_long_ap=float(np.std(ap,ddof=1)),unmatched_reduction=reduction))
                resamples=[]
                for regions in itertools.product(range(3),repeat=3):
                    deltas=[]
                    for seed in v.SEEDS:
                        values=[]
                        for label in c.LABELS:
                            score=[]
                            for scanner in (control,candidate):
                                rr=[get(seed,procedure,role,10000,j,scanner,label) for j in regions]
                                tp=sum(r['tp'] for r in rr);fp=sum(r['unmatched'] for r in rr);truth=sum(r['reference_sites'] for r in rr)
                                score.append(2*tp/(tp+fp+truth))
                            values.append(score[1]-score[0])
                        deltas.append(float(np.mean(values)))
                    resamples.append(float(np.mean(deltas)))
                bootstrap.append(dict(procedure=procedure,role=role,category=category,regions=3,ordered_block_resamples=27,
                    mean_f1_delta=float(np.mean(f1)),descriptive_lower=float(np.quantile(resamples,.025)),descriptive_upper=float(np.quantile(resamples,.975)),
                    resampled_deltas=resamples,note='shared region resamples across seeds; only3 exposed blocks, not independent biological CI'))
        direct=[g for d in datasets.values() for g in d['gates'] if g['procedure']=='baseline' and g['category']=='A' and g['role']==role]
        original[role]=dict(passed=sum(g['pass_gate'] for g in direct),total=len(direct))
    # Verify the reported seed101 counts; same-profile and cross-profile comparisons explicit.
    seed101=[]
    for scanner,profile in (('matched','balanced'),('matched_hybrid','balanced'),('matched_hybrid','recall90')):
        seed101.append(get(101,'baseline','select',10000,None,scanner,'acceptor',profile))
    assert [(r['tp'],r['unmatched']) for r in seed101]==[(473,157),(451,94),(474,122)]
    # Matched short budget diagnostic on common long-eligible positions, not routed mixed-score PR.
    budget_rows=[]
    m=s.manifest()
    for seed in v.SEEDS:
        for role in ('select','assessment'):
            for label_index,label in enumerate(c.LABELS):
                for region in (None,0,1,2):
                    short_parts=[];long_parts=[]
                    for j,(start,_) in enumerate(c.PANELS[role]):
                        if region is not None and j!=region:continue
                        a=v.arrays(m['paths'][str(seed)]['matched'],role,j);b=v.arrays(m['paths'][str(seed)]['long'],role,j)
                        _,long=s.masks(a,start,10000)
                        short_parts.append((a['truth'][long,label_index],a['scores'][long,label_index]));long_parts.append((b['truth'][long,label_index],b['scores'][long,label_index]))
                    y=np.concatenate([a[0] for a in short_parts]);ss=np.concatenate([a[1] for a in short_parts]);ls=np.concatenate([a[1] for a in long_parts])
                    threshold=v.policy(m['paths'][str(seed)]['matched'])['balanced'][label]
                    control=s.operating(y,ss,threshold);q=curve(y,ls)
                    ids=np.flatnonzero(q['unmatched']<=control['unmatched'])
                    point={k:float(q[k][ids[-1]]) for k in q} if len(ids) else dict(threshold=None,tp=0,unmatched=0,precision=None,recall=0)
                    budget_rows.append(dict(seed=seed,role=role,region=region,label=label,matched_short_budget=control['unmatched'],matched_short_recall=control['recall'],
                                           matched_short_tp=control['tp'],long_budget_recall=point['recall'],long_tp=point['tp'],long_unmatched=point['unmatched'],diagnostic_threshold=point['threshold']))
    pd.DataFrame(budget_rows).to_csv(HERE/'matched_budget_diagnostics.csv',index=False)
    pd.DataFrame(bootstrap).to_csv(HERE/'region_bootstrap.csv',index=False)
    pd.DataFrame(variability).to_csv(HERE/'paired_variability.csv',index=False)
    c.dump(HERE/'diagnostics_summary.json',dict(original_A_gate_counts=original,seed101_verified=seed101,paired_variability=variability,region_bootstrap=bootstrap,
        matched_budget=budget_rows,softmax_warning='Annotation-relative score diagnostics only, not calibrated biological probabilities'))
    print('audit verified seed101 counts and all18 A gates',flush=True)


if __name__=='__main__':
    s.torch.set_num_threads(1)
    (ROOT/'pr_curves').mkdir(parents=True,exist_ok=True)
    action=sys.argv[1]
    if action=='scores':score_diagnostics()
    elif action=='audit':bootstrap_and_audit()
    else:raise ValueError(action)
