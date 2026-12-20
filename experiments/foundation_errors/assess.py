"""Independent output checks and unchanged predictive safeguards; no promotion."""
import importlib.util
import json
from pathlib import Path
import time

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('f02_assessment',HERE/'run.py')
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
c,np,pd=r.c,r.np,r.pd


def main():
    m,policies,freeze=r.frozen()
    started=json.loads((r.ROOT/'evaluation_started.json').read_text())
    assert freeze['created_epoch'] < started['started_epoch']
    # Independently compare arithmetic averaging and re-fit only on tune, never assessment.
    tune=[]
    for j in range(3):
        mm=r.members(m,'tune',j)
        arithmetic=np.mean([mm[str(seed)]['scores'].astype(np.float64) for seed in r.v.SEEDS],axis=0)
        assert np.allclose(mm['mean3']['scores'],arithmetic,rtol=0,atol=2e-16)
        tune.append(mm['mean3'])
    assert r.c.calibrate(r.c.concat(tune))==policies['mean3']
    df=pd.read_csv(HERE/'scorecard.csv')
    assert not df.duplicated(['role','region','length','model','label','stratum','profile']).any()
    old=pd.read_csv(r.f.HERE/'frozen_scorecard.csv')
    old=old[(old.scanner=='incumbent')&(old.branch=='routed')]
    new=df[(df.length>0)&(df.model!='mean3')].copy()
    new['seed']=new.model.astype(int)
    new['region']=new.region.replace('pooled',np.nan).astype(float)
    keys=['seed','role','region','length','label','stratum','profile']
    joined=new.merge(old,on=keys,suffixes=('_new','_old'),validate='one_to_one')
    assert len(joined)==len(new)==len(old)
    for k in ('tp','unmatched','reference_sites','eligible_positions','precision','recall','f1','unmatched_per_genomic_kb','recall_all_annotated','excluded_annotations'):
        assert np.allclose(joined[k+'_new'],joined[k+'_old'],rtol=0,atol=1e-12,equal_nan=True),k
    # Check eligible/missing counts and the exhaustive stratum partition, not only pooled tables.
    overlaps=json.loads((HERE/'overlap.json').read_text())
    for x in overlaps:
        assert sum(x['annotation_by_recovered_seeds'])==x['eligible_annotations']
        assert sum(x['annotation_by_recovered_seeds'])+sum(x['unmatched_by_calling_seeds'])==x['eligible_positions']
    for role in r.v.ROLES:
        for region in range(3):
            for length in (1000,2000,10000):
                for label in r.c.LABELS:
                    z=[x for x in overlaps if (x['role'],x['region'],x['length'],x['label'])==(role,region,length,label)]
                    allrow=next(x for x in z if x['motif']=='all');strata=[x for x in z if x['motif']!='all']
                    for k in ('eligible_positions','eligible_annotations','unscored_positions','unscored_annotations'):
                        assert sum(x[k] for x in strata)==allrow[k],(role,region,length,label,k)
                    for k in ('annotation_by_recovered_seeds','unmatched_by_calling_seeds'):
                        assert [sum(x[k][j] for x in strata) for j in range(4)]==allrow[k]
    balanced=df[(df.profile=='balanced')&(df.stratum=='all')]
    gates=[]
    for role in ('select','assessment'):
        for length in (1000,2000,10000):
            dd=balanced[(balanced.role==role)&(balanced.length==length)]
            for control in ('42','73','101'):
                failures=[]
                cc=dd[(dd.model==control)&(dd.region=='pooled')].set_index('label')
                ee=dd[(dd.model=='mean3')&(dd.region=='pooled')].set_index('label')
                ap_gain=float((ee.ap-cc.ap).mean());f1_gain=float((ee.f1-cc.f1).mean())
                if length==10000 and max(ap_gain,f1_gain)<.01:failures.append('minimum mean AP or F1 gain')
                for label in r.c.LABELS:
                    for k in ('ap','f1','recall'):
                        if ee.loc[label,k]<cc.loc[label,k]-.02:failures.append(f'{label} {k} loss>.02')
                    if ee.loc[label,'unmatched']>1.1*cc.loc[label,'unmatched']:failures.append(f'{label} unmatched increase>10%')
                    assert ee.loc[label,'eligible_positions']==cc.loc[label,'eligible_positions']
                    for region in ('0','1','2'):
                        cr=dd[(dd.model==control)&(dd.region==region)&(dd.label==label)].iloc[0]
                        er=dd[(dd.model=='mean3')&(dd.region==region)&(dd.label==label)].iloc[0]
                        if er.f1<cr.f1-.03:failures.append(f'region{region} {label} F1 loss>.03')
                if ee.unmatched.sum()>1.1*cc.unmatched.sum():failures.append('pooled unmatched increase>10%')
                gates.append(dict(role=role,length=length,control=control,mean_ap_gain=ap_gain,mean_f1_gain=f1_gain,
                    predictive_checks_pass=not failures,failures=failures,latency_gate='unmeasured; no promotion'))
    c.dump(HERE/'diagnostic_gates.json',gates)
    transitions=[]
    for role in r.v.ROLES:
        for region,(start,_) in enumerate(r.c.PANELS[role]):
            mm=r.members(m,role,region);a=mm['mean3']
            keep=r.query_masks(a['position'],a['strand'],start,10000)[0]
            for i,label in enumerate(r.c.LABELS):
                calls=np.stack([mm[str(seed)]['scores'][:,i]>=policies[str(seed)]['balanced'][label] for seed in r.v.SEEDS],axis=1)
                support=calls.sum(1);y=a['truth'][:,i];ensemble=a['scores'][:,i]>=policies['mean3']['balanced'][label]
                transitions.append(dict(role=role,region=region,label=label,
                    shared_missed=int((keep&y&(support==0)).sum()),
                    shared_missed_rescued_by_mean=int((keep&y&(support==0)&ensemble).sum()),
                    shared_unmatched=int((keep&~y&(support==3)).sum()),
                    shared_unmatched_retained_by_mean=int((keep&~y&(support==3)&ensemble).sum()),
                    mean_only_unmatched=int((keep&~y&(support==0)&ensemble).sum()),
                    unanimous_recoveries_lost_by_mean=int((keep&y&(support==3)&~ensemble).sum())))
    c.dump(HERE/'ensemble_error_transitions.json',transitions)
    c.dump(HERE/'verification.json',dict(passed=True,verified_epoch=time.time(),policy_precedes_evaluation=True,
        exact_member_operating_rows=len(joined),independent_mean_and_tune_refit=True,overlap_partition_conservation=True,
        parent_handoff_verified=True,locked_test_accessed=False))
    print('Verified member rows',len(joined),'all overlaps conserved; diagnostic gates',sum(x['predictive_checks_pass'] for x in gates),'/',len(gates),flush=True)


if __name__=='__main__':main()
