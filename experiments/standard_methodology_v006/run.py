"""Serial v006 stages; only frozen selection can authorize confirmation fits."""
import argparse
import gc
import math
from collections import Counter,defaultdict
from common import *


def checked_audit():
    audit=json.loads((ROOT/'audit.json').read_text())
    assert file_sha256(BASE/'experiments/standard_methodology_v006/plan.md')==audit['plan_sha256']
    for path,expected in audit['outputs'].items():
        assert file_sha256(path)==expected,(path,'frozen input changed')
    return audit


def load_saved_scores(destination,role):
    return concat([dict(np.load(Path(destination)/f'{role}_{j}.npz')) for j in range(3)])


def measure_artifact(name,artifact,roles=('tune','select')):
    destination=ROOT/'evaluations'/name
    destination.mkdir(parents=True,exist_ok=True)
    model,info=load_artifact(artifact,'mps')
    cov={}
    for role in roles:
        if role=='assessment':
            frozen=json.loads((ROOT/'selection.json').read_text())
            assert frozen['assessment_opened'] is False
            assert name in frozen['assessment_models']
            assert file_sha256(Path(artifact)/'model.ts')==frozen['artifact_hashes'][name]
        arrays,coverage=score_panel(model,info,role,destination=destination)
        cov[role]=coverage
        if role=='tune':
            policy=calibrate(arrays)
            dump(destination/'policy.json',dict(thresholds=policy,model_sha256=file_sha256(Path(artifact)/'model.ts'),
                 calibration_panel_hashes={str(p):file_sha256(p) for p in (ROOT/'panels').glob('tune_*.npz')}))
        else:
            frozen_policy=json.loads((destination/'policy.json').read_text())
            assert frozen_policy['model_sha256']==file_sha256(Path(artifact)/'model.ts')
            policy=frozen_policy['thresholds']
        dump(destination/f'{role}_metrics.json',evaluate(arrays,policy,600000))
        for j in range(3):
            local=dict(np.load(destination/f'{role}_{j}.npz'))
            dump(destination/f'{role}_{j}_metrics.json',evaluate(local,policy,200000))
        dump(destination/f'{role}_coverage.json',coverage)
        print(name,role,'eligible',len(arrays['truth']),'seconds',sum(c['seconds'] for c in coverage),flush=True)
        del arrays
    del model
    gc.collect(); torch.mps.empty_cache()


def baseline():
    audit=checked_audit()
    for name in ('residual','attention'):
        measure_artifact('historical_'+name,audit['models'][name]['artifact'])
    dump(ROOT/'baseline_complete.json',dict(completed_epoch=time.time(),models=audit['models']))


def mine():
    audit=checked_audit(); destination=ROOT/'mining'; destination.mkdir(exist_ok=False)
    frame=pd.read_csv(ROOT/'train.csv'); val=pd.read_csv(ROOT/'validation.csv')
    assert frame.chrom.ne(CHROM).all()
    forbidden={bytes(h) for h in np.load(ROOT/'forbidden_panel_hashes.npy')}
    forbidden.update(digest(s) for s in val.sequence)
    forbidden.update(digest(s) for s in frame.sequence)
    truth=truth_set(); genomes=genome()
    art=audit['models']['residual']['artifact']; model,info=load_artifact(art,'mps')
    backgrounds=frame[frame.negative_type.eq('background')]
    from scan_cnn import canonical_motifs,anchored_window
    bins=defaultdict(list)
    for row in backgrounds.itertuples():
        bins[canonical_motifs(genomes[row.chrom],int(row.position),row.strand)].append(row.Index)
    quotas={k:len(v)//4 for k,v in bins.items()}
    candidates=[]; regions=[]; counters=Counter()
    train_chroms=sorted(frame.chrom.unique())
    for chrom in train_chroms:
        text=genomes[chrom]
        for region,fraction in enumerate((.2,.5,.8)):
            start=int(len(text)*fraction)//10000*10000+1; end=start+99999
            scores,cov=scan(model,info,text,chrom,start,end,'mps')
            scores['difficulty']=scores[['score_donor','score_acceptor']].max(axis=1)
            scores=scores.sort_values('difficulty',ascending=False).head(50000)
            for row in scores.itertuples():
                counters['screened_top_positions']+=1
                if any((chrom,row.strand,int(row.position),l) in truth for l in LABELS):
                    counters['supported_positive_excluded']+=1; continue
                context=anchored_window(text,int(row.position),row.strand,160)
                h=digest(context)
                if h in forbidden:
                    counters['sequence_contamination_or_duplicate_excluded']+=1; continue
                key=(bool(row.donor_canonical),bool(row.acceptor_canonical))
                if key not in quotas or not quotas[key]: continue
                candidates.append((float(row.difficulty),chrom,row.strand,int(row.position),region,start,key,context,h))
            regions.append(dict(chrom=chrom,start=start,end=end,coverage=cov))
            print('mined',chrom,region,'candidates',len(candidates),flush=True)
    del model; torch.mps.empty_cache()
    candidates.sort(reverse=True,key=lambda r:r[0])
    counts=Counter(); cells=Counter(); region_counts=Counter(); strand_counts=Counter(); selected=[]
    for row in candidates:
        score,chrom,strand,position,region,start,key,context,h=row
        cell=(chrom,region,(position-start)//10000); reg=(chrom,region)
        if counts[key]>=quotas[key] or cells[cell]>=100 or region_counts[reg]>=1000 or strand_counts[reg,strand]>=600 or h in forbidden:
            continue
        forbidden.add(h); selected.append(row); counts[key]+=1; cells[cell]+=1; region_counts[reg]+=1; strand_counts[reg,strand]+=1
    supported_positions={(chrom,strand):np.array(sorted({p for c,s,p,l in truth if c==chrom and s==strand}))
                         for chrom in train_chroms for strand in ('+','-')}
    rng=np.random.default_rng(42); replacements=[]
    for key,indices in bins.items():
        take=int(counts[key]); ids=rng.permutation(indices)[:take]
        rows=[r for r in selected if r[6]==key]
        assert len(rows)==len(ids)
        for index,row in zip(ids,rows):
            score,chrom,strand,position,region,start,key,context,h=row
            frame.loc[index,['sequence','chrom','strand','position','intron_start','intron_end','source_row']]=[context,chrom,strand,position,np.nan,np.nan,-1-index]
            positions=supported_positions[chrom,strand]
            at=np.searchsorted(positions,position)
            distance=min(abs(position-int(positions[min(at,len(positions)-1)])),abs(position-int(positions[max(0,at-1)])))
            replacements.append(dict(row_index=int(index),chrom=chrom,strand=strand,position=position,region=region,
                difficulty=score,donor_motif=key[0],acceptor_motif=key[1],nearest_supported_site_distance=distance))
    assert len(replacements)>0
    assert len(frame)==len(pd.read_csv(ROOT/'train.csv'))
    assert frame.label.value_counts().to_dict()==pd.read_csv(ROOT/'train.csv').label.value_counts().to_dict()
    frame.to_csv(ROOT/'train_mined.csv',index=False)
    pd.DataFrame(replacements).to_csv(destination/'replacements.csv',index=False)
    dump(destination/'manifest.json',dict(model_artifact=str(art),model_sha256=file_sha256(Path(art)/'model.ts'),
        source_train_sha256=file_sha256(ROOT/'train.csv'),output_sha256=file_sha256(ROOT/'train_mined.csv'),
        replacement_count=len(replacements),training_none_count=int(frame.label.eq('none').sum()),
        quotas={str(k):v for k,v in quotas.items()},actual={str(k):v for k,v in counts.items()},
        unchanged_categories=frame.negative_type.value_counts().to_dict(),regions=regions,rejections=dict(counters),
        max_replacements_per_10kb_cell=max(cells.values()),max_per_region=max(region_counts.values()),
        uncertainty='Annotation-unmatched only; cryptic/unannotated splice sites may be included. All supported same-strand donor/acceptor anchors excluded; no validation/test chromosome mined.',
        original_background_motif_counts={str(k):len(v) for k,v in bins.items()},
        mined_background_motif_counts={str(k):int(v) for k,v in counts.items()},
        distance_quantiles=pd.DataFrame(replacements).nearest_supported_site_distance.quantile([0,.25,.5,.75,1]).tolist()))


def fit(recipe,seed):
    audit=checked_audit(); out=ROOT/f'trials/{recipe}_s{seed}'; out.mkdir(parents=True,exist_ok=False)
    if seed!=42:
        choice=json.loads((ROOT/'selection.json').read_text())
        assert choice['candidate'] is not None and recipe in ('ce',choice['candidate_recipe'])
    if recipe=='mined':
        contamination=json.loads((ROOT/'mining/independent_contamination_audit.json').read_text())
        assert not contamination['conflicts']
        assert contamination['train_mined_sha256']==file_sha256(ROOT/'train_mined.csv')
    seed_training(1,seed)
    data={}
    for split in ('train','validation'):
        path=ROOT/('train_mined.csv' if split=='train' and recipe=='mined' else f'{split}.csv')
        if recipe=='mined' and split=='train':
            assert file_sha256(path)==json.loads((ROOT/'mining/manifest.json').read_text())['output_sha256']
        d=pd.read_csv(path)
        data[split]=(torch.from_numpy(encode_sequences(d.sequence,320)),torch.from_numpy(d.label.map({'none':0,'donor':1,'acceptor':2}).to_numpy(copy=True)))
    model=make_model('residual').to('mps'); optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    x,y=data['train']; vx,vy=data['validation']; generator=torch.Generator().manual_seed(42)
    config=dict(model='residual',recipe=recipe,seed=seed,epochs=12,input_bases=320,channels=32,dilations=[1,2,4,8,16,32],
        head='anchor+mean',optimizer='Adam',learning_rate=.001,batch_size=128,precision='float32',device='mps',cpu_threads=1,
        loss='focal_gamma2' if recipe=='focal' else 'cross_entropy',
        train_sha256=file_sha256(ROOT/('train_mined.csv' if recipe=='mined' else 'train.csv')),
        validation_sha256=file_sha256(ROOT/'validation.csv'),audit_sha256=file_sha256(ROOT/'audit.json'),test_evaluated=False)
    dump(out/'config.json',config)
    history=[]; updates=0; began=time.monotonic()
    for epoch in range(1,13):
        t=time.monotonic(); model.train(); order=torch.randperm(len(x),generator=generator); losses=0
        for begin in range(0,len(x),128):
            ids=order[begin:begin+128]; optimizer.zero_grad(set_to_none=True)
            logits=model(x[ids].to('mps')); target=y[ids].to('mps')
            ce=torch.nn.functional.cross_entropy(logits,target,reduction='none')
            loss=(((1-torch.exp(-ce))**2)*ce).mean() if recipe=='focal' else ce.mean()
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite training loss')
            loss.backward(); optimizer.step(); updates+=1; losses+=float(loss.detach())*len(ids)
        probs=predict(model,vx,'mps',128,False)
        metrics,_=classification_metrics(vy.numpy(),probs)
        torch.save(model.state_dict(),out/f'epoch_{epoch:02d}.pt')
        model.eval()
        arrays,cov=score_panel(model,{'length':320,'grid':1},'select',screen=True)
        aps=[float(average_precision_score(arrays['truth'][:,i],arrays['scores'][:,i])) for i in range(2)]
        row=dict(epoch=epoch,window_f1=metrics['macro_f1_all'],donor_ap=aps[0],acceptor_ap=aps[1],mean_ap=sum(aps)/2,
                 seconds=time.monotonic()-t,training_loss=losses/len(x),updates=updates,
                 screen_eligible_positions=len(arrays['truth']),screen_reference_sites=arrays['truth'].sum(0).tolist())
        history.append(row); dump(out/'history.json',history); print(json.dumps(row),flush=True)
        del arrays,probs
    window=max(history,key=lambda r:r['window_f1'])
    eligible=[r for r in history if r['donor_ap']>=window['donor_ap']-.02 and r['acceptor_ap']>=window['acceptor_ap']-.02]
    continuous=max(eligible,key=lambda r:r['mean_ap'])
    selected={'window':window['epoch'],'continuous':continuous['epoch']}
    for selector,epoch in selected.items():
        model.load_state_dict(torch.load(out/f'epoch_{epoch:02d}.pt',map_location='mps',weights_only=True))
        info=save_artifact(model,out/selector,'residual',dict(config,checkpoint_selection=selector,selected_epoch=epoch))
        # Export moves the model to CPU; reload parity before moving it back.
        loaded,_=load_artifact(out/selector,'cpu')
        sample=vx[:7]
        with torch.inference_mode():
            reference=model.eval()(sample); actual=loaded(sample)
        assert torch.equal(reference,actual),'Saved reload logits differ'
        model.to('mps')
        del loaded
    dump(out/'result.json',dict(status='complete',epochs_completed=12,selected_epochs=selected,
        training_seconds=time.monotonic()-began,updates=updates,training_examples_seen=len(x)*12,
        train_rows=len(x),validation_rows=len(vx),parameters=info['parameters'],reload_max_logit_error=0))
    del model,data,x,y,vx,vy; gc.collect(); torch.mps.empty_cache()
    for selector in selected:
        measure_artifact(f'{recipe}_s{seed}_{selector}',out/selector)


def read_metrics(name,role='select',region=None):
    suffix=f'_{region}' if region is not None else ''
    destination=ROOT/f'evaluations/{name}'
    normalized=destination/f'{role}{suffix}_normalized_metrics.json'
    path=normalized if normalized.exists() else destination/f'{role}{suffix}_metrics.json'
    return json.loads(path.read_text())


def choose():
    checked_audit()
    control='ce_s42_window'
    names=['ce_s42_continuous','focal_s42_window','focal_s42_continuous','mined_s42_window','mined_s42_continuous']
    comparisons={}
    for name in names:
        comparisons[name]=gate(read_metrics(control),read_metrics(name),
            [(read_metrics(control,region=j),read_metrics(name,region=j)) for j in range(3)])
    qualified=[n for n in names if comparisons[n]['pass_gate']]
    def rank(name):
        rows=[r for r in read_metrics(name) if r['stratum']=='all' and r['profile']=='balanced']
        return (sum(r['ap'] for r in rows)/2,sum(r['f1'] for r in rows)/2,-names.index(name))
    candidate=max(qualified,key=rank) if qualified else None
    models=[control]+names+['historical_residual','historical_attention']
    artifacts={n:artifact_for(n) for n in models}
    dump(ROOT/'selection.json',dict(frozen_epoch=time.time(),candidate=candidate,
         candidate_recipe=candidate.split('_s')[0] if candidate else None,
         candidate_selector=candidate.rsplit('_',1)[1] if candidate else None,
         comparisons=comparisons,assessment_opened=False,assessment_models=models,
         artifact_hashes={n:file_sha256(p/'model.ts') for n,p in artifacts.items()},
         threshold_hashes={n:file_sha256(ROOT/f'evaluations/{n}/policy.json') for n in models},
         selection_metrics_hashes={n:file_sha256(ROOT/f'evaluations/{n}/select_metrics.json') for n in models}))
    print('candidate',candidate,'gates',json.dumps(comparisons),flush=True)


def artifact_for(name):
    if name.startswith('historical_'):
        return Path(json.loads((ROOT/'audit.json').read_text())['models'][name[len('historical_'):]]['artifact'])
    trial,selector=name.rsplit('_',1)
    return ROOT/'trials'/trial/selector


def assess():
    selection=json.loads((ROOT/'selection.json').read_text())
    assert not selection['assessment_opened']
    for name in selection['assessment_models']:
        assert file_sha256(ROOT/f'evaluations/{name}/policy.json')==selection['threshold_hashes'][name]
        measure_artifact(name,artifact_for(name),roles=('assessment',))
    selection['assessment_opened']=True
    selection['assessment_completed_epoch']=time.time()
    dump(ROOT/'selection.json',selection)
    comparisons={n:gate(read_metrics('ce_s42_window','assessment'),read_metrics(n,'assessment'),
        [(read_metrics('ce_s42_window','assessment',j),read_metrics(n,'assessment',j)) for j in range(3)])
        for n in selection['assessment_models'] if n!='ce_s42_window'}
    dump(ROOT/'assessment_gates.json',comparisons)
    print(json.dumps(comparisons),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['baseline','mine','fit','choose','assess'])
    parser.add_argument('--recipe',choices=['ce','focal','mined'],default='ce')
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args(); torch.set_num_threads(1)
    if args.stage=='fit': fit(args.recipe,args.seed)
    else:
        globals()[{'mine':'mine','baseline':'baseline','choose':'choose','assess':'assess'}[args.stage]]()
        if args.stage=='mine':
            from audit_mining import main as audit_mining
            audit_mining()
