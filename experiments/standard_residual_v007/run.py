"""Finite serial research jobs. All thresholds and cohorts are explicitly saved."""
import argparse
import gc
import importlib.util
import json
from pathlib import Path
import platform
import sys
import time

from backbone import Backbone, receptive_field, load
BASE=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(BASE/'experiments/standard_methodology_v006'))
import common as inherited
from common import (np,pd,torch,dump,file_sha256,encode_sequences,seed_training,
                    classification_metrics,predict,synchronize,scan,calibrate,evaluate,concat,gate)
from scan_cnn import anchored_window

ROOT=BASE/'results/standard_residual_v007'
HERE=Path(__file__).resolve().parent
PREVIOUS=inherited.ROOT
PRESETS={
 'control':dict(length=320,channels=32,dilations=[1,2,4,8,16,32],head='anchor+mean'),
 'width48':dict(length=320,channels=48,dilations=[1,2,4,8,16,32],head='anchor+mean'),
 'width64':dict(length=320,channels=64,dilations=[1,2,4,8,16,32],head='anchor+mean'),
 'input640':dict(length=640,channels=32,dilations=[1,2,4,8,16,32],head='anchor+mean'),
 'context640':dict(length=640,channels=32,dilations=[1,2,4,8,16,32,64],head='anchor+mean'),
 'context1280':dict(length=1280,channels=32,dilations=[1,2,4,8,16,32,64,128],head='anchor+mean'),
}


def source_hashes():
    return {str(p.relative_to(BASE)):file_sha256(p) for p in list(HERE.glob('*.py'))+[HERE/'plan.md',BASE/'experiments/model_comparison_v005/scanner.py',BASE/'experiments/standard_methodology_v006/common.py']}


def prepare():
    genomes=inherited.genome()
    audit=json.loads((PREVIOUS/'audit.json').read_text())
    assert all(file_sha256(p)==h for p,h in audit['outputs'].items())
    for path,expected in audit['protected_hashes'].items():
        assert file_sha256(path)==expected,(path,'inherited protected input changed')
    protected={str(p):file_sha256(p) for p in PREVIOUS.rglob('*') if p.is_file() and p.suffix in ('.json','.ts','.pt','.csv','.npz','.npy')}
    # Include prior report/recipe and reference sources, without changing any of them.
    for p in [inherited.FASTA,inherited.GFF,BASE/'experiments/standard_methodology_v006/report.md',BASE/'experiments/standard_methodology_v006/recipe.json']:
        protected[str(p)]=file_sha256(p)
    cohorts={}
    for split,filename in [('train','train_mined.csv'),('validation','validation.csv')]:
        frame=pd.read_csv(PREVIOUS/filename)
        keep=[]; sequences=[]; reasons={}
        for row in frame.itertuples():
            text=genomes[row.chrom]; pos=int(row.position)
            original=anchored_window(text,pos,row.strand,160)
            assert original==row.sequence,(split,row.Index,'reference/anchor mismatch')
            seq=anchored_window(text,pos,row.strand,640)
            reason=None
            if seq is None or len(seq)!=1280 or set(seq)-set('ACGT'):
                reason='missing_or_ambiguous_1280_context'
            elif split=='validation':
                # Conservative symmetric bound includes both strands and extended panel contexts.
                if any(start-640<=pos+640 and pos-640<=end+640 for regions in inherited.PANELS.values() for start,end in regions):
                    reason='expanded_panel_context_overlap'
            if reason:
                reasons[reason]=reasons.get(reason,0)+1
            else:
                keep.append(row.Index); sequences.append(seq)
        out=frame.loc[keep].copy(); out['sequence']=sequences
        out.to_csv(ROOT/f'{split}.csv',index=False)
        cohorts[split]=dict(source_rows=len(frame),rows=len(out),removed=reasons,labels=out.label.value_counts().to_dict(),
                            source_sha256=file_sha256(PREVIOUS/filename),sha256=file_sha256(ROOT/f'{split}.csv'))
        print(split,cohorts[split],flush=True)
    train=pd.read_csv(ROOT/'train.csv'); val=pd.read_csv(ROOT/'validation.csv')
    central=lambda s:s[480:800]
    train_ids={inherited.digest(central(s)) for s in train.sequence}
    val_ids={inherited.digest(central(s)) for s in val.sequence}
    forbidden={bytes(h) for h in np.load(PREVIOUS/'forbidden_panel_hashes.npy')}
    assert not train_ids&val_ids
    assert not train_ids&forbidden
    assert not val_ids&forbidden
    assert set(train.chrom)=={'NC_003279.8','NC_003280.10','NC_003281.10','NC_003282.8'}
    assert set(val.chrom)=={inherited.CHROM}
    dump(ROOT/'audit.json',dict(cohorts=cohorts,protected_hashes=protected,source_hashes=source_hashes(),
        fasta_sha256=file_sha256(inherited.FASTA),gff_sha256=file_sha256(inherited.GFF),
        panel_manifest_sha256=file_sha256(BASE/'experiments/standard_methodology_v006/panel_manifest.json'),
        overlap='zero train/validation/panel central320 identities; extended identities imply same center',
        roles=inherited.PANELS,stage='standard_residual_v007',created_epoch=time.time()))


def assemble(frame,policy):
    calls=[]
    for profile,classes in policy.items():
        for label,threshold in classes.items():
            if threshold is not None:
                calls.extend(dict(chrom=r.chrom,strand=r.strand,position=int(r.position),label=label,profile=profile,
                                  score=float(getattr(r,'score_'+label)))
                             for r in frame.loc[frame['score_'+label].ge(threshold)].itertuples())
    return calls


def benchmark(model,info,policy=None):
    sequence=inherited.genome()[inherited.CHROM][4000000:4010000]
    policy=policy or {p:{l:.5 for l in inherited.LABELS} for p in ('balanced','recall70','recall80','recall90','recall95')}
    result={}
    for n in (1000,10000):
        samples=[]; coverages=[]; counts=[]
        for repetition in range(4):
            synchronize('mps'); began=time.monotonic()
            frame,cov=scan(model,info,sequence[:n],device='mps')
            calls=assemble(frame,policy)
            synchronize('mps'); elapsed=time.monotonic()-began
            if repetition==0: warmup=elapsed
            else: samples.append(elapsed);coverages.append(cov);counts.append(len(calls))
        result[str(n)]=dict(warmup_seconds=warmup,seconds=samples,median_seconds=float(np.median(samples)),
                           coverage=coverages,call_counts=counts,coverage_fraction=coverages[0]['scored_strand_positions']/(2*n))
    return result


def preflight():
    assert torch.backends.mps.is_available()
    results={}; started=time.monotonic()
    for name,config in PRESETS.items():
        model=Backbone(**config).to('mps').eval()
        x=torch.zeros(128,4,config['length'],device='mps'); x[:,0]=1
        timings=[]
        with torch.inference_mode():
            for i in range(4):
                synchronize('mps'); began=time.monotonic(); out=model(x);synchronize('mps')
                if i: timings.append(time.monotonic()-began)
                assert out.shape==(128,3)
        info={'length':config['length'],'grid':1}
        timing=benchmark(model,info)
        results[name]=dict(config=config,parameters=sum(p.numel() for p in model.parameters()),
            anchor_receptive_field=receptive_field(model),head_shape=list(model.head[0].weight.shape),
            logit_input_dependency='whole input via mean readout',minimum_query_length=config['length'],
            forward_batch128_seconds=timings,timing=timing,
            eligible_latency=timing['10000']['median_seconds']<=5,
            mps_current_allocated_bytes=torch.mps.current_allocated_memory(),mps_driver_allocated_bytes=torch.mps.driver_allocated_memory())
        dump(ROOT/'preflight.json',dict(hardware=platform.platform(),torch=torch.__version__,device='Apple M3 MPS',
             precision='float32',batch_size=128,cpu_threads=1,variants=results,elapsed_seconds=time.monotonic()-started,
             onnx='unavailable: onnx package absent; no installation solely for optional export' if not importlib.util.find_spec('onnx') else 'installed, not attempted',
             optional96='not attempted: prioritize matched confirmation and mandatory context factors'))
        print(name,'params',results[name]['parameters'],'RF',results[name]['anchor_receptive_field'],
              '10kb',timing['10000']['median_seconds'],'eligible',results[name]['eligible_latency'],flush=True)
        del model,x,out;gc.collect();torch.mps.empty_cache()


def save(model,destination,config,sample):
    destination.mkdir(parents=True,exist_ok=False)
    model.cpu().eval()
    torch.save(model.state_dict(),destination/'weights.pt')
    torch.jit.script(model).save(str(destination/'model.ts'))
    info=dict(stage='standard_residual_v007',length=config['length'],grid=1,labels=['none','donor','acceptor'],
              config=config,parameters=sum(p.numel() for p in model.parameters()),anchor_receptive_field=receptive_field(model),
              model_sha256=file_sha256(destination/'model.ts'),weights_sha256=file_sha256(destination/'weights.pt'))
    dump(destination/'metadata.json',info)
    reloaded,_=load(destination)
    with torch.inference_mode():
        expected=model(sample);actual=reloaded(sample)
        assert torch.equal(expected,actual)
        mps=reloaded.to('mps')(sample.to('mps')).cpu()
        assert torch.allclose(expected,mps,atol=2e-4,rtol=2e-4)
    return dict(cpu_max_logit_error=float((expected-actual).abs().max()),mps_max_logit_error=float((expected-mps).abs().max()))


def fit(name,seed,epochs):
    config=PRESETS[name];out=ROOT/f'trials/{name}_s{seed}_e{epochs}';out.mkdir(parents=True,exist_ok=False)
    seed_training(1,seed)
    data={}
    audit=json.loads((ROOT/'audit.json').read_text())
    for split in ('train','validation'):
        assert file_sha256(ROOT/f'{split}.csv')==audit['cohorts'][split]['sha256']
        frame=pd.read_csv(ROOT/f'{split}.csv');r=config['length']//2
        strings=frame.sequence.str.slice(640-r,640+r)
        if split=='train':
            # Keep exact one-hot bytes on host; float32 batches avoid a >6GiB1280nt cohort.
            encoded=np.empty((len(strings),4,config['length']),dtype=np.uint8)
            for begin in range(0,len(strings),1024):
                encoded[begin:begin+1024]=encode_sequences(strings.iloc[begin:begin+1024],config['length'])
        else:
            encoded=encode_sequences(strings,config['length'])
        data[split]=(torch.from_numpy(encoded),
                     torch.from_numpy(frame.label.map({'none':0,'donor':1,'acceptor':2}).to_numpy(copy=True)))
    x,y=data['train'];vx,vy=data['validation']
    model=Backbone(**config).to('mps');optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    generator=torch.Generator().manual_seed(42);history=[];updates=0;began=time.monotonic()
    full_config=dict(**config,name=name,seed=seed,epochs=epochs,optimizer='Adam',learning_rate=.001,batch_size=128,
         shuffle_seed=42,loss='cross_entropy',checkpoint_selector='sampled_validation_macro_f1_earliest_tie',
         train_sha256=audit['cohorts']['train']['sha256'],validation_sha256=audit['cohorts']['validation']['sha256'],
         source_hashes=source_hashes(),precision='float32',device='mps',cpu_threads=1)
    dump(out/'config.json',full_config)
    for epoch in range(1,epochs+1):
        t=time.monotonic();model.train();order=torch.randperm(len(x),generator=generator);losses=0
        for begin in range(0,len(x),128):
            ids=order[begin:begin+128];optimizer.zero_grad(set_to_none=True)
            logits=model(x[ids].to('mps',dtype=torch.float32));target=y[ids].to('mps')
            loss=torch.nn.functional.cross_entropy(logits,target)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
            loss.backward();optimizer.step();updates+=1;losses+=float(loss.detach())*len(ids)
        probs=predict(model,vx,'mps',128,False);metrics,_=classification_metrics(vy.numpy(),probs)
        torch.save(model.state_dict(),out/f'epoch_{epoch:02d}.pt')
        row=dict(epoch=epoch,window_f1=metrics['macro_f1_all'],training_loss=losses/len(x),updates=updates,
                 seconds=time.monotonic()-t,elapsed_seconds=time.monotonic()-began)
        history.append(row);dump(out/'history.json',history);print(json.dumps(row),flush=True)
        del probs
    selected=max(history,key=lambda r:r['window_f1'])['epoch']
    model.load_state_dict(torch.load(out/f'epoch_{selected:02d}.pt',weights_only=True,map_location='mps'))
    parity=save(model,out/'artifact',dict(full_config,selected_epoch=selected),vx[:7])
    dump(out/'result.json',dict(status='complete',epochs_completed=epochs,selected_epoch=selected,updates=updates,
        training_examples_seen=len(x)*epochs,train_rows=len(x),validation_rows=len(vx),
        training_seconds=time.monotonic()-began,parameters=sum(p.numel() for p in model.parameters()),reload=parity))
    del model,data,x,y,vx,vy;gc.collect();torch.mps.empty_cache()


def measure(trial,roles):
    destination=ROOT/'evaluations'/trial;destination.mkdir(parents=True,exist_ok=True)
    artifact=ROOT/'trials'/trial/'artifact'; began=time.monotonic();model,info=load(artifact,'mps')
    load_seconds=time.monotonic()-began
    for role in roles:
        if role=='assessment':
            selection=json.loads((ROOT/'selection.json').read_text())
            assert trial in selection['assessment_trials']
            assert selection['artifact_hashes'][trial]==file_sha256(artifact/'model.ts')
            assert selection['policy_hashes'][trial]==file_sha256(destination/'policy.json')
        arrays,cov=inherited.score_panel(model,info,role,destination=destination)
        shared_path=ROOT/f'{role}_shared_keys.npz'
        if shared_path.exists():
            shared=dict(np.load(shared_path))
            for key in ('position','strand','truth','canonical'):
                assert np.array_equal(arrays[key],shared[key]),(trial,role,key,'nonmatched continuous cohort')
        else:
            np.savez_compressed(shared_path,**{key:arrays[key] for key in ('position','strand','truth','canonical')})
        if role=='tune':
            policy=calibrate(arrays)
            dump(destination/'policy.json',dict(thresholds=policy,model_sha256=file_sha256(artifact/'model.ts'),
                panel_hashes={str(p):file_sha256(p) for p in (PREVIOUS/'panels').glob('tune_*.npz')}))
        else:
            saved=json.loads((destination/'policy.json').read_text())
            assert saved['model_sha256']==file_sha256(artifact/'model.ts');policy=saved['thresholds']
        rows=evaluate(arrays,policy,600000)
        # Inherited evaluate uses null AP for unsupported strata; normalize undefined precision consistently.
        for row in rows:
            if row['reference_sites']==0:
                for field in ('ap','precision','recall','f1'):row[field]=None
        dump(destination/f'{role}_metrics.json',rows)
        for j in range(3):
            local=dict(np.load(destination/f'{role}_{j}.npz'))
            regional=evaluate(local,policy,200000)
            for row in regional:
                if row['reference_sites']==0:
                    for field in ('ap','precision','recall','f1'):row[field]=None
            dump(destination/f'{role}_{j}_metrics.json',regional)
        dump(destination/f'{role}_coverage.json',cov)
        print(trial,role,'sites',arrays['truth'].sum(0).tolist(),'eligible',len(arrays['truth']),flush=True)
        del arrays
    if 'select' in roles:
        dump(destination/'timing.json',dict(load_seconds=load_seconds,measurements=benchmark(model,info,policy),
                hardware='Apple M3',backend='MPS',precision='float32',batch_size=128,cpu_threads=1,
                startup='process import/startup excluded; load and first warmup separate'))
    del model;gc.collect();torch.mps.empty_cache()


def metrics(trial,role='select',region=None):
    suffix=f'_{region}' if region is not None else ''
    return json.loads((ROOT/f'evaluations/{trial}/{role}{suffix}_metrics.json').read_text())


def comparison(control,candidate,role='select'):
    return gate(metrics(control,role),metrics(candidate,role),[(metrics(control,role,j),metrics(candidate,role,j)) for j in range(3)])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','preflight','fit','measure'])
    parser.add_argument('--name',choices=list(PRESETS),default='control');parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--epochs',type=int,default=12);parser.add_argument('--trial');parser.add_argument('--assessment',action='store_true')
    args=parser.parse_args();torch.set_num_threads(1)
    if args.stage=='fit':fit(args.name,args.seed,args.epochs)
    elif args.stage=='measure':measure(args.trial,('assessment',) if args.assessment else ('tune','select'))
    else:globals()[args.stage]()
