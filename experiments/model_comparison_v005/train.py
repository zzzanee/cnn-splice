"""Matched validation-only real-data screening; one new directory per trial."""
import argparse
import json
import os
import time
from pathlib import Path
import traceback

import numpy as np
import pandas as pd
import torch
from torch import nn

from models import make_model, save_artifact, load_artifact
from train_cnn import encode_sequences, classification_metrics, seed_training, file_sha256, save_checkpoint
from scan_cnn import peak_process_memory_mib

ROOT = Path(os.environ.get('CNN_SPLICE_EXPERIMENT_ROOT', 'results/model_comparison_v005'))


def synchronize(device):
    """Complete device work before recording wall time."""
    if str(device)=='mps':
        torch.mps.synchronize()
    elif str(device).startswith('cuda'):
        torch.cuda.synchronize()


def load_data(dense, length=320):
    """Read only frozen train/validation inputs; never evaluate test examples."""
    result={}
    directory=ROOT/('data_long510' if length==510 else 'data')
    manifest=json.loads((directory/'manifest.json').read_text())
    for split in ('train','validation'):
        path=directory/(f'dense_{split}.npz' if dense else f'anchored_{split}.csv')
        expected=manifest['files' if length==510 else 'outputs'][str(path)]
        if file_sha256(path)!=expected: raise ValueError('Frozen training input hash mismatch')
        if dense:
            data=np.load(path)
            x=torch.from_numpy(encode_sequences(data['sequences'],1344))
            y=torch.from_numpy(data['targets'])
        else:
            data=pd.read_csv(path)
            x=torch.from_numpy(encode_sequences(data.sequence,length))
            y=torch.from_numpy(data.label.map({'none':0,'donor':1,'acceptor':2}).to_numpy(copy=True))
        result[split]=(x,y)
    return result


def predict(model,x,device,batch,dense):
    """Collect validation probabilities from scored cores, no padding supervision."""
    model.eval()
    outputs=[]
    with torch.inference_mode():
        for begin in range(0,len(x),batch):
            logits=model(x[begin:begin+batch].to(device))
            if dense:
                logits=logits[:,:,160:1184].transpose(1,2).reshape(-1,3)
            outputs.append(logits.softmax(1).cpu())
    return torch.cat(outputs).numpy()


def cache_representations(model,data,device,out):
    """Freeze BERT embeddings once; head still receives the matched update budget."""
    before=time.monotonic()
    model.eval()
    cached={}
    with torch.inference_mode():
        for split,(x,y) in data.items():
            features=[]
            for begin in range(0,len(x),8):
                features.append(model.representations(x[begin:begin+8].to(device)).cpu())
                if begin%2048==0:
                    print(f'BERT cache {split} {begin}/{len(x)}',flush=True)
            cached[split]=(torch.cat(features).clone(),y)
    cached={split:(x.clone(),y) for split,(x,y) in cached.items()}
    synchronize(device)
    seconds=time.monotonic()-before
    torch.save(cached,out/'frozen_representations.pt')
    return cached,seconds


def run(args,out):
    """Fit a fixed-budget candidate and verify its saved inference path."""
    seed_training(1,args.seed)
    device=torch.device(args.device)
    dense=args.model in ('dense_residual','unet')
    batch=16 if dense else 128
    length=getattr(args,'input_length',320)
    if (length!=320 or getattr(args,'cache_from',None)) and args.model!='splicebert': raise ValueError('Longer/cache trial is SpliceBERT-only')
    data=load_data(dense,length)
    pretrained_identity=None
    if args.model=='splicebert':
        from pretrained import load_pretrained
        model,pretrained_identity=load_pretrained(length)
    else:
        model=make_model(args.model)
    model.to(device)
    before=time.monotonic()
    cache_seconds=0
    reused_cache=None
    fitted=model
    if args.model=='splicebert':
        cache_from=getattr(args,'cache_from',None)
        if cache_from:
            source=Path(cache_from)
            old=json.loads((source/'config.json').read_text())
            if (old['model']!='splicebert' or not old['pretrained']['backbone_frozen'] or old['input_bases']!=length or old['data_manifest_sha256']!=file_sha256(ROOT/'data/manifest.json') or
                old.get('long_context_manifest_sha256')!=(file_sha256(ROOT/'data_long510/manifest.json') if length==510 else None) or
                old['pretrained']['files']!=pretrained_identity['files']):
                raise ValueError('Frozen representation cache provenance mismatch')
            cached=torch.load(source/'frozen_representations.pt',weights_only=True)
            if set(cached)!=set(data): raise ValueError('Frozen cache partitions mismatch')
            for split,(features,targets) in cached.items():
                if features.shape!=(len(data[split][1]),1024) or features.dtype!=torch.float32 or not torch.isfinite(features).all() or not torch.equal(targets,data[split][1]):
                    raise ValueError('Frozen representation cache shape/targets mismatch')
            data=cached
            reused_cache={'source':str(source),'sha256':file_sha256(source/'frozen_representations.pt'),
                          'one_off_encoding_seconds':json.loads((source/'result.json').read_text())['cache_seconds']}
        else:
            data,cache_seconds=cache_representations(model,data,device,out)
        fitted=model.head
    criterion=nn.CrossEntropyLoss(weight=torch.tensor([1.,20.,20.],device=device) if dense else None,ignore_index=-100)
    optimizer=torch.optim.Adam([p for p in fitted.parameters() if p.requires_grad],lr=.001)
    x,y=data['train']; vx,vy=data['validation']
    truth=vy.flatten().numpy()
    mask=truth!=-100
    truth=truth[mask]
    best=-1.; best_epoch=None; history=[]; updates=0
    generator=torch.Generator().manual_seed(42)
    config={'model':args.model,'seed':args.seed,'epochs':args.epochs,'batch_size':batch,'learning_rate':.001,
            'optimizer':'Adam','loss_weights':[1,20,20] if dense else None,
            'input_bases':1344 if dense else length,'scored_core':1024 if dense else None,
            'long_context_manifest_sha256':file_sha256(ROOT/'data_long510/manifest.json') if length==510 else None,
            'checkpoint_selection':'scored-core validation macro F1' if dense else 'sampled-window validation macro F1',
            'data_manifest_sha256':file_sha256(ROOT/'data/manifest.json'),'device':str(device),'cpu_threads':1,
            'test_evaluated':False,'pretrained':pretrained_identity,'reused_frozen_cache':reused_cache}
    (out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    for epoch in range(1,args.epochs+1):
        start=time.monotonic(); fitted.train()
        order=torch.randperm(len(x),generator=generator)
        loss_sum=0.; seen=0
        for begin in range(0,len(x),batch):
            ids=order[begin:begin+batch]
            inputs=x[ids].to(device); targets=y[ids].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits=fitted(inputs)
            if dense:
                logits=logits[:,:,160:1184]
            loss=criterion(logits,targets)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite loss')
            loss.backward(); optimizer.step(); updates+=1
            loss_sum+=loss.item()*len(ids); seen+=len(ids)
        scores=predict(fitted,vx,device,batch,dense)[mask]
        metrics,per_class=classification_metrics(truth,scores)
        predicted_counts=np.bincount(scores.argmax(1),minlength=3)
        per_class['predicted_count']=predicted_counts
        per_class.loc[predicted_counts==0,'precision']=np.nan
        per_class.loc[per_class.support==0,'recall']=np.nan
        per_class.loc[(predicted_counts+per_class.support)==0,'f1']=np.nan
        macro=metrics['macro_f1_all']
        synchronize(device)
        row={'epoch':epoch,'training_loss':loss_sum/seen,'validation_macro_f1':macro,
             'epoch_seconds':time.monotonic()-start,'updates':updates}
        history.append(row)
        print(json.dumps(row),flush=True)
        pd.DataFrame(history).to_csv(out/'history.csv',index=False)
        if macro>best:
            best=macro; best_epoch=epoch
            save_checkpoint(fitted.state_dict(),out/'best.pt')
            per_class.to_csv(out/'validation_per_class.csv',index=False)
            (out/'validation_metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    fitted.load_state_dict(torch.load(out/'best.pt',weights_only=True,map_location=device))
    synchronize(device)
    training_seconds=time.monotonic()-before
    info=save_artifact(model,out/'artifact',args.model,config)
    loaded,checked=load_artifact(out/'artifact','cpu')
    sample=torch.zeros(2,4,1344 if dense else length); sample[:,0]=1
    with torch.inference_mode():
        reference=model.cpu().eval()(sample)
        actual=loaded(sample)
        max_error=float((reference-actual).abs().max())
        if not torch.allclose(reference,actual,atol=2e-5,rtol=2e-5):
            raise RuntimeError(f'Export mismatch {max_error}')
    device_error=None
    if device.type!='cpu':
        device_model,_=load_artifact(out/'artifact',device)
        with torch.inference_mode():
            device_logits=device_model(sample.to(device)).cpu()
        device_error=float((reference-device_logits).abs().max())
        if not torch.allclose(reference,device_logits,atol=2e-4,rtol=2e-4):
            raise RuntimeError(f'Saved device reload mismatch {device_error}')
    result={'status':'Real-data screen complete','model':args.model,'seed':args.seed,'epochs_completed':args.epochs,
            'best_epoch':best_epoch,'validation_macro_f1':best,'updates':updates,
            'training_examples_seen':len(x)*args.epochs,'training_scored_bases_seen':int((y!=-100).sum())*args.epochs if dense else None,
            'validation_examples_or_positions':len(truth),'training_seconds':training_seconds,'cache_seconds':cache_seconds,
            'peak_process_lifetime_rss_bytes':int(peak_process_memory_mib()*1024**2),
            'parameters':info['parameters'],'trainable_parameters':info['trainable_parameters'],
            'saved_reload_max_abs_logit_error':max_error,'saved_device_reload_max_abs_logit_error':device_error,
            'artifact':str(out/'artifact')}
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


def main():
    """Create an immutable trial root; preserve explicit failure evidence."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',required=True,choices=['residual','attention','dense_residual','unet','transformer','splicebert'])
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--input-length',type=int,choices=[320,510],default=320)
    parser.add_argument('--cache-from',type=Path,help='Trusted identical frozen-BERT representation source trial.')
    parser.add_argument('--epochs',type=int,default=6)
    parser.add_argument('--device',default='mps',choices=['cpu','mps'])
    args=parser.parse_args()
    if args.epochs<1 or args.seed<0: parser.error('Epochs must be positive and seed nonnegative')
    trial_name=f'{args.model}510' if args.input_length==510 else args.model
    out=ROOT/f'trials/{trial_name}_s{args.seed}'
    out.mkdir(parents=True,exist_ok=False)
    try:
        run(args,out)
    except Exception as exc:
        (out/'failure.json').write_text(json.dumps({'status':'Real-data screen incomplete','error':repr(exc),'traceback':traceback.format_exc()},indent=2)+'\n')
        raise


if __name__=='__main__':
    main()
