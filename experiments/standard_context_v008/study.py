"""Reuse frozen v007 fit/scan machinery with v008-only models and output paths."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time
from context import Context,load,receptive_field

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]
spec=importlib.util.spec_from_file_location('v008_inherited_run',BASE/'experiments/standard_residual_v007/run.py')
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
ROOT=BASE/'results/standard_context_v008'
PRIOR=BASE/'results/standard_residual_v007'
r.ROOT=ROOT;r.HERE=HERE;r.Backbone=Context;r.load=load
BASE_CONFIG=dict(length=320,channels=32,dilations=[1,2,4,8,16,32],head='anchor+mean')
r.PRESETS={name:dict(BASE_CONFIG,context=mode) for name,mode in [('control','none'),('attention','attention'),('pool','pool')]}


def save(model,destination,config,sample):
    destination.mkdir(parents=True,exist_ok=False);model.cpu().eval()
    r.torch.save(model.state_dict(),destination/'weights.pt')
    r.torch.jit.script(model).save(str(destination/'model.ts'))
    r.dump(destination/'metadata.json',dict(stage='standard_context_v008',length=320,grid=1,labels=['none','donor','acceptor'],
        config=config,parameters=sum(p.numel() for p in model.parameters()),anchor_receptive_field=receptive_field(model),
        model_sha256=r.file_sha256(destination/'model.ts'),weights_sha256=r.file_sha256(destination/'weights.pt')))
    reloaded,_=load(destination)
    with r.torch.inference_mode():
        expected=model(sample);actual=reloaded(sample);assert r.torch.equal(expected,actual)
        mps=reloaded.to('mps')(sample.to('mps')).cpu()
        assert r.torch.allclose(expected,mps,atol=2e-4,rtol=2e-4)
    return dict(cpu_max_logit_error=float((expected-actual).abs().max()),mps_max_logit_error=float((expected-mps).abs().max()))
r.save=save


def prepare():
    audit=json.loads((PRIOR/'audit.json').read_text())
    protected={str(p):r.file_sha256(p) for root in (PRIOR,BASE/'experiments/standard_residual_v007') for p in root.rglob('*') if p.is_file() and p.suffix!='.pyc'}
    protected.update(audit['protected_hashes'])
    for p,h in protected.items():assert r.file_sha256(p)==h,(p,'inherited input changed')
    assert r.file_sha256(r.inherited.FASTA)==audit['fasta_sha256']
    assert r.file_sha256(r.inherited.GFF)==audit['gff_sha256']
    for split in ('train','validation'):
        source=PRIOR/f'{split}.csv'
        assert r.file_sha256(source)==audit['cohorts'][split]['sha256']
        (ROOT/source.name).symlink_to(source)
    r.dump(ROOT/'audit.json',dict(audit,protected_hashes=protected,source_hashes=r.source_hashes(),stage='standard_context_v008',created_epoch=time.time()))
    # Reuse the exact compatible fit/evaluation, never write through these links.
    trial='control_s42_e12'
    config=json.loads((PRIOR/f'trials/{trial}/config.json').read_text())
    assert all(config[k]==v for k,v in BASE_CONFIG.items())
    assert config['seed']==42 and config['epochs']==12 and config['shuffle_seed']==42
    fit=json.loads((PRIOR/f'trials/{trial}/result.json').read_text())
    assert fit['status']=='complete' and fit['epochs_completed']==12 and fit['train_rows']==272275 and fit['validation_rows']==69898
    model,info=load(PRIOR/f'trials/{trial}/artifact');del model
    for name in ('trials','evaluations'):
        (ROOT/name).mkdir(exist_ok=True);(ROOT/name/trial).symlink_to(PRIOR/name/trial,target_is_directory=True)
    for role in r.inherited.PANELS:
        (ROOT/f'{role}_shared_keys.npz').symlink_to(PRIOR/f'{role}_shared_keys.npz')
    r.dump(ROOT/'reuse.json',dict(trial=trial,artifact=info,fit=fit,source_config=config,
        reason='identical matched cohorts, initialization, full budget, tuning rules, reference and eligible positions',
        exposed_roles=['tune','select','assessment'],prior_recipe_sha256=r.file_sha256(BASE/'experiments/standard_residual_v007/recipe.json')))
    print('Verified inherited data and compatible seed42 control; protected files',len(protected),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','preflight','fit','measure'])
    parser.add_argument('--name',choices=list(r.PRESETS));parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--trial');parser.add_argument('--assessment',action='store_true');args=parser.parse_args()
    r.torch.set_num_threads(1)
    if args.stage=='prepare':prepare()
    elif args.stage=='preflight':r.preflight()
    elif args.stage=='fit':r.fit(args.name,args.seed,12)
    else:
        assert args.trial!='control_s42_e12','Never write into a reused evaluation'
        r.measure(args.trial,('assessment',) if args.assessment else ('tune','select'))
