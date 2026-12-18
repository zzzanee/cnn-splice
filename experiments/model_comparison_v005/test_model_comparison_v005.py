"""Small synthetic checks for architecture, coordinates, chunk grid and contracts."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).parent))
from models import make_model, save_artifact, load_artifact, unet_dependency
from scanner import scan, eligible, encode_context
from prepare import site_tracks
from train_cnn import load_bundle
import pandas as pd


torch.set_num_threads(1)


@pytest.mark.parametrize('name',['residual','attention','transformer','dense_residual','unet'])
def test_backward_export_reload(tmp_path,name):
    torch.manual_seed(42)
    model=make_model(name)
    dense=name in ('dense_residual','unet')
    x=torch.nn.functional.one_hot(torch.randint(4,(2,321 if dense else 320)),4).transpose(1,2).float()
    y=model(x)
    assert tuple(y.shape)==((2,3,321) if dense else (2,3))
    y.square().mean().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    if name=='attention':
        assert model.relative.grad.abs().sum()>0
        captured=[]
        hook=model.head.register_forward_pre_hook(lambda m,args:captured.append(args[0].detach()))
        model.eval()(x)
        assert torch.allclose(captured[0][:,32:],model.features(x).mean(2))
        hook.remove()
    save_artifact(model,tmp_path/'artifact',name,{})
    loaded,info=load_artifact(tmp_path/'artifact')
    with torch.inference_mode():
        assert torch.allclose(loaded(x),model.eval()(x),atol=1e-6)
    with pytest.raises(FileExistsError):
        save_artifact(model,tmp_path/'artifact',name,{})
    (tmp_path/'artifact/model.ts').write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='hash'):
        load_artifact(tmp_path/'artifact')


@pytest.mark.parametrize('name',['dense_residual','unet'])
@pytest.mark.parametrize('length',[1024,1025])
@pytest.mark.parametrize('ambiguity',[False,True])
def test_dense_boundaries_and_full_record(name,length,ambiguity):
    torch.manual_seed(11)
    model=make_model(name).eval()
    rng=np.random.default_rng(9)
    sequence=''.join(rng.choice(list('ACGT'),length))
    if ambiguity:
        sequence=sequence[:500]+'N'+sequence[501:]
    info={'grid':4 if name=='unet' else 1,'length':None}
    scores,coverage=scan(model,info,sequence,core=128)
    other,other_coverage=scan(model,info,sequence,core=256)
    assert coverage==other_coverage
    assert scores[['chrom','strand','position']].equals(other[['chrom','strand','position']])
    assert np.allclose(scores.filter(like='score_'),other.filter(like='score_'),atol=2e-6,rtol=2e-5)
    from scan_cnn import reverse_complement
    for strand in ('+','-'):
        oriented=sequence if strand=='+' else reverse_complement(sequence)
        with torch.inference_mode():
            full=model(encode_context(oriented).unsqueeze(0)).softmax(1)[0].numpy()
        subset=scores[scores.strand==strand]
        indexes=subset.position.to_numpy()-1 if strand=='+' else length-subset.position.to_numpy()
        assert np.allclose(subset.filter(like='score_'),full[:,indexes].T,atol=2e-6,rtol=2e-5)
    subset,subcoverage=scan(model,info,sequence,start=200,end=800,core=256)
    expected=scores[scores.position.between(200,800)].reset_index(drop=True)
    assert subset[['strand','position']].equals(expected[['strand','position']])
    assert np.allclose(subset.filter(like='score_'),expected.filter(like='score_'),atol=2e-6,rtol=2e-5)
    assert coverage['requested_strand_positions']==2*length
    assert coverage['sequence_end']==638
    if ambiguity:
        assert coverage['ambiguous']>0


def test_unet_receptive_field_exact(monkeypatch):
    # Average pooling exposes every potential dependency; max-pool ties hide paths.
    import models
    monkeypatch.setattr(models.F,'max_pool1d',torch.nn.functional.avg_pool1d)
    model=make_model('unet')
    for parameter in model.parameters():
        torch.nn.init.constant_(parameter,.01)
    for phase in range(4):
        x=torch.ones(1,4,512,requires_grad=True)
        j=256+phase
        model(x)[0,0,j].backward()
        nonzero=torch.nonzero(x.grad[0].abs().sum(0)>0).flatten()
        assert (int(nonzero[0]),int(nonzero[-1]))==unet_dependency(j)
        assert len(nonzero)==44


def test_coordinate_mapping_and_empty_short():
    class BaseModel(torch.nn.Module):
        def forward(self,x):
            return x[:,:3]
    sequence='ACGT'*250
    scores,counts=scan(BaseModel(),{'grid':1,'length':None},sequence,core=127)
    for row in scores.itertuples():
        base=sequence[row.position-1]
        if row.strand=='-': base=base.translate(str.maketrans('ACGT','TGCA'))
        expected=torch.tensor([float(base==c) for c in 'ACG']).softmax(0).numpy()
        assert np.allclose([row.score_none,row.score_donor,row.score_acceptor],expected)
    scores,counts=scan(BaseModel(),{'grid':1,'length':None},'ACGT'*20)
    assert scores.empty and counts['sequence_end']==160
    assert eligible('A'*320).sum()==1
    assert eligible('A'*319).sum()==0
    with pytest.raises(ValueError): scan(BaseModel(),{'grid':4,'length':None},sequence,core=127)


def test_dual_role_shared_exclusion():
    sites=pd.DataFrame([['c','+',200,'donor'],['c','+',200,'acceptor'],['c','-',100,'acceptor']],columns=['chrom','strand','position','label'])
    tracks,conflicts=site_tracks({'c':'A'*1000},sites)
    assert tracks['c','+'][199]==-100 and tracks['c','-'][900]==2
    assert conflicts==[('c','+',200)]


@pytest.mark.parametrize('length',[320,510])
def test_optional_bert_export_dynamic_batches(tmp_path,length):
    optional=Path('results/model_comparison_v005/.optional')
    if optional.exists(): sys.path.insert(0,str(optional.resolve()))
    transformers=pytest.importorskip('transformers')
    from models import FrozenSpliceBERT
    backbone=transformers.BertModel(transformers.BertConfig(vocab_size=10,hidden_size=16,
        num_hidden_layers=1,num_attention_heads=2,intermediate_size=32,max_position_embeddings=512),add_pooling_layer=False)
    model=FrozenSpliceBERT(backbone,[6,7,8,9],2,3).eval()
    save_artifact(model,tmp_path/'artifact','splicebert',{'input_bases':length})
    loaded,info=load_artifact(tmp_path/'artifact')
    assert info['length']==length
    for batch in (1,2,7):
        x=torch.nn.functional.one_hot(torch.randint(4,(batch,length)),4).transpose(1,2).float()
        with torch.inference_mode():
            assert torch.allclose(model(x),loaded(x),atol=2e-5,rtol=2e-4)
    # Device-specific constants in the original trace caused the real MPS failure.
    graph=str(loaded.backbone.graph)
    assert 'aten::ones(' not in graph


def test_long_context_anchor_and_coverage():
    from scan_cnn import anchored_window,reverse_complement
    sequence=''.join(np.random.default_rng(17).choice(list('ACGT'),1200))
    for strand in ('+','-'):
        short=anchored_window(sequence,600,strand,160)
        long=anchored_window(sequence,600,strand,255)
        assert long[95:415]==short
        assert long[255]==(sequence[599] if strand=='+' else reverse_complement(sequence[599]))
    class Anchored(torch.nn.Module):
        def forward(self,x): return x[:,:3,x.shape[-1]//2]
    a,ca=scan(Anchored(),{'length':320,'grid':1},sequence,coverage_radius=255)
    b,cb=scan(Anchored(),{'length':510,'grid':1},sequence)
    assert ca==cb and ca['sequence_end']==1018
    assert a[['strand','position']].equals(b[['strand','position']])
    assert np.allclose(a.filter(like='score_'),b.filter(like='score_'))


def test_exhaustive_ap_and_nulls():
    from evaluate import average_precisions
    scores=pd.DataFrame({'chrom':['c']*4,'strand':['+']*4,'position':[1,2,3,4],
                         'score_donor':[.9,.8,.7,.6],'score_acceptor':[.1,.2,.3,.4],
                         'donor_canonical':[True,True,False,False],
                         'acceptor_canonical':[False]*4})
    sites={('c','+',2,'donor'):{'canonical':True,'status':'scorable'}}
    result=average_precisions(scores,sites)
    assert result[0]['exhaustive_average_precision']==.5
    assert result[0]['shared_eligible_strand_positions']==4
    assert result[3]['exhaustive_average_precision'] is None


@pytest.mark.parametrize('dense',[False,True])
def test_training_loop_end_to_end(tmp_path,monkeypatch,dense):
    import train
    from argparse import Namespace
    root=tmp_path/'experiment'; data=root/'data'; data.mkdir(parents=True)
    monkeypatch.setattr(train,'ROOT',root)
    (data/'manifest.json').write_text('{}')
    for split in ('train','validation'):
        if dense:
            y=np.zeros((3,1024),dtype=np.int64); y[:,300]=1; y[:,600]=2
            np.savez(data/f'dense_{split}.npz',sequences=np.array(['ACGT'*336]*3),targets=y)
        else:
            pd.DataFrame({'sequence':['ACGT'*80,'GTAC'*80,'CAGT'*80],
                          'label':['none','donor','acceptor']}).to_csv(data/f'anchored_{split}.csv',index=False)
    from train_cnn import file_sha256
    (data/'manifest.json').write_text(json.dumps({'outputs':{str(p):file_sha256(p) for p in data.iterdir() if p.name!='manifest.json'}}))
    out=root/'trial'; out.mkdir()
    train.run(Namespace(seed=42,model='dense_residual' if dense else 'residual',device='cpu',epochs=1),out)
    result=json.loads((out/'result.json').read_text())
    assert result['status']=='Real-data screen complete'
    assert result['updates']==1 and result['saved_reload_max_abs_logit_error']==0
    assert json.loads((out/'config.json').read_text())['test_evaluated'] is False


def test_cli_streaming_blocks(tmp_path,monkeypatch):
    import scan as cli
    artifact=tmp_path/'artifact'
    model=make_model('dense_residual').eval()
    save_artifact(model,artifact,'dense_residual',{})
    sequence='ACGT'*200
    fasta=tmp_path/'query.fa'; fasta.write_text('>query\n'+sequence+'\n>short\nACGT\n')
    output=tmp_path/'output'
    monkeypatch.setattr(cli,'OUTPUT_BLOCK',200)
    monkeypatch.setattr(sys,'argv',['scan.py','--artifact',str(artifact),'--fasta',str(fasta),'--output-dir',str(output),'--core','128'])
    cli.main()
    actual=pd.read_csv(output/'scores.csv').sort_values(['chrom','strand','position']).reset_index(drop=True)
    expected,coverage=scan(model,{'length':None,'grid':1},sequence,core=128)
    assert actual[['chrom','strand','position']].equals(expected[['chrom','strand','position']])
    assert np.allclose(actual.filter(like='score_'),expected.filter(like='score_'),atol=2e-6,rtol=2e-5)
    summary=json.loads((output/'summary.json').read_text())
    assert summary['coverage']['query']==coverage
    assert summary['coverage']['short']['sequence_end']==8
    assert summary['batch_size']==1


def test_threshold_contract(tmp_path):
    from scan import load_policy
    from train_cnn import file_sha256
    (tmp_path/'model.ts').write_bytes(b'fixture')
    (tmp_path/'metadata.json').write_text('{}')
    policy={'_contract':'cnn-splice-experimental-thresholds-v1','_model_sha256':file_sha256(tmp_path/'model.ts'),
            '_metadata_sha256':file_sha256(tmp_path/'metadata.json')}
    for profile in ('balanced','sensitive'):
        policy[profile]={'donor':{'threshold':.5},'acceptor':{'threshold':None}}
    path=tmp_path/'policy.json'; path.write_text(json.dumps(policy))
    assert load_policy(path,tmp_path)['balanced']['donor']['threshold']==.5
    for bad in [float('nan'),-1,1.1,True,'0.5']:
        policy['balanced']['donor']['threshold']=bad; path.write_text(json.dumps(policy))
        with pytest.raises(ValueError,match='Threshold'): load_policy(path,tmp_path)
    policy['balanced']['donor']['threshold']=.5; policy['_model_sha256']='wrong'; path.write_text(json.dumps(policy))
    with pytest.raises(ValueError,match='identity'): load_policy(path,tmp_path)


def test_frozen_cache_reuse_and_provenance(tmp_path,monkeypatch):
    import train,pretrained
    from models import FrozenSpliceBERT
    from train_cnn import file_sha256
    from types import SimpleNamespace
    root=tmp_path/'experiment'; data=root/'data'; data.mkdir(parents=True)
    monkeypatch.setattr(train,'ROOT',root)
    tables={}
    for split in ('train','validation'):
        path=data/f'anchored_{split}.csv'
        pd.DataFrame({'sequence':['ACGT'*80]*3,'label':['none','donor','acceptor']}).to_csv(path,index=False)
        tables[str(path)]=file_sha256(path)
    (data/'manifest.json').write_text(json.dumps({'outputs':tables}))
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.config=SimpleNamespace(hidden_size=512); self.embedding=torch.nn.Embedding(10,512)
        def forward(self,input_ids,attention_mask,token_type_ids,return_dict=False):
            return (self.embedding(input_ids),)
    identity={'files':{'fixture':'hash'},'backbone_frozen':True}
    monkeypatch.setattr(pretrained,'load_pretrained',lambda length:(FrozenSpliceBERT(Tiny(),[6,7,8,9],2,3),identity))
    source=root/'source'; source.mkdir()
    torch.save({split:(torch.zeros(3,1024),torch.tensor([0,1,2])) for split in ('train','validation')},source/'frozen_representations.pt')
    config={'model':'splicebert','input_bases':320,'data_manifest_sha256':file_sha256(data/'manifest.json'),
            'long_context_manifest_sha256':None,'pretrained':identity}
    (source/'config.json').write_text(json.dumps(config)); (source/'result.json').write_text('{"cache_seconds":3}')
    def unexpected(*args): raise AssertionError('Backbone cache recomputed')
    monkeypatch.setattr(train,'cache_representations',unexpected)
    out=root/'trial'; out.mkdir()
    args=SimpleNamespace(seed=73,model='splicebert',device='cpu',epochs=1,input_length=320,cache_from=source)
    train.run(args,out)
    assert json.loads((out/'config.json').read_text())['reused_frozen_cache']['sha256']==file_sha256(source/'frozen_representations.pt')
    per_class=pd.read_csv(out/'validation_per_class.csv')
    assert per_class.loc[per_class.predicted_count==0,'precision'].isna().all()
    config['input_bases']=510; (source/'config.json').write_text(json.dumps(config))
    bad=root/'bad'; bad.mkdir()
    with pytest.raises(ValueError,match='provenance'): train.run(args,bad)


def test_job_timeout_and_preservation(tmp_path):
    import os,subprocess
    root=tmp_path/'owned'
    env=dict(os.environ,CNN_SPLICE_EXPERIMENT_ROOT=str(root),CNN_SPLICE_DEADLINE_UTC='2099-01-01T00:00:00+00:00')
    argv=[sys.executable,'experiments/model_comparison_v005/job.py','--name','timeout','--seconds','1',
          sys.executable,'-u','-c','import time; print("partial",flush=True); time.sleep(30)']
    completed=subprocess.run(argv,env=env,capture_output=True,text=True,timeout=10)
    assert completed.returncode!=0
    state=json.loads((root/'jobs/timeout/state.json').read_text())
    assert state['stop_reason']=='deadline_or_resource_bound'
    assert 'partial' in (root/'jobs/timeout/output.log').read_text()
    assert subprocess.run(argv,env=env,capture_output=True,timeout=10).returncode!=0
    assert 'partial' in (root/'jobs/timeout/output.log').read_text()


def test_job_group_permission_fallback(tmp_path,monkeypatch):
    import job
    monkeypatch.setattr(job,'ROOT',tmp_path/'owned')
    monkeypatch.setenv('CNN_SPLICE_DEADLINE_UTC','2099-01-01T00:00:00+00:00')
    def denied(*args): raise PermissionError('fixture')
    monkeypatch.setattr(job.os,'killpg',denied)
    monkeypatch.setattr(sys,'argv',['job.py','--name','limited','--seconds','1',sys.executable,'-c','import time; time.sleep(30)'])
    with pytest.raises(SystemExit): job.main()
    state=json.loads((job.ROOT/'jobs/limited/state.json').read_text())
    assert state['returncode']!=0 and state['stop_reason']=='deadline_or_resource_bound'


def test_legacy_loader_unchanged():
    path=Path('results/architecture_comparison_v001/models/c_elegans/WBcel235/finalist_residual_w160_s42')
    if not path.exists(): pytest.skip('Historical local bundle unavailable')
    loaded,info=load_bundle(path,torch.device('cpu'))
    direct=torch.jit.load(str(path/'model.ts')).eval()
    x=torch.nn.functional.one_hot(torch.randint(4,(4,320)),4).transpose(1,2).float()
    with torch.inference_mode():
        assert torch.equal(loaded(x),direct(x))
