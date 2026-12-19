"""Context identity, signed offsets, scripting, anchors and owned timeout checks."""
import importlib.util
from pathlib import Path
import sys
import pytest
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from context import Context,Backbone
sys.path.insert(0,str(HERE.parent/'model_comparison_v005'))
from models import LocalAttention
from scanner import scan


def test_exact_control_and_historical_attention():
    torch.set_num_threads(1)
    for cls,mode in [(Backbone,'none'),(LocalAttention,'attention')]:
        torch.manual_seed(42);original=cls().eval()
        torch.manual_seed(42);candidate=Context(context=mode).eval()
        assert original.state_dict().keys()==candidate.state_dict().keys()
        for k,v in original.state_dict().items():assert torch.equal(v,candidate.state_dict()[k])
        x=torch.randn(3,4,320)
        assert torch.equal(original(x),candidate(x))


@pytest.mark.parametrize('mode',['none','attention','pool'])
def test_backward_script_and_signed_boundaries(mode):
    model=Context(context=mode);x=torch.randn(2,4,320)
    model(x).sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    model.eval();script=torch.jit.script(model)
    assert torch.equal(model(x),script(x))
    assert model.anchor==160 and model.left==96 and model.right==225
    assert list(range(model.left-model.anchor,model.right-model.anchor))==list(range(-64,65))
    if mode=='attention':
        # Relative rows are signed genomic-in-transcript offsets, never absolute distances.
        before=model(x).detach().clone()
        with torch.no_grad():model.relative.copy_(model.relative.flip(0))
        assert not torch.equal(model(x),before)
        assert torch.equal(model(x),script(x))


def test_native_scan_query_ends():
    model=Context(context='attention').eval()
    for length,count in [(319,0),(320,2),(321,4)]:
        frame,cov=scan(model,{'length':320,'grid':1},('ACGT'*81)[:length])
        assert len(frame)==count
        assert cov['sequence_end']==2*length-count
    frame,_=scan(model,{'length':320,'grid':1},'A'*400+'N'+'A'*400)
    assert not frame.position.between(242,560).any()


def test_recall_diagnostics_and_length_bins(tmp_path,monkeypatch):
    spec=importlib.util.spec_from_file_location('v008_diagnostics_test',HERE/'diagnostics.py')
    diagnostic=importlib.util.module_from_spec(spec);spec.loader.exec_module(diagnostic)
    np=diagnostic.np
    point=diagnostic.recall_point(np.array([True,False,True,False]),np.array([.9,.8,.7,.1]),1.)
    assert point['achieved_recall']==1. and point['precision']==pytest.approx(2/3)
    assert diagnostic.recall_point(np.zeros(2,bool),np.ones(2),.7) is None
    assert diagnostic.length_bin('intron',99)=='<100'
    assert diagnostic.length_bin('intron',100)=='100-999'
    assert diagnostic.length_bin('intron',1000)=='>=1000'
    assert diagnostic.length_bin('exon',300)=='>=300'
    gff=tmp_path/'annotation.gff3'
    chrom=diagnostic.r.inherited.CHROM
    gff.write_text('\n'.join([
        f'{chrom}\tfixture\ttranscript\t1\t40\t.\t+\t.\tID=rna-plus',
        f'{chrom}\tfixture\texon\t1\t10\t.\t+\t.\tParent=rna-plus',
        f'{chrom}\tfixture\texon\t21\t40\t.\t+\t.\tParent=rna-plus',
        f'{chrom}\tfixture\tncRNA\t51\t100\t.\t-\t.\tID=rna-minus',
        f'{chrom}\tfixture\texon\t51\t60\t.\t-\t.\tParent=rna-minus',
        f'{chrom}\tfixture\texon\t81\t100\t.\t-\t.\tParent=rna-minus'])+'\n')
    monkeypatch.setattr(diagnostic.r.inherited,'GFF',gff)
    lengths=diagnostic.site_lengths()
    assert lengths[False,11,'donor']==dict(intron=10,exon=10)
    assert lengths[False,20,'acceptor']==dict(intron=10,exon=20)
    assert lengths[True,80,'donor']==dict(intron=20,exon=20)
    assert lengths[True,61,'acceptor']==dict(intron=20,exon=10)


def test_supervised_timeout(tmp_path):
    spec=importlib.util.spec_from_file_location('v008_supervise_test',HERE/'supervise.py')
    sup=importlib.util.module_from_spec(spec);spec.loader.exec_module(sup)
    import time,json,psutil
    sup.parent.ROOT=tmp_path;now=time.time()
    (tmp_path/'clock.json').write_text(json.dumps(dict(deadline_epoch=now+2000,heavy_stop_epoch=now+500,recorded_monotonic=time.monotonic(),remaining_at_record=2000)))
    state=sup.run('timeout',[sys.executable,'-c','import time;time.sleep(30)'],.1)
    assert not state['complete'] and state['stop_reason']=='time_or_resource_bound'
    assert not psutil.pid_exists(state['pid']) and not psutil.pid_exists(state['guard_pid'])
