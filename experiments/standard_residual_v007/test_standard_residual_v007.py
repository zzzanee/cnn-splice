"""Small contract checks: matched control, true context, RF, calls and bounds."""
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from backbone import Backbone,receptive_field,load
# Avoid the shared module name 'run' when pytest collects other experiment stages.
spec=importlib.util.spec_from_file_location('residual_v007_run',HERE/'run.py')
study=importlib.util.module_from_spec(spec);spec.loader.exec_module(study)
from train_cnn import ResidualCNN
from scanner import scan,eligible
from scan_cnn import anchored_window,reverse_complement


def test_original_control_identical():
    torch.set_num_threads(1);torch.manual_seed(42)
    original=ResidualCNN(320).eval();candidate=Backbone().eval()
    candidate.load_state_dict(original.state_dict())
    x=torch.randn(3,4,320)
    assert torch.equal(original(x),candidate(x))
    assert sum(p.numel() for p in original.parameters())==sum(p.numel() for p in candidate.parameters())


@pytest.mark.parametrize('name,rf',[('control',259),('width48',259),('width64',259),('input640',259),('context640',515),('context1280',1027)])
def test_fields_and_shapes(name,rf):
    config=study.PRESETS[name];model=Backbone(**config).eval()
    assert receptive_field(model)==rf
    assert model(torch.zeros(2,4,config['length'])).shape==(2,3)
    assert model.head[0].weight.shape==(64,config['channels']*2)
    assert torch.jit.script(model)(torch.zeros(2,4,config['length'])).shape==(2,3)


def test_real_flanks_both_strands():
    text='ACGT'*1000
    for strand in '+-':
        short=anchored_window(text,2001,strand,160)
        long=anchored_window(text,2001,strand,640)
        assert long[480:800]==short
    assert anchored_window(text,1,'+',640) is None
    assert not eligible(text[:1279],640).any()
    assert eligible(text[:1280],640).sum()==1


def test_scan_ends_and_calls():
    model=Backbone(length=640).eval()
    frame,cov=scan(model,{'length':640,'grid':1},'ACGT'*200)
    assert cov['requested_strand_positions']==1600
    assert cov['sequence_end']==1278
    assert len(frame)==322
    policy={profile:{'donor':0.,'acceptor':None} for profile in ('balanced','recall70')}
    calls=study.assemble(frame,policy)
    assert len(calls)==len(frame)*2
    assert all(c['label']=='donor' and 1<=c['position']<=800 for c in calls)


def test_hash_bound_reload(tmp_path):
    config=study.PRESETS['context640'];model=Backbone(**config).eval()
    destination=tmp_path/'artifact';destination.mkdir()
    from train_cnn import file_sha256
    study.dump(destination/'metadata.json',dict(stage='standard_residual_v007',length=640,grid=1,labels=['none','donor','acceptor'],model_sha256='bad'))
    torch.jit.script(model).save(str(destination/'model.ts'))
    with pytest.raises(ValueError,match='hash'):load(destination)
    meta=dict(stage='standard_residual_v007',length=640,grid=1,labels=['none','donor','acceptor'],model_sha256=file_sha256(destination/'model.ts'))
    study.dump(destination/'metadata.json',meta)
    loaded,_=load(destination)
    x=torch.randn(2,4,640)
    assert torch.equal(model(x),loaded(x))


def test_supervisor_timeout(tmp_path):
    spec=importlib.util.spec_from_file_location('residual_supervise',HERE/'supervise.py')
    supervisor=importlib.util.module_from_spec(spec);spec.loader.exec_module(supervisor)
    import time
    supervisor.ROOT=tmp_path
    now=time.time();study.dump(tmp_path/'clock.json',dict(deadline_epoch=now+2000,heavy_stop_epoch=now+500,
        recorded_monotonic=time.monotonic(),remaining_at_record=2000))
    state=supervisor.run('timeout',[sys.executable,'-c','import time;time.sleep(30)'],.1)
    assert not state['complete'] and state['stop_reason']=='time_or_resource_bound'
    assert state['returncode']!=0
    import psutil
    assert not psutil.pid_exists(state['pid'])
    assert not psutil.pid_exists(state['guard_pid'])
