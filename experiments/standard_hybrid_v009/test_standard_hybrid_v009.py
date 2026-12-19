"""Focused route/coordinate tests; no locked-test data or training."""
import importlib.util
from pathlib import Path
import sys

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from hybrid import c, np, torch, request, routes, reverse_complement
torch.set_num_threads(1)
spec = importlib.util.spec_from_file_location('v009_run', HERE/'run.py')
v009 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v009)
crop_arrays, routed_gate = v009.crop_arrays, v009.routed_gate


class CountingModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.windows = 0

    def forward(self, x):
        self.windows += len(x)
        # Context-sensitive, deterministic scores catch reversed/cropped windows.
        a = x[:,0,:].mean(1)
        b = x[:,1,x.shape[2]//2]
        return torch.stack((a, b, 1-a-b), 1)


def setup_models():
    models = {'short': CountingModel(), 'long': CountingModel()}
    policies = {b: {p: {'donor': .25, 'acceptor': .35} for p in ('balanced','recall70','recall80','recall90','recall95')} for b in models}
    return models, policies


@pytest.mark.parametrize('n', [319,320,321,1000,1279,1280,1281,2000])
def test_exact_boundaries_no_duplicates_and_assigned_execution(n):
    models, policies = setup_models()
    text = ('ACGT'*((n+3)//4))[:n]
    f, calls, cov = request(models, policies, text, device='cpu')
    long = max(0,n-1279)*2
    eligible = max(0,n-319)*2
    assert cov['scored_strand_positions'] == eligible
    assert cov['executed_windows'] == {'short': eligible-long, 'long': long}
    assert models['short'].windows == eligible-long and models['long'].windows == long
    assert cov['sequence_end']+cov['ambiguous']+eligible == 2*n
    assert not f.duplicated(['strand','position']).any()
    keys=[(x['strand'],x['position'],x['label'],x['profile']) for x in calls]
    assert len(keys) == len(set(keys))
    for strand in ('+', '-'):
        oriented=text if strand=='+' else reverse_complement(text)
        assert np.array_equal(routes(oriented)>=2,c.eligible(oriented,160))


def test_1kb_identical_short_behavior():
    models, policies=setup_models();text='ACGT'*250
    f,calls,cov=request(models,policies,text,device='cpu')
    g,short_calls,short_cov=request(models,policies,text,device='cpu',use_long=False)
    assert f.equals(g) and calls==short_calls and cov==short_cov
    assert models['long'].windows==0
    direct,_=c.scan(models['short'],{'length':320,'grid':1},text,device='cpu')
    assert np.array_equal(f.position,direct.position)
    assert np.array_equal(f[['score_donor','score_acceptor']],direct[['score_donor','score_acceptor']])


def test_ambiguity_invalidates_only_long_when_short_window_fits():
    text=list('A'*2000);text[300]='N';text=''.join(text)
    route=routes(text)
    assert route[800]==2 and c.eligible(text,160)[800] and not c.eligible(text,640)[800]
    models,policies=setup_models();f,_,cov=request(models,policies,text,device='cpu')
    assert f.loc[(f.strand=='+')&(f.position==801),'long_reason'].item()=='ambiguous'
    assert cov['ambiguous']>0
    for strand,oriented in (('+',text),('-',reverse_complement(text))):
        expected=np.flatnonzero(c.eligible(oriented,160))
        actual=f.loc[f.strand==strand,'position'].to_numpy()
        expected=np.sort(expected+1 if strand=='+' else len(text)-expected)
        assert np.array_equal(actual,expected)


def test_reverse_complement_coordinates_and_motifs():
    rng=np.random.default_rng(42);text=''.join(rng.choice(list('ACGT'),2000))
    models,policies=setup_models();f,_,_=request(models,policies,text,device='cpu')
    g,_,_=request(models,policies,reverse_complement(text),device='cpu')
    g['position']=len(text)+1-g.position;g['strand']=g.strand.map({'+':'-','-':'+'})
    g=g.sort_values(['strand','position']).reset_index(drop=True)
    assert f.equals(g)


@pytest.mark.parametrize('text', ['', 'ACGT-', 'ACGT🙂', None])
def test_invalid_query(text):
    models,policies=setup_models()
    with pytest.raises(ValueError):request(models,policies,text,device='cpu')


@pytest.mark.parametrize('n',[319,320,321,1000,1279,1280,1281,2000])
def test_replay_masks_match_direct_routes_both_strands(n):
    start=12345
    a={'position':np.tile(np.arange(start,start+n),2),'strand':np.repeat([False,True],n)}
    short,long=crop_arrays(a,start,n)
    r=routes('A'*n)
    assert np.array_equal(short,np.r_[r>=2,(r>=2)[::-1]])
    assert np.array_equal(long,np.r_[r==3,(r==3)[::-1]])


def test_supervisor_timeout_cleans_owned_process_group(tmp_path):
    spec=importlib.util.spec_from_file_location('v009_test_supervisor',HERE/'supervise.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    import json,time,psutil
    now=time.time()
    clock=dict(deadline_epoch=now+30,heavy_stop_epoch=now+25,remaining_at_record=30,recorded_monotonic=time.monotonic())
    (tmp_path/'clock.json').write_text(json.dumps(clock));module.owned.ROOT=tmp_path
    state=module.owned.run('timeout',[sys.executable,'-c','import time; time.sleep(30)'],.1)
    assert not state['complete'] and state['stop_reason']=='time_or_resource_bound'
    assert not psutil.pid_exists(state['pid'])
    if 'guard_pid' in state:assert not psutil.pid_exists(state['guard_pid'])
