"""Focused tests: exact candidate definitions, crop masks and routed metrics."""
import importlib.util
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('v009b_test_study',HERE/'study.py')
s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)
np=s.np
s.torch.set_num_threads(1)


def test_calibration_matches_brute_definitions_and_ties():
    rng=np.random.default_rng(9)
    for repeat in range(10):
        parts=[]
        for j in range(3):
            truth=rng.random(20)<.3;truth[0]=True
            parts.append((truth,np.round(rng.random(20),1)))
        fitted=s.fit_thresholds(parts)
        thresholds=np.unique(np.concatenate([p[1] for p in parts]))[::-1]
        f=np.array([[s.operating(y,score,t)['f1'] for t in thresholds] for y,score in parts])
        mean=f.mean(0);worst=f.min(0)
        assert fitted['region_macro_f1']==thresholds[np.flatnonzero(mean==mean.max())[0]]
        assert fitted['region_plateau005']==thresholds[np.flatnonzero(mean>=mean.max()-.005)[-1]]
        valid=worst==worst.max()
        assert fitted['region_minimax_f1']==thresholds[np.flatnonzero(valid&(mean==mean[valid].max()))[0]]
        assert fitted['baseline']==s.c.thresholds(np.concatenate([p[0] for p in parts]),np.concatenate([p[1] for p in parts]))['balanced']


def test_tiled_strand_masks_match_original_crop_union():
    for n in (1000,2000,10000):
        start=12345;length=20000
        a={'position':np.tile(np.arange(start,start+length),2),'strand':np.repeat([False,True],length)}
        short,long=s.masks(a,start,n)
        oldshort=np.zeros(2*length,bool);oldlong=oldshort.copy()
        for at in range(0,length,n):
            x,y=s.v.crop_arrays(a,start+at,n);oldshort|=x;oldlong|=y
        assert np.array_equal(short,oldshort) and np.array_equal(long,oldlong)


def test_new_metric_implementation_exactly_matches_original():
    a=dict(scores=np.array([[.6,.9],[.8,.4],[.2,.6],[.4,.2]]),
           truth=np.array([[1,1],[1,0],[0,1],[0,0]],bool),canonical=np.array([[1,1],[0,1],[1,0],[0,0]],bool),
           long=np.array([False,True,False,True]))
    policies={branch:{p:{l:t for l in s.c.LABELS} for p in s.v.PROFILES} for branch,t in (('short',.7),('long',.3))}
    current=s.metrics(a,policies,1000,np.array([3,3]),True,s.rankings(a))
    original=s.v.metric_rows(a,a['long'],policies['short'],policies['long'],1000,np.array([3,3]),True)
    assert current==original
    assert all(r['ap'] is None for r in current if r['branch']=='routed')
