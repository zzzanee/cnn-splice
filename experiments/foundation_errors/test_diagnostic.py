import importlib.util
from pathlib import Path
import numpy as np
import pytest

spec = importlib.util.spec_from_file_location('f02_diagnostic', Path(__file__).with_name('diagnostic.py'))
d = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d)


def fixture():
    return dict(position=np.array([1, 1, 2]), strand=np.array([0, 1, 0],bool),
                truth=np.array([[1,0],[0,1],[0,0]],bool), canonical=np.ones((3,2),bool),
                scores=np.array([[.3,.1],[.2,.7],[.1,.1]]))


def test_identical_average_and_alignment_failures():
    a=fixture()
    assert np.array_equal(d.aligned_mean([a,a,a])['scores'], a['scores'])
    for b in ({k:v[::-1] for k,v in a.items()}, {k:v[:-1] for k,v in a.items()}):
        with pytest.raises(ValueError,match='alignment'):
            d.aligned_mean([a,b,a])
    for key in ('truth','canonical'):
        b={**a,key:~a[key]}
        with pytest.raises(ValueError,match=key): d.aligned_mean([a,b])
    b={**a,'position':np.array([1,1,1]),'strand':np.array([0,0,0])}
    with pytest.raises(ValueError,match='Duplicate'): d.aligned_mean([b,b])


def test_three_seed_mean():
    a=fixture();b={**a,'scores':a['scores']+.1};c={**a,'scores':a['scores']+.2}
    assert np.allclose(d.aligned_mean([a,b,c])['scores'], a['scores']+.1)


def test_overlap_denominators_and_unscored():
    a=d.overlap_counts([1,1,1,1,0,0,1],[[0,0,0],[1,0,0],[1,1,0],[1,1,1],[1,0,1],[0,0,0],[1,1,1]],[1,1,1,1,1,1,0])
    assert a['annotation_by_recovered_seeds']==[1,1,1,1]
    assert a['unmatched_by_calling_seeds']==[1,0,1,0]
    assert a['unscored_annotations']==1 and a['eligible_annotations']==4
    assert sum(a['annotation_by_recovered_seeds'])+sum(a['unmatched_by_calling_seeds'])==a['eligible_positions']


def test_boundary_orientation_and_availability():
    p=np.arange(1,10001);strand=np.zeros(len(p),bool)
    short,long,distance=d.query_masks(p,strand,1,10000)
    assert short.sum()==9681 and long.sum()==8721
    assert short[160] and short[9840] and not short[159] and not short[9841]
    ss,ll,dd=d.query_masks(p,~strand,1,10000)
    assert np.array_equal(ss,short[::-1]) and np.array_equal(ll,long[::-1])
    assert np.array_equal(dd,distance[::-1])
    assert not d.query_masks(p[:1000],strand[:1000],1,1000)[1].any()


def test_unsupported_strata_are_unavailable():
    spec=importlib.util.spec_from_file_location('f02_unsupported_check',Path(__file__).with_name('run.py'))
    r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
    a=fixture();a['truth']=np.zeros_like(a['truth'])
    policy={profile:{label:.1 for label in r.c.LABELS} for profile in r.v.PROFILES}
    rows=r.metric_rows(a,policy,{},100,np.array([0,0]))
    for row in rows:
        assert row['ap'] is None and row['top_k_hit_rate'] is None
        assert row['precision'] is None and row['recall'] is None and row['f1'] is None
