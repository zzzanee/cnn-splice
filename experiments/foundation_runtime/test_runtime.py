"""Focused diagnostic tests; no datasets or model outcomes needed."""
import importlib.util
from pathlib import Path
import pytest

spec=importlib.util.spec_from_file_location('f04_benchmark_test',Path(__file__).with_name('benchmark.py'))
b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)


def test_profile_matches_scanner():
    b.torch.set_num_threads(1)
    model=b.ResidualCNN(320).eval()
    info=dict(length=320,grid=1)
    policy={p:{'donor':.4,'acceptor':.4} for p in ('balanced','recall70','recall80','recall90','recall95')}
    text='ACGT'*100+'N'+'TGCA'*100
    f,c,i=b.request(model,info,text,policy,'cpu')
    pf,pc,pi,st,total=b.profiled(model,info,text,policy,'cpu')
    assert c==pc and i==pi
    b.pd.testing.assert_frame_equal(f,pf)
    assert c['requested_strand_positions']==c['scored_strand_positions']+c['sequence_end']+c['ambiguous']
    assert total>=sum(st.values())*.99


def test_fixtures_and_invalid():
    f=b.fixture_sequences()
    assert [len(f[k]) for k in ('short319','exact320','edge321')]==[319,320,321]
    assert f['lowercase1000'].upper()==f['random1000']
    for seq in ('',None,'ACGTZ'):
        with pytest.raises(ValueError):b.profiled(None,None,seq,{},'cpu')
