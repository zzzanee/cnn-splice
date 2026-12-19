"""Small outcome-independent regression checks for routed metrics and hard gates."""
import importlib.util
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
spec=importlib.util.spec_from_file_location('v009_metric_checks',HERE/'run.py')
v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)
np=v.np


def test_branch_thresholds_no_pooled_ap_and_excluded_annotations():
    a=dict(scores=np.array([[.6,.6],[.6,.6],[.2,.2],[.2,.2]]),
           truth=np.array([[1,1],[1,1],[0,0],[0,0]],bool),canonical=np.ones((4,2),bool))
    short={p:{l:.7 for l in v.c.LABELS} for p in v.PROFILES}
    long={p:{l:.5 for l in v.c.LABELS} for p in v.PROFILES}
    rows=v.metric_rows(a,np.array([False,True,False,True]),short,long,1000,[3,3])
    for label in v.c.LABELS:
        row=next(r for r in rows if r['branch']=='routed' and r['label']==label and r['profile']=='balanced' and r['stratum']=='all')
        assert row['tp']==1 and row['unmatched']==0 and row['recall']==.5
        assert row['recall_all_annotated']==1/3 and row['excluded_annotations']==1
        assert row['ap'] is None
    assert all(r['ap'] is None and r['recall'] is None for r in rows if r['stratum']=='noncanonical')


def gate_rows(f1=.8,recall=.8,unmatched=10,ap=.8):
    return [dict(label=l,branch=b,profile='balanced',stratum='all',f1=f1,recall=recall,
                 unmatched=unmatched,eligible_positions=100,ap=None if b=='routed' else ap)
            for l in v.c.LABELS for b in ('routed','short','long')]


def test_f1_required_not_branch_ap_substitution_and_short_gain_waiver():
    control=gate_rows();candidate=gate_rows(ap=.95)
    assert 'minimum routed mean F1 gain' in v.routed_gate(control,candidate,10000,[])['failures']
    assert v.routed_gate(control,candidate,1000,[])['pass_gate']


def test_zero_unmatched_stays_zero_and_regional_recall_safeguards():
    control=gate_rows(unmatched=0);candidate=gate_rows(f1=.85,unmatched=1,recall=.77)
    result=v.routed_gate(control,candidate,10000,[(control,gate_rows(f1=.76))])
    assert 'donor unmatched limit' in result['failures']
    assert 'pooled unmatched limit' in result['failures']
    assert 'acceptor recall safeguard' in result['failures']
    assert 'region0 donor F1 safeguard' in result['failures']
