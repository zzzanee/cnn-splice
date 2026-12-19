"""Diagnostic counts and region-aware curve semantics, not model fitting."""
import importlib.util
from pathlib import Path

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('v009b_diag_test',HERE/'diagnostics.py')
d=importlib.util.module_from_spec(spec);spec.loader.exec_module(d)
np=d.np


def test_curve_ties_pr_and_unmatched_budgets():
    y=np.array([True,False,True,False]);scores=np.array([.8,.8,.6,.2])
    q=d.curve(y,scores)
    assert q['threshold'].tolist()==[.8,.6,.2]
    assert q['tp'].tolist()==[1,2,2] and q['unmatched'].tolist()==[1,1,2]
    points,_=d.pr_points(y,scores,10000)
    point=next(p for p in points if p['diagnostic']=='unmatched_per_kb_budget' and p['target']==.1)
    assert point['recall']==1 and point['unmatched']==1
    ap=float(np.sum(np.diff(np.r_[0,q['recall']])*q['precision']))
    assert abs(ap-d.c.average_precision_score(y,scores))<1e-12


def test_reliability_counts_and_endpoints():
    y=np.array([False,False,True,True]);scores=np.array([0,.1,.9,1])
    rows,summary=d.reliability(y,scores)
    assert sum(r['count'] for r in rows)==4 and sum(r['annotated'] for r in rows)==2
    assert rows[19]['count']==1 and rows[0]['count']==1
    assert abs(summary['brier']-.005)<1e-12
    assert abs(summary['ece20']-.05)<1e-12
    assert all(r['mean_score'] is None for r in rows if not r['count'])
