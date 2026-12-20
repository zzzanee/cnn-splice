import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location('f03_audit_test', Path(__file__).with_name('audit.py'))
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)


def test_union_and_strand_context():
    assert a.components([(2,4),(4,7),(20,21)]) == dict(components=2,union_bases=8)
    assert a.components([]) == dict(components=0,union_bases=0)
    assert a.context('ACGTACGT',4,'+',2)=='CGTA'
    assert a.context('ACGTACGT',4,'-',2)=='GTAC'
    assert a.context('ACGTACGT',1,'+',2) is None


def test_cohort_counts():
    f=a.pd.DataFrame([dict(sequence='A'*320,label='none',chrom='x',strand='+',position=200,negative_type='background'),
                      dict(sequence='A'*320,label='donor',chrom='x',strand='+',position=200,negative_type='')])
    r=a.cohort(f)
    assert r['rows']==2 and r['unique_contexts']==1 and r['duplicate_context_rows']==1
    assert r['conflicting_context_groups']==1 and r['conflicting_physical_anchors']==1
    assert sum(x['rows'] for x in r['motif_counts'])==2
