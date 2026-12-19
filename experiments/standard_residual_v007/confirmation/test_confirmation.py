"""Prospective continuation gates must require every matched budget/seed safeguard."""
import copy
import importlib.util
from pathlib import Path

spec=importlib.util.spec_from_file_location('v007_confirmation',Path(__file__).with_name('continue.py'))
confirmation=importlib.util.module_from_spec(spec);spec.loader.exec_module(confirmation)


def fixture():
    pairs=[];timings={}
    for seed,epochs in [(42,12),(73,12),(101,12),(42,18)]:
        candidate=f'context1280_s{seed}_e{epochs}'
        gate=dict(pass_gate=True,mean_ap_gain=.03,mean_f1_gain=.02)
        pairs.append(dict(seed=seed,epochs=epochs,candidate=candidate,selection=gate.copy(),assessment=gate.copy()))
        timings[candidate]=4.
    return pairs,timings


def test_all_budget_seed_pairs_required():
    pairs,timings=fixture()
    assert confirmation.decision(pairs,timings)
    for index in range(len(pairs)):
        assert not confirmation.decision(pairs[:index]+pairs[index+1:],timings)


def test_no_pooled_gain_overrides_safeguards_or_latency():
    for role in ('selection','assessment'):
        for index in range(4):
            pairs,timings=fixture();pairs[index][role]['pass_gate']=False
            assert not confirmation.decision(pairs,timings)
    pairs,timings=fixture();pairs[1]['assessment']['mean_f1_gain']=-.001
    assert not confirmation.decision(pairs,timings)
    pairs,timings=fixture();timings[pairs[0]['candidate']]=5.001
    assert not confirmation.decision(pairs,timings)
    timings[pairs[0]['candidate']]=5.
    assert confirmation.decision(pairs,timings)


def test_continuation_does_not_rebind_inherited_panels():
    assert confirmation.study.inherited.ROOT==confirmation.BASE/'results/standard_methodology_v006'
    assert confirmation.ROOT!=confirmation.OLD
    assert confirmation.supervise.ROOT==confirmation.ROOT
    assert confirmation.study.PRESETS['context1280']==dict(length=1280,channels=32,dilations=[1,2,4,8,16,32,64,128],head='anchor+mean')
