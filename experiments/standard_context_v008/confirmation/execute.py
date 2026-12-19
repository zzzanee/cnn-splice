"""Finish the preallocated paired repeats irrespective of individual seed outcomes."""
import json
import sys
import time
from run import ROOT,HERE,r,supervise
STATE=dict(started_epoch=time.time(),completed=[],failures=[])


def job(name,stage,args,budget):
    state=supervise(name,[sys.executable,'-u',str(HERE/'run.py'),stage]+args,budget)
    if state['complete']:STATE['completed'].append(name)
    else:STATE['failures'].append(state)
    r.dump(ROOT/'execution_status.json',STATE)
    if not state['complete']:raise RuntimeError('Incomplete '+name)


def main():
    trials=[f'{variant}_s{seed}_e12' for seed in (42,73,101) for variant in ('control','attention','pool')]
    for seed in (73,101):
        for variant in ('control','attention','pool'):
            trial=f'{variant}_s{seed}_e12'
            job('fit_'+trial,'fit',['--name',variant,'--seed',str(seed)],1500)
            job('measure_'+trial,'measure',['--trial',trial],600)
    selection=dict(frozen_epoch=time.time(),assessment_trials=trials,
        artifact_hashes={t:r.file_sha256(ROOT/f'trials/{t}/artifact/model.ts') for t in trials},
        policy_hashes={t:r.file_sha256(ROOT/f'evaluations/{t}/policy.json') for t in trials},
        selection_metrics_hashes={t:r.file_sha256(ROOT/f'evaluations/{t}/select_metrics.json') for t in trials},
        note='All six new fits allocated prospectively regardless of seed outcomes; no assessment-driven selection.')
    r.dump(ROOT/'selection.json',selection)
    for trial in trials:
        if '_s42_' not in trial:job('assess_'+trial,'measure',['--trial',trial,'--assessment'],400)
    STATE['finished_epoch']=time.time();r.dump(ROOT/'execution_complete.json',STATE)
    print('Completed six paired fits and frozen development assessment',flush=True)


if __name__=='__main__':
    try:main()
    except BaseException as error:
        STATE.update(error=repr(error),finished_epoch=time.time());r.dump(ROOT/'execution_failed.json',STATE);raise
