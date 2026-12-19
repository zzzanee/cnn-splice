"""Finite serial comparison; replicate only a qualifying seed42 candidate."""
import json
import sys
import time
from supervise import run
from study import ROOT,HERE,r
CLOCK=json.loads((ROOT/'clock.json').read_text())
STATE=dict(started_epoch=time.time(),completed=[],skipped={},failures=[])


def remaining():
    return min(CLOCK['heavy_stop_epoch']-time.time(),CLOCK['remaining_at_record']-1500-(time.monotonic()-CLOCK['recorded_monotonic']))


def job(name,stage,args,budget):
    state=run(name,[sys.executable,'-u',str(HERE/'study.py'),stage]+args,min(budget,remaining()))
    STATE['completed'].append(name) if state['complete'] else STATE['failures'].append(state)
    r.dump(ROOT/'execution_status.json',STATE)
    if not state['complete']:raise RuntimeError('Incomplete '+name)


def fit_measure(name,seed):
    trial=f'{name}_s{seed}_e12'
    job('fit_'+trial,'fit',['--name',name,'--seed',str(seed)],1800)
    job('measure_'+trial,'measure',['--trial',trial],1300)
    return trial


def main():
    r.dump(ROOT/'execution_source_hashes.json',r.source_hashes())
    pre=json.loads((ROOT/'preflight.json').read_text())['variants']
    control='control_s42_e12';trials=[control]
    for name in ('attention','pool'):
        if not pre[name]['eligible_latency']:
            STATE['skipped'][name]='native MPS latency gate';continue
        # Existing measured full control fit plus actual forward/scan throughput.
        baseline=json.loads((ROOT/f'trials/{control}/result.json').read_text())['training_seconds']
        estimate=baseline*(sum(pre[name]['forward_batch128_seconds'])/sum(pre['control']['forward_batch128_seconds']))*1.5+pre[name]['timing']['10000']['median_seconds']*280
        if remaining()<estimate+5400:
            STATE['skipped'][name]='insufficient confirmation reserve';continue
        trials.append(fit_measure(name,42))
    gates={t:r.comparison(control,t) for t in trials[1:]}
    passing=[t for t,g in gates.items() if g['pass_gate'] and json.loads((ROOT/f'evaluations/{t}/timing.json').read_text())['measurements']['10000']['median_seconds']<=5]
    def rank(t):
        rows=[v for v in r.metrics(t) if v['stratum']=='all' and v['profile']=='balanced']
        return sum(v['ap'] for v in rows),sum(v['f1'] for v in rows),-trials.index(t)
    candidate=max(passing,key=rank) if passing else None
    r.dump(ROOT/'screening.json',dict(control=control,trials=trials,candidate=candidate,gates=gates))
    confirmations=[]
    if candidate:
        name=candidate.split('_s')[0]
        fit_seconds=json.loads((ROOT/f'trials/{candidate}/result.json').read_text())['training_seconds']
        control_seconds=json.loads((ROOT/f'trials/{control}/result.json').read_text())['training_seconds']
        # Each model has tune/select plus later frozen assessment: 3*120 scans per10kb.
        required=2*(1.3*(fit_seconds+control_seconds)+360*(pre[name]['timing']['10000']['median_seconds']+pre['control']['timing']['10000']['median_seconds']))+900
        if remaining()>required:
            for seed in (73,101):
                for variant in ('control',name):confirmations.append(fit_measure(variant,seed))
        else:STATE['skipped']['confirmation']='measured paired repeats plus assessment do not fit; retain control'
    else:STATE['skipped']['confirmation']='neither seed42 candidate passes frozen safeguards; retain control and finish early'
    STATE['skipped']['radii_heads']='no additional sweep: matched confirmation prioritized; no justified extra variant'
    assessed=list(dict.fromkeys([control]+([candidate] if candidate else [])+confirmations))
    # Assess seed42 screens as diagnostic only even if rejected; no new decisions from them.
    assessed=list(dict.fromkeys(assessed+trials))
    r.dump(ROOT/'selection.json',dict(frozen_epoch=time.time(),control=control,candidate=candidate,trials=trials,
        confirmation_trials=confirmations,assessment_trials=assessed,gates=gates,
        artifact_hashes={t:r.file_sha256(ROOT/f'trials/{t}/artifact/model.ts') for t in assessed},
        policy_hashes={t:r.file_sha256(ROOT/f'evaluations/{t}/policy.json') for t in assessed},
        selection_metrics_hashes={t:r.file_sha256(ROOT/f'evaluations/{t}/select_metrics.json') for t in assessed},skipped=STATE['skipped']))
    for trial in assessed:
        if trial==control:continue
        job('assess_'+trial,'measure',['--trial',trial,'--assessment'],650)
    STATE.update(finished_epoch=time.time(),remaining_seconds=remaining(),candidate=candidate)
    r.dump(ROOT/'execution_complete.json',STATE)
    print(json.dumps(STATE),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException as error:
        STATE.update(error=repr(error),finished_epoch=time.time());r.dump(ROOT/'execution_failed.json',STATE);raise
