"""Serial budget-aware execution; never starts another version or opens locked data."""
import json
from pathlib import Path
import sys
import time

from supervise import run
from run import ROOT,HERE,PRESETS,dump,comparison,metrics,file_sha256,source_hashes

CLOCK=json.loads((ROOT/'clock.json').read_text())
STATE={'started_epoch':time.time(),'completed':[],'skipped':{},'failures':[]}


def remaining():
    return min(CLOCK['heavy_stop_epoch']-time.time(),CLOCK['remaining_at_record']-1500-(time.monotonic()-CLOCK['recorded_monotonic']))


def job(name,stage,extra,seconds):
    argv=[sys.executable,'-u',str(HERE/'run.py'),stage]+extra
    result=run(name,argv,seconds)
    if not result['complete']:
        STATE['failures'].append(dict(job=name,state=result));dump(ROOT/'execution_status.json',STATE)
        raise RuntimeError('Incomplete job '+name+'; retain partial evidence')
    STATE['completed'].append(name);dump(ROOT/'execution_status.json',STATE)
    return result


def fit_and_measure(name,seed,epochs,fit_budget=None):
    trial=f'{name}_s{seed}_e{epochs}'
    job('fit_'+trial,'fit',['--name',name,'--seed',str(seed),'--epochs',str(epochs)],fit_budget or remaining())
    job('measure_'+trial,'measure',['--trial',trial],min(1500,remaining()))
    return trial


def qualified(control,trials):
    gates={trial:comparison(control,trial) for trial in trials if trial!=control}
    passing=[trial for trial,g in gates.items() if g['pass_gate']]
    def rank(trial):
        rows=[r for r in metrics(trial) if r['stratum']=='all' and r['profile']=='balanced']
        return (sum(r['ap'] for r in rows)/2,sum(r['f1'] for r in rows)/2,-trials.index(trial))
    return (max(passing,key=rank) if passing else None),gates


def main():
    dump(ROOT/'execution_source_hashes.json',source_hashes())
    preflight=json.loads((ROOT/'preflight.json').read_text())['variants']
    control=fit_and_measure('control',42,12)
    base_seconds=json.loads((ROOT/f'trials/{control}/result.json').read_text())['training_seconds']
    base_forward=sum(preflight['control']['forward_batch128_seconds'])/3
    trials=[control]
    # Measured forward ratio is only a conservative scheduling estimate, never a speed claim.
    for name in ('width48','width64','input640','context640','context1280'):
        if not preflight[name]['eligible_latency']:
            STATE['skipped'][name]='preflight median warm MPS10kb exceeds5s';continue
        ratio=(sum(preflight[name]['forward_batch128_seconds'])/3)/base_forward
        estimate=base_seconds*ratio*1.25+preflight[name]['timing']['10000']['median_seconds']*260
        candidate,gates=qualified(control,trials)
        reserve=3500
        if candidate:
            candidate_seconds=json.loads((ROOT/f'trials/{candidate}/result.json').read_text())['training_seconds']
            reserve=2*(base_seconds+candidate_seconds)+1200
        if remaining()<estimate+reserve:
            STATE['skipped'][name]=f'projected {estimate:.0f}s plus matched confirmation reserve{reserve:.0f}s exceeds remaining{remaining():.0f}s'
            dump(ROOT/'execution_status.json',STATE);continue
        trials.append(fit_and_measure(name,42,12,min(estimate+600,remaining()-reserve)))
        candidate,gates=qualified(control,trials)
        dump(ROOT/'screening.json',dict(control=control,trials=trials,candidate=candidate,gates=gates,
            remaining_seconds=remaining(),skipped=STATE['skipped']))
    candidate,gates=qualified(control,trials)
    confirmations=[]
    if candidate:
        chosen=candidate.split('_s')[0]
        candidate_seconds=json.loads((ROOT/f'trials/{candidate}/result.json').read_text())['training_seconds']
        pair_estimate=2*(base_seconds+candidate_seconds)*1.2+900
        if remaining()>pair_estimate+600:
            for name in ('control',chosen):
                confirmations.append(fit_and_measure(name,42,24))
            confirm_candidate,confirm_gates=qualified(confirmations[0],confirmations)
            if confirm_candidate:
                # Both replication seeds are required; do not start an unfinishable pair.
                if remaining()>2*pair_estimate+600:
                    for seed in (73,101):
                        for name in ('control',chosen):
                            confirmations.append(fit_and_measure(name,seed,24))
                else:
                    STATE['skipped']['paired_confirmation_seeds73_101']='both24-epoch paired repeats do not fit remaining enforced budget; no architecture promotion'
            else:
                STATE['skipped']['paired_confirmation_seeds73_101']='24-epoch seed42 candidate fails frozen selection safeguards'
        else:
            STATE['skipped']['larger_budget_confirmation']='matched24-epoch pair cannot finish with evaluation reserve; retain control'
    else:
        STATE['skipped']['larger_budget_confirmation']='no candidate passes frozen full-selection safeguards; no confirmation is justified'
    STATE['skipped']['optional_heads_dilations_96']='prioritized mandatory principal factors and matched confirmation; no factorial or unsupported combined recommendation'
    assessment_trials=list(dict.fromkeys([control]+([candidate] if candidate else [])+confirmations))
    selection=dict(frozen_epoch=time.time(),control=control,screening_trials=trials,candidate=candidate,
        gates=gates,confirmation_trials=confirmations,assessment_trials=assessment_trials,skipped=STATE['skipped'],
        artifact_hashes={trial:file_sha256(ROOT/f'trials/{trial}/artifact/model.ts') for trial in assessment_trials},
        policy_hashes={trial:file_sha256(ROOT/f'evaluations/{trial}/policy.json') for trial in assessment_trials},
        selection_metrics_hashes={trial:file_sha256(ROOT/f'evaluations/{trial}/select_metrics.json') for trial in trials+confirmations})
    dump(ROOT/'selection.json',selection)
    for trial in assessment_trials:
        if remaining()<300:
            STATE['skipped']['assessment_'+trial]='insufficient bounded remaining time';continue
        job('assess_'+trial,'measure',['--trial',trial,'--assessment'],min(1500,remaining()))
    assessments={trial:comparison(control,trial,'assessment') for trial in assessment_trials if trial!=control and
                 (ROOT/f'evaluations/{trial}/assessment_metrics.json').exists()}
    for seed in (42,73,101):
        c=f'control_s{seed}_e24';a=f'{candidate.split("_s")[0]}_s{seed}_e24' if candidate else ''
        if c in confirmations and a in confirmations:
            assessments[a+'_vs_matched24']=comparison(c,a,'assessment')
    dump(ROOT/'assessment_gates.json',assessments)
    STATE.update(finished_epoch=time.time(),remaining_seconds=remaining(),candidate=candidate)
    dump(ROOT/'execution_complete.json',STATE)
    print(json.dumps(STATE),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException as error:
        STATE['error']=repr(error);STATE['finished_epoch']=time.time();dump(ROOT/'execution_failed.json',STATE)
        raise
