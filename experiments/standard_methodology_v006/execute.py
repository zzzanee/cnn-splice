"""Autonomous finite stage allocation; never chains versions or extends the clock."""
import json
from pathlib import Path
import sys
import time
from supervise import ROOT, run

HERE=Path(__file__).resolve().parent


def stage(name,args,seconds):
    result=run(name,[sys.executable,'-X','faulthandler','-u',str(HERE/'run.py')]+args,seconds)
    if not result['complete']:
        raise RuntimeError(f'{name} incomplete; preserved logs and partial artifacts')


def main():
    if not (ROOT/'audit.json').exists(): raise RuntimeError('Preparation prerequisite missing')
    for name,args,seconds in [
        ('baseline',['baseline'],1500),('mining',['mine'],1500),
        ('ce42',['fit','--recipe','ce'],3600),('focal42',['fit','--recipe','focal'],3600),
        ('mined42',['fit','--recipe','mined'],3600),('selection',['choose'],120)]:
        stage(name,args,seconds)
    selection=json.loads((ROOT/'selection.json').read_text())
    clock=json.loads((ROOT/'invocation.json').read_text())
    remaining=min(clock['heavy_stop_epoch']-time.time(),clock['heavy_stop_epoch']-clock['recorded_epoch']-(time.monotonic()-clock['recorded_monotonic']))
    candidate=selection['candidate']
    estimate=json.loads((ROOT/'trials/ce_s42/result.json').read_text())['training_seconds']+200
    fits=2 if selection['candidate_recipe']=='ce' else 4
    if candidate and remaining > estimate*fits+1800:
        for seed in (73,101):
            recipes=['ce'] if selection['candidate_recipe']=='ce' else ['ce',selection['candidate_recipe']]
            for recipe in recipes:
                stage(f'{recipe}{seed}',['fit','--recipe',recipe,'--seed',str(seed)],3600)
            for name in (f'ce_s{seed}_window',f'{selection["candidate_recipe"]}_s{seed}_{selection["candidate_selector"]}'):
                if name in selection['assessment_models']: continue
                selection['assessment_models'].append(name)
                artifact=ROOT/f'trials/{name.rsplit("_",1)[0]}/{name.rsplit("_",1)[1]}'
                from common import file_sha256
                selection['artifact_hashes'][name]=file_sha256(artifact/'model.ts')
                selection['threshold_hashes'][name]=file_sha256(ROOT/f'evaluations/{name}/policy.json')
                selection['selection_metrics_hashes'][name]=file_sha256(ROOT/f'evaluations/{name}/select_metrics.json')
        selection['replication_status']='paired seeds73/101 complete'
    else:
        selection['replication_status']='not warranted: no eligible seed42 candidate' if not candidate else 'insufficient projected time for both paired seeds'
    selection['assessment_frozen_epoch']=time.time()
    (ROOT/'selection.json').write_text(json.dumps(selection,indent=2)+'\n')
    (ROOT/'pre_assessment_frozen.json').write_text(json.dumps(selection,indent=2)+'\n')
    stage('assessment',['assess'],1800)
    (ROOT/'execution_complete.json').write_text(json.dumps(dict(completed_epoch=time.time(),replication_status=selection['replication_status']),indent=2)+'\n')


if __name__=='__main__': main()
