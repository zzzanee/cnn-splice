"""Real saved-artifact CPU/MPS, dense boundary and CLI verification."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

from models import load_artifact,make_model
from scanner import scan, assemble_calls
from prepare import ROOT, PANELS, load_genome
from scan import load_policy
from train_cnn import file_sha256


def main():
    """Exercise every changed saved loading path with both-strand cropped input."""
    torch.set_num_threads(1)
    genome=load_genome(); chrom,start,_=PANELS['select']
    sequence=genome[chrom][start-1:start+1024]
    query=ROOT/'verification_query.fa'
    with query.open('x') as handle: handle.write('>query\n'+sequence+'\n')
    result=[]
    for trial in sorted((ROOT/'trials').iterdir()):
        if not (trial/'result.json').exists() or not trial.name.endswith('_s42'): continue
        model,info=load_artifact(trial/'artifact','cpu')
        if info['name']=='splicebert':
            from pretrained import load_pretrained
            eager,_=load_pretrained(info['length'])
        else:
            eager=make_model(info['name'])
        eager.load_state_dict(torch.load(trial/'artifact/weights.pt',weights_only=True,map_location='cpu'))
        eager.eval()
        x=torch.zeros(2,4,info['length'] or 1344); x[:,0]=1
        with torch.inference_mode():
            reference=eager(x); scripted=model(x)
        weight_error=float((reference-scripted).abs().max())
        assert torch.allclose(reference,scripted,atol=2e-5,rtol=2e-4)
        scores,coverage=scan(model,info,sequence,device='cpu',core=512)
        reloaded,other_info=load_artifact(trial/'artifact','mps')
        accelerated,accelerated_coverage=scan(reloaded,other_info,sequence,device='mps',core=256)
        assert coverage==accelerated_coverage
        assert scores[['chrom','strand','position']].equals(accelerated[['chrom','strand','position']])
        error=float(np.max(np.abs(scores.filter(like='score_').to_numpy()-accelerated.filter(like='score_').to_numpy())))
        assert np.allclose(scores.filter(like='score_'),accelerated.filter(like='score_'),atol=2e-5,rtol=2e-4)
        dense_error=None
        if info['length'] is None:
            other,_=scan(model,info,sequence,device='cpu',core=128)
            dense_error=float(np.max(np.abs(scores.filter(like='score_').to_numpy()-other.filter(like='score_').to_numpy())))
            assert np.allclose(scores.filter(like='score_'),other.filter(like='score_'),atol=2e-6,rtol=2e-5)
        policy_path=ROOT/f'scans/{trial.name}/tune/thresholds.json'
        if policy_path.exists():
            policy=load_policy(policy_path,trial/'artifact')
            calls=assemble_calls(accelerated,policy)
            argv=[sys.executable,'experiments/model_comparison_v005/scan.py','--artifact',str(trial/'artifact'),
                  '--fasta',str(query),'--thresholds',str(policy_path),'--output-dir',str(ROOT/f'verification_cli/{trial.name}'),'--device','mps','--core','256']
            subprocess.run(argv,check=True)
            cli=pd.read_csv(ROOT/f'verification_cli/{trial.name}/scores.csv')
            assert np.allclose(cli.filter(like='score_'),accelerated.filter(like='score_'),atol=1e-7)
        result.append({'trial':trial.name,'weights_vs_script_max_abs_logit_error':weight_error,'cpu_mps_max_abs_score_error':error,'dense_boundary_max_abs_score_error':dense_error,
                       'coverage':coverage,'model_sha256':info['model_sha256'],'cli_verified':policy_path.exists()})
        (ROOT/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
        print(result[-1],flush=True)
    print('all saved contracts verified',flush=True)


if __name__=='__main__':
    main()
