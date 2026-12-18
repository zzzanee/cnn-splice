"""CLI for experimental saved models; deliberately separate from legacy scanning."""
import argparse
from collections import Counter
from contextlib import closing
import json
import math
from pathlib import Path
import time

from Bio import SeqIO
import pandas as pd
import torch

from models import load_artifact
from scanner import scan, assemble_calls
from train import synchronize
from train_cnn import file_sha256

OUTPUT_BLOCK=100000


def load_policy(path,artifact):
    """Reject policies not bound to this exact experimental model and metadata."""
    policy=json.loads(Path(path).read_text())
    if (policy.get('_contract')!='cnn-splice-experimental-thresholds-v1' or
        policy.get('_model_sha256')!=file_sha256(Path(artifact)/'model.ts') or
        policy.get('_metadata_sha256')!=file_sha256(Path(artifact)/'metadata.json')):
        raise ValueError('Threshold/model identity mismatch')
    for profile in ('balanced','sensitive'):
        settings=policy.get(profile)
        if not isinstance(settings,dict) or set(settings)!={'donor','acceptor'}:
            raise ValueError('Invalid threshold profile/classes')
        for point in settings.values():
            if not isinstance(point,dict) or 'threshold' not in point:
                raise ValueError('Missing threshold')
            threshold=point['threshold']
            if threshold is not None and (type(threshold) not in (int,float) or not math.isfinite(threshold) or not 0<=threshold<=1):
                raise ValueError('Threshold must be null or finite in [0,1]')
    return policy


def main():
    """Scan complete pasted FASTA records, with explicit shared320 coverage policy."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--artifact',required=True,type=Path)
    parser.add_argument('--fasta',required=True,type=Path)
    parser.add_argument('--thresholds',type=Path)
    parser.add_argument('--output-dir',required=True,type=Path)
    parser.add_argument('--device',default='cpu',choices=['cpu','mps'])
    parser.add_argument('--core',default=1024,type=int)
    parser.add_argument('--batch-size',default=128,type=int)
    args=parser.parse_args()
    torch.set_num_threads(1)
    args.output_dir.mkdir(parents=True,exist_ok=False)
    model,info=load_artifact(args.artifact,args.device)
    policy=load_policy(args.thresholds,args.artifact) if args.thresholds else None
    coverage={}; before=time.monotonic(); score_header=True
    call_columns=['chrom','strand','position','label','profile','score']
    pd.DataFrame(columns=call_columns).to_csv(args.output_dir/'predictions.csv',index=False)
    with closing(SeqIO.index(str(args.fasta),'fasta')) as genome:
        if not len(genome): raise ValueError('Empty FASTA')
        for chrom in genome:
            sequence=str(genome[chrom].seq).upper()
            if not sequence: raise ValueError('Empty FASTA record')
            total=Counter()
            for start in range(1,len(sequence)+1,OUTPUT_BLOCK):
                frame,counts=scan(model,info,sequence,chrom,start,min(len(sequence),start+OUTPUT_BLOCK-1),
                                  device=args.device,batch_size=args.batch_size,core=args.core)
                frame.to_csv(args.output_dir/'scores.csv',mode='a',header=score_header,index=False)
                score_header=False; total.update(counts)
                calls=assemble_calls(frame,policy) if policy else []
                pd.DataFrame(calls,columns=call_columns).to_csv(args.output_dir/'predictions.csv',mode='a',header=False,index=False)
            coverage[chrom]=dict(total)
    synchronize(args.device)
    (args.output_dir/'summary.json').write_text(json.dumps({'coverage':coverage,'scan_and_output_seconds':time.monotonic()-before,
        'fasta_sha256':file_sha256(args.fasta),'model_sha256':info['model_sha256'],
        'contract':info['contract'],'policy':'shared full320-base ACGT context; both strands; cropped-record context',
        'core':args.core,'batch_size':args.batch_size if info['length'] else 1,'device':args.device},indent=2)+'\n')


if __name__=='__main__':
    main()
