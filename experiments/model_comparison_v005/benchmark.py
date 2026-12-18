"""Warm complete requests, separate workers/devices; no competing fits permitted."""
import argparse
import json
from pathlib import Path
import threading
import time

import numpy as np
import psutil
import torch

from models import load_artifact
from scanner import scan, assemble_calls
from scan import load_policy
from prepare import ROOT, PANELS, load_genome
from train import synchronize
from train_cnn import file_sha256
from scan_cnn import peak_process_memory_mib
from compare_architectures import atomic_json


class MemorySampler:
    """Sample RSS and non-additive MPS allocator counters, not exact device peaks."""
    def __init__(self,device):
        self.device=device; self.stop=threading.Event(); self.values={'sampled_rss_bytes':0,'sampled_mps_current_bytes':None,'sampled_mps_driver_bytes':None}
        self.thread=threading.Thread(target=self.run,daemon=True)

    def run(self):
        process=psutil.Process()
        while not self.stop.is_set():
            self.values['sampled_rss_bytes']=max(self.values['sampled_rss_bytes'],process.memory_info().rss)
            if self.device=='mps':
                for name,fn in [('sampled_mps_current_bytes',torch.mps.current_allocated_memory),('sampled_mps_driver_bytes',torch.mps.driver_allocated_memory)]:
                    self.values[name]=max(self.values[name] or 0,fn())
            self.stop.wait(.02)

    def __enter__(self):
        self.thread.start(); return self

    def __exit__(self,*args):
        self.stop.set(); self.thread.join()


def request(model,info,sequence,policy,device,coverage_radius=None):
    """Include encoding, both strands, coverage and exhaustive score/call assembly."""
    scores,coverage=scan(model,info,sequence,device=device,coverage_radius=coverage_radius)
    calls=assemble_calls(scores,policy)
    return coverage,len(calls)


def main():
    """Persist every completed warmup/repetition; do not invent timeout medians."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--trial',required=True)
    parser.add_argument('--device',choices=['cpu','mps'],required=True)
    parser.add_argument('--lengths',nargs='+',type=int,default=[1000,10000])
    parser.add_argument('--coverage-radius',type=int,choices=[160,255])
    args=parser.parse_args()
    if any(length<1 for length in args.lengths): parser.error('Request lengths must be positive')
    torch.set_num_threads(1)
    suffix=f'_shared{args.coverage_radius*2}' if args.coverage_radius else ''
    path=ROOT/f'timings/{args.trial}_{args.device}{suffix}.json'
    path.parent.mkdir(exist_ok=True)
    if path.exists(): raise FileExistsError(path)
    trial=ROOT/'trials'/args.trial
    model,info=load_artifact(trial/'artifact',args.device)
    policy=load_policy(ROOT/f'scans/{args.trial}/tune/thresholds.json',trial/'artifact')
    genome=load_genome(); chrom,start,_=PANELS['select']
    result={'trial':args.trial,'device':args.device,'cpu_threads':1,'batch_size':128 if info['length'] else 1,'dense_core':1024,
            'repetitions':3,'warmups_per_query':1,'loading_io_startup_excluded':True,
            'policy':'both strands; cropped query only; exhaustive scores plus balanced/.90-target call lists',
            'model_input_bases':info['length'] or 1344,'coverage_radius':max((info['length'] or 320)//2,args.coverage_radius or 160),
            'input_reference_sha256':file_sha256('data/c_elegans/genome.fna'),
            'model_sha256':info['model_sha256'],'memory_sampling_seconds':.02,
            'memory_caveat':'RSS includes imports, reference, JIT and caches; MPS unified-memory counters are not additive to RSS; sampled peaks may miss transients.',
            'queries':[]}
    for length in args.lengths:
        sequence=genome[chrom][start-1:start-1+length]
        if len(sequence)!=length: raise ValueError('Requested crop exceeds reference context')
        import hashlib
        query={'chrom':chrom,'start':start,'end':start+length-1,'length':length,
               'sequence_sha256':hashlib.sha256(sequence.encode()).hexdigest(),'seconds':[]}
        result['queries'].append(query)
        query['status']='warming'
        atomic_json(path,result)
        print(args.trial,args.device,length,'warmup started',flush=True)
        synchronize(args.device)
        t=time.monotonic()
        coverage,calls=request(model,info,sequence,policy,args.device,args.coverage_radius)
        synchronize(args.device)
        query['warmup_seconds']=time.monotonic()-t; query['coverage']=coverage
        atomic_json(path,result)
        print(args.trial,args.device,length,'warmup',query['warmup_seconds'],flush=True)
        for repeat in range(3):
            query['status']=f'timing_repeat_{repeat+1}'
            atomic_json(path,result)
            with MemorySampler(args.device) as memory:
                synchronize(args.device); t=time.monotonic()
                observed,observed_calls=request(model,info,sequence,policy,args.device,args.coverage_radius)
                synchronize(args.device); seconds=time.monotonic()-t
            assert observed==coverage and observed_calls==calls
            query['seconds'].append(seconds)
            query.setdefault('memory',[]).append(memory.values)
            query['process_lifetime_rss_highwater_bytes']=int(peak_process_memory_mib()*1024**2)
            atomic_json(path,result)
            print(args.trial,args.device,length,repeat,seconds,flush=True)
        query['status']='complete'
        query['median_seconds']=float(np.median(query['seconds']))
        query['genomic_bases_per_second']=length/query['median_seconds']
        query['shared_eligible_strand_positions_per_second']=coverage['scored_strand_positions']/query['median_seconds']
        atomic_json(path,result)


if __name__=='__main__':
    main()
