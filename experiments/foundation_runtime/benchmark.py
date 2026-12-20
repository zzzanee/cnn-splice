"""Bounded synthetic complete-request and unchanged-graph export diagnostic."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import importlib.util
import json
import platform
from pathlib import Path
import resource
import sys
import time

BASE=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
ROOT=BASE/'results/foundation_runtime'
sys.path[:0]=[str(BASE/'scripts'),str(BASE/'experiments/model_comparison_v005'),str(ROOT/'python_deps')]
IMPORT_START=time.perf_counter()
import numpy as np
import pandas as pd
import psutil
import torch
import scanner
from models import load_artifact
from train_cnn import ResidualCNN, encode_sequences
IMPORT_SECONDS=time.perf_counter()-IMPORT_START
ARTIFACT=BASE/'results/standard_methodology_v006/trials/mined_s42/window'
POLICY=BASE/'results/standard_methodology_v006/evaluations/mined_s42_window/policy.json'


def dump(p,x): p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sync(device):
    if str(device)=='mps': torch.mps.synchronize()


def fixture_sequences():
    text=''.join(np.random.default_rng(20261219).choice(list('ACGT'),10000))
    return dict(short319=text[:319],exact320=text[:320],edge321=text[:321],random1000=text[:1000],
                ambiguity1000=text[:499]+'N'+text[500:1000],iupac1000=text[:499]+'R'+text[500:1000],lowercase1000=text[:1000].lower())


def call_ids(frame,policy):
    calls=[]
    for profile,classes in policy.items():
        for label,threshold in classes.items():
            if threshold is None: continue
            for row in frame.loc[frame['score_'+label]>=threshold].itertuples():
                calls.append([profile,label,row.strand,int(row.position)])
    return calls


def request(model,info,sequence,policy,device):
    frame,coverage=scanner.scan(model,info,sequence,'query',device=device,batch_size=128)
    return frame,coverage,call_ids(frame,policy)


def profiled(model,info,sequence,policy,device):
    """Same anchored scan, synchronized stages; not the primary latency statistic."""
    times=defaultdict(float); total=time.perf_counter()
    def record(name,start):
        sync(device);times[name]+=time.perf_counter()-start
    t=time.perf_counter()
    if not isinstance(sequence,str) or not sequence: raise ValueError('Expected nonempty DNA text')
    sequence=sequence.upper()
    if any(c not in 'ACGTRYMKBDHVNSW' for c in sequence): raise ValueError('Unsupported DNA symbol')
    n=len(sequence);record('validation',t)
    rows=[];counts=Counter();model.eval()
    with torch.inference_mode():
        for strand in ('+','-'):
            t=time.perf_counter();oriented=sequence if strand=='+' else scanner.reverse_complement(sequence);record('orientation',t)
            t=time.perf_counter();good=scanner.eligible(oriented,160);requested=np.arange(n);selected=requested[good]
            counts['requested_strand_positions']+=n;counts['scored_strand_positions']+=len(selected)
            boundary=(requested<160)|(requested>n-160)
            counts['sequence_end']+=int(boundary.sum());counts['ambiguous']+=int((~good&~boundary).sum());record('eligibility',t)
            outputs=[]
            for at in range(0,len(selected),128):
                t=time.perf_counter();ids=selected[at:at+128];windows=[oriented[j-160:j+160] for j in ids];record('window_preparation',t)
                t=time.perf_counter();x=torch.from_numpy(encode_sequences(windows,320));record('encoding',t)
                t=time.perf_counter();x=x.to(device);record('upload',t)
                t=time.perf_counter();y=model(x).softmax(1);record('forward_softmax',t)
                t=time.perf_counter();outputs.append(y.cpu().numpy());record('download',t)
            t=time.perf_counter();scores=np.concatenate(outputs) if outputs else np.empty((0,3))
            for j,values in zip(selected,scores):
                position=int(j+1 if strand=='+' else n-j)
                d,a=scanner.canonical_motifs(sequence,position,strand)
                rows.append(('query',strand,position,*map(float,values),bool(d),bool(a)))
            record('score_motif_assembly',t)
    t=time.perf_counter();frame=pd.DataFrame(rows,columns=['chrom','strand','position','score_none','score_donor','score_acceptor','donor_canonical','acceptor_canonical'])
    if not frame.empty and not np.isfinite(frame[['score_none','score_donor','score_acceptor']].to_numpy()).all(): raise ValueError('Nonfinite scanner scores')
    frame=frame.sort_values(['chrom','strand','position']).reset_index(drop=True);record('dataframe_validation_sort',t)
    t=time.perf_counter();calls=call_ids(frame,policy);record('call_assembly_all_profiles',t)
    return frame,dict(counts),calls,dict(times),time.perf_counter()-total


def checked():
    parent=json.loads((BASE/'experiments/foundation_data/recipe.json').read_text())
    assert sha(ARTIFACT/'model.ts')==parent['incumbent']['model_sha256']
    assert sha(POLICY)==parent['incumbent']['policy_sha256']
    return json.loads(POLICY.read_text())['thresholds']


def native():
    torch.set_num_threads(1);policy=checked()
    text=''.join(np.random.default_rng(20261219).choice(list('ACGT'),10000))
    result=dict(import_seconds=IMPORT_SECONDS,hardware=platform.platform(),processor=platform.processor(),memory_bytes=psutil.virtual_memory().total,
        torch_version=torch.__version__,python=sys.version,threads=torch.get_num_threads(),precision='float32',batch_size=128,
        definition='Complete unchanged scan plus all five profile call IDs; excludes load/import/disk; stage replay not used as end-to-end statistic',rows=[])
    cpu_model,info=load_artifact(ARTIFACT,'cpu')
    for device in ('cpu','mps'):
        if device=='mps' and not torch.backends.mps.is_available(): continue
        t=time.perf_counter();model,info=load_artifact(ARTIFACT,device);sync(device);load_seconds=time.perf_counter()-t
        for length in (1000,10000):
            seq=text[:length];sync(device);start=time.perf_counter();request(model,info,seq,policy,device);sync(device);first=time.perf_counter()-start
            repeats=[]
            for _ in range(3):
                sync(device);start=time.perf_counter();frame,cov,calls=request(model,info,seq,policy,device);sync(device);repeats.append(time.perf_counter()-start)
            pf,pc,pi,stages,profile_total=profiled(model,info,seq,policy,device)
            assert cov==pc and calls==pi
            np.testing.assert_array_equal(frame[['strand','position']].values,pf[['strand','position']].values)
            np.testing.assert_allclose(frame[['score_none','score_donor','score_acceptor']].values,pf[['score_none','score_donor','score_acceptor']].values,atol=2e-5,rtol=1e-4)
            cf,cc,ci=request(cpu_model,info,seq,policy,'cpu')
            assert cc==cov and ci==calls
            err=float(np.max(np.abs(frame[['score_none','score_donor','score_acceptor']].values-cf[['score_none','score_donor','score_acceptor']].values)))
            np.testing.assert_allclose(frame[['score_none','score_donor','score_acceptor']].values,cf[['score_none','score_donor','score_acceptor']].values,atol=2e-5,rtol=1e-4)
            row=dict(device=device,length=length,query_sha256=hashlib.sha256(seq.encode()).hexdigest(),model_load_seconds=load_seconds,first_complete_request_seconds=first,
                warm_repetitions_seconds=repeats,median_seconds=float(np.median(repeats)),coverage=cov,call_count_all_profiles=len(calls),
                stage_seconds=stages,profiled_total_seconds=profile_total,cpu_score_max_abs_error=err,exact_cpu_call_identity=True,
                process_rss_bytes=psutil.Process().memory_info().rss,lifetime_max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                mps_current_allocated_bytes=torch.mps.current_allocated_memory() if device=='mps' else None,
                mps_driver_allocated_bytes=torch.mps.driver_allocated_memory() if device=='mps' else None)
            result['rows'].append(row);dump(HERE/'native_results.json',result);print(device,length,row['median_seconds'],flush=True)
        del model
        if device=='mps': torch.mps.empty_cache()
    assets=[]
    for p in ARTIFACT.iterdir():
        if p.is_file(): assets.append(dict(path=str(p.relative_to(BASE)),bytes=p.stat().st_size,gzip_bytes=len(gzip.compress(p.read_bytes(),mtime=0)),sha256=sha(p)))
    dump(HERE/'artifact_sizes.json',dict(parameters=info['parameters'],float32_parameter_bytes=info['parameters']*4,artifacts=assets,
        input_batch_float32_bytes=128*4*320*4,feature_tensor_128x32x320_bytes=128*32*320*4,
        note='Tensor sizes are arithmetic, not full peak memory; native process/MPS figures include framework/cache, not browser memory'))


def startup(device):
    torch.set_num_threads(1);policy=checked()
    t=time.perf_counter();model,info=load_artifact(ARTIFACT,device);sync(device);load_seconds=time.perf_counter()-t
    text=fixture_sequences()['random1000']
    t=time.perf_counter();_,coverage,calls=request(model,info,text,policy,device);sync(device)
    dump(HERE/f'startup_{device}.json',dict(fresh_process=True,device=device,library_import_seconds=IMPORT_SECONDS,
        first_model_load_verify_seconds=load_seconds,first_complete_1kb_seconds=time.perf_counter()-t,coverage=coverage,calls=len(calls),
        caveat='OS file cache not flushed; Python interpreter startup not included; no application cold-network claim'))


def export():
    torch.set_num_threads(1);policy=checked()
    import onnx
    import onnxruntime as ort
    model=ResidualCNN(320).eval();model.load_state_dict(torch.load(ARTIFACT/'weights.pt',map_location='cpu',weights_only=True))
    scripted,info=load_artifact(ARTIFACT,'cpu')
    onnx_path=ROOT/'v006_mined32_s42.onnx'
    x=torch.from_numpy(encode_sequences(['A'*320],320))
    with torch.inference_mode(): assert torch.equal(model(x),scripted(x))
    torch.onnx.export(model,x,str(onnx_path),input_names=['windows'],output_names=['logits'],opset_version=17,
        dynamic_axes={'windows':{0:'batch'},'logits':{0:'batch'}},dynamo=False)
    graph=onnx.load(onnx_path);onnx.checker.check_model(graph)
    options=ort.SessionOptions();options.intra_op_num_threads=1;options.inter_op_num_threads=1
    session=ort.InferenceSession(str(onnx_path),sess_options=options,providers=['CPUExecutionProvider'])
    fixtures=[];maxerr=0.
    for name,seq in fixture_sequences().items():
        frame,cov,calls=request(scripted,info,seq,policy,'cpu')
        windows=[]
        for r in frame.itertuples(): windows.append(scanner.anchored_window(seq.upper(),r.position,r.strand,160))
        if windows:
            encoded=encode_sequences(windows,320);outputs=[]
            for at in range(0,len(encoded),128): outputs.append(session.run(None,{'windows':encoded[at:at+128]})[0])
            logits=np.concatenate(outputs)
            with torch.inference_mode(): ref=scripted(torch.from_numpy(encoded)).numpy()
            np.testing.assert_allclose(logits,ref,atol=2e-4,rtol=2e-4)
            scores=torch.from_numpy(logits).softmax(1).numpy()
            np.testing.assert_allclose(scores,frame[['score_none','score_donor','score_acceptor']].values,atol=2e-5,rtol=1e-4)
            maxerr=max(maxerr,float(np.max(abs(scores-frame[['score_none','score_donor','score_acceptor']].values))))
            other=frame.copy();other[['score_none','score_donor','score_acceptor']]=scores
            assert call_ids(other,policy)==calls
        fixtures.append(dict(name=name,sequence=seq,coverage=cov,identities=frame[['strand','position']].values.tolist(),scores=frame[['score_none','score_donor','score_acceptor']].values.tolist(),calls=calls))
    for bad in ('ACGTZ','',None):
        try:request(scripted,info,bad,policy,'cpu')
        except ValueError:pass
        else:raise AssertionError('Invalid input accepted')
    dump(ROOT/'browser_fixtures.json',dict(policy=policy,fixtures=fixtures,synthetic_seed=20261219))
    text=''.join(np.random.default_rng(20261219).choice(list('ACGT'),10000))
    timing={str(n):text[:n] for n in (1000,10000)}
    timing['coverage']={};timing['calls']={}
    for n in (1000,10000):
        _,cov,calls=request(scripted,info,text[:n],policy,'cpu')
        timing['coverage'][str(n)]=cov;timing['calls'][str(n)]=calls
    dump(ROOT/'timing_sequences.json',timing)
    nodes=Counter(n.op_type for n in graph.graph.node)
    dump(HERE/'export_results.json',dict(passed=True,opset=17,onnx_version=onnx.__version__,onnxruntime_version=ort.__version__,providers=session.get_providers(),
        model_path=str(onnx_path.relative_to(BASE)),model_sha256=sha(onnx_path),bytes=onnx_path.stat().st_size,gzip_bytes=len(gzip.compress(onnx_path.read_bytes(),mtime=0)),
        graph_operations=dict(nodes),fixed_length=320,dynamic_batch=True,fixture_names=[f['name'] for f in fixtures],max_score_abs_error=maxerr,
        score_tolerance={'atol':2e-5,'rtol':1e-4},logit_tolerance={'atol':2e-4,'rtol':2e-4},exact_calls_coordinates_masks=True,training=False))
    print('ONNX checked, CPU parity passed',maxerr,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['native','export','startup']);p.add_argument('--device',choices=['cpu','mps'],default='cpu');a=p.parse_args()
    if a.action=='startup':startup(a.device)
    else:{'native':native,'export':export}[a.action]()
