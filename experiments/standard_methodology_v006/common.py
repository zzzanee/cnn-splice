"""Fixed v006 panels, exact eligible-position metrics and tuning-only thresholds."""
import hashlib
import json
from pathlib import Path
import sys
import time

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE/'scripts'))
sys.path.insert(0, str(BASE/'experiments/model_comparison_v005'))
import numpy as np
import pandas as pd
from Bio import SeqIO
from sklearn.metrics import average_precision_score, precision_recall_curve
import torch
from models import make_model, save_artifact, load_artifact
from scanner import scan, eligible
from train import predict, synchronize
from train_cnn import file_sha256, encode_sequences, seed_training, classification_metrics
from scan_cnn import reverse_complement

ROOT = BASE/'results/standard_methodology_v006'
OLD = BASE/'results/model_comparison_v005/full_matched'
FASTA = BASE/'data/c_elegans/genome.fna'
GFF = BASE/'data/c_elegans/annotation.gff3'
CHROM = 'NC_003284.9'
PANELS = {role: [(start+1, start+200000) for start in starts] for role, starts in {
    'tune': [1000000,6000000,11000000], 'select': [2000000,7000000,12000000],
    'assessment': [3000000,9000000,15000000]}.items()}
LABELS = ('donor','acceptor')


def dump(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def digest(seq):
    return hashlib.sha256(seq.encode('ascii')).digest()


def genome():
    return {r.id: str(r.seq).upper() for r in SeqIO.parse(FASTA,'fasta') if r.id != 'NC_001328.1'}


def truth_set():
    sites = pd.read_csv(OLD/'data/sites.csv')
    return set(map(tuple,sites[['chrom','strand','position','label']].to_numpy()))


def thresholds(y, score):
    if not np.any(y):
        raise ValueError('Calibration has no supported positives')
    p,r,t = precision_recall_curve(y,score)
    f = 2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1],1e-30)
    # sklearn thresholds ascend, so last tie is the highest threshold.
    balanced = int(np.flatnonzero(f == f.max())[-1])
    result = {'balanced': float(t[balanced])}
    for target in (.70,.80,.90,.95):
        valid = np.flatnonzero(r[:-1] >= target)
        result[f'recall{round(target*100)}'] = float(t[valid[-1]]) if len(valid) else None
    return result


def class_metrics(y, score, threshold, bases):
    call = np.zeros(len(y),bool) if threshold is None else score >= threshold
    tp = int(np.sum(call & y)); fp = int(np.sum(call & ~y)); n = int(y.sum())
    return dict(precision=tp/(tp+fp) if n and tp+fp else None, recall=tp/n if n else None,
                f1=2*tp/(tp+fp+n) if n else None,
                tp=tp, unmatched=fp, reference_sites=n, eligible_positions=len(y),
                unmatched_per_genomic_kb=fp/(bases/1000), threshold=threshold,
                ap=float(average_precision_score(y,score)) if 0<n<len(y) else None)


def evaluate(arrays, policy, bases):
    rows=[]
    for i,label in enumerate(LABELS):
        for stratum in ('all','canonical','noncanonical'):
            mask = np.ones(len(arrays['truth']),bool) if stratum=='all' else arrays['canonical'][:,i] == (stratum=='canonical')
            y=arrays['truth'][mask,i]; score=arrays['scores'][mask,i]
            for profile in policy:
                rows.append(dict(label=label, stratum=stratum, profile=profile,
                                 **class_metrics(y,score,policy[profile][label],bases)))
    return rows


def calibrate(arrays):
    classes={label:thresholds(arrays['truth'][:,i],arrays['scores'][:,i]) for i,label in enumerate(LABELS)}
    return {profile:{label:classes[label][profile] for label in LABELS} for profile in classes['donor']}


def concat(arrays):
    return {k:np.concatenate([a[k] for a in arrays]) for k in arrays[0]}


def score_panel(model, info, role, device='mps', screen=False, destination=None):
    sequence=next(str(r.seq).upper() for r in SeqIO.parse(FASTA,'fasta') if r.id==CHROM)
    truth=truth_set(); parts=[]; coverage=[]
    for j,(start,end) in enumerate(PANELS[role]):
        if screen:
            end=start+49999
        began=time.monotonic()
        frame,cov=scan(model,info,sequence,CHROM,start,end,device)
        native=np.load(ROOT/f'panels/{role}_{j}.npz')
        keys=list(zip(frame.strand,frame.position))
        indices=np.array([(0 if s=='+' else 200000)+int(p)-PANELS[role][j][0] for s,p in keys])
        keep=native['keep'][indices]
        frame=frame.loc[keep]
        arr={'scores':frame[['score_donor','score_acceptor']].to_numpy(),
             'canonical':frame[['donor_canonical','acceptor_canonical']].to_numpy(dtype=bool),
             'truth':np.array([[(CHROM,s,int(p),label) in truth for label in LABELS] for s,p in zip(frame.strand,frame.position)],bool),
             'position':frame.position.to_numpy(), 'strand':frame.strand.eq('-').to_numpy()}
        synchronize(device)
        cov.update(exact_context_cross_role_excluded=int((~keep).sum()), evaluated_positions=len(frame),seconds=time.monotonic()-began,
                   reference_sites_all=[sum(1 for c,s,p,l in truth if c==CHROM and start<=p<=end and l==label) for label in LABELS])
        parts.append(arr); coverage.append(cov)
        if destination:
            Path(destination).mkdir(parents=True,exist_ok=True)
            np.savez_compressed(Path(destination)/f'{role}_{j}.npz',**arr)
    return concat(parts),coverage


def gate(control,candidate, regional=None):
    failures=[]
    c={r['label']:r for r in control if r['stratum']=='all' and r['profile']=='balanced'}
    a={r['label']:r for r in candidate if r['stratum']=='all' and r['profile']=='balanced'}
    if any(a[l][k] is None or c[l][k] is None for l in LABELS for k in ('ap','f1','recall')):
        return dict(pass_gate=False, failures=['undefined primary metric'])
    gains={k:sum(a[l][k]-c[l][k] for l in LABELS)/2 for k in ('ap','f1')}
    if gains['ap'] < .01 and gains['f1'] < .01:
        failures.append('minimum useful gain')
    for l in LABELS:
        for k in ('ap','f1','recall'):
            if a[l][k] < c[l][k]-.02:
                failures.append(f'{l} {k} safeguard')
        if a[l]['unmatched'] > c[l]['unmatched']*1.10:
            failures.append(f'{l} unmatched limit')
    if sum(a[l]['unmatched'] for l in LABELS)>sum(c[l]['unmatched'] for l in LABELS)*1.10:
        failures.append('pooled unmatched limit')
    if regional:
        for region,(cr,ar) in enumerate(regional):
            for label in LABELS:
                cv=next(r['f1'] for r in cr if r['stratum']=='all' and r['profile']=='balanced' and r['label']==label)
                av=next(r['f1'] for r in ar if r['stratum']=='all' and r['profile']=='balanced' and r['label']==label)
                if cv is None or av is None or av < cv-.03:
                    failures.append(f'region{region} {label} F1 safeguard')
    return dict(pass_gate=not failures,failures=failures,mean_ap_gain=gains['ap'],mean_f1_gain=gains['f1'])
