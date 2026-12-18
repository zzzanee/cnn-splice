"""Freeze matched anchored inputs and complete-annotation dense chunks."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys

from Bio import SeqIO
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
from train_cnn import file_sha256, split_by_chromosome, validate_dataset
from scan_cnn import anchored_window, reverse_complement
from scanner import eligible

ROOT = Path(os.environ.get('CNN_SPLICE_EXPERIMENT_ROOT', 'results/model_comparison_v005'))
OLD = Path('results/architecture_comparison_v001')
FASTA = Path('data/c_elegans/genome.fna')
SITES = Path('results/scanner_pilot_v001/pooled_v002/reference_c_elegans_w40/sites.csv')
PANELS = {'tune': ['NC_003284.9',4000001,4050000], 'select': ['NC_003284.9',8000001,8050000],
          'assessment': ['NC_003283.11',10000001,10100000]}


def digest(sequence):
    """Use full SHA256 identities, never a truncated or randomized Python hash."""
    return hashlib.sha256(sequence.encode('ascii')).digest()


def load_genome():
    """Load only the available nuclear records without altering sequence."""
    return {r.id:str(r.seq).upper() for r in SeqIO.parse(FASTA,'fasta') if r.id != 'NC_001328.1'}


def site_tracks(genome, sites):
    """Complete exclusive labels with explicit shared exclusion for dual roles."""
    tracks = {(c,s):np.zeros(len(seq), dtype=np.int64) for c,seq in genome.items() for s in ('+','-')}
    conflicts = set()
    for row in sites.itertuples():
        if row.chrom not in genome:
            continue
        n = len(genome[row.chrom])
        index = row.position-1 if row.strand == '+' else n-row.position
        label = 1 if row.label == 'donor' else 2
        a = tracks[row.chrom,row.strand]
        if a[index] not in (0,label):
            a[index] = -100
            conflicts.add((row.chrom,row.strand,int(row.position)))
        else:
            a[index] = label
    return tracks, sorted(conflicts)


def main():
    """Prepare once, checking all reused provenance and emitting immutable identities."""
    out = ROOT/'data'
    out.mkdir(exist_ok=False)
    provenance = json.loads((OLD/'provenance.json').read_text())
    for kind, name in [('full','windows_w160.csv'),('screen','screen_w160.csv')]:
        assert file_sha256(OLD/name) == provenance['datasets']['160'][kind]['sha256']
    assert file_sha256(OLD/'splits.json') == provenance['split_sha256']
    reference = json.loads(SITES.with_name('provenance.json').read_text())
    assert reference['fasta_sha256'] == file_sha256(FASTA)
    assert reference['annotation_sha256'] == file_sha256('data/c_elegans/annotation.gff3')
    sites = pd.read_csv(SITES)
    independent = pd.read_csv('results/scanner_pilot_v001/preflight_v002/c_elegans/sites.csv')
    columns = ['chrom','strand','position','label']
    assert set(map(tuple,sites[columns].to_numpy())) == set(map(tuple,independent[columns].to_numpy()))
    genome = load_genome()
    full = pd.read_csv(OLD/'windows_w160.csv')
    validate_dataset(full)
    holdouts = json.loads((OLD/'splits.json').read_text())
    splits = split_by_chromosome(full,holdouts['test'],holdouts['validation'])
    assert sum(map(len,splits.values())) == len(full)
    mismatch = 0
    for r in full.itertuples():
        mismatch += anchored_window(genome[r.chrom],int(r.position),r.strand,160) != r.sequence
    assert mismatch == 0
    screen = pd.read_csv(OLD/'screen_w160.csv')
    assert set(screen.source_row) <= set(full.source_row)
    for a,b in [(s,full.set_index('source_row').loc[s.source_row]) for _,s in screen.groupby('chrom')]:
        for column in ('sequence','label','chrom','strand','position','negative_type'):
            assert a[column].reset_index(drop=True).equals(b[column].reset_index(drop=True))
    screen_splits = split_by_chromosome(screen,holdouts['test'],holdouts['validation'])
    annotation_overlaps={name:len(frame.loc[frame.label.eq('none')].merge(sites,on=['chrom','strand','position']))
                         for name,frame in screen_splits.items()}
    if annotation_overlaps['train'] or annotation_overlaps['validation']:
        raise ValueError('Historical training/validation negatives overlap complete annotation anchors')
    for name in ('train','validation'):
        screen_splits[name].to_csv(out/f'anchored_{name}.csv',index=False)
    tracks, conflicts = site_tracks(genome,sites)
    sites.to_csv(out/'sites.csv',index=False)
    rng = np.random.default_rng(42)
    chunks = {}
    counts = {}
    for split, count in [('train',1024),('validation',64)]:
        chroms = sorted(splits[split].chrom.unique())
        keys, seqs, ys, metadata = set(), [], [], []
        rejected = 0
        while len(seqs) < count:
            chrom = str(rng.choice(chroms))
            strand = str(rng.choice(['+','-']))
            oriented = genome[chrom] if strand == '+' else reverse_complement(genome[chrom])
            core_start = int(rng.integers(40,(len(oriented)-1184)//4))*4
            key = (chrom,strand,core_start)
            sequence = oriented[core_start-160:core_start+1184]
            if key in keys or len(sequence) != 1344 or any(c not in 'ACGT' for c in sequence):
                rejected += 1
                continue
            keys.add(key)
            seqs.append(sequence)
            ys.append(tracks[chrom,strand][core_start:core_start+1024].copy())
            metadata.append(key)
        chunks[split] = [seqs,np.stack(ys),metadata]
        counts[split] = {'chunks':count,'ambiguity_or_duplicate_rejected':rejected}
    # Highest-priority held-out and panel identities are consulted only for leakage guards.
    known = {}
    def register(sequence,label,priority):
        key = digest(sequence)
        old = known.get(key)
        if old is None:
            known[key] = (label,priority)
        else:
            known[key] = (label if old[0] == label else -100,max(priority,old[1]))
    for priority, split in enumerate(('train','validation','test')):
        for row in splits[split].itertuples():
            register(row.sequence, {'none':0,'donor':1,'acceptor':2}[row.label], priority)
    # Include every assessment/tuning/selection position in split safeguards, not just annotations.
    for panel,(chrom,start,end) in PANELS.items():
        priority = 2 if panel == 'assessment' else 1
        for strand in ('+','-'):
            oriented = genome[chrom] if strand=='+' else reverse_complement(genome[chrom])
            n=len(oriented)
            lo,hi = (start-1,end) if strand=='+' else (n-end,n-start+1)
            good = eligible(oriented)
            for j in range(lo,hi):
                if good[j]:
                    register(oriented[j-160:j+160],int(tracks[chrom,strand][j]),priority)
    for split,priority in [('validation',1),('train',0)]:
        seqs,ys,metadata = chunks[split]
        for seq,y in zip(seqs,ys):
            for j,label in enumerate(y):
                register(seq[j:j+320],int(label),priority)
    for split,priority in [('train',0),('validation',1)]:
        seqs,ys,metadata = chunks[split]
        for seq,y in zip(seqs,ys):
            for j in range(1024):
                label,p = known[digest(seq[j:j+320])]
                if label == -100 or p > priority:
                    y[j] = -100
        counts[split].update(label_counts={str(k):int(v) for k,v in zip(*np.unique(ys,return_counts=True))},
                             scored_bases=int((ys!=-100).sum()),masked_bases=int((ys==-100).sum()))
        np.savez_compressed(out/f'dense_{split}.npz',sequences=np.asarray(seqs),targets=ys)
        pd.DataFrame(metadata,columns=['chrom','strand','core_start_oriented_zero']).to_csv(out/f'chunks_{split}.csv',index=False)
    manifest = {'cohort':'C. elegans WBcel235 historical matched radius160 cohort',
                'historical_provenance':provenance,'reference_provenance':reference,
                'coordinate_context_mismatches':mismatch,'conflicting_physical_anchors':conflicts,
                'screen_negative_complete_annotation_overlaps':annotation_overlaps,
                'panels':PANELS,'dense_counts':counts,'anchored_counts':{s:{'examples':len(f),'labels':f.label.value_counts().to_dict()} for s,f in screen_splits.items()},
                'policy':'ACGT full context, no padding, 320-base shared eligibility; complete supported annotation; dual roles/sequence conflicts ignored; cross-split SHA256 identities test>validation>train; not homology control',
                'inputs':{str(p):file_sha256(p) for p in [FASTA,Path('data/c_elegans/annotation.gff3'),SITES,OLD/'windows_w160.csv',OLD/'screen_w160.csv',OLD/'splits.json']},
                'outputs':{str(p):file_sha256(p) for p in out.iterdir() if p.is_file()}}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'dense':counts,'anchored':manifest['anchored_counts'],'conflicts':len(conflicts)},indent=2),flush=True)


if __name__=='__main__':
    main()
