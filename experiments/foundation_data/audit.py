"""Read-only F03 counters on explicitly exposed C. elegans development data."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from Bio import SeqIO

BASE = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
ROOT = BASE/'results/foundation_data'
V006 = BASE/'results/standard_methodology_v006'
X = 'NC_003284.9'
ALLOWED = {'NC_003279.8','NC_003280.10','NC_003281.10','NC_003282.8',X}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def components(intervals):
    """Closed-coordinate union lengths and connected components, not effective n."""
    merged = []
    for lo, hi in sorted(intervals):
        assert lo <= hi
        if merged and lo <= merged[-1][1]+1:
            merged[-1][1] = max(hi, merged[-1][1])
        else: merged.append([lo,hi])
    return dict(components=len(merged), union_bases=sum(b-a+1 for a,b in merged))


def context(sequence, position, strand, radius=160):
    p = int(position)
    lo, hi = (p-radius-1,p+radius-1) if strand=='+' else (p-radius,p+radius)
    if lo < 0 or hi > len(sequence): return None
    text = sequence[lo:hi]
    return text if strand=='+' else text.translate(str.maketrans('ACGT','TGCA'))[::-1]


def cohort(frame):
    seq = frame.sequence
    conflict = frame.groupby('sequence').label.nunique()
    physical = frame.groupby(['chrom','strand','position']).label.nunique()
    cells = frame.groupby(['chrom',frame.position//100000]).size().sort_values(ascending=False)
    intervals=[]
    for chrom, group in frame.groupby('chrom'):
        spans = [(int(r.position)-160 if r.strand=='+' else int(r.position)-159,
                  int(r.position)+159 if r.strand=='+' else int(r.position)+160) for r in group.itertuples()]
        intervals.append(dict(chrom=chrom,rows=len(group),**components(spans)))
    motifs=Counter()
    for r in frame.itertuples():
        d,a=r.sequence[160:162]=='GT',r.sequence[159:161]=='AG'
        motifs[(r.label,str(r.negative_type),d,a)]+=1
    return dict(rows=len(frame),unique_contexts=int(seq.nunique()),duplicate_context_rows=int(seq.duplicated().sum()),
        conflicting_context_groups=int((conflict>1).sum()),conflicting_physical_anchors=int((physical>1).sum()),
        duplicate_physical_rows=int(frame.duplicated(['chrom','strand','position']).sum()),
        labels=frame.label.value_counts().to_dict(),chromosomes=frame.chrom.value_counts().to_dict(),
        negative_sources=frame.loc[frame.label=='none','negative_type'].value_counts().to_dict(),
        motif_counts=[dict(label=l,negative_source=s,donor_GT=bool(d),acceptor_AG=bool(a),rows=n) for (l,s,d,a),n in sorted(motifs.items())],
        top10_100kb_cells_rows=int(cells.head(10).sum()),context_unions=intervals)


def inventory():
    old=json.loads((BASE/'experiments/scanner_pilot_v001/evidence/reference_inventory.json').read_text())
    rows=[]
    for r in old:
        species=r['species_id']; folder=BASE/'data'/('plant/a_thaliana' if species=='a_thaliana' else species)
        source=folder/'reference_source.json'
        row={k:r.get(k) for k in ('species_id','assembly_id','status','fasta_sha256','annotation_sha256','source_sha256','annotation_directives')}
        row['source_manifest']=str(source.relative_to(BASE)) if source.exists() else None
        row['release']=r.get('source',{}).get('release') if r.get('source') else None
        for name,key in [('genome.fna','fasta_sha256'),('annotation.gff3','annotation_sha256')]:
            p=folder/name; row[name+'_bytes']=p.stat().st_size
            assert sha(p)==r[key],p
        if source.exists():
            row['current_source_sha256']=sha(source)
            if r.get('source_sha256'): assert row['current_source_sha256']==r['source_sha256'],source
            else: row['source_hash_limitation']='Historical failed-preflight record omitted source hash; current hash newly recorded'
        rows.append(row)
    # File inventory is names/sizes only: no unused/possibly reserved cohort labels or outcomes opened.
    files=[]
    for root in ('data','artifacts','personal_ref'):
        for p in (BASE/root).rglob('*'):
            if p.is_file() and p.name!='.DS_Store': files.append(dict(path=str(p.relative_to(BASE)),bytes=p.stat().st_size))
    dump(OUT/'inventory.json',dict(references=rows,files=files,policy='Other species: source/identity/exposure records only; no new labels, predictions or sequence analysis'))


def main():
    started=time.time(); inventory()
    inputs={}
    def load(p):
        inputs[str(p.relative_to(BASE))]=sha(p)
        return pd.read_csv(p)
    frames={name:load(V006/f'{name}.csv') for name in ('train','train_mined','validation')}
    for frame in frames.values(): assert set(frame.chrom)<=ALLOWED
    summary={name:cohort(frame) for name,frame in frames.items()}
    train,valid=frames['train_mined'],frames['validation']
    for radius in (20,40,129,160):
        lo,hi=160-radius,160+radius
        pool=set(train.sequence.str.slice(lo,hi))
        summary.setdefault('cross_split_exact_subcontexts',[]).append(dict(bases=2*radius,
            validation_rows_with_train_match=int(valid.sequence.str.slice(lo,hi).isin(pool).sum()),validation_rows=len(valid)))
    summary['cross_split_exact_320_contexts']=len(set(train.sequence)&set(valid.sequence))
    expected=json.loads((V006/'audit.json').read_text())
    for split in ('train','validation'):
        assert inputs[str((V006/f'{split}.csv').relative_to(BASE))]==expected['cohorts'][split]['sha256']
    mining=json.loads((V006/'mining/manifest.json').read_text())
    assert inputs[str((V006/'train_mined.csv').relative_to(BASE))]==mining['output_sha256']
    panels=json.loads((BASE/'experiments/standard_methodology_v006/panel_manifest.json').read_text())['panels']
    genome={r.id:str(r.seq).upper() for r in SeqIO.parse(BASE/'data/c_elegans/genome.fna','fasta') if r.id in ALLOWED}
    # Check every supplied training/checkpoint window, including minus-strand anchor offsets.
    for name,frame in frames.items():
        mismatch=sum(context(genome[r.chrom],r.position,r.strand)!=r.sequence for r in frame.itertuples())
        summary[name]['reference_window_mismatches']=mismatch
        assert mismatch==0,(name,mismatch)
    del frames['train']
    # X-only gene/intron descriptors; do not analyze V or unused species annotations.
    genes=[]; exons=defaultdict(list); parent_gene={}
    gff=BASE/'data/c_elegans/annotation.gff3'; inputs[str(gff.relative_to(BASE))]=sha(gff)
    with gff.open() as f:
        for line in f:
            if line.startswith('#'): continue
            z=line.rstrip('\n').split('\t')
            if len(z)!=9 or z[0]!=X: continue
            attrs=dict(a.split('=',1) for a in z[8].split(';') if '=' in a)
            if z[2]=='gene': genes.append((int(z[3]),int(z[4]),z[6],attrs.get('ID','')))
            if 'Parent' in attrs and 'ID' in attrs: parent_gene[attrs['ID']]=attrs['Parent'].split(',')[0]
            if z[2]=='exon':
                for p in attrs.get('Parent','').split(','): exons[(p,z[6])].append((int(z[3]),int(z[4])))
    multiplicity=Counter(); introns=set()
    for (parent,strand),ee in exons.items():
        for a,b in zip(sorted(set(ee)),sorted(set(ee))[1:]):
            if b[0]-a[1]<3: continue
            donor,acceptor=(a[1]+1,b[0]-1) if strand=='+' else (b[0]-1,a[1]+1)
            for label,pos in [('donor',donor),('acceptor',acceptor)]: multiplicity[(strand,pos,label)]+=1
            introns.add((strand,a[1]+1,b[0]-1))
    regions=[]; error_rows=[]
    models={str(seed):V006/f'evaluations/mined_s{seed}_window' for seed in (42,73,101)}
    policies={s:json.loads((p/'policy.json').read_text())['thresholds'] for s,p in models.items()}
    train_sequences={r:set(train.sequence.str.slice(160-r,160+r)) for r in (20,40,160)}
    for panel in panels:
        role,j,lo,hi=panel['role'],panel['region'],panel['start'],panel['end']
        aa=[dict(np.load(models[str(seed)]/f'{role}_{j}.npz')) for seed in (42,73,101)]
        a=aa[0]; n=len(a['position']); assert n==400000
        for other in aa[1:]:
            for key in ('position','strand','truth','canonical'): assert np.array_equal(a[key],other[key])
        position=a['position']; strand=a['strand']; distance=np.where(strand,(hi-position)%10000,(position-lo)%10000)
        short=(distance>=160)&(distance<=9840)
        # Import the established exact mask to avoid redefining strand-aware crop eligibility.
        sys.path.insert(0,str(BASE/'experiments/foundation_errors'))
        from diagnostic import query_masks
        short,long,_=query_masks(position,strand,lo,10000)
        counts=Counter(); gene_counts=Counter()
        for i,label in enumerate(('donor','acceptor')):
            calls=np.stack([ar['scores'][:,i]>=policies[str(seed)]['balanced'][label] for seed,ar in zip((42,73,101),aa)],axis=1)
            truth=a['truth'][:,i]
            counts[label+'_all']=int(truth.sum()); counts[label+'_eligible10kb']=int((truth&short).sum())
            counts[label+'_canonical']=int((truth&a['canonical'][:,i]).sum())
            shared_miss=truth&short&~calls.any(1); shared_unmatched=~truth&short&calls.all(1)
            for group,mask in [('shared_miss',shared_miss),('shared_unmatched',shared_unmatched)]:
                for idx in np.flatnonzero(mask):
                    pos=int(position[idx]); st='-' if strand[idx] else '+'; text=context(genome[X],pos,st)
                    assert text is not None
                    overlapping=[g[3] for g in genes if g[2]==st and g[0]<=pos<=g[1]]
                    for g in overlapping: gene_counts[g]+=1
                    error_rows.append(dict(role=role,region=j,label=label,group=group,position=pos,strand=st,
                        canonical=bool(a['canonical'][idx,i]),long_context_available=bool(long[idx]),model_input_bases=320,
                        annotation_transcript_occurrences=multiplicity[(st,pos,label)],same_strand_genes=overlapping,
                        exact_training_context_matches={str(2*r):text[160-r:160+r] in train_sequences[r] for r in (20,40,160)},
                        scores=[float(ar['scores'][idx,i]) for ar in aa],thresholds=[policies[str(seed)]['balanced'][label] for seed in (42,73,101)]))
        overlapping=[g for g in genes if g[0]<=hi and g[1]>=lo]
        annotated_positions=[(('-' if st else '+'),int(p),label) for i,label in enumerate(('donor','acceptor')) for st,p in zip(strand[a['truth'][:,i]],position[a['truth'][:,i]])]
        per_gene=Counter()
        for st,p,label in annotated_positions:
            for ga,gb,gs,g in overlapping:
                if gs==st and ga<=p<=gb: per_gene[g]+=1
        valid_overlap=sum(valid.position.between(lo-319,hi+319))
        assert valid_overlap==0
        regions.append(dict(role=role,region=j,start=lo,end=hi,genomic_bases=hi-lo+1,eligible_strand_positions=n,
            counts=dict(counts),motif_opportunities={label:int(a['canonical'][:,i].sum()) for i,label in enumerate(('donor','acceptor'))},
            genes_overlapping=len(overlapping),genes_with_annotated_sites=len(per_gene),top5_gene_site_memberships=sum(v for _,v in per_gene.most_common(5)),
            gene_site_memberships=sum(per_gene.values()),annotated_site_gene_assignment_max=max(per_gene.values(),default=0),
            transcript_site_occurrences=sum(multiplicity[k] for k in annotated_positions),unique_annotated_sites=len(annotated_positions),
            unique_intron_pairs=sum(lo<=a<=hi or lo<=b<=hi for st,a,b in introns),checkpoint_rows_with_overlapping320_flanks=int(valid_overlap),
            gc=panel['gc'],error_top5_gene_memberships=sum(v for _,v in gene_counts.most_common(5))))
    summary['regions']=regions
    # Distance audit uses only already-exposed I-IV/X annotation; no V analysis.
    sites=pd.read_csv(BASE/'results/model_comparison_v005/full_matched/data/sites.csv')
    sites=sites.loc[sites.chrom.isin(ALLOWED)]
    site_positions={key:np.sort(group.position.unique()) for key,group in sites.groupby(['chrom','strand'])}
    def nearest(positions, values):
        if not len(positions): return np.full(len(values),10**12,dtype=np.int64)
        at=np.searchsorted(positions,values)
        return np.minimum(abs(values-positions[np.maximum(at-1,0)]),abs(values-positions[np.minimum(at,len(positions)-1)]))
    distance_rows=[]
    for source,group in train.loc[train.label=='none'].groupby('negative_type'):
        distances=[]
        for (chrom,st),part in group.groupby(['chrom','strand']):
            distances.extend(nearest(site_positions[(chrom,st)],part.position.to_numpy()).tolist())
        d=np.asarray(distances)
        distance_rows.append(dict(source=source,rows=len(d),within={str(r):int((d<=r).sum()) for r in (0,1,2,10,40,160,320)},quantiles=np.quantile(d,[0,.25,.5,.75,1]).tolist()))
    summary['training_none_distance_to_supported_same_strand_site']=distance_rows
    for row in error_rows:
        for st,name in [(row['strand'],'same'),('+' if row['strand']=='-' else '-','opposite')]:
            row[name+'_strand_nearest_annotated_site_nt']=int(nearest(site_positions[(X,st)],np.asarray([row['position']]))[0])
    summary['mining']={k:mining[k] for k in ('replacement_count','training_none_count','distance_quantiles','uncertainty','rejections')}
    summary['inputs_sha256']=inputs; summary['elapsed_seconds']=time.time()-started
    dump(OUT/'audit_results.json',summary); dump(OUT/'systematic_disagreements.json',error_rows)
    assert sum(r['group']=='shared_miss' and r['role']=='assessment' for r in error_rows)==114
    assert sum(r['group']=='shared_unmatched' and r['role']=='assessment' for r in error_rows)==100
    print(json.dumps(dict(cohorts={k:{q:v for q,v in x.items() if q not in ('motif_counts','context_unions')} for k,x in summary.items() if k in ('train','train_mined','validation')},cross_split=summary['cross_split_exact_subcontexts'],errors=len(error_rows),seconds=summary['elapsed_seconds']),indent=2))


if __name__=='__main__': main()
