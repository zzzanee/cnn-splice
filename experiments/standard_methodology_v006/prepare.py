"""Audit immutable inputs and freeze development roles without scoring outcomes."""
from collections import defaultdict
import platform
import subprocess
import sys
import psutil
from common import *


def main():
    torch.set_num_threads(1)
    out=ROOT/'panels'; out.mkdir(exist_ok=False)
    parent=json.loads((OLD/'data/manifest.json').read_text())
    for path,expected in parent['inputs'].items():
        assert file_sha256(BASE/path)==expected,(path,'input identity changed')
    for path,expected in parent['outputs'].items():
        assert file_sha256(BASE/path)==expected,(path,'output identity changed')
    reference=parent['reference_provenance']
    assert file_sha256(FASTA)==reference['fasta_sha256']
    assert file_sha256(GFF)==reference['annotation_sha256']
    models={}
    for name,trial in [('residual','residual_s42'),('attention','attention_retry_s42')]:
        p=OLD/'trials'/trial
        result=json.loads((p/'result.json').read_text())
        assert result['epochs_completed']==12
        m,info=load_artifact(p/'artifact','cpu')
        assert info['config']['data_manifest_sha256']==file_sha256(OLD/'data/manifest.json')
        models[name]={'artifact':str(p/'artifact'),'hashes':{str(f):file_sha256(f) for f in (p/'artifact').iterdir()},'best_epoch':result['best_epoch']}
        del m
    seq=genome()[CHROM]; n=len(seq)
    oriented={'+':seq,'-':reverse_complement(seq)}
    known={}; regions={}; statistics=[]
    sites=pd.read_csv(OLD/'data/sites.csv')
    for priority,role in enumerate(('tune','select','assessment')):
        for j,(start,end) in enumerate(PANELS[role]):
            hashes=[]; keep=[]
            for strand in ('+','-'):
                text=oriented[strand]
                for position in range(start,end+1):
                    anchor=position-1 if strand=='+' else n-position
                    context=text[anchor-160:anchor+160]
                    valid=len(context)==320 and set(context)<=set('ACGT')
                    h=digest(context) if valid else None
                    hashes.append(h); keep.append(valid)
                    if valid:
                        known[h]=max(priority,known.get(h,-1))
            regions[role,j]=(hashes,np.array(keep,bool))
            subset=sites[(sites.chrom==CHROM)&sites.position.between(start,end)]
            statistics.append(dict(role=role,region=j,start=start,end=end,
                                   reference_sites=subset.label.value_counts().to_dict(),
                                   ambiguous_or_end_positions=int((~np.array(keep)).sum()),
                                   gc=float((seq[start-1:end].count('G')+seq[start-1:end].count('C'))/(end-start+1))))
    for priority,role in enumerate(('tune','select','assessment')):
        for j in range(3):
            hashes,keep=regions[role,j]
            cross=np.array([h is not None and known[h]>priority for h in hashes])
            keep &= ~cross
            np.savez_compressed(out/f'{role}_{j}.npz',keep=keep)
            next(s for s in statistics if s['role']==role and s['region']==j)['cross_role_context_exclusions']=int(cross.sum())
    del regions
    # GFF context descriptors are annotation-only and never predictive outcomes.
    genes=[]; exons=defaultdict(list)
    with GFF.open() as handle:
        for line in handle:
            if line.startswith('#'): continue
            fields=line.rstrip('\n').split('\t')
            if len(fields)!=9 or fields[0]!=CHROM: continue
            lo,hi=int(fields[3]),int(fields[4])
            if fields[2]=='gene': genes.append((lo,hi))
            if fields[2]=='exon':
                attrs=dict(item.split('=',1) for item in fields[8].split(';') if '=' in item)
                for parent_id in attrs.get('Parent','').split(','):
                    if parent_id: exons[parent_id].append((lo,hi))
    introns=set()
    for exon_list in exons.values():
        pairs=sorted(set(exon_list))
        for a,b in zip(pairs,pairs[1:]):
            if b[0]-a[1]>2: introns.add((a[1]+1,b[0]-1))
    for s in statistics:
        lo,hi=s['start'],s['end']
        lengths=[b-a+1 for a,b in introns if lo<=a<=hi or lo<=b<=hi]
        s['overlapping_genes']=sum(a<=hi and b>=lo for a,b in genes)
        s['genes_per_100kb']=s['overlapping_genes']/2
        s['intron_length_quantiles']=np.quantile(lengths,[0,.25,.5,.75,1]).tolist() if lengths else None
        s['introns_unique_coordinate_pairs']=len(lengths)
    cohorts={}
    for split in ('train','validation'):
        frame=pd.read_csv(OLD/f'data/anchored_{split}.csv')
        original=len(frame)
        match=np.array([digest(s) in known for s in frame.sequence])
        spatial=np.zeros(len(frame),bool)
        if split=='validation':
            for panels in PANELS.values():
                for start,end in panels:
                    spatial |= frame.chrom.eq(CHROM).to_numpy() & frame.position.between(start-319,end+319).to_numpy()
        retained=frame.loc[~(match|spatial)].copy()
        assert not retained.chrom.isin(parent['historical_provenance']['split_assignments']['test']).any()
        retained.to_csv(ROOT/f'{split}.csv',index=False)
        cohorts[split]=dict(original_rows=original,rows=len(retained),exact_panel_context_removed=int(match.sum()),
                            context_overlap_removed=int(spatial.sum()),labels=retained.label.value_counts().to_dict(),
                            sha256=file_sha256(ROOT/f'{split}.csv'))
    np.save(ROOT/'forbidden_panel_hashes.npy',np.array(list(known),dtype='V32'))
    status=subprocess.check_output(['git','status','--short'],text=True)
    protected=[]
    for line in status.splitlines():
        path=Path(line[3:])
        if path.is_file() and 'standard_methodology_v006' not in str(path): protected.append(path)
    for stage in ('residual_improvements_v003','residual_replication_v004','model_comparison_v005'):
        protected += [p for p in (BASE/'experiments'/stage).rglob('*') if p.is_file() and '__pycache__' not in str(p) and '/.' not in str(p.relative_to(BASE))]
    dump(ROOT/'audit.json',dict(parent_manifest_sha256=file_sha256(OLD/'data/manifest.json'),reference=reference,
         source_release_provenance='Local WBcel235 reference identity verified; original provider/release provenance incomplete',
         models=models,cohorts=cohorts,panels=statistics,
         prior_exposure='All X is development; old models selected using sampled X windows. No listed v003/v004 C. briggsae intervals apply to C. elegans. New intervals do not overlap v005 X:4,000,001-4,050,000 or 8,000,001-8,050,000. Whole-reference/model-development exposure remains.',
         untouched_test='None proven locally. Do not score V or claim other preconsulted species untouched. Need newly acquired independently held-out reference/annotations or prospective independent experimental data with documented provenance, reserved before development; only v009 may open locked outcomes.',
         historical_epoch_weights='Only best.pt and saved best artifacts available; no historical per-epoch trajectory',
         protected_hashes={str(p):file_sha256(p) for p in set(protected)},git_status=status,
         hardware=dict(platform=platform.platform(),memory_bytes=psutil.virtual_memory().total,cpu_count=psutil.cpu_count(),
                       mps_available=torch.backends.mps.is_available(),disk_free=psutil.disk_usage('.').free,swap=psutil.swap_memory()._asdict()),
         outputs={str(p):file_sha256(p) for p in list(out.glob('*.npz'))+[ROOT/'train.csv',ROOT/'validation.csv',ROOT/'forbidden_panel_hashes.npy']},
         plan_sha256=file_sha256(BASE/'experiments/standard_methodology_v006/plan.md')))
    print(json.dumps(dict(cohorts=cohorts,panels=statistics)),flush=True)


if __name__=='__main__': main()
