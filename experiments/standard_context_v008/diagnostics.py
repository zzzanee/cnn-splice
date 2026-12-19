"""Development-only recall diagnostics; never create a deployable assessment policy."""
from bisect import bisect_left
from collections import defaultdict
import json
from urllib.parse import unquote
from study import ROOT,HERE,r
np=r.np


def recall_point(y,scores,target):
    if not np.any(y):return None
    precision,recall,thresholds=r.inherited.precision_recall_curve(y,scores)
    ids=np.flatnonzero(recall[:-1]>=target)
    if not len(ids):return None
    i=ids[-1]
    return dict(target=target,achieved_recall=float(recall[i]),precision=float(precision[i]),
                reference_sites=int(y.sum()),eligible_positions=len(y),diagnostic_only=True)


def site_lengths():
    """Shortest compatible intron/adjacent exon using inherited supported features."""
    manifest=json.loads((r.BASE/'experiments/standard_methodology_v006/panel_manifest.json').read_text())
    features=set(manifest['reference']['transcript_feature'].split(','))
    transcripts={};exons=defaultdict(list)
    with r.inherited.GFF.open() as f:
        for line in f:
            if line.startswith('#'):continue
            fields=line.rstrip('\n').split('\t')
            if len(fields)!=9 or fields[0]!=r.inherited.CHROM or fields[2] not in features|{'exon'}:continue
            attrs=dict(s.split('=',1) for s in fields[8].split(';') if '=' in s)
            if fields[2] in features:transcripts[unquote(attrs['ID'])]=fields[6]
            else:
                for parent in attrs.get('Parent','').split(','):
                    if parent:exons[unquote(parent)].append((int(fields[3]),int(fields[4])))
    out=defaultdict(lambda:dict(intron=[],exon=[]))
    for parent,strand in transcripts.items():
        pairs=sorted(exons[parent])
        for a,b in zip(pairs,pairs[1:]):
            start,end=a[1]+1,b[0]-1
            if end<=start:continue
            for label,position,exon in [('donor',start,a),('acceptor',end,b)] if strand=='+' else [('donor',end,b),('acceptor',start,a)]:
                key=(strand=='-',position,label)
                out[key]['intron'].append(end-start+1);out[key]['exon'].append(exon[1]-exon[0]+1)
    return {key:{kind:min(lengths) for kind,lengths in values.items()} for key,values in out.items()}


def length_bin(kind,n):
    if kind=='intron':return '<100' if n<100 else '100-999' if n<1000 else '>=1000'
    return '<100' if n<100 else '100-299' if n<300 else '>=300'


def analyze(trial,role,lengths):
    directory=ROOT/f'evaluations/{trial}'
    arrays=r.concat([dict(np.load(directory/f'{role}_{j}.npz')) for j in range(3)])
    policy=json.loads((directory/'policy.json').read_text())['thresholds']
    rows=[];length_rows=[];high=[]
    for i,label in enumerate(r.inherited.LABELS):
        for region in (None,0,1,2):
            lo,hi=(None,None) if region is None else r.inherited.PANELS[role][region]
            region_mask=np.ones(len(arrays['truth']),bool) if region is None else (arrays['position']>=lo)&(arrays['position']<=hi)
            for stratum in ('all','canonical','noncanonical'):
                mask=region_mask.copy()
                if stratum!='all':mask&=arrays['canonical'][:,i]==(stratum=='canonical')
                for target in (.70,.80,.90,.95):
                    rows.append(dict(trial=trial,role=role,region=region,label=label,stratum=stratum,
                                     **(recall_point(arrays['truth'][mask,i],arrays['scores'][mask,i],target) or dict(target=target,achieved_recall=None,precision=None,reference_sites=int(arrays['truth'][mask,i].sum()),eligible_positions=int(mask.sum()),diagnostic_only=True))))
        indices=np.flatnonzero(arrays['truth'][:,i]);groups=defaultdict(list)
        for index in indices:
            key=(bool(arrays['strand'][index]),int(arrays['position'][index]),label)
            assert key in lengths,(key,'truth without a supported transcript exon gap')
            for kind,n in lengths[key].items():groups[kind,length_bin(kind,n)].append(index)
        for (kind,bucket),ids in sorted(groups.items()):
            for profile,thresholds in policy.items():
                values=arrays['scores'][ids,i]>=thresholds[label]
                length_rows.append(dict(trial=trial,role=role,label=label,kind=kind,bucket=bucket,profile=profile,
                    reference_sites=len(ids),tp=int(values.sum()),recall=float(values.mean()),
                    canonical_sites=int(arrays['canonical'][ids,i].sum()),precision=None,
                    note='positive-site length strata; negative length undefined; shortest compatible annotated length'))
        threshold=policy['balanced'][label]
        unmatched=np.flatnonzero(~arrays['truth'][:,i] & (arrays['scores'][:,i]>=threshold))
        top=unmatched[np.argsort(-arrays['scores'][unmatched,i],kind='stable')[:20]]
        truth_by_strand={strand:sorted(int(v) for v in arrays['position'][arrays['truth'][:,i]&(arrays['strand']==strand)]) for strand in (False,True)}
        for index in top:
            position=int(arrays['position'][index]);strand=bool(arrays['strand'][index]);near=truth_by_strand[strand];j=bisect_left(near,position)
            distance=min([abs(position-v) for v in near[max(0,j-1):j+1]],default=None)
            high.append(dict(trial=trial,role=role,label=label,chrom=r.inherited.CHROM,strand='-' if strand else '+',position=position,
                score=float(arrays['scores'][index,i]),threshold=threshold,canonical=bool(arrays['canonical'][index,i]),
                nearest_same_class_panel_truth_distance=distance,interpretation='annotation-unmatched, not a verified biological error'))
    return rows,length_rows,high


def main():
    selection=json.loads((ROOT/'selection.json').read_text());trials=selection['assessment_trials'];lengths=site_lengths()
    points=[];length_rows=[];high=[]
    for trial in trials:
        for role in ('select','assessment'):
            if not (ROOT/f'evaluations/{trial}/{role}_metrics.json').exists():continue
            a,b,c=analyze(trial,role,lengths);points.extend(a);length_rows.extend(b);high.extend(c)
    r.pd.DataFrame(points).to_csv(HERE/'recall_diagnostics.csv',index=False)
    r.pd.DataFrame(length_rows).to_csv(HERE/'length_diagnostics.csv',index=False)
    r.pd.DataFrame(high).to_csv(HERE/'unmatched_examples.csv',index=False)
    # Prior calibrated diagnostic is compatible with the old pair, not the newly mined fits.
    historical={}
    for name in ('historical_residual','historical_attention'):
        directory=r.PREVIOUS/f'evaluations/{name}'
        historical[name]=dict(assessment=json.loads((directory/'assessment_metrics.json').read_text()),
            policy=json.loads((directory/'policy.json').read_text()))
    r.dump(HERE/'diagnostics.json',dict(recall_points=points,length_strata=length_rows,high_confidence_unmatched=high,
        historical=historical,policy='fixed-recall PR diagnostics only, not assessment-calibrated deployment thresholds',
        length_rule='shortest compatible supported-transcript intron/adjacent exon; one vote per unique site; bins frozen before new outcomes'))
    print('diagnostics',len(points),'recall points,',len(length_rows),'length rows,',len(high),'unmatched examples',flush=True)


if __name__=='__main__':
    r.torch.set_num_threads(1);main()
