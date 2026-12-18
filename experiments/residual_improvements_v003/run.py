#!/usr/bin/env python3
"""Frozen local experiment; run from repository root with a NEW results root."""
import argparse
from contextlib import closing
import copy
import csv
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'scripts'))
import train_cnn as t
import evaluate_intervals as e
import scan_cnn as s
import benchmark_queries as b
from Bio import SeqIO
import pandas as pd
import torch

PLAN = Path(__file__).resolve().parent
PILOT = Path('results/scanner_pilot_v001/within')
LEGACY = Path('data/prepared/scanner_sampling_v002_legacy/c_briggsae/CGC2/windows.csv')
FASTA = Path('data/c_briggsae/genome.fna')
SITES = PILOT / 'reference_w160/sites.csv'


def choose_epoch(rows):
    """Strict improvement only; deterministic earliest-epoch ties."""
    return max(sorted(rows, key=lambda r: r['epoch']), key=lambda r: r['mean_f1'])


def validate_panels(info, panels):
    for intervals in panels.values():
        e.check_holdout(info, intervals, 'validation')
    names = list(panels)
    for i, name in enumerate(names):
        for other in names[i + 1:]:
            for a in panels[name]:
                for c in panels[other]:
                    if a.chrom == c.chrom and max(a.start, c.start) <= min(a.end, c.end):
                        raise ValueError('Development panels overlap')


def baseline(seed):
    return PILOT / f'models/c_briggsae/CGC2/residual_w160_s{seed}'


def mean_f1(rows):
    return statistics.mean(r['f1_all_annotated'] for r in rows if r['stratum'] == 'all')


def measure(bundle, panel, out, policy=None, regions=False):
    """Existing full-context scanner/evaluator; validation chromosomes ONLY."""
    out.mkdir(parents=True, exist_ok=False)
    model, info = t.load_bundle(bundle, torch.device('mps'))
    with closing(SeqIO.index(str(FASTA), 'fasta')) as genome:
        intervals = s.read_intervals(PLAN / f'{panel}.csv', genome)
        e.check_holdout(info, intervals, 'validation')
        sites, counts = e.read_reference_sites(SITES, intervals, genome, 160)
        summary = s.scan_intervals(model, info, genome, intervals, out, 'exhaustive', 128, torch.device('mps'))
        if policy is None:
            selected = e.select_strategy_thresholds(out / 'scores.csv', sites, .99, .90)
            policy = {'schema_version': 1, 'type': 'splice_site_thresholds',
                      'identity': s.model_identity(info), 'artifact_sha256': info['artifact_sha256'],
                      'metadata_sha256': t.file_sha256(bundle / 'metadata.json'), 'sequence_length': 320,
                      'selection': {'split': 'validation', 'chromosomes': ['X'],
                                    'intervals': [vars(r) for r in intervals], 'intervals_sha256': t.file_sha256(PLAN / f'{panel}.csv'),
                                    'fasta_sha256': t.file_sha256(FASTA), 'sites_sha256': t.file_sha256(SITES)},
                      'profiles': {p: {'exhaustive': selected[p]} for p in s.PROFILES}}
            # Policies require both strategies; unused motif is explicitly disabled.
            for p in s.PROFILES:
                policy['profiles'][p]['motif'] = {label: {'threshold': None} for label in s.SITE_LABELS}
            t.write_json(out / 'thresholds.json', policy)
        else:
            assert policy['artifact_sha256'] == info['artifact_sha256']
            assert policy['metadata_sha256'] == t.file_sha256(bundle / 'metadata.json')
        # Exercise the same policy contract used by normal inference.
        policy_path = out / 'applied_thresholds.json'
        t.write_json(policy_path, policy)
        s.load_threshold_policy(policy_path, bundle, info)
        rows = []
        with (out / 'predictions.csv').open('w', newline='') as ph, (out / 'missed.csv').open('w', newline='') as mh:
            pw = csv.DictWriter(ph, e.SITE_FIELDS + ['score','threshold','canonical','strategy','profile','matched_reference'])
            mw = csv.DictWriter(mh, e.SITE_FIELDS + ['canonical','strategy','profile','reason'])
            pw.writeheader(); mw.writeheader()
            rows = e.assess_predictions(out / 'scores.csv', sites, policy['profiles']['balanced']['exhaustive'],
                                       'exhaustive', 'balanced', summary, pw, mw)
        e.write_table(out / 'metrics.csv', rows)
        t.write_json(out / 'runtime.json', {'summary': summary, 'annotation_counts': counts})
        if regions:
            regional = []
            for start in sorted({r.start for r in intervals}):
                sub = [r for r in intervals if r.start == start]
                lookup = e.interval_lookup(sub)
                subset = {k:v for k,v in sites.items() if e.site_in_intervals(*k[:3], lookup)}
                # Filter scores to the exact regional anchors, without re-scanning/tuning.
                path = out / f'region_{start}_scores.csv'
                with (out / 'scores.csv').open() as source, path.open('x', newline='') as target:
                    reader = csv.DictReader(source); writer = csv.DictWriter(target, reader.fieldnames); writer.writeheader()
                    writer.writerows(r for r in reader if e.site_in_intervals(r['chrom'],r['strand'],int(r['position']),lookup))
                rs = dict(summary, requested_genomic_bases=sub[0].end-start+1,
                          requested_strand_bases=2*(sub[0].end-start+1))
                # Exact scorable opportunities from coverage file are not needed here:
                # these interior ACGT panels are asserted fully scorable below.
                assert summary['scorable_strand_bases'] == summary['requested_strand_bases']
                rs['scorable_strand_bases'] = rs['requested_strand_bases']
                with open(os.devnull, 'w') as sink:
                    class Sink:
                        def writerow(self, row): pass
                    rr = e.assess_predictions(path, subset, policy['profiles']['balanced']['exhaustive'],
                                              'exhaustive','balanced',rs,Sink(),Sink())
                regional.extend(dict(r, region_start=start, region_end=sub[0].end) for r in rr)
            e.write_table(out / 'regional_metrics.csv', regional)
    return rows, policy


def fit(root, kind, seed, data):
    name = f'{kind}_s{seed}'
    cmd = [sys.executable, 'scripts/train_cnn.py', '--train', '--features', str(data),
           '--output-dir', str(root / 'models'), '--genome-id','c_briggsae','--species-name','Caenorhabditis briggsae',
           '--assembly-id','CGC2','--model-version',name,'--architecture','residual',
           '--training-seed',str(seed),'--split-file',str(PILOT / 'splits.json'),
           '--epochs','20','--patience','4','--learning-rate','.001','--batch-size','128',
           '--cpu-threads','1','--device','mps','--withhold-test','--log-every','1000']
    if kind == 'focal': cmd += ['--loss','focal','--focal-gamma','2','--save-epoch-weights']
    command(root, name, cmd)
    return root / 'models/c_briggsae/CGC2' / name


def command(root, name, cmd):
    with (root / 'commands.jsonl').open('a') as handle:
        handle.write(json.dumps(cmd)+'\n')
    start = time.monotonic()
    with (root / f'{name}.log').open('x') as log:
        result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    t.write_json(root / f'{name}_execution.json', {'seconds':time.monotonic()-start,'returncode':result.returncode})
    result.check_returncode()


def scan_epochs(root, bundle):
    run = bundle.with_name(bundle.name+'_run')
    candidates = []
    template = json.loads((bundle / 'metadata.json').read_text())
    for checkpoint in sorted(run.glob('epoch_*.pt')):
        payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
        epoch = payload['epoch']; model = t.make_model('residual',320)
        model.load_state_dict(payload['model_state_dict']); model.eval()
        dest = root / 'epoch_bundles' / bundle.name / f'epoch_{epoch:03d}'
        dest.mkdir(parents=True, exist_ok=False)
        torch.jit.script(model).save(str(dest / 'model.ts'))
        info = copy.deepcopy(template)
        info['model_version'] += f'_epoch_{epoch:03d}'
        info['artifact_sha256'] = t.file_sha256(dest / 'model.ts')
        info['training']['checkpoint_selection'] = 'offline_scan_development_candidate'
        info['training']['checkpoint_epoch'] = epoch
        # Standalone inference bundle only; do not invent a weights.pt identity.
        info.pop('weights',None); info.pop('weights_sha256',None)
        t.write_json(dest / 'metadata.json',info)
        _, policy = measure(dest,'tune',root / 'scans' / dest.parent.name / dest.name / 'tune')
        rows,_ = measure(dest,'select',root / 'scans' / dest.parent.name / dest.name / 'select',policy)
        candidates.append({'epoch':epoch,'mean_f1':mean_f1(rows),'bundle':str(dest),
                           'thresholds':str(root / 'scans' / dest.parent.name / dest.name / 'tune/thresholds.json')})
    chosen = choose_epoch(candidates)
    t.write_json(root / f'{bundle.name}_epoch_selection.json',{'candidates':candidates,'selected':chosen})
    return chosen


def worker(root):
    torch.set_num_threads(1)
    for path,digest in json.loads((PLAN / 'inputs.json').read_text()).items():
        assert t.file_sha256(path) == digest, path
    info = json.loads((baseline(42) / 'metadata.json').read_text())
    assert info['dataset']['sha256'] == t.file_sha256(LEGACY)
    with closing(SeqIO.index(str(FASTA),'fasta')) as genome:
        validate_panels(info,{p:s.read_intervals(PLAN / f'{p}.csv',genome) for p in ('tune','select','assess')})
    prepared = root / 'prepared'
    command(root,'prepare',[sys.executable,'scripts/train_multi.py','prepare','--table','species_references_v001.csv',
                            '--species','c_briggsae','--prepared-dir',str(prepared),'--window','160','--seed','42',
                            '--negative-policy','near-boundary','--near-boundary-fraction','.125'])
    data = prepared / 'c_briggsae/CGC2/windows.csv'
    old,_=t.load_training_table(LEGACY); new,_=t.load_training_table(data)
    def positives(frame):
        return frame.loc[frame.label.ne('none'),['sequence','label','chrom','strand','position']].sort_values(['chrom','strand','position','label']).reset_index(drop=True)
    pd.testing.assert_frame_equal(positives(old),positives(new))
    osplits=t.split_by_chromosome(old,['V'],['X']); nsplits=t.split_by_chromosome(new,['V'],['X'])
    for part in osplits: pd.testing.assert_frame_equal(positives(osplits[part]),positives(nsplits[part]))
    audit=json.loads(data.with_suffix('.sampling.json').read_text())
    totals={cat:sum(r['count'] for r in audit['counts'] if r['category']==cat) for cat in ('background','hard_donor_gt','hard_acceptor_ag','near_boundary')}
    assert totals==dict(background=74589,hard_donor_gt=49726,hard_acceptor_ag=49726,near_boundary=24863)
    t.write_json(root/'cohort_check.json',{'identical_positives':True,'negative_categories':totals,
                 'rows':{p:{'legacy':len(osplits[p]),'quota':len(nsplits[p]),'positive':len(positives(osplits[p]))} for p in osplits},
                 'dataset_sha256':t.file_sha256(data)})
    del old,new,osplits,nsplits
    f=fit(root,'focal',42,LEGACY)
    q=fit(root,'quota',42,data)
    ranked=[]
    for kind,bundle in [('baseline',baseline(42)),('focal',f),('quota',q)]:
        _,policy=measure(bundle,'tune',root/'scans'/f'{kind}_s42'/'tune')
        rows,_=measure(bundle,'select',root/'scans'/f'{kind}_s42'/'select',policy)
        entry={'kind':kind,'seed':42,'bundle':str(bundle),'thresholds':str(root/'scans'/f'{kind}_s42'/'tune/thresholds.json'),'mean_f1':mean_f1(rows)}
        ranked.append(entry)
    chosen=scan_epochs(root,f)
    ranked.append(dict(chosen,kind='focal_scan',seed=42))
    winner=max(ranked[1:],key=lambda r:r['mean_f1'])
    choice={'ranked':ranked,'winner':winner,'assessment_not_opened':True}
    t.write_json(root/'frozen_choice.json',choice)
    # Existing matched baseline73 avoids an extra baseline fit.
    if time.monotonic()-float(os.environ['EXPERIMENT_STARTED']) < 45*60:
        repeat=fit(root,'focal' if winner['kind'].startswith('focal') else 'quota',73,
                   LEGACY if winner['kind'].startswith('focal') else data)
        if winner['kind']=='focal_scan':
            entry=scan_epochs(root,repeat); entry.update(kind='focal_scan',seed=73)
        else:
            _,policy=measure(repeat,'tune',root/'scans'/'repeat_s73'/'tune')
            entry={'kind':winner['kind'],'seed':73,'bundle':str(repeat),'thresholds':str(root/'scans'/'repeat_s73'/'tune/thresholds.json')}
        ranked.append(entry)
        _,policy=measure(baseline(73),'tune',root/'scans'/'baseline_s73'/'tune')
        ranked.append({'kind':'baseline','seed':73,'bundle':str(baseline(73)),'thresholds':str(root/'scans'/'baseline_s73'/'tune/thresholds.json')})
    else: t.write_json(root/'repeat_incomplete.json',{'reason':'Less than 15 minutes remain'})
    t.write_json(root/'assessment_manifest.json',ranked)
    for entry in ranked:
        policy=json.loads(Path(entry['thresholds']).read_text())
        measure(Path(entry['bundle']),'assess',root/'assessment'/f"{entry['kind']}_s{entry['seed']}",policy,True)
    timing(root,ranked)
    t.write_json(root/'completed.json',{'status':'completed'})


def timing(root,entries):
    with closing(SeqIO.index(str(FASTA),'fasta')) as genome:
        query=str(genome['X'].seq)[252000:262000]
    pairs=[]
    for entry in entries:
        model,info=t.load_bundle(Path(entry['bundle']),torch.device('mps'))
        policy=json.loads(Path(entry['thresholds']).read_text())
        b.request(model,info,query,policy,torch.device('mps')); b.synchronize(torch.device('mps'))
        pairs.append((entry,model,info,policy,[]))
    for _ in range(3):
        for entry,model,info,policy,times in pairs:
            b.synchronize(torch.device('mps')); start=time.perf_counter()
            b.request(model,info,query,policy,torch.device('mps')); b.synchronize(torch.device('mps'))
            times.append(time.perf_counter()-start)
    t.write_json(root/'timing.json',[{'kind':v[0]['kind'],'seed':v[0]['seed'],'seconds':v[4],
                                    'median':statistics.median(v[4]),'query':'X:252001-262000',
                                    'batch_size':128,'device':'mps','cpu_threads':1} for v in pairs])


def supervise(root):
    root.mkdir(parents=True,exist_ok=False)
    start=time.monotonic(); env=dict(os.environ,EXPERIMENT_STARTED=str(start))
    with (root/'worker.log').open('x') as log:
        process=subprocess.Popen([sys.executable,__file__,str(root),'--worker'],env=env,
                                 stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        reason=None; peaks={}; size=0
        try:
            while process.poll() is None:
                output=subprocess.check_output(['ps','-axo','pid=,pgid=,rss='],text=True)
                for line in output.splitlines():
                    pid,pgid,rss=map(int,line.split())
                    if pgid==process.pid:
                        peaks[str(pid)]=max(peaks.get(str(pid),0),rss*1024)
                        if rss*1024>8*1024**3: reason='8GiB process RSS limit'
                size=sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
                if size>4*1024**3: reason='4GiB artifact limit'
                if time.monotonic()-start>=3600: reason='60 minute wall limit'
                t.write_json(root/'resources.json',{'seconds':time.monotonic()-start,'peak_sampled_rss_bytes_by_pid':peaks,
                                                   'artifact_bytes':size,'stop_reason':reason,'status':'running'})
                if reason: break
                time.sleep(1)
        finally:
            if process.poll() is None:
                os.killpg(process.pid,signal.SIGTERM)
                try: process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid,signal.SIGKILL); process.wait()
            t.write_json(root/'resources.json',{'seconds':time.monotonic()-start,'peak_sampled_rss_bytes_by_pid':peaks,
                                               'artifact_bytes':size,'stop_reason':reason,'returncode':process.returncode})
    if reason or process.returncode: raise SystemExit(f'Experiment incomplete: {reason or process.returncode}')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path); parser.add_argument('--worker',action='store_true')
    args=parser.parse_args()
    if args.worker: worker(args.root)
    else: supervise(args.root)
