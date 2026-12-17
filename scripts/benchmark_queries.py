#!/usr/bin/env python3
"""Bounded local pasted-query experiment. No training or test predictions.

Prepare freezes queries/provenance without loading models; run consumes that freeze.
Large outputs live under a new ignored results root. Run from repository root.
"""
import argparse
from collections import Counter
from contextlib import closing
import csv
import hashlib
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

from Bio import SeqIO
import numpy as np
import torch

import evaluate_intervals as evaluation
import scan_cnn as scan
from train_cnn import file_sha256, load_bundle, select_device, write_json

PILOT = Path('results/scanner_pilot_v001/within')
MODELS = ('cnn_w40_s42', 'residual_w160_s42')
FASTA = Path('data/c_briggsae/genome.fna')
ANNOTATION = Path('data/c_briggsae/annotation.gff3')
SITES = PILOT / 'reference_w160/sites.csv'


def synchronize(device):
    if device.type == 'mps':
        torch.mps.synchronize()
    elif device.type == 'cuda':
        torch.cuda.synchronize(device)


def query_sites(sequence, start, rows, radius, original):
    """Map original anchors into a crop, without reversing minus coordinates."""
    sites = {}
    for row in rows:
        position = int(row['position'])
        if row['chrom'] != 'X' or not start <= position < start + len(sequence):
            continue
        local = position - start + 1
        strand, label = row['strand'], row['label']
        window = scan.anchored_window(sequence, local, strand, radius)
        status = ('sequence_end' if window is None else
                  'ambiguous' if any(base not in 'ACGT' for base in window) else 'scorable')
        motifs = scan.canonical_motifs(original, position, strand)
        sites[('query', strand, local, label)] = {
            'canonical': motifs[label == 'acceptor'], 'status': status}
    return sites


class CallSink:
    """Existing scanner batch writer, minus exhaustive CSV serialization."""
    def __init__(self, policy):
        self.policy = policy
        self.calls = {profile: [] for profile in scan.PROFILES}

    def writerow(self, row):
        for profile, calls in self.calls.items():
            for label in scan.SITE_LABELS:
                threshold = self.policy['profiles'][profile]['exhaustive'][label]['threshold']
                score = row[f'score_{label}']
                if threshold is not None and score >= threshold:
                    calls.append(dict(chrom='query', strand=row['strand'], position=row['position'],
                                      label=label, score=score, threshold=threshold,
                                      canonical=int(row[f'{label}_canonical'])))


def request(model, info, sequence, policy, device, batch_size=128):
    """Complete in-memory exhaustive request; no reference context or disk writes."""
    if not isinstance(sequence, str) or not sequence:
        raise ValueError('Expected nonempty DNA text.')
    sequence = sequence.upper()
    if any(base not in 'ACGTRYMKBDHVN' for base in sequence):
        raise ValueError('Unsupported DNA symbol; bases are never deleted.')
    if batch_size < 1:
        raise ValueError('Batch size must be positive.')
    sink, counts, batch = CallSink(policy), Counter(), []
    length = info['input']['sequence_length']
    for strand in ('+', '-'):
        region = scan.Interval('query', 1, len(sequence), strand)
        for position, status, donor, acceptor, window in scan.iter_windows(
                sequence, region, length // 2, 'exhaustive'):
            counts[(strand, status)] += 1
            if window is None:
                continue
            motifs = scan.canonical_motifs(sequence, position, strand)
            batch.append((dict(strand=strand, position=position,
                               donor_canonical=motifs[0], acceptor_canonical=motifs[1]), window))
            if len(batch) == batch_size:
                scan.write_score_batch(model, batch, sink, length, batch_size, device)
                batch.clear()
    if batch:
        scan.write_score_batch(model, batch, sink, length, batch_size, device)
    return sink.calls, {f'{strand}:{status}': value for (strand, status), value in counts.items()}


def quality(calls, sites, bases):
    """Same exact-anchor, annotation-relative definitions as interval evaluator."""
    hits = {(r['chrom'], r['strand'], r['position'], r['label']) for r in calls} & sites.keys()
    rows = []
    for screen in evaluation.screening_metrics(sites, 'exhaustive'):
        label, stratum = screen['label'], screen['stratum']
        def included(canonical):
            return stratum == 'all' or canonical == (stratum == 'canonical')
        tp = sum(key[3] == label and included(sites[key]['canonical']) for key in hits)
        count = sum(r['label'] == label and included(bool(r['canonical'])) for r in calls)
        ratio = evaluation.safe_ratio
        rows.append(dict(screen, predictions=count, true_positives=tp, unmatched=count - tp,
                         false_negatives=screen['annotated'] - tp,
                         sequence_end_annotated=sum(k[3] == label and included(v['canonical']) and
                                                   v['status'] == 'sequence_end' for k, v in sites.items()),
                         ambiguous_annotated=sum(k[3] == label and included(v['canonical']) and
                                                v['status'] == 'ambiguous' for k, v in sites.items()),
                         precision=ratio(tp, count), recall_all=ratio(tp, screen['annotated']),
                         recall_scorable=ratio(tp, screen['scorable_annotated']),
                         f1_all=ratio(2 * tp, count + screen['annotated']),
                         f1_scorable=ratio(2 * tp, count + screen['scorable_annotated']),
                         genomic_bases=bases, unmatched_per_mb=ratio(1e6 * (count - tp), bases)))
    return rows


def prepare(root):
    root.mkdir(parents=True, exist_ok=False)
    inventory = []
    for bundle in sorted(list(Path('results').rglob('model.ts')) + list(Path('artifacts').rglob('model.ts'))):
        metadata = bundle.with_name('metadata.json')
        info = json.loads(metadata.read_text())
        assert file_sha256(bundle) == info['artifact_sha256']
        history = bundle.with_name('training_history.csv')
        weights = bundle.with_name('weights.pt')
        assert file_sha256(weights) == info['weights_sha256']
        preparation = bundle.with_name('preparation.json')
        sampling = ('near-boundary: 25% background/25% GT/25% AG/25% offsets 1..160'
                    if 'near' in str(bundle) else
                    'legacy: 50% background/25% GT/25% AG; excludes within radius of truth'
                    if info['genome_id'] == 'c_briggsae' else
                    'historical negatives; original sampling seed/provenance incomplete; '
                    'comparison reuses matched anchors, does not resample')
        inventory.append(dict(bundle=str(bundle.parent), sampling_policy=sampling,
                              preparation=json.loads(preparation.read_text()) if preparation.exists() else None,
                              metadata_sha256=file_sha256(metadata),
                              model_sha256=file_sha256(bundle), weights_sha256=info.get('weights_sha256'),
                              history_sha256=file_sha256(history) if history.exists() else None,
                              history=history.read_text() if history.exists() else None, metadata=info))
    with closing(SeqIO.index(str(FASTA), 'fasta')) as genome:
        original = str(genome['X'].seq).upper()
    with SITES.open() as handle:
        truth = list(csv.DictReader(handle))
    genes = []
    with ANNOTATION.open() as handle:
        for line in handle:
            if line.startswith('#'):
                continue
            fields = line.rstrip().split('\t')
            if len(fields) == 9 and fields[0] == 'X' and fields[2] == 'gene':
                genes.append((int(fields[3]) + int(fields[4])) // 2)
    queries = []
    for group, start in (('dense', 250001), ('median', 14250001)):
        for length in (1000, 10000, 50000, 100000):
            name = f'{group}_{length}'
            seq = original[start - 1:start - 1 + length]
            assert len(seq) == length
            (root / f'{name}.fa').write_text(f'>query\n{seq}\n')
            sites = query_sites(seq, start, truth, 40, original)
            queries.append(dict(name=name, chrom='X', start=start, end=start + length - 1,
                                length=length, sha256=hashlib.sha256(seq.encode()).hexdigest(),
                                gc_fraction=sum(b in 'GC' for b in seq) / length,
                                ambiguous=sum(b not in 'ACGT' for b in seq), sites=len(sites),
                                sites_per_kb=1000 * len(sites) / length,
                                gene_midpoints=sum(start <= p < start + length for p in genes)))
            start += length + 1000
    manifest = dict(status='prepared', queries=queries, inventory=inventory,
                    inputs={str(p): file_sha256(p) for p in (FASTA, ANNOTATION, SITES)},
                    code={str(p): file_sha256(p) for p in
                          (Path(__file__), Path('scripts/scan_cnn.py'), Path('scripts/train_cnn.py'),
                           Path('scripts/evaluate_intervals.py'), Path('experiments/query_benchmark_v001/plan.md'))},
                    policies={m: file_sha256(PILOT / f'validation_{m}/thresholds.json') for m in MODELS},
                    platform=platform.platform(), torch=torch.__version__,
                    devices=['cpu'] + (['mps'] if torch.backends.mps.is_available() else []))
    write_json(root / 'manifest.json', manifest)


def worker(root, model_name, device_name):
    if (root / f'{model_name}_{device_name}_progress.json').exists():
        raise FileExistsError('Worker outputs already exist; use a new root.')
    torch.set_num_threads(1)
    device = select_device(device_name)
    manifest = json.loads((root / 'manifest.json').read_text())
    bundle = PILOT / 'models/c_briggsae/CGC2' / model_name
    started = time.perf_counter()
    model, info = load_bundle(bundle, device)
    synchronize(device)
    cold = time.perf_counter() - started
    policy = scan.load_threshold_policy(PILOT / f'validation_{model_name}/thresholds.json', bundle, info)
    with closing(SeqIO.index(str(FASTA), 'fasta')) as genome:
        original = str(genome['X'].seq).upper()
    with SITES.open() as handle:
        truth = list(csv.DictReader(handle))
    evaluation.check_holdout(info, [scan.Interval('X', q['start'], q['end'], s)
                                   for q in manifest['queries'] for s in ('+', '-')], 'validation')
    timings, metrics, pooled_calls, pooled_sites = [], [], {p: [] for p in scan.PROFILES}, {}
    for query in manifest['queries']:
        sequence = str(SeqIO.read(root / f"{query['name']}.fa", 'fasta').seq)
        assert hashlib.sha256(sequence.encode()).hexdigest() == query['sha256']
        sites = query_sites(sequence, query['start'], truth, info['input']['window'], original)
        request(model, info, sequence, policy, device)
        synchronize(device)
        durations = []
        for repeat in range(3):
            started = time.perf_counter()
            calls, coverage = request(model, info, sequence, policy, device)
            synchronize(device)
            durations.append(time.perf_counter() - started)
        median = statistics.median(durations)
        windows = sum(coverage.get(f'{s}:scored', 0) for s in ('+', '-'))
        timings.append(dict(query=query['name'], seconds=durations, median_seconds=median,
                            min_seconds=min(durations), max_seconds=max(durations), coverage=coverage,
                            genomic_bases_per_second=query['length'] / median, windows_per_second=windows / median,
                            peak_rss_mib=scan.peak_process_memory_mib()))
        for profile in scan.PROFILES:
            metrics.extend(dict(row, query=query['name'], profile=profile) for row in
                           quality(calls[profile], sites, query['length']))
            pooled_calls[profile].extend(dict(r, chrom=query['name']) for r in calls[profile])
        pooled_sites.update({(query['name'], *k[1:]): v for k, v in sites.items()})
        # CLI cost is separate; compare exact calls from its exhaustive score file.
        if query['name'] in ('dense_1000', 'median_100000'):
            out = root / f"cli_{model_name}_{device_name}_{query['name']}"
            command = [sys.executable, 'scripts/scan_cnn.py', '--bundle', str(bundle), '--fasta',
                       str(root / f"{query['name']}.fa"), '--thresholds',
                       str(PILOT / f'validation_{model_name}/thresholds.json'), '--profile', 'balanced',
                       '--device', device_name, '--batch-size', '128',
                       '--output-dir', str(out)]
            started = time.perf_counter()
            with (root / f'{out.name}.log').open('w') as log:
                subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=600)
            cli_wall = time.perf_counter() - started
            max_difference = 0.0
            for profile in scan.PROFILES:
                settings = policy['profiles'][profile]['exhaustive']
                expected = list(scan.selected_predictions(out / 'scores.csv', settings))
                assert len(expected) == len(calls[profile])
                for a, b in zip(expected, calls[profile]):
                    assert all(a[k] == b[k] for k in ('chrom', 'strand', 'position', 'label', 'canonical'))
                    max_difference = max(max_difference, abs(a['score'] - b['score']))
                    assert np.isclose(a['score'], b['score'], rtol=1e-4, atol=1e-5)
            timings[-1].update(cli_wall_seconds=cli_wall, cli_score_max_difference=max_difference,
                               cli_summary=json.loads((out / 'summary.json').read_text()),
                               cli_runtime=json.loads((out / 'runtime.json').read_text()), command=command)
        write_json(root / f'{model_name}_{device_name}_progress.json', timings)
    bases = sum(q['length'] for q in manifest['queries'])
    for profile in scan.PROFILES:
        metrics.extend(dict(row, query='pooled', profile=profile) for row in
                       quality(pooled_calls[profile], pooled_sites, bases))
    write_json(root / f'{model_name}_{device_name}.json', dict(
        cold_load_seconds=cold, peak_rss_mib=scan.peak_process_memory_mib(), timings=timings, metrics=metrics))


def run(root):
    path = root / 'manifest.json'
    manifest = json.loads(path.read_text())
    if manifest['status'] != 'prepared':
        raise ValueError('Use a freshly prepared root; runs never resume/overwrite.')
    for p, digest in {**manifest['inputs'], **manifest['code']}.items():
        assert file_sha256(Path(p)) == digest, p
    for entry in manifest['inventory']:
        bundle = Path(entry['bundle'])
        assert file_sha256(bundle / 'model.ts') == entry['model_sha256']
        assert file_sha256(bundle / 'metadata.json') == entry['metadata_sha256']
    for name, digest in manifest['policies'].items():
        assert file_sha256(PILOT / f'validation_{name}/thresholds.json') == digest
    manifest['status'] = 'running'
    write_json(path, manifest)
    started = time.monotonic()
    try:
        for model in MODELS:
            for device in manifest['devices']:
                command = [sys.executable, __file__, 'worker', '--root', str(root),
                           '--model', model, '--device', device]
                with (root / f'{model}_{device}.log').open('w') as log:
                    child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                    try:
                        while child.poll() is None:
                            if time.monotonic() - started > 2700:
                                raise TimeoutError('45 minute budget exhausted')
                            ps = subprocess.run(['ps', '-o', 'rss=', '-p', str(child.pid)],
                                                capture_output=True, text=True, check=False)
                            if ps.stdout.strip() and int(ps.stdout) > 8 * 1024**2:
                                raise MemoryError('8 GiB worker RSS limit exceeded')
                            if sum(p.stat().st_size for p in root.rglob('*') if p.is_file()) > 1024**3:
                                raise RuntimeError('1 GiB output budget exhausted')
                            time.sleep(1)
                        if child.returncode:
                            raise RuntimeError(f'{command}: exit {child.returncode}; see log')
                    finally:
                        if child.poll() is None:
                            # Include any CLI grandchild; terminate it before the worker.
                            subprocess.run(['pkill', '-TERM', '-P', str(child.pid)], check=False)
                            child.terminate()
                            child.wait(timeout=15)
        manifest['status'] = 'completed'
    except BaseException as error:
        manifest.update(status='failed', error=repr(error))
        raise
    finally:
        manifest['wall_seconds'] = time.monotonic() - started
        write_json(path, manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'run', 'worker'])
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--model', choices=MODELS)
    parser.add_argument('--device', choices=['cpu', 'mps'])
    args = parser.parse_args()
    if args.action == 'worker':
        worker(args.root, args.model, args.device)
    elif args.action == 'prepare':
        prepare(args.root)
    else:
        run(args.root)


if __name__ == '__main__':
    main()
