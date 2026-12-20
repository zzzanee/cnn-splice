#!/usr/bin/env python3
"""
File: scan_cnn.py
Description:
    Scores anchored DNA windows on either strand using a trusted CNN bundle.
    Exhaustive scanning is the reference; optional GT/AG screening trades scope
    for speed. This module is separate from the self-contained remote trainer.
Example:
    python scripts/scan_cnn.py --bundle artifacts/species/assembly/version \
        --fasta genome.fna --intervals intervals.csv --output-dir results/scan
Output:
    scores.csv, coverage.csv, summary.json and report.md; predictions.csv when
    validation-selected thresholds are supplied. Existing outputs are protected.
"""

import argparse
from collections import Counter
from contextlib import closing, contextmanager
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import sys
import time

try:
    import resource
except ImportError:  # Unavailable on Windows; memory telemetry is optional.
    resource = None

from Bio import SeqIO
import numpy as np
import torch

from train_cnn import file_sha256, load_bundle, score_sequences, select_device, write_json

SITE_LABELS = ('donor', 'acceptor')
STRATEGIES = ('exhaustive', 'motif')
PROFILES = ('sensitive', 'balanced', 'selective')
COMPLEMENT = str.maketrans('ACGTRYMKBDHVN', 'TGCAYRKMVHDBN')
SCORE_FIELDS = ['interval_id', 'chrom', 'strand', 'position', 'donor_candidate',
                'acceptor_candidate', 'donor_canonical', 'acceptor_canonical',
                'score_none', 'score_donor', 'score_acceptor']
COVERAGE_FIELDS = ['interval_id', 'chrom', 'strand', 'start', 'end', 'status']
PREDICTION_FIELDS = ['chrom', 'strand', 'position', 'label', 'score', 'threshold', 'canonical', 'profile']


@dataclass(frozen=True)
class Interval:
    """A 1-based inclusive anchor range on one original FASTA record and strand."""

    chrom: str
    start: int
    end: int
    strand: str


@contextmanager
def new_output_directory(path):
    """Reserves a new directory; removes only this invocation's output on failure."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    try:
        yield path
    except BaseException:
        shutil.rmtree(path)
        raise


def positive_integer(text):
    """Rejects fractional, missing and nonpositive coordinates rather than rounding."""
    text = str(text)
    if not text.isascii() or not text.isdigit() or int(text) < 1:
        raise ValueError(f'Expected a positive integer, got {text!r}.')
    return int(text)


def read_intervals(path, genome):
    """
    Reads nonoverlapping anchor intervals, or selects both strands of every record.

    PARAMETERS
    ----------
    path : pathlib.Path or None
        CSV with chrom,start,end,strand; coordinates are 1-based inclusive, NOT BED
    genome : Bio.SeqIO indexed FASTA
        full original records providing context outside the requested intervals

    RETURNS
    -------
    list[Interval]
        sorted ranges; opposite strands may cover the same genomic bases

    RAISES
    ------
    ValueError
        for empty input, unknown records, invalid bounds/strands or same-strand
        overlaps (which would double-count predictions and evaluation exposure)
    """
    intervals = []
    if path is None:
        for chrom in genome:
            size = len(genome[chrom])
            for strand in ('+', '-'):
                intervals.append(Interval(chrom, 1, size, strand))
    else:
        with Path(path).open(newline='') as handle:
            reader = csv.DictReader(handle)
            if not {'chrom', 'start', 'end', 'strand'} <= set(reader.fieldnames or []):
                raise ValueError('Intervals require chrom,start,end,strand columns (not BED).')
            for row in reader:
                intervals.append(Interval(row['chrom'], positive_integer(row['start']),
                                          positive_integer(row['end']), row['strand']))
    intervals.sort(key=lambda region: (region.chrom, region.strand, region.start))
    previous = None
    lengths = {}
    for region in intervals:
        if region.chrom not in genome:
            raise ValueError(f'Unknown FASTA record: {region.chrom}')
        if region.chrom not in lengths:
            lengths[region.chrom] = len(genome[region.chrom])
        if region.strand not in ('+', '-') or not 1 <= region.start <= region.end <= lengths[region.chrom]:
            raise ValueError(f'Invalid interval: {region}')
        if (previous is not None and (previous.chrom, previous.strand) == (region.chrom, region.strand)
                and region.start <= previous.end):
            raise ValueError(f'Overlapping same-strand intervals: {previous}, {region}')
        previous = region
    if not intervals:
        raise ValueError('No intervals to scan.')
    return intervals


def reverse_complement(sequence):
    """Preserves ambiguous bases and sequence length while reversing orientation."""
    return sequence.translate(COMPLEMENT)[::-1]


def window_bounds(position, strand, radius):
    """Maps a 1-based original anchor to an unclipped genomic half-open slice."""
    center = position - 1 if strand == '+' else position
    return center - radius, center + radius


def anchored_window(sequence, position, strand, radius):
    """Returns a full oriented window or None; never clips, pads or deletes bases."""
    start, end = window_bounds(position, strand, radius)
    if start < 0 or end > len(sequence):
        return None
    window = sequence[start:end]
    return reverse_complement(window) if strand == '-' else window


def canonical_motifs(sequence, position, strand):
    """Checks GT at donor and AG ending at acceptor anchors in transcript orientation."""
    anchor = position - 1
    if strand == '+':
        return sequence[anchor:anchor + 2] == 'GT', sequence[max(0, anchor - 1):anchor + 1] == 'AG'
    donor = reverse_complement(sequence[max(0, anchor - 1):anchor + 1])
    acceptor = reverse_complement(sequence[anchor:anchor + 2])
    return donor == 'GT', acceptor == 'AG'


def iter_windows(sequence, region, radius, strategy):
    """
    Visits every requested anchor, screening before constructing model windows.

    PARAMETERS
    ----------
    sequence : str
        uppercase full original FASTA record; ambiguous bases stay in place
    region : Interval
        original-coordinate anchor range; full-record context is used
    radius : int
        model input length is exactly 2 * radius
    strategy : str
        exhaustive, or motif (GT donors / AG acceptors only)

    YIELDS
    ------
    tuple
        position, status, donor_candidate, acceptor_candidate, window or None;
        status is sequence_end, ambiguous, screened_out or scored. A rolling
        invalid-base count avoids allocating a chromosome-sized encoding or
        checking every base of every overlapping window.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f'Unknown scan strategy: {strategy}')
    previous_start, invalid_count = None, 0
    for position in range(region.start, region.end + 1):
        start, end = window_bounds(position, region.strand, radius)
        if start < 0 or end > len(sequence):
            yield position, 'sequence_end', False, False, None
            continue
        if previous_start is None:
            invalid_count = sum(base not in 'ACGT' for base in sequence[start:end])
        else:
            invalid_count -= sequence[start - 1] not in 'ACGT'
            invalid_count += sequence[end - 1] not in 'ACGT'
        previous_start = start
        if invalid_count:
            yield position, 'ambiguous', False, False, None
            continue
        donor, acceptor = canonical_motifs(sequence, position, region.strand)
        if strategy == 'exhaustive':
            donor, acceptor = True, True
        if not (donor or acceptor):
            yield position, 'screened_out', False, False, None
            continue
        window = sequence[start:end]
        if region.strand == '-':
            window = reverse_complement(window)
        yield position, 'scored', donor, acceptor, window


def write_score_batch(model, batch, writer, length, batch_size, device):
    """Encodes only one bounded batch and writes scores in stable coordinate order."""
    windows = [item[1] for item in batch]
    scores = score_sequences(model, windows, length, batch_size, device)
    if not np.isfinite(scores).all():
        raise ValueError('Model returned nonfinite scores.')
    for (row, _), values in zip(batch, scores):
        for label, score in zip(('none', *SITE_LABELS), values):
            row[f'score_{label}'] = float(score)
        writer.writerow(row)


def peak_process_memory_mib():
    """Return process-lifetime peak RSS, or None when the OS cannot report it."""
    if resource is None:
        return None
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value / (1024 * 1024 if sys.platform == 'darwin' else 1024)


def genomic_bases(intervals):
    """Count the union of genomic bases, not twice the length when both strands are scanned."""
    total, chrom, end = 0, None, 0
    for region in sorted(intervals, key=lambda item: (item.chrom, item.start, item.end)):
        if region.chrom != chrom:
            chrom, end = region.chrom, 0
        total += max(0, region.end - max(end, region.start - 1))
        end = max(end, region.end)
    return total


def scan_intervals(model, info, genome, intervals, out_dir, strategy, batch_size, device):
    """
    Writes scores and run-length encoded coverage with bounded batch memory.

    PARAMETERS
    ----------
    model, info : TorchScript module and dict
        checked local bundle and metadata from train_cnn.load_bundle
    genome : Bio.SeqIO indexed FASTA
        record-indexed input; at most one full chromosome string is retained here
    intervals : list[Interval]
        validated, nonoverlapping per strand
    out_dir : pathlib.Path
        already reserved destination
    strategy : str
        exhaustive or canonical-motif screening; motif gates each output class
    batch_size : int
        positive maximum number of windows encoded together
    device : torch.device
        CPU, CUDA, or MPS; thread count is configured by the caller

    RETURNS
    -------
    dict
        counts, wall-clock scan time (including scan CSV I/O, excluding model
        load), process-lifetime peak RSS and CUDA allocation high-water mark
    """
    if batch_size < 1 or strategy not in STRATEGIES:
        raise ValueError('Choose a positive batch size and a supported strategy.')
    length = info['input']['sequence_length']
    counts, batch = Counter(), []
    started = time.perf_counter()
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    elif device.type == 'mps':
        torch.mps.synchronize()
    with (out_dir / 'scores.csv').open('w', newline='') as scores_handle, \
            (out_dir / 'coverage.csv').open('w', newline='') as coverage_handle:
        scores_writer = csv.DictWriter(scores_handle, SCORE_FIELDS)
        coverage_writer = csv.DictWriter(coverage_handle, COVERAGE_FIELDS)
        scores_writer.writeheader()
        coverage_writer.writeheader()
        chrom, sequence = None, None
        for interval_id, region in enumerate(intervals, 1):
            if chrom != region.chrom:
                chrom = region.chrom
                sequence = str(genome[chrom].seq).upper()
            run = None
            for position, status, donor, acceptor, window in iter_windows(
                    sequence, region, length // 2, strategy):
                counts[status] += 1
                if run is not None and status == run['status']:
                    run['end'] = position
                else:
                    if run is not None:
                        coverage_writer.writerow(run)
                    run = dict(interval_id=interval_id, chrom=chrom, strand=region.strand,
                               start=position, end=position, status=status)
                if window is not None:
                    row = dict(interval_id=interval_id, chrom=chrom, strand=region.strand,
                               position=position, donor_candidate=int(donor), acceptor_candidate=int(acceptor))
                    donor_motif, acceptor_motif = canonical_motifs(sequence, position, region.strand)
                    row.update(donor_canonical=int(donor_motif), acceptor_canonical=int(acceptor_motif))
                    batch.append((row, window))
                    if len(batch) == batch_size:
                        write_score_batch(model, batch, scores_writer, length, batch_size, device)
                        batch.clear()
            if run is not None:
                coverage_writer.writerow(run)
        if batch:
            write_score_batch(model, batch, scores_writer, length, batch_size, device)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elif device.type == 'mps':
        torch.mps.synchronize()
    total = sum(counts.values())
    scorable = counts['scored'] + counts['screened_out']
    summary = {
        'strategy': strategy, 'requested_genomic_bases': genomic_bases(intervals),
        'requested_strand_bases': total, 'scorable_strand_bases': scorable,
        'model_windows': counts['scored'], 'sequence_end': counts['sequence_end'],
        'ambiguous': counts['ambiguous'], 'screened_out': counts['screened_out'],
        'fraction_scorable_sent_to_cnn': counts['scored'] / scorable if scorable else None,
        'scan_seconds': time.perf_counter() - started,
        'peak_process_rss_mib': peak_process_memory_mib(),
        'peak_cuda_allocated_mib': torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == 'cuda' else None,
    }
    summary['windows_per_second'] = summary['model_windows'] / summary['scan_seconds']
    summary['scan_output_bytes'] = sum((out_dir / name).stat().st_size for name in ('scores.csv', 'coverage.csv'))
    write_json(out_dir / 'summary.json', summary)
    return summary


def model_identity(info):
    """Keeps species/assembly/version identity visible in every prediction report."""
    return {key: info.get(key) for key in ('genome_id', 'species_name', 'assembly_id', 'model_version')}


def source_identity(info, species=None, assembly=None, fasta_hash=None):
    """Verify an explicit pooled source against bundle provenance, never rename FASTA IDs."""
    if bool(species) != bool(assembly):
        raise ValueError('Supply both --source-species and --source-assembly.')
    if info.get('model_type') != 'pooled':
        if species and (species, assembly) != (info['genome_id'], info['assembly_id']):
            raise ValueError('Unknown species/assembly for this bundle.')
        return {'species_id': info['genome_id'], 'assembly_id': info['assembly_id'], 'namespace': ''}
    sources = [source for source in info.get('dataset', {}).get('sources', [])
               if (source.get('species_id'), source.get('assembly_id')) == (species, assembly)]
    if len(sources) != 1:
        raise ValueError('Pooled evaluation needs a known --source-species and --source-assembly.')
    expected = sources[0].get('preparation', {}).get('inputs', {}).get('fasta', {}).get('sha256')
    if not expected or fasta_hash != expected:
        raise ValueError('Source FASTA hash differs from pooled preparation provenance.')
    return {'species_id': species, 'assembly_id': assembly, 'namespace': f'{species}/{assembly}/'}


def load_threshold_policy(path, bundle, info):
    """
    Loads a trusted threshold sidecar bound to the exact model and metadata.

    PARAMETERS
    ----------
    path : pathlib.Path
        validation-selected thresholds.json, never a test-tuned policy
    bundle : pathlib.Path
        trusted local model directory; metadata must not have been edited
    info : dict
        metadata already checked by load_bundle

    RETURNS
    -------
    dict
        policy with all profiles, strategies and per-class score thresholds;
        null thresholds explicitly disable that class

    RAISES
    ------
    ValueError
        for incompatible hashes/contracts, missing validation provenance, or
        incomplete/nonfinite/out-of-range thresholds. Hashes are not signatures.
    """
    policy = json.loads(Path(path).read_text())
    if (policy.get('schema_version') != 1 or policy.get('type') != 'splice_site_thresholds'
            or policy.get('artifact_sha256') != info['artifact_sha256']
            or policy.get('metadata_sha256') != file_sha256(Path(bundle) / 'metadata.json')
            or policy.get('sequence_length') != info['input']['sequence_length']
            or policy.get('identity') != model_identity(info)
            or policy.get('selection', {}).get('split') != 'validation'):
        raise ValueError('Threshold policy does not match this bundle/validation contract.')
    selection_chromosomes = policy.get('selection', {}).get('chromosomes')
    validation_chromosomes = set(map(str, info.get('training', {}).get('validation_chromosomes', [])))
    if (not isinstance(selection_chromosomes, list) or not selection_chromosomes
            or not set(map(str, selection_chromosomes)) <= validation_chromosomes):
        raise ValueError('Threshold selection must record only the bundle validation chromosomes.')
    if info.get('model_type') == 'pooled':
        selection = policy['selection']
        source = selection.get('source', {})
        checked = source_identity(info, source.get('species_id'), source.get('assembly_id'), selection.get('fasta_sha256'))
        if (source != checked or not all(chrom.startswith(checked['namespace']) for chrom in selection_chromosomes)
                or info.get('pooled_training', {}).get('species_splits', {}).get('validation') != [source['species_id']]):
            raise ValueError('Pooled policy requires exactly one verified validation source.')
    try:
        for profile in PROFILES:
            for strategy in STRATEGIES:
                for label in SITE_LABELS:
                    value = policy['profiles'][profile][strategy][label]['threshold']
                    if value is not None and (type(value) not in (int, float) or not np.isfinite(value)
                                              or not 0 <= value <= 1):
                        raise ValueError('Thresholds must be finite scores in [0,1], or null (disabled).')
    except (KeyError, TypeError) as error:
        raise ValueError('Incomplete threshold policy.') from error
    return policy


def selected_predictions(scores_path, settings):
    """Streams independent donor/acceptor calls; null thresholds disable a class."""
    with Path(scores_path).open(newline='') as handle:
        for row in csv.DictReader(handle):
            for label in SITE_LABELS:
                threshold = settings[label]['threshold']
                score = float(row[f'score_{label}'])
                if threshold is not None and row[f'{label}_candidate'] == '1' and score >= threshold:
                    yield dict(chrom=row['chrom'], strand=row['strand'], position=int(row['position']),
                               label=label, score=score, threshold=threshold,
                               canonical=int(row[f'{label}_canonical']))


def write_scan_report(out_dir, summary, identity, profile):
    """Explains scan scope, missing coverage and measurement limits in plain text."""
    lines = ['# Splice-site scan', '', f'Model: `{identity}`', '',
             f"Strategy: **{summary['strategy']}**. Profile: **{profile or 'scores only'}**.", '',
             f"- Requested strand-bases: {summary['requested_strand_bases']:,}",
             f"- Windows sent to CNN: {summary['model_windows']:,}",
             f"- Unscored sequence ends: {summary['sequence_end']:,}",
             f"- Unscored ambiguous-base windows: {summary['ambiguous']:,}",
             f"- Screened-out anchors: {summary['screened_out']:,}",
             f"- Scan time including scan CSV I/O: {summary['scan_seconds']:.3f} seconds", '',
             'Coordinates are original-record 1-based anchors: first intronic base for donors,',
             'last intronic base for acceptors. Minus-strand windows are reverse-complemented.',
             'Scores are uncalibrated softmax scores, not probabilities.', '',
             'Motif screening allows only GT donors and AG acceptors in transcript orientation.',
             'It cannot recover excluded noncanonical sites. Exhaustive scanning has no motif gate.',
             'coverage.csv distinguishes unscorable from screened-out positions; neither means',
             'a confident negative. No prediction establishes biological function.', '',
             'Memory: summary.json reports process-lifetime peak RSS (including dependencies/model),',
             'not isolated per-strategy memory. CUDA allocation peak is reported separately.',
             'runtime.json records whole-workflow elapsed time, including bundle load and hashing',
             '(excluding Python imports/startup). For memory comparisons use fresh processes. FASTA indexing is',
             'record-based: one chromosome is loaded, not a bounded-size whole-genome stream.', '']
    (out_dir / 'report.md').write_text('\n'.join(lines))


def parse_args(argv=None):
    """Parses a scores-only scan or prediction using frozen validation thresholds."""
    parser = argparse.ArgumentParser(description='Batched two-strand splice-site scanning (trusted local models only)')
    parser.add_argument('--bundle', required=True, type=Path)
    parser.add_argument('--fasta', required=True, type=Path)
    parser.add_argument('--intervals', type=Path, help='1-based inclusive chrom,start,end,strand CSV; default both strands of all records.')
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--strategy', choices=STRATEGIES, default='exhaustive')
    parser.add_argument('--thresholds', type=Path, help='Validation-selected thresholds.json; omit to write scores only.')
    parser.add_argument('--profile', choices=PROFILES, default='balanced')
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='cpu')
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error('--batch-size must be positive.')
    return args


def main(argv=None):
    """Loads one trusted model, scans intervals and optionally writes site calls."""
    started = time.perf_counter()
    args = parse_args(argv)
    torch.set_num_threads(1)
    device = select_device(args.device)
    model, info = load_bundle(args.bundle, device)
    policy = load_threshold_policy(args.thresholds, args.bundle, info) if args.thresholds else None
    with closing(SeqIO.index(str(args.fasta), 'fasta')) as genome:
        intervals = read_intervals(args.intervals, genome)
        with new_output_directory(args.output_dir) as out_dir:
            summary = scan_intervals(model, info, genome, intervals, out_dir, args.strategy, args.batch_size, device)
            provenance = {'identity': model_identity(info), 'artifact_sha256': info['artifact_sha256'],
                          'fasta_sha256': file_sha256(args.fasta),
                          'intervals_sha256': file_sha256(args.intervals) if args.intervals else None,
                          'thresholds_sha256': file_sha256(args.thresholds) if args.thresholds else None,
                          'batch_size': args.batch_size, 'device': str(device), 'torch_cpu_threads': 1,
                          'intervals': [vars(region) for region in intervals]}
            write_json(out_dir / 'provenance.json', provenance)
            if policy:
                settings = policy['profiles'][args.profile][args.strategy]
                with (out_dir / 'predictions.csv').open('w', newline='') as handle:
                    writer = csv.DictWriter(handle, PREDICTION_FIELDS)
                    writer.writeheader()
                    for row in selected_predictions(out_dir / 'scores.csv', settings):
                        writer.writerow(dict(row, profile=args.profile))
            write_scan_report(out_dir, summary, model_identity(info), args.profile if policy else None)
            write_json(out_dir / 'runtime.json', {'end_to_end_seconds': time.perf_counter() - started,
                                                 'peak_process_rss_mib': peak_process_memory_mib()})
    print(f'Scan written to {args.output_dir}')


if __name__ == '__main__':
    main()
