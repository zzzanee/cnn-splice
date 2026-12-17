#!/usr/bin/env python3
"""
File: evaluate_intervals.py
Description:
    Selects splice-site thresholds on validation chromosomes, then evaluates
    frozen thresholds on test chromosomes. Compares exhaustive and canonical-
    motif scanning against complete positive-site annotation CSVs, not sampled
    negative windows. No CNN training or test-driven threshold selection occurs.
Example:
    python scripts/evaluate_intervals.py select --bundle MODEL --fasta genome.fna \
        --intervals validation.csv --sites annotated_sites.csv --output-dir results/validation
    python scripts/evaluate_intervals.py test --bundle MODEL --fasta genome.fna \
        --intervals test.csv --sites annotated_sites.csv \
        --thresholds results/validation/thresholds.json --output-dir results/test
Output:
    Readable report.md, metrics.csv, screening.csv, predictions.csv, missed_sites.csv,
    per-strategy scan outputs and provenance.json. Selection also writes thresholds.json.
"""

import argparse
from bisect import bisect_right
from collections import Counter
from contextlib import closing
import csv
from datetime import datetime, timezone
from pathlib import Path
import time

from Bio import SeqIO
import numpy as np
import torch

from scan_cnn import (
    PROFILES, SITE_LABELS, STRATEGIES, anchored_window, canonical_motifs,
    load_threshold_policy, model_identity, new_output_directory, peak_process_memory_mib, positive_integer,
    read_intervals, scan_intervals, selected_predictions, source_identity,
)
from train_cnn import file_sha256, load_bundle, select_device, write_json

SITE_FIELDS = ['chrom', 'strand', 'position', 'label']


def check_holdout(info, intervals, split, source=None):
    """Requires the bundle's own disjoint chromosome assignments; no row splits."""
    training = info.get('training', {})
    groups = {}
    for name in ('train', 'validation', 'test'):
        values = training.get(f'{name}_chromosomes')
        if not isinstance(values, list) or not values:
            raise ValueError('Interval evaluation needs recorded train/validation/test chromosomes.')
        groups[name] = set(map(str, values))
    if any(groups[left] & groups[right] for left, right in
           (('train', 'validation'), ('train', 'test'), ('validation', 'test'))):
        raise ValueError('Bundle chromosome assignments overlap.')
    if info.get('model_type') == 'pooled' and not source:
        raise ValueError('Pooled holdout validation requires verified source identity.')
    prefix = source['namespace'] if source else ''
    requested = {prefix + region.chrom for region in intervals}
    if not requested <= groups[split]:
        raise ValueError(f'{split} requires only its recorded chromosomes; unexpected: {sorted(requested - groups[split])}')
    return sorted(requested)


def interval_lookup(intervals):
    """Indexes sorted, nonoverlapping same-strand intervals for annotation filtering."""
    lookup = {}
    for region in intervals:
        lookup.setdefault((region.chrom, region.strand), []).append(region)
    return {key: ([region.start for region in regions], regions) for key, regions in lookup.items()}


def site_in_intervals(chrom, strand, position, lookup):
    """Returns whether an original-coordinate anchor belongs to the requested ranges."""
    if (chrom, strand) not in lookup:
        return False
    starts, regions = lookup[(chrom, strand)]
    index = bisect_right(starts, position) - 1
    return index >= 0 and position <= regions[index].end


def read_reference_sites(path, intervals, genome, radius):
    """
    Loads unique positive annotation sites and diagnoses unscorable references.

    PARAMETERS
    ----------
    path : pathlib.Path
        chrom,strand,position,label CSV, positives only. Supply all annotated sites
        including noncanonical, ambiguous and sequence-end sites; a filtered
        training-window CSV is NOT a complete scanning benchmark.
    intervals : list[Interval]
        requested ranges; sites elsewhere are counted but not evaluated
    genome : Bio.SeqIO indexed FASTA
        matching original assembly/release records
    radius : int
        model context length divided by two

    RETURNS
    -------
    tuple[dict, dict]
        unique (chrom,strand,position,label) -> canonical/status diagnostics;
        input counts including duplicates and sites outside requested intervals

    RAISES
    ------
    ValueError
        for malformed rows, invalid/out-of-bounds coordinates, unknown records, or no
        reference sites in the requested ranges
    """
    lookup = interval_lookup(intervals)
    sites, counts, record_lengths = {}, Counter(), {}
    with Path(path).open(newline='') as handle:
        reader = csv.DictReader(handle)
        if not set(SITE_FIELDS) <= set(reader.fieldnames or []):
            raise ValueError('Reference sites require chrom,strand,position,label columns.')
        for row in reader:
            counts['input_rows'] += 1
            chrom, strand, label = row['chrom'], row['strand'], row['label']
            position = positive_integer(row['position'])
            if strand not in ('+', '-') or label not in SITE_LABELS or chrom not in genome:
                raise ValueError(f'Invalid positive reference site: {row}')
            if chrom not in record_lengths:
                record_lengths[chrom] = len(genome[chrom])
            if position > record_lengths[chrom]:
                raise ValueError(f'Reference position outside FASTA record: {row}')
            if not site_in_intervals(chrom, strand, position, lookup):
                counts['outside_intervals'] += 1
                continue
            key = (chrom, strand, position, label)
            if key in sites:
                counts['duplicate_sites'] += 1
            sites[key] = None
    chrom, sequence = None, None
    for key in sorted(sites):
        record, strand, position, label = key
        if chrom != record:
            chrom = record
            sequence = str(genome[chrom].seq).upper()
        window = anchored_window(sequence, position, strand, radius)
        status = 'scorable'
        if window is None:
            status = 'sequence_end'
        elif any(base not in 'ACGT' for base in window):
            status = 'ambiguous'
        donor, acceptor = canonical_motifs(sequence, position, strand)
        sites[key] = {'canonical': donor if label == 'donor' else acceptor, 'status': status}
    if not sites:
        raise ValueError('No annotated splice sites in the requested intervals.')
    counts['unique_sites_in_intervals'] = len(sites)
    return sites, dict(counts)


def ranked_thresholds(scores_path, sites, label):
    """Groups tied candidate scores; returns thresholds, TP and call counts descending."""
    values, positives = [], []
    with Path(scores_path).open(newline='') as handle:
        for row in csv.DictReader(handle):
            if row[f'{label}_candidate'] != '1':
                continue
            key = (row['chrom'], row['strand'], int(row['position']), label)
            values.append(float(row[f'score_{label}']))
            positives.append(key in sites)
    if not values:
        return np.array([]), np.array([], dtype=int), np.array([], dtype=int)
    values, positives = np.asarray(values), np.asarray(positives, dtype=int)
    order = np.argsort(-values, kind='stable')
    values, positives = values[order], positives[order]
    ends = np.r_[np.flatnonzero(values[:-1] != values[1:]), len(values) - 1]
    return values[ends], np.cumsum(positives)[ends], ends + 1


def choose_operating_points(thresholds, true_positives, calls, total, recall_target, precision_target):
    """
    Selects interpretable operating points using validation candidates only.

    PARAMETERS
    ----------
    thresholds, true_positives, calls : numpy.ndarray
        tied-score groups sorted by descending score; every group includes all
        scores >= its threshold, matching the prediction rule exactly
    total : int
        all scorable annotated sites of this class, INCLUDING screen misses
    recall_target, precision_target : float
        desired sensitive recall and selective precision in (0,1]

    RETURNS
    -------
    dict
        sensitive: highest threshold reaching recall target, or best reachable
        recall if impossible; balanced: maximum F1 using scorable recall;
        selective: highest recall meeting precision target, or disabled. Ties
        favor higher thresholds. Null thresholds explicitly disable prediction.
    """
    if total < 1:
        raise ValueError('Selection needs scorable annotated donors AND acceptors.')
    recall = true_positives / total
    precision = true_positives / calls if len(calls) else np.array([])
    has_hits = len(true_positives) > 0 and true_positives[-1] > 0
    indices = {profile: None for profile in PROFILES}
    if has_hits:
        reaching = np.flatnonzero(recall >= recall_target)
        indices['sensitive'] = int(reaching[0]) if len(reaching) else int(np.argmax(recall))
        f1 = np.divide(2 * precision * recall, precision + recall,
                       out=np.zeros_like(recall), where=(precision + recall) > 0)
        indices['balanced'] = int(np.argmax(f1))
        acceptable = np.flatnonzero(precision >= precision_target)
        if len(acceptable):
            indices['selective'] = int(acceptable[np.argmax(recall[acceptable])])
    result = {}
    for profile, index in indices.items():
        target, target_met = None, None
        if profile == 'sensitive':
            target = recall_target
            target_met = bool(index is not None and recall[index] >= recall_target)
        elif profile == 'selective':
            target = precision_target
            target_met = index is not None
        result[profile] = {
            'threshold': float(thresholds[index]) if index is not None else None,
            'validation_precision': float(precision[index]) if index is not None else None,
            'validation_scorable_recall': float(recall[index]) if index is not None else 0.0,
            'target': target, 'target_met': target_met,
        }
    return result


def select_strategy_thresholds(scores_path, sites, recall_target, precision_target):
    """Selects donor and acceptor thresholds independently for each profile."""
    profiles = {profile: {} for profile in PROFILES}
    for label in SITE_LABELS:
        total = sum(key[3] == label and value['status'] == 'scorable' for key, value in sites.items())
        values, true_positives, calls = ranked_thresholds(scores_path, sites, label)
        points = choose_operating_points(values, true_positives, calls, total, recall_target, precision_target)
        for profile in PROFILES:
            profiles[profile][label] = points[profile]
    return profiles


def safe_ratio(numerator, denominator):
    """Uses null for undefined rates, not a misleading zero."""
    return numerator / denominator if denominator else None


def screening_metrics(sites, strategy):
    """Separates unscorable sites from true sites discarded by the motif gate."""
    rows = []
    for label in SITE_LABELS:
        for stratum in ('all', 'canonical', 'noncanonical'):
            selected = {key: value for key, value in sites.items() if key[3] == label
                        and (stratum == 'all' or value['canonical'] == (stratum == 'canonical'))}
            scorable = sum(value['status'] == 'scorable' for value in selected.values())
            missed = sum(value['status'] == 'scorable' and not value['canonical']
                         for value in selected.values()) if strategy == 'motif' else 0
            rows.append(dict(strategy=strategy, label=label, stratum=stratum,
                             annotated=len(selected), scorable_annotated=scorable,
                             unscorable_annotated=len(selected) - scorable, screen_missed=missed,
                             screening_recall=safe_ratio(scorable - missed, scorable)))
    return rows


def assess_predictions(scores_path, sites, settings, strategy, profile, summary, prediction_writer, missed_writer):
    """
    Writes exact-position calls and missed sites without tuning any thresholds.

    PARAMETERS
    ----------
    scores_path : pathlib.Path
        scored windows from one strategy; unscored sites are represented in sites
    sites : dict
        complete reference-site keys and canonical/scorability diagnostics
    settings : dict
        frozen per-class thresholds for one strategy/profile
    strategy, profile : str
        operating-point identifiers retained in each output row
    summary : dict
        scan counts, denominators and measurements
    prediction_writer, missed_writer : csv.DictWriter
        open outputs receiving calls and per-site miss reasons

    RETURNS
    -------
    list[dict]
        per-class all/canonical/noncanonical metrics; undefined rates use None
    """
    calls, hits = Counter(), set()
    for row in selected_predictions(scores_path, settings):
        key = tuple(row[field] for field in SITE_FIELDS)
        matched = key in sites
        calls[(row['label'], 'all')] += 1
        stratum = 'canonical' if row['canonical'] else 'noncanonical'
        calls[(row['label'], stratum)] += 1
        if matched:
            hits.add(key)
        prediction_writer.writerow(dict(row, strategy=strategy, profile=profile, matched_reference=int(matched)))
    for key, diagnostic in sites.items():
        if key in hits:
            continue
        reason = diagnostic['status']
        if reason == 'scorable':
            if strategy == 'motif' and not diagnostic['canonical']:
                reason = 'screened_out'
            elif settings[key[3]]['threshold'] is None:
                reason = 'class_disabled'
            else:
                reason = 'below_threshold'
        missed_writer.writerow(dict(zip(SITE_FIELDS, key), canonical=int(diagnostic['canonical']),
                                    strategy=strategy, profile=profile, reason=reason))
    rows = []
    for screen in screening_metrics(sites, strategy):
        label, stratum = screen['label'], screen['stratum']
        matches = sum(key[3] == label and (stratum == 'all' or sites[key]['canonical'] == (stratum == 'canonical'))
                      for key in hits)
        predictions = calls[(label, stratum)]
        unmatched = predictions - matches
        false_negatives = screen['annotated'] - matches
        rows.append(dict(screen, profile=profile, threshold=settings[label]['threshold'],
                         true_positives=matches, false_positives=unmatched, false_negatives=false_negatives,
                         false_negatives_scorable=screen['scorable_annotated'] - matches,
                         f1_all_annotated=safe_ratio(2 * matches, predictions + screen['annotated']),
                         f1_scorable_annotated=safe_ratio(2 * matches, predictions + screen['scorable_annotated']),
                         threshold_missed=screen['scorable_annotated'] - screen['screen_missed'] - matches,
                         sequence_end_annotated=sum(key[3] == label and value['status'] == 'sequence_end'
                             and (stratum == 'all' or value['canonical'] == (stratum == 'canonical'))
                             for key, value in sites.items()),
                         ambiguous_annotated=sum(key[3] == label and value['status'] == 'ambiguous'
                             and (stratum == 'all' or value['canonical'] == (stratum == 'canonical'))
                             for key, value in sites.items()),
                         evaluated_genomic_bases=summary.get('requested_genomic_bases'),
                         strand_position_opportunities=summary['requested_strand_bases'],
                         scorable_strand_positions=summary['scorable_strand_bases'],
                         false_positives_per_genomic_mb=safe_ratio(1e6 * unmatched, summary.get('requested_genomic_bases')),
                         predictions_per_genomic_mb=safe_ratio(1e6 * predictions, summary.get('requested_genomic_bases')),
                         predictions=predictions, matched_reference=matches, unmatched_predictions=unmatched,
                         precision=safe_ratio(matches, predictions),
                         recall_all_annotated=safe_ratio(matches, screen['annotated']),
                         recall_scorable_annotated=safe_ratio(matches, screen['scorable_annotated']),
                         unmatched_per_requested_strand_kb=safe_ratio(1000 * unmatched, summary['requested_strand_bases']),
                         unmatched_per_scorable_strand_kb=safe_ratio(1000 * unmatched, summary['scorable_strand_bases']),
                         fraction_scorable_sent_to_cnn=summary['fraction_scorable_sent_to_cnn'],
                         scan_seconds=summary['scan_seconds'], peak_process_rss_mib=summary['peak_process_rss_mib']))
    return rows


def write_table(path, rows):
    """Writes a nonempty list of plain dictionaries with a stable header."""
    with Path(path).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def display_rate(value):
    """Formats undefined metrics explicitly for the Markdown report."""
    return 'undefined' if value is None else f'{value:.3f}'


def write_report(out_dir, rows, split, identity, policy):
    """Produces a compact human-readable comparison with the necessary caveats."""
    lines = ['# Held-out interval evaluation', '', f'Model: `{identity}`', '',
             f'Partition: **{split}**. Exact chromosome / strand / anchor / class matching.', '',
             '| Strategy | Profile | Class | Threshold | Precision* | Recall (all) | Recall (scorable) | Unmatched / scorable strand-kb* | CNN fraction | Scan seconds |',
             '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        if row['stratum'] != 'all':
            continue
        values = [row['strategy'], row['profile'], row['label'],
                  display_rate(row['threshold']), display_rate(row['precision']),
                  display_rate(row['recall_all_annotated']), display_rate(row['recall_scorable_annotated']),
                  display_rate(row['unmatched_per_scorable_strand_kb']),
                  display_rate(row['fraction_scorable_sent_to_cnn']), f"{row['scan_seconds']:.3f}"]
        lines.append('| ' + ' | '.join(values) + ' |')
    lines += ['', '*Precision and unmatched rates are relative to the supplied annotation. Unmatched',
              'predictions are not proven biological false positives; annotations can be incomplete.',
              'A strand-kb is 1,000 requested anchor positions on one strand. Scanning both strands',
              'of 1 kb contributes 2 strand-kb. Both requested and scorable denominators are in metrics.csv.',
              'Per-genomic-Mb rates instead use the union of requested genomic bases (both strands counted once).',
              'TP/FP/FN and F1 are annotation-relative; no true-negative claim is made.', '',
              '## How to read these results', '',
              '- Scores are uncalibrated softmax scores, not probabilities.',
              '- Sensitive maximizes the threshold subject to the requested scorable recall.',
              '  If unreachable, it uses best reachable recall and records target_met=false.',
              '- Balanced maximizes validation F1 on scorable annotation sites.',
              '- Selective maximizes recall subject to requested annotation-relative precision.',
              '  If no threshold qualifies, the class is disabled (null threshold).',
              '- Thresholds are independent by class and strategy. Test never reselects them.',
              '- screening.csv counts true-site losses before CNN thresholding. Noncanonical sites',
              '  remain in recall denominators; canonical-only screening cannot recover them.',
              '- metrics.csv separates all/canonical/noncanonical sites. missed_sites.csv names',
              '  each miss as sequence_end, ambiguous, screened_out, class_disabled or below_threshold.',
              '- No incomplete windows are padded and no ambiguous bases are removed.', '',
              '## Measurement limits', '',
              'Scan time includes sequence reading, candidate generation, encoding, inference and scan CSV I/O;',
              'it excludes bundle loading, hashing and metric/report generation. runtime.json records',
              'whole-workflow elapsed time including those stages (excluding Python imports/startup).',
              'Strategies run separately',
              'in fixed order, so these are diagnostic timings, not controlled deployment benchmarks.',
              'RSS is the process-lifetime high-water mark, including dependencies and previous strategies.',
              'Use separate scan processes on the intended host for isolated memory measurements.',
              'Evaluation retains reference sites and one class of candidate scores in memory during selection.',
              'Scanning retains one chromosome plus bounded encoded batches. This is not a web service.', '',
              'The software enforces recorded chromosome membership, not annotation completeness or',
              'biological provenance. Supply matching assemblies and complete positive annotation sites.',
              'Natural sequence repeats on held-out chromosomes remain in this interval benchmark;',
              'training CSV split deduplication is unchanged. Do not tune experiments using test results.', '']
    if split == 'validation':
        lines += ['## Unmet validation targets', '']
        for profile in ('sensitive', 'selective'):
            for strategy in STRATEGIES:
                for label in SITE_LABELS:
                    entry = policy['profiles'][profile][strategy][label]
                    if not entry['target_met']:
                        lines.append(f'- {strategy} / {profile} / {label}: target {entry["target"]} not met.')
        lines.append('')
    (out_dir / 'report.md').write_text('\n'.join(lines))


def parse_args(argv=None):
    """Makes validation selection and frozen test evaluation distinct CLI modes."""
    parser = argparse.ArgumentParser(description='Validation-selected splice thresholds and held-out interval evaluation')
    parser.add_argument('mode', choices=['select', 'test'])
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--source-species', help='Required for pooled bundles: original reference species ID.')
    parser.add_argument('--source-assembly', help='Required for pooled bundles: original reference assembly ID.')
    parser.add_argument('--fasta', type=Path, required=True)
    parser.add_argument('--intervals', type=Path, required=True)
    parser.add_argument('--sites', type=Path, required=True, help='Complete positive annotation-site CSV, not sampled windows.')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--thresholds', type=Path, help='Required in test mode; forbidden in select mode.')
    parser.add_argument('--sensitive-recall', type=float, default=None, help='Selection only; default 0.99 of scorable annotated sites.')
    parser.add_argument('--selective-precision', type=float, default=None, help='Selection only; default 0.90 relative to annotation.')
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='cpu')
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error('--batch-size must be positive.')
    if args.mode == 'select' and args.thresholds is not None:
        parser.error('select cannot consume thresholds; it creates them using validation only.')
    if args.mode == 'test' and (args.thresholds is None or args.sensitive_recall is not None or args.selective_precision is not None):
        parser.error('test requires frozen --thresholds and forbids selection targets.')
    for name, default in (('sensitive_recall', 0.99), ('selective_precision', 0.90)):
        value = getattr(args, name)
        if value is None:
            setattr(args, name, default)
        elif not np.isfinite(value) or not 0 < value <= 1:
            parser.error(f'--{name.replace("_", "-")} must be finite and in (0,1].')
    return args


def main(argv=None):
    """Scans both strategies and writes selection or frozen-test evidence."""
    started = time.perf_counter()
    args = parse_args(argv)
    split = 'validation' if args.mode == 'select' else 'test'
    torch.set_num_threads(1)
    device = select_device(args.device)
    model, info = load_bundle(args.bundle, device)
    policy = load_threshold_policy(args.thresholds, args.bundle, info) if args.mode == 'test' else None
    with closing(SeqIO.index(str(args.fasta), 'fasta')) as genome:
        intervals = read_intervals(args.intervals, genome)
        fasta_hash = file_sha256(args.fasta)
        source = source_identity(info, args.source_species, args.source_assembly, fasta_hash)
        if (args.mode == 'select' and info.get('model_type') == 'pooled'
                and info.get('pooled_training', {}).get('species_splits', {}).get('validation') != [source['species_id']]):
            raise ValueError('Threshold selection supports exactly one validation species; no implicit aggregation.')
        chromosomes = check_holdout(info, intervals, split, source)
        sites, site_counts = read_reference_sites(args.sites, intervals, genome, info['input']['window'])
        provenance = {
            'split': split, 'identity': model_identity(info), 'artifact_sha256': info['artifact_sha256'],
            'metadata_sha256': file_sha256(args.bundle / 'metadata.json'),
            'source': source, 'fasta_sha256': fasta_hash, 'sites_sha256': file_sha256(args.sites),
            'intervals_sha256': file_sha256(args.intervals),
            'thresholds_sha256': file_sha256(args.thresholds) if args.thresholds else None,
            'chromosomes': chromosomes, 'intervals': [vars(region) for region in intervals],
            'annotation_counts': site_counts, 'batch_size': args.batch_size,
            'device': str(device), 'torch_cpu_threads': 1,
        }
        if policy is None:
            policy = {'schema_version': 1, 'type': 'splice_site_thresholds',
                      'identity': model_identity(info), 'artifact_sha256': info['artifact_sha256'],
                      'metadata_sha256': provenance['metadata_sha256'],
                      'sequence_length': info['input']['sequence_length'],
                      'created_utc': datetime.now(timezone.utc).isoformat(), 'selection': provenance,
                      'profiles': {profile: {} for profile in PROFILES}}
        with new_output_directory(args.output_dir) as out_dir:
            prediction_fields = SITE_FIELDS + ['score', 'threshold', 'canonical', 'strategy', 'profile', 'matched_reference']
            missed_fields = SITE_FIELDS + ['canonical', 'strategy', 'profile', 'reason']
            metrics, screening = [], []
            with (out_dir / 'predictions.csv').open('w', newline='') as prediction_handle, \
                    (out_dir / 'missed_sites.csv').open('w', newline='') as missed_handle:
                prediction_writer = csv.DictWriter(prediction_handle, prediction_fields)
                missed_writer = csv.DictWriter(missed_handle, missed_fields)
                prediction_writer.writeheader()
                missed_writer.writeheader()
                for strategy in STRATEGIES:
                    scan_dir = out_dir / strategy
                    scan_dir.mkdir()
                    summary = scan_intervals(model, info, genome, intervals, scan_dir, strategy, args.batch_size, device)
                    if args.mode == 'select':
                        selected = select_strategy_thresholds(scan_dir / 'scores.csv', sites,
                                                              args.sensitive_recall, args.selective_precision)
                        for profile in PROFILES:
                            policy['profiles'][profile][strategy] = selected[profile]
                    screening.extend(screening_metrics(sites, strategy))
                    for profile in PROFILES:
                        metrics.extend(assess_predictions(scan_dir / 'scores.csv', sites,
                                                          policy['profiles'][profile][strategy], strategy, profile,
                                                          summary, prediction_writer, missed_writer))
            write_table(out_dir / 'metrics.csv', metrics)
            write_table(out_dir / 'screening.csv', screening)
            write_json(out_dir / 'provenance.json', provenance)
            if args.mode == 'select':
                write_json(out_dir / 'thresholds.json', policy)
            write_report(out_dir, metrics, split, model_identity(info), policy)
            write_json(out_dir / 'runtime.json', {'end_to_end_seconds': time.perf_counter() - started,
                                                 'peak_process_rss_mib': peak_process_memory_mib()})
    print(f'{split.capitalize()} interval results written to {args.output_dir}')


if __name__ == '__main__':
    main()
