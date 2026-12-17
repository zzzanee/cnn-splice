#!/usr/bin/env python3
"""
File: audit_training.py
Description:
    Audits a training CSV before an expensive run, using the trainer's exact
    chromosome assignment and sequence-overlap removal. Summarizes motif-decoy
    negatives and optionally verifies every oriented window against its FASTA.
    Does not change data, train a model or choose settings from test performance.
Example:
    python scripts/audit_training.py --features data/species/features.csv \
        --fasta genome.fna --output-dir results/preflight_v001
Output:
    report.md, audit.json, split_summary.csv, negative_types.csv and
    reference_mismatches.csv in a new directory. Reference mismatch exits nonzero.
"""

import argparse
import json
from contextlib import closing
from pathlib import Path

from Bio import SeqIO
import pandas as pd

from scan_cnn import anchored_window, new_output_directory, positive_integer
from train_cnn import (
    LABEL_ORDER, build_chromosome_folds, file_sha256, load_training_table,
    split_by_chromosome, write_json,
)


def summarize_partition(name, frame, radius):
    """Summarizes the actual retained split by class, motif and GC composition."""
    rows = []
    for label in LABEL_ORDER:
        sequences = frame.loc[frame.label.eq(label), 'sequence']
        donor = sequences.str.slice(radius, radius + 2).eq('GT')
        acceptor = sequences.str.slice(radius - 1, radius + 1).eq('AG')
        gc = sequences.map(lambda sequence: (sequence.count('G') + sequence.count('C')) / len(sequence))
        rows.append(dict(split=name, label=label, rows=len(sequences), unique_sequences=sequences.nunique(),
                         donor_gt=int(donor.sum()), acceptor_ag=int(acceptor.sum()),
                         motif_candidate_fraction=float((donor | acceptor).mean()),
                         mean_gc=float(gc.mean())))
    return rows


def verify_reference(frame, fasta, radius):
    """
    Checks all original coordinates and transcript-oriented sequences against FASTA.

    PARAMETERS
    ----------
    frame : pandas.DataFrame
        validated training sequences with original 1-based position and strand
    fasta : pathlib.Path
        matching original assembly; ambiguous bases remain at their coordinates
    radius : int
        expected sequence length divided by two

    RETURNS
    -------
    list[dict]
        every mismatch's CSV row number, coordinates and reason; no corrections
        are made. Processing is chromosome-ordered to retain one record at a time.
    """
    mismatches = []
    with closing(SeqIO.index(str(fasta), 'fasta')) as genome:
        for chrom, group in frame.groupby('chrom', sort=True):
            sequence = str(genome[str(chrom)].seq).upper() if str(chrom) in genome else None
            for index, row in group.iterrows():
                reason = None
                if sequence is None:
                    reason = 'unknown FASTA record'
                elif row.position > len(sequence):
                    reason = 'position outside FASTA record'
                else:
                    expected = anchored_window(sequence, int(row.position), row.strand, radius)
                    if expected is None:
                        reason = 'incomplete context at sequence end'
                    elif expected != row.sequence:
                        reason = 'sequence differs from oriented FASTA window'
                if reason:
                    mismatches.append(dict(csv_row=index + 2, chrom=str(chrom), strand=row.strand,
                                           position=int(row.position), label=row.label, reason=reason))
    return mismatches


def write_report(out_dir, audit, rows):
    """Presents pre-training evidence and specific manual review gates."""
    lines = ['# Pre-training audit', '', f"Status: **{audit['status']}**", '',
             f"Dataset SHA-256: `{audit['features_sha256']}`", '',
             f"Window length: {audit['sequence_length']} bases. Radius: {audit['sequence_length'] // 2}.", '',
             '## Frozen chromosome assignment', '']
    for name, values in audit['chromosomes'].items():
        lines.append(f'- {name}: {", ".join(map(str, values))}')
    lines += ['', 'These use the trainer\'s split checks and the supplied split file, or automatic folds.',
              'Changing CSV content can change the assignments; verify the exported metadata after training.',
              'Exact sequence overlap is removed with test > validation > train priority.', '',
              '| Split | Class | Rows | Unique sequences | GT anchors | AG anchors | Mean GC |',
              '|---|---|---:|---:|---:|---:|---:|']
    for row in rows:
        lines.append(f"| {row['split']} | {row['label']} | {row['rows']} | {row['unique_sequences']} | "
                     f"{row['donor_gt']} | {row['acceptor_ag']} | {row['mean_gc']:.3f} |")
    lines += ['', '## Reference verification', '',
              f"FASTA verification performed: {audit['reference_checked']}.",
              f"Mismatching rows: {audit['reference_mismatches']}.",
              'A passing sequence comparison checks coordinates/orientation, not annotation correctness.', '',
              '## Review before starting training', '',
              '- Approve matching FASTA/GFF3 assembly and release; record URLs, hashes, exclusions and commands.',
              '- Investigate unexpectedly low canonical positive motif rates before training.',
              '- Review negative_types.csv and the none rows above: training should include realistic',
              '  anchored motif decoys, not only easy background. Missing negative_type is reported as',
              '  unspecified; this audit does not infer how negatives were collected.',
              '- The builder already supports --hard-negative-fraction. Do not change it based on test',
              '  predictions. If errors later justify mining negatives, mine training chromosomes only.',
              '- These counts describe data composition, not model accuracy or approved biological labels.',
              '- Keep the architecture and training defaults as the baseline until validation evidence',
              '  justifies changes. No negative resampling or hard-negative mining is performed here.',
              '- Reserve complete positive annotations (including sequence ends, ambiguous and noncanonical',
              '  sites) and full-context intervals on validation/test chromosomes for scanning evaluation.',
              '  Filtered training-window positives alone would hide unscorable reference sites.',
              '- Predeclare threshold objectives and annotation scope before looking at test performance.',
              '- Use a new model version for training. Keep the audit alongside your research outputs.', '']
    (out_dir / 'report.md').write_text('\n'.join(lines))


def main(argv=None):
    """Audits without modifying CSVs, builders or the standalone remote trainer."""
    parser = argparse.ArgumentParser(description='Readable pre-training data and negative-sampling audit')
    parser.add_argument('--features', required=True, type=Path)
    parser.add_argument('--fasta', type=Path, help='Optional but recommended: verify every window against this assembly.')
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--split-file', type=Path, help='Same frozen test/validation assignments passed to the trainer.')
    args = parser.parse_args(argv)
    frame, length = load_training_table(args.features)
    # The trainer preserves provenance; preflight additionally checks coordinate types.
    for value in frame.position:
        positive_integer(value)
    folds = build_chromosome_folds(frame)
    holdouts = json.loads(args.split_file.read_text()) if args.split_file else {'test': folds[0], 'validation': folds[1]}
    splits = split_by_chromosome(frame, holdouts['test'], holdouts['validation'])
    rows, negatives = [], []
    for name, partition in splits.items():
        rows.extend(summarize_partition(name, partition, length // 2))
        none = partition.loc[partition.label.eq('none')]
        types = none['negative_type'] if 'negative_type' in none else pd.Series('unspecified', index=none.index)
        for category, count in types.fillna('unspecified').replace('', 'unspecified').value_counts().items():
            negatives.append(dict(split=name, negative_type=category, rows=int(count), fraction=float(count / len(none))))
    mismatches = verify_reference(frame, args.fasta, length // 2) if args.fasta else []
    audit = {
        'status': 'FAIL: reference mismatches' if mismatches else 'software checks passed; manual biological review required',
        'features_sha256': file_sha256(args.features), 'sequence_length': length,
        'split_file_sha256': file_sha256(args.split_file) if args.split_file else None,
        'input_rows': len(frame), 'duplicate_sequence_label_rows': int(frame.duplicated(['sequence', 'label']).sum()),
        'chromosomes': {name: sorted(map(str, partition.chrom.unique())) for name, partition in splits.items()},
        'removed_overlap_rows': {name: int(frame.chrom.isin(partition.chrom.unique()).sum() - len(partition))
                                 for name, partition in splits.items()},
        'reference_checked': args.fasta is not None, 'reference_mismatches': len(mismatches),
        'fasta_sha256': file_sha256(args.fasta) if args.fasta else None,
    }
    with new_output_directory(args.output_dir) as out_dir:
        write_json(out_dir / 'audit.json', audit)
        pd.DataFrame(rows).to_csv(out_dir / 'split_summary.csv', index=False)
        pd.DataFrame(negatives).to_csv(out_dir / 'negative_types.csv', index=False)
        pd.DataFrame(mismatches, columns=['csv_row', 'chrom', 'strand', 'position', 'label', 'reason']).to_csv(
            out_dir / 'reference_mismatches.csv', index=False)
        write_report(out_dir, audit, rows)
    print(f"{audit['status']}: {args.output_dir}")
    if mismatches:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
