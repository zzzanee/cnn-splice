#!/usr/bin/env python3
"""
File: prepare_scan_reference.py
Description:
    Exports complete positive splice-site anchors from approved GFF3 exon gaps
    and full-chromosome validation/test intervals from a pre-training audit.
    Unlike the training builder, does not discard sequence ends, ambiguous-base
    windows or noncanonical sites. Always uses a fresh temporary annotation DB.
Example:
    python scripts/prepare_scan_reference.py --fasta genome.fna \
        --annotation annotation.gff3 --audit results/preflight/audit.json \
        --output-dir results/scan_reference
Output:
    sites.csv, validation_intervals.csv, test_intervals.csv, provenance.json,
    report.md. Existing directories are never overwritten; no DB cache is kept.
"""

import argparse
from collections import Counter
from contextlib import closing
import csv
import json
from pathlib import Path
import tempfile

from Bio import SeqIO

from build_dataset import get_introns, load_annotation
from scan_cnn import new_output_directory
from train_cnn import file_sha256, write_json


def audit_chromosomes(audit, genome, fasta_hash):
    """Checks the planned split and optional FASTA hash before exporting a reference."""
    groups = audit.get('chromosomes', {})
    if (not str(audit.get('status', '')).startswith('software checks passed')
            or any(not isinstance(groups.get(name), list) or not groups[name]
                   for name in ('train', 'validation', 'test'))):
        raise ValueError('Supply a successful pre-training audit with chromosome assignments.')
    sets = {name: set(map(str, groups[name])) for name in ('train', 'validation', 'test')}
    if any(sets[left] & sets[right] for left, right in
           (('train', 'validation'), ('train', 'test'), ('validation', 'test'))):
        raise ValueError('Audit chromosome assignments overlap.')
    unknown = set.union(*sets.values()) - set(genome)
    if unknown:
        raise ValueError(f'Audited chromosomes missing from FASTA: {sorted(unknown)}')
    if audit.get('fasta_sha256') is not None and audit['fasta_sha256'] != fasta_hash:
        raise ValueError('FASTA differs from the reference checked by the pre-training audit.')
    return sets


def export_reference_sites(db, genome, chromosomes, transcript_feature):
    """
    Preserves all inferred anchors on audited chromosomes without context filtering.

    PARAMETERS
    ----------
    db : gffutils.FeatureDB
        fresh matching GFF3 database with transcript/exon relationships
    genome : Bio.SeqIO indexed FASTA
        original records used to validate chromosome bounds
    chromosomes : set[str]
        audited train/validation/test chromosome IDs; other introns are counted
        but excluded
    transcript_feature : str
        feature type used for the builder's exon-gap inference

    RETURNS
    -------
    tuple[list[tuple], dict]
        sorted unique (chrom,strand,position,label) sites and extraction counts;
        no motif, ambiguous-base or sequence-end window filters are applied

    RAISES
    ------
    ValueError
        if a selected intron has invalid strand/bounds or no sites are found
    """
    sites, counts, lengths = set(), Counter(), {}
    for chrom, strand, intron_start, intron_end in get_introns(db, transcript_feature):
        if chrom not in chromosomes:
            counts['introns_outside_audited_chromosomes'] += 1
            continue
        if chrom not in lengths:
            lengths[chrom] = len(genome[chrom])
        if strand not in ('+', '-') or not 1 <= intron_start <= intron_end <= lengths[chrom]:
            raise ValueError(f'Invalid annotated intron: {chrom}, {strand}, {intron_start}, {intron_end}')
        donor, acceptor = (intron_start, intron_end) if strand == '+' else (intron_end, intron_start)
        for position, label in ((donor, 'donor'), (acceptor, 'acceptor')):
            site = (chrom, strand, position, label)
            counts['duplicate_transcript_sites'] += site in sites
            sites.add(site)
    if not sites:
        raise ValueError('No splice sites found; check transcript feature type and chromosome IDs.')
    counts['unique_sites'] = len(sites)
    return sorted(sites), dict(counts)


def main(argv=None):
    """Prepares explicit reference inputs without touching either protected builder."""
    parser = argparse.ArgumentParser(description='Prepare complete splice reference sites and audited interval CSVs')
    parser.add_argument('--fasta', required=True, type=Path)
    parser.add_argument('--annotation', required=True, type=Path)
    parser.add_argument('--audit', required=True, type=Path, help='audit.json from audit_training.py on the final training CSV.')
    parser.add_argument('--transcript-feature', default='mRNA')
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args(argv)
    audit = json.loads(args.audit.read_text())
    fasta_hash = file_sha256(args.fasta)
    with closing(SeqIO.index(str(args.fasta), 'fasta')) as genome:
        groups = audit_chromosomes(audit, genome, fasta_hash)
        with new_output_directory(args.output_dir) as out_dir:
            with tempfile.TemporaryDirectory(prefix='annotation_', dir=out_dir) as temporary:
                db = load_annotation(args.annotation, Path(temporary) / 'annotation.gffdb', rebuild_db=True)
                try:
                    sites, counts = export_reference_sites(db, genome, set.union(*groups.values()), args.transcript_feature)
                finally:
                    db.conn.close()
            with (out_dir / 'sites.csv').open('w', newline='') as handle:
                writer = csv.writer(handle)
                writer.writerow(['chrom', 'strand', 'position', 'label'])
                writer.writerows(sites)
            for split in ('validation', 'test'):
                with (out_dir / f'{split}_intervals.csv').open('w', newline='') as handle:
                    writer = csv.writer(handle)
                    writer.writerow(['chrom', 'start', 'end', 'strand'])
                    for chrom in sorted(groups[split]):
                        for strand in ('+', '-'):
                            writer.writerow([chrom, 1, len(genome[chrom]), strand])
            write_json(out_dir / 'provenance.json', {
                'fasta_sha256': fasta_hash, 'annotation_sha256': file_sha256(args.annotation),
                'audit_sha256': file_sha256(args.audit), 'features_sha256': audit['features_sha256'],
                'transcript_feature': args.transcript_feature, 'counts': counts,
                'chromosomes': {name: sorted(values) for name, values in groups.items()},
            })
            (out_dir / 'report.md').write_text('\n'.join([
                '# Scanning reference preparation', '', f"Unique annotated sites: {len(sites):,}.", '',
                'Sites are exon-gap intron boundaries in the selected transcript feature type.',
                'Transcript reuse is deduplicated by chromosome, strand, position and class.',
                'No sequence-context, ambiguity or canonical-motif filtering is performed.',
                'The builder\'s exon-gap semantics are reused, including its exclusion of introns',
                'shorter than two bases. Only chromosomes present in the audit are exported.', '',
                'Default intervals cover both strands of every validation/test chromosome.',
                'For a smaller experiment, create separate nonoverlapping interval CSVs and predeclare',
                'their selection. Full chromosome scans can be expensive and write large score files.',
                'Do not pick intervals based on model scores or test performance.', '',
                'The audit freezes a plan, not the trainer configuration. Verify that the trained',
                'bundle records the same assignments. The evaluator enforces bundle membership.',
                'Keep this directory and provenance alongside the audit and source manifests.',
                'Matching file hashes do not prove biological completeness or correctness.', '',
            ]))
    print(f'Scanning reference written to {args.output_dir}')


if __name__ == '__main__':
    main()
