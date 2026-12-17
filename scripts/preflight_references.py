#!/usr/bin/env python3
"""Inventory local FASTA/GFF3 pairs and independently audit explicit exon-parent conventions.

No downloads, chromosome renaming, cached annotation DBs, or model predictions.
Writes a compact inventory plus complete unfiltered site CSVs in a new directory.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import csv
import json
from pathlib import Path
import subprocess
import time
from urllib.parse import unquote

from Bio import SeqIO

from build_dataset import get_window
from scan_cnn import anchored_window, canonical_motifs, new_output_directory, peak_process_memory_mib
from train_cnn import file_sha256, write_json
from train_multi import read_table


def attributes(text):
    return {key: value for key, value in (item.split('=', 1) for item in text.split(';') if '=' in item)}


def inspect_pair(record, destination):
    """Validate every feature's bounds and every exon's direct parent before deriving sites."""
    started = time.perf_counter()
    fasta, annotation = Path(record['fasta_path']), Path(record['annotation_path'])
    selected = set(record.get('transcript_feature', 'mRNA').split(','))
    transcripts, exons = {}, defaultdict(list)
    duplicate_ids = set()
    types, seqids, parent_types = Counter(), Counter(), Counter()
    directives, regions = [], {}
    with closing(SeqIO.index(str(fasta), 'fasta')) as genome:
        lengths = {chrom: len(genome[chrom]) for chrom in genome}
        if not lengths or any(length < 1 for length in lengths.values()):
            raise ValueError('Empty FASTA or empty record')
        unknown_exclusions = set(record['exclude_chroms']) - set(lengths)
        if unknown_exclusions:
            raise ValueError(f'Excluded records missing from FASTA: {sorted(unknown_exclusions)}')
        with annotation.open() as handle:
            for number, line in enumerate(handle, 1):
                if line.startswith('#'):
                    if line.startswith('#!'):
                        directives.append(line.strip())
                    continue
                if not line.strip():
                    continue
                fields = line.rstrip('\n').split('\t')
                if len(fields) != 9:
                    raise ValueError(f'GFF3 line {number}: expected nine fields')
                chrom, _, kind, start, end, _, strand, _, text = fields
                start, end = int(start), int(end)
                if chrom not in lengths or not 1 <= start <= end <= lengths[chrom]:
                    raise ValueError(f'GFF3 line {number}: unknown record or invalid coordinates: {chrom}:{start}-{end}')
                types[kind] += 1
                seqids[chrom] += 1
                attrs = attributes(text)
                ident = unquote(attrs.get('ID', ''))
                if kind == 'region':
                    regions[chrom] = {'genome': attrs.get('genome'), 'name': attrs.get('Name')}
                if kind in selected:
                    if not ident:
                        raise ValueError(f'GFF3 line {number}: missing selected parent ID')
                    if ident in transcripts:
                        duplicate_ids.add(ident)
                    transcripts[ident] = (chrom, strand, start, end, kind)
                if kind == 'exon':
                    if not attrs.get('Parent'):
                        raise ValueError(f'GFF3 line {number}: exon without Parent')
                    for parent in attrs['Parent'].split(','):
                        exons[unquote(parent)].append((chrom, strand, start, end))
        if selected - set(types):
            raise ValueError(f'Configured transcript feature types absent: {sorted(selected - set(types))}')
        if duplicate_ids & set(exons):
            raise ValueError(f'Duplicate exon-parent IDs: {sorted(duplicate_ids & set(exons))[:5]}')
        missing = set(exons) - set(transcripts)
        if missing:
            raise ValueError(f'{len(missing)} exon parents unsupported by explicit transcript_feature; examples: {sorted(missing)[:5]}')
        for chrom, region in regions.items():
            if region['genome'] in ('mitochondrion', 'chloroplast') and chrom not in record['exclude_chroms']:
                raise ValueError(f'Organelle record needs explicit exclusion: {chrom}')
        sites, relationships = set(), Counter()
        for parent, children in exons.items():
            chrom, strand, lo, hi, kind = transcripts[parent]
            parent_types[kind] += len(children)
            relationships['exon_parents'] += 1
            relationships['multi_exon_parents'] += len(children) >= 2
            if strand not in ('+', '-'):
                raise ValueError(f'Unknown transcript strand: {parent}')
            for child_chrom, child_strand, start, end in children:
                if (child_chrom, child_strand) != (chrom, strand) or not lo <= start <= end <= hi:
                    raise ValueError(f'Exon/parent coordinate or strand mismatch: {parent}')
            if chrom in record['exclude_chroms']:
                continue
            ordered = sorted(children, key=lambda item: item[2])
            for left, right in zip(ordered, ordered[1:]):
                start, end = left[3] + 1, right[2] - 1
                if end <= start:
                    relationships['unsupported_gaps_lt_two_bases'] += 1
                    continue
                donor, acceptor = (start, end) if strand == '+' else (end, start)
                sites.add((chrom, strand, donor, 'donor'))
                sites.add((chrom, strand, acceptor, 'acceptor'))
        if not sites:
            raise ValueError('No usable nuclear splice sites')
        counts, examples = Counter(), {}
        current, sequence, chrom_record = None, None, None
        for chrom, strand, position, label in sorted(sites):
            if current != chrom:
                current = chrom
                chrom_record = genome[chrom]
                sequence = str(chrom_record.seq).upper()
            canonical = canonical_motifs(sequence, position, strand)[label == 'acceptor']
            counts[(chrom, label, strand, 'all')] += 1
            counts[(chrom, label, strand, 'canonical')] += canonical
            for radius in (40, 160):
                window = anchored_window(sequence, position, strand, radius)
                status = 'sequence_end' if window is None else ('ambiguous' if set(window) - set('ACGT') else 'scorable')
                counts[(chrom, label, strand, f'w{radius}_{status}')] += 1
                if window is not None and window != get_window(chrom_record, position, strand, radius):
                    raise ValueError(f'Builder/scanner orientation mismatch at {chrom}:{position}{strand}')
                if canonical and status == 'scorable':
                    motif = window[radius:radius + 2] if label == 'donor' else window[radius - 1:radius + 1]
                    if motif != ('GT' if label == 'donor' else 'AG'):
                        raise ValueError('Anchor motif is not centered correctly')
                    examples.setdefault(f'{strand}_{label}', dict(chrom=chrom, position=position, strand=strand,
                                                                 label=label, radius=radius, motif=motif, window=window))
        if len(examples) != 4:
            raise ValueError('Missing canonical donor/acceptor examples on both strands')
        with (destination / 'sites.csv').open('x', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(['chrom', 'strand', 'position', 'label'])
            writer.writerows(sorted(sites))
        source_path = fasta.with_name('reference_source.json')
        source = json.loads(source_path.read_text()) if source_path.exists() else None
        if source and source.get('retained_sequence_lengths') != lengths:
            raise ValueError('Source manifest retained sequence lengths differ from actual FASTA')
        if source and source.get('assembly', '').replace('.', '_') != record['assembly_id']:
            raise ValueError('Table assembly differs from source manifest assembly')
        return dict(status='passed', species_id=record['species_id'], species_name=record['species_name'],
                    assembly_id=record['assembly_id'], fasta_sha256=file_sha256(fasta),
                    annotation_sha256=file_sha256(annotation), source=source,
                    source_sha256=file_sha256(source_path) if source else None,
                    fasta_records=lengths, annotation_seqids=dict(seqids), annotation_directives=directives,
                    region_identity=regions, feature_counts=dict(types), exon_parent_feature_counts=dict(parent_types),
                    relationships=dict(relationships), excluded_records=record['exclude_chroms'],
                    duplicate_nonparent_ids=sorted(duplicate_ids - set(exons)),
                    site_counts=[dict(chrom=k[0], label=k[1], strand=k[2], category=k[3], count=v) for k, v in sorted(counts.items())],
                    known_anchor_examples=examples, unique_sites=len(sites),
                    sites_sha256=file_sha256(destination / 'sites.csv'), seconds=time.perf_counter() - started,
                    peak_process_rss_mib=peak_process_memory_mib())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--table', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    with new_output_directory(args.output_dir) as root:
        manifest = {'status': 'running', 'table_sha256': file_sha256(args.table),
                    'base_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                    'code_sha256': {str(p): file_sha256(p) for p in sorted(Path('scripts').glob('*.py'))}, 'species': []}
        for record in read_table(args.table):
            directory = root / record['species_id']
            directory.mkdir()
            try:
                result = inspect_pair(record, directory)
            except Exception as error:
                result = {'status': 'failed', 'species_id': record['species_id'],
                          'species_name': record['species_name'], 'assembly_id': record['assembly_id'],
                          'error': f'{type(error).__name__}: {error}',
                          'fasta_sha256': file_sha256(record['fasta_path']) if Path(record['fasta_path']).is_file() else None,
                          'annotation_sha256': file_sha256(record['annotation_path']) if Path(record['annotation_path']).is_file() else None}
                try:
                    with closing(SeqIO.index(record['fasta_path'], 'fasta')) as genome:
                        result['fasta_records'] = {chrom: len(genome[chrom]) for chrom in genome}
                except Exception as detail:
                    result['fasta_inventory_error'] = f'{type(detail).__name__}: {detail}'
                source = Path(record['fasta_path']).with_name('reference_source.json')
                try:
                    result['source'] = json.loads(source.read_text()) if source.exists() else None
                except Exception as detail:
                    result['source_inventory_error'] = f'{type(detail).__name__}: {detail}'
                counts, seqids = Counter(), Counter()
                if Path(record['annotation_path']).is_file():
                    with Path(record['annotation_path']).open() as handle:
                        for line in handle:
                            fields = line.split('\t')
                            if len(fields) == 9 and not line.startswith('#'):
                                counts[fields[2]] += 1
                                seqids[fields[0]] += 1
                result['feature_counts'], result['annotation_seqids'] = dict(counts), dict(seqids)
            manifest['species'].append(result)
            write_json(directory / 'inventory.json', result)
            write_json(root / 'manifest.json', manifest)
            print(record['species_id'], result['status'], result.get('error', result.get('unique_sites')), flush=True)
        manifest['status'] = 'passed' if all(item['status'] == 'passed' for item in manifest['species']) else 'failed'
        write_json(root / 'manifest.json', manifest)
    if manifest['status'] != 'passed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
