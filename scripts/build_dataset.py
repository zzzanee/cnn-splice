"""
File: build_dataset.py
Description:
    This file collects a genome's fasta and GFF files and will create a csv
    containing splice donor/acceptor sites, randomly selected non-site 
    windows, and genomic hard negatives centered on GT or AG motifs 

Example:
    python scripts/build_dataset.py \
        --genome path/to/genome.fna \
        --annotation path/to/annotation.gff3 \
        --output data/<species>/splice_dataset.csv \
        --window 40 \
        --seed 42 \
        --hard-negative-fraction 0.5 \
        --exclude-chrom NC_001224.1

Output:
    splice_dataset.csv        

See `python scripts/build_dataset.py --help` for options
Date Created: 8/20/2026
Date Last Modified: 10/8/2026   
"""
import argparse
from bisect import bisect_left
from collections import defaultdict
import json
import random
from pathlib import Path

import gffutils
import pandas as pd
from Bio import SeqIO


def parse_args(argv=None):
    """
    Parses command-line arguments for splice-site dataset generation.

    PARAMETERS
    ----------
    None

    RETURNS
    -------
    argparse.Namespace
        input paths, output paths, window size, sampling settings, exclusions,
        and annotation database settings
    """
    parser = argparse.ArgumentParser(
        description=(
            "Build a labeled splice-site dataset from a reference genome "
            "and GFF3 annotation."
        )
    )
    parser.add_argument(
        "--genome",
        type=Path,
        required=True,
        help="Reference genome in FASTA format.",
    )
    parser.add_argument(
        "--annotation",
        type=Path,
        required=True,
        help="Genome annotation in GFF3 format.",
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=None,
        help="Location for the cached gffutils database "
             "(default: annotation.gffdb next to --output).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Location of the output CSV file.",
    )
    parser.add_argument("--species-id", help="Optional species identity retained on every row.")
    parser.add_argument("--assembly-id", help="Assembly identity; required with --species-id.")
    parser.add_argument(
        "--window",
        type=int,
        default=40,
        help="Number of bases to extract on each side of a site.",
    )
    parser.add_argument(
        "--transcript-feature",
        default="mRNA",
        help="Comma-separated explicit GFF feature types representing transcripts.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used when sampling negative examples.",
    )
    parser.add_argument(
        "--hard-negative-fraction",
        type=float,
        default=0.5,
        help=(
            "Fraction of negative examples centered on genomic GT or AG "
            "motifs. The targeted examples are divided equally between "
            "donor-like GT and acceptor-like AG motifs."
        ),
    )
    parser.add_argument('--negative-policy', choices=('legacy', 'near-boundary'), default='legacy',
                        help='legacy preserves old cohorts; near-boundary enables annotation-relative nearby negatives.')
    parser.add_argument('--near-boundary-fraction', type=float, default=0.25,
                        help='Near category quota; remaining quota goes to background, motifs unchanged.')
    parser.add_argument('--near-boundary-distance', type=int, default=160,
                        help='Sampling distance in bases, independent of input context radius.')
    parser.add_argument(
        "--exclude-chrom",
        action="append",
        default=[],
        help=(
            "Chromosome or sequence ID to exclude (e.g. the mitochondrial "
            "genome). This option may be "
            "supplied multiple times."
        ),
    )
    parser.add_argument(
        "--rebuild-db",
        action="store_true",
        help="Rebuild the annotation database even if it already exists.",
    )
    args = parser.parse_args(argv)
    if args.database is None:
        args.database = args.output.parent / "annotation.gffdb"
    return args


def validate_args(args):
    """
    Validates command-line paths and values before processing.

    PARAMETERS
    ----------
    args : argparse.Namespace
        parsed genome and annotation paths, window size, seed, and hard-negative
        fraction

    RAISES
    ------
    FileNotFoundError
        if the genome FASTA or annotation GFF3 file does not exist
    ValueError
        if the window is not positive, the seed is negative, or the
        hard-negative fraction is outside the inclusive zero-to-one range
    """
    if not args.genome.is_file():
        raise FileNotFoundError(
            f"Reference genome was not found: {args.genome}"
        )
    if not args.annotation.is_file():
        raise FileNotFoundError(
            f"Annotation file was not found: {args.annotation}"
        )
    if bool(args.species_id) != bool(args.assembly_id):
        raise ValueError("--species-id and --assembly-id must be supplied together")
    if args.output.exists():
        raise FileExistsError(f"Dataset already exists: {args.output}. Choose a new output path.")
    if args.output.with_suffix('.sampling.json').exists():
        raise FileExistsError(f'Sampling audit already exists: {args.output.with_suffix(".sampling.json")}')
    if args.near_boundary_distance < 1:
        raise ValueError('--near-boundary-distance must be positive')
    validate_sampling_quota(args.negative_policy, args.hard_negative_fraction,
                            args.near_boundary_fraction)
    if args.window <= 0:
        raise ValueError("--window must be greater than zero")
    if args.seed < 0:
        raise ValueError("--seed must be zero or greater")
    if not 0 <= args.hard_negative_fraction <= 1:
            raise ValueError(
                "--hard-negative-fraction must be between zero and one"
            )


def get_window(chrom_record, anchor_1based, strand, window):
    """
    Extracts a DNA sequence window around a 1-based genomic position and
    orients it in the direction of transcription.

    PARAMETERS
    ----------
    chrom_record : Bio.SeqRecord.SeqRecord
        chromosome sequence from which the window will be extracted
    anchor_1based : int
        1-base genomic position around which the window will be centered
    strand : str
        "+" or "-" denoting strand of splice site
    window : int
        # of bases collected either side of anchor

    RETURNS
    -------
    str
        uppercase DNA sequence containing up to twice the requested window
        size, reverse-complemented when the site is on the minus strand
    """
    if strand == "-":
        idx = anchor_1based
    else:
        idx = anchor_1based - 1

    start = max(0, idx - window)
    end = min(len(chrom_record.seq), idx + window)

    piece = chrom_record.seq[start:end]

    if strand == "-":
        piece = piece.reverse_complement()

    return str(piece).upper()


def get_introns(db, transcript_feature):
    """
    Infers intron coordinates from direct exon children of the same transcript

    PARAMETERS
    ----------
    db : gffutils.FeatureDB
        annotation database containing transcript and exon features
    transcript_feature : str
        GFF feature type used to identify transcript records

    YIELDS
    ------
    tuple
        chromosome identifier, strand, 1-based intron start, and 1-based
        intron end for each valid inferred intron
    """
    n_transcripts = 0
    n_multi_exon = 0
    n_malformed = 0

    for transcript in db.features_of_type(transcript_feature.split(',')):
        n_transcripts += 1
        exons = list(
            db.children(
                transcript,
                featuretype="exon",
                level=1,
                order_by="start",
            )
        )

        if len(exons) < 2:
            continue
        n_multi_exon += 1

        for index in range(len(exons) - 1):
            intron_start = exons[index].end + 1
            intron_end = exons[index + 1].start - 1

            if intron_end <= intron_start:
                n_malformed += 1
                continue

            yield (
                transcript.seqid,
                transcript.strand,
                intron_start,
                intron_end,
            )

    print(
        f"  found {n_transcripts} '{transcript_feature}' features; "
        f"{n_multi_exon} have two or more exons"
    )

    if n_malformed:
        print(
            f"  skipped {n_malformed} overlapping or malformed intron gaps"
        )


def check_motif(sequences, expected, near_offset, tolerance=3):
    """
    Calculates the percentage of sequences containing an expected motif near
    a specified position.

    PARAMETERS
    ----------
    sequences : list[str]
        DNA sequences to examine
    expected : str
        nucleotide motif to search for
    near_offset : int
        expected zero-based position of the motif within each sequence
    tolerance : int
        number of positions on either side of the expected offset to search,
        by default 3

    RETURNS
    -------
    float
        percentage of sequences containing the motif within the search region
    """

    if not sequences:
        print(f"  no sequences available to check for '{expected}'")
        return 0.0

    hits = 0

    for sequence in sequences:
        start = max(0, near_offset - tolerance)
        end = min(
            len(sequence),
            near_offset + tolerance + len(expected),
        )
        neighborhood = sequence[start:end]

        if expected in neighborhood:
            hits += 1

    percentage = 100 * hits / len(sequences)

    print(
        f"  {hits}/{len(sequences)} ({percentage:.1f}%) contain "
        f"'{expected}' near position {near_offset}"
    )

    return percentage


def load_genome(genome_path):
    """
    Loads all sequences from a reference genome FASTA file.

    PARAMETERS
    ----------
    genome_path : pathlib.Path
        path to the reference genome FASTA file

    RETURNS
    -------
    dict[str, Bio.SeqRecord.SeqRecord]
        dictionary mapping each FASTA sequence identifier to its sequence
        record

    RAISES
    ------
    ValueError
        if the FASTA file contains no sequence records
    """

    print("loading genome...")

    genome = SeqIO.to_dict(SeqIO.parse(genome_path, "fasta"))

    if not genome:
        raise ValueError(
            f"No FASTA records were found in {genome_path}"
        )

    preview = list(genome.keys())[:5]
    suffix = " ..." if len(genome) > 5 else ""

    print(
        f"  {len(genome)} sequences loaded: {preview}{suffix}"
    )

    return genome


def load_annotation(annotation_path, database_path, rebuild_db):
    """
    Loads a cached annotation database or creates one from a GFF3 annotation
    file.

    PARAMETERS
    ----------
    annotation_path : pathlib.Path
        path to the source GFF3 annotation file
    database_path : pathlib.Path
        path at which the gffutils database is stored
    rebuild_db : bool
        whether to recreate the database when a cached database already
        exists

    RETURNS
    -------
    gffutils.FeatureDB
        searchable database containing features from the GFF3 annotation
    """

    print("loading annotation...")

    if database_path.exists() and not rebuild_db:
        print(f"  using cached database: {database_path}")
        db = gffutils.FeatureDB(str(database_path))
    else:
        database_path.parent.mkdir(parents=True, exist_ok=True)

        if rebuild_db and database_path.exists():
            print(f"  rebuilding database: {database_path}")
        else:
            print(f"  creating database: {database_path}")

        db = gffutils.create_db(
            str(annotation_path),
            dbfn=str(database_path),
            force=True,
            keep_order=True,
            merge_strategy="create_unique",
        )

    print("  feature types in annotation:")

    for feature_type in db.featuretypes():
        count = db.count_features_of_type(feature_type)
        print(f"    {feature_type}: {count}")

    return db


def extract_positive_examples(
    genome,
    db,
    transcript_feature,
    excluded_chroms,
    window,
):
    """
    Extracts donor and acceptor sequence windows from annotated introns while
    removing duplicate splice sites and unusable windows.

    PARAMETERS
    ----------
    genome : dict[str, Bio.SeqRecord.SeqRecord]
        dictionary mapping chromosome identifiers to genome sequence records
    db : gffutils.FeatureDB
        annotation database containing transcript and exon features
    transcript_feature : str
        GFF feature type used to identify transcript records
    excluded_chroms : set[str]
        chromosome identifiers that should not contribute examples
    window : int
        number of bases to extract on each side of each splice site

    RETURNS
    -------
    tuple[list[dict], set[tuple]]
        dataset rows for unique donor and acceptor examples, followed by the
        complete (chromosome, strand, 1-based anchor) truth, including sites
        whose positive windows are filtered
    """

    rows = []
    used_positions = set()
    seen_sites = set()

    n_introns = 0
    n_excluded = 0
    n_missing_chrom = 0
    n_edge_clipped = 0
    n_ambiguous = 0
    n_duplicates = 0

    print("walking transcripts for introns...")

    for seqid, strand, intron_start, intron_end in get_introns(
        db,
        transcript_feature,
    ):
        n_introns += 1

        if seqid not in genome:
            n_missing_chrom += 1
            continue

        if seqid in excluded_chroms:
            n_excluded += 1
            continue

        chrom = genome[seqid]

        if strand == "+":
            donor_anchor = intron_start
            acceptor_anchor = intron_end
        elif strand == "-":
            donor_anchor = intron_end
            acceptor_anchor = intron_start
        else:
            print(
                f"  warning: skipping intron with unknown strand "
                f"'{strand}' on {seqid}"
            )
            continue

        sites = [
            ("donor", donor_anchor),
            ("acceptor", acceptor_anchor),
        ]

        for label, anchor in sites:
            site_key = (seqid, strand, anchor, label)

            if site_key in seen_sites:
                n_duplicates += 1
                continue

            seen_sites.add(site_key)
            # Protect complete supported truth, even when its context is unusable.
            used_positions.add((seqid, strand, anchor))

            sequence = get_window(
                chrom_record=chrom,
                anchor_1based=anchor,
                strand=strand,
                window=window,
            )

            if len(sequence) != 2 * window:
                n_edge_clipped += 1
                continue
            if not set(sequence) <= set("ACGT"):
                n_ambiguous += 1
                continue

            rows.append(
                {
                    "sequence": sequence,
                    "label": label,
                    "chrom": seqid,
                    "strand": strand,
                    "position": anchor,
                    "intron_start": intron_start,
                    "intron_end": intron_end,
                    "negative_type": None,
                }
            )

    print(f"  examined {n_introns} annotated introns")
    print(f"  extracted {len(rows)} unique positive windows")
    print(f"  skipped {n_excluded} introns from excluded chromosomes")
    print(f"  skipped {n_missing_chrom} introns with missing chromosomes")
    print(f"  skipped {n_edge_clipped} windows near chromosome edges")
    print(f"  skipped {n_ambiguous} positive windows with ambiguous bases")
    print(f"  skipped {n_duplicates} duplicate splice sites")

    return rows, used_positions


def validate_sampling_quota(policy, hard_fraction, near_fraction):
    """Reject nonfinite/overcommitted quotas before sampling or creating outputs."""
    if not 0 <= near_fraction <= 1:
        raise ValueError('Near-boundary fraction must be finite and in [0, 1]')
    if policy == 'legacy' and near_fraction != 0.25:
        raise ValueError('Near-boundary fraction requires near-boundary policy')
    if policy == 'near-boundary' and hard_fraction + near_fraction > 1:
        raise ValueError('Near-boundary and hard fractions must sum to <= 1')


def generate_negative_examples(
    genome,
    excluded_chroms,
    used_positions,
    count,
    window,
    rng,
    hard_negative_fraction=0.5,
    used_sequences=None,
    negative_policy='legacy',
    near_boundary_distance=160,
    near_boundary_fraction=0.25,
):
    """
    Generates background and motif-centered genomic negative examples.

    Hard negatives are extracted from real genomic positions that contain a
    centered donor-like GT or acceptor-like AG motif after strand orientation.
    All negatives avoid actual same-strand annotated anchors and positive
    sequences. Legacy additionally excludes the radius band on either strand.
    Near-boundary reserves the configured fraction (default 25%) for offsets
    1..near_boundary_distance from truth;
    the remaining background/motif draws may also land near boundaries.

    PARAMETERS
    ----------
    genome : dict[str, Bio.SeqRecord.SeqRecord]
        dictionary mapping chromosome identifiers to genome sequence records
    excluded_chroms : set[str]
        chromosome identifiers that should not contribute examples
    used_positions : set[tuple]
        complete (chromosome, strand, 1-based anchor) annotation truth
    count : int
        number of negative examples to generate
    window : int
        number of bases to extract on each side of each sampled position
    rng : random.Random
        initialized random-number generator used for reproducible sampling
    hard_negative_fraction : float, optional
        fraction of negatives targeted to centered GT or AG motifs, by default
        0.5
    used_sequences : set[str] or None, optional
        positive sequences that cannot be reused as negatives, by default None
    negative_policy : str
        legacy radius-band exclusion, or near-boundary annotation-relative sampling
    near_boundary_distance : int
        maximum offset for the near-boundary quota, independent of window
    near_boundary_fraction : float
        fraction reserved for near-boundary draws; background receives the remainder

    RETURNS
    -------
    list[dict]
        dataset rows containing randomly sampled negative examples

    RAISES
    ------
    ValueError
        if no chromosome is long enough to provide a complete sequence window
    RuntimeError
        if the requested number of negative examples cannot be generated
        within the maximum number of attempts
    """

    if negative_policy not in ('legacy', 'near-boundary'):
        raise ValueError('Unknown negative policy')
    if not 0 <= hard_negative_fraction <= 1 or near_boundary_distance < 1:
        raise ValueError('Invalid sampling fraction or distance')
    validate_sampling_quota(negative_policy, hard_negative_fraction, near_boundary_fraction)
    if any(len(site) != 3 for site in used_positions):
        raise ValueError('Truth must contain (chrom, strand, 1-based anchor) triples')
    legacy_positions = {(chrom, position) for chrom, strand, position in used_positions}
    truth = sorted(site for site in used_positions if site[0] not in excluded_chroms
                   and site[0] in genome)
    if negative_policy == 'near-boundary' and count and not truth:
        raise ValueError('near-boundary sampling requires complete annotation truth')
    print("generating negative examples...")

    chromosome_ids = [
        seqid
        for seqid, record in genome.items()
        if seqid not in excluded_chroms
        and len(record.seq) > 2 * window + 2
    ]

    if not chromosome_ids:
        raise ValueError(
            "No chromosomes are long enough for negative sampling"
        )

    # Sampling weights make positions on longer chromosomes more likely.
    chromosome_weights = [
        len(genome[seqid].seq) - 2 * window
        for seqid in chromosome_ids
    ]

    if used_sequences is None:
        used_sequences = set()

    hard_count = round(count * hard_negative_fraction)
    hard_donor_count = hard_count // 2
    hard_acceptor_count = hard_count - hard_donor_count
    near_count = min(count - hard_count, round(count * near_boundary_fraction)) if negative_policy == 'near-boundary' else 0
    background_count = count - hard_count - near_count

    sampling_targets = [
        ("background", background_count),
        ("hard_donor_gt", hard_donor_count),
        ("hard_acceptor_ag", hard_acceptor_count),
        ("near_boundary", near_count),
    ]

    rows = []
    selected_positions = set()
    selected_sequences = set(used_sequences)

    for negative_type, target_count in sampling_targets:
        category_rows = []
        attempts = 0
        max_attempts = max(1000, target_count * 500)

        while len(category_rows) < target_count and attempts < max_attempts:
            attempts += 1

            seqid = rng.choices(
                chromosome_ids,
                weights=chromosome_weights,
                k=1,
            )[0]

            chrom = genome[seqid]
            chrom_len = len(chrom.seq)
            position = rng.randint(
                window + 1,
                chrom_len - window - 1,
            )
            strand = rng.choice(("+", "-"))
            if negative_type == 'near_boundary':
                seqid, strand, anchor = rng.choice(truth)
                position = anchor + rng.choice((-1, 1)) * rng.randint(1, near_boundary_distance)
                chrom = genome[seqid]
            position_key = ((seqid, position) if negative_policy == 'legacy'
                            else (seqid, strand, position))

            if position_key in selected_positions:
                continue

            near_splice_site = (
                any((seqid, p) in legacy_positions
                    for p in range(position - window, position + window + 1))
                if negative_policy == 'legacy'
                else (seqid, strand, position) in used_positions
            )
            if position < 1 or position > len(chrom.seq):
                continue

            if near_splice_site:
                continue

            sequence = get_window(
                chrom_record=chrom,
                anchor_1based=position,
                strand=strand,
                window=window,
            )

            if len(sequence) != 2 * window:
                continue
            if not set(sequence) <= set("ACGT"):
                continue
            if sequence in selected_sequences:
                continue

            has_donor_gt = sequence[window:window + 2] == "GT"
            has_acceptor_ag = sequence[window - 1:window + 1] == "AG"

            if negative_type == "hard_donor_gt" and not has_donor_gt:
                continue
            if negative_type == "hard_acceptor_ag" and not has_acceptor_ag:
                continue

            selected_positions.add(position_key)
            selected_sequences.add(sequence)

            category_rows.append(
                {
                    "sequence": sequence,
                    "label": "none",
                    "chrom": seqid,
                    "strand": strand,
                    "position": position,
                    "intron_start": None,
                    "intron_end": None,
                    "negative_type": negative_type,
                }
            )

        print(
            f"  generated {len(category_rows)} {negative_type} examples "
            f"after {attempts} attempts"
        )

        if len(category_rows) < target_count:
            raise RuntimeError(
                f"Only generated {len(category_rows)} of the requested "
                f"{target_count} {negative_type} examples after {attempts} "
                "attempts. Try reducing --hard-negative-fraction or the "
                "window size."
            )

        rows.extend(category_rows)

    print(f"  generated {len(rows)} total negative examples")

    return rows


def sampling_audit(rows, truth, policy, distance):
    """Count categories by chromosome, strand and nearest same-strand truth distance."""
    anchors = defaultdict(list)
    for chrom, strand, position in sorted(truth):
        anchors[chrom, strand].append(position)
    counts = defaultdict(int)
    for row in rows:
        positions = anchors[row['chrom'], row['strand']]
        index = bisect_left(positions, row['position'])
        neighbors = positions[max(0, index - 1):index + 1]
        nearest = min((abs(p - row['position']) for p in neighbors), default=None)
        band = ('no_truth' if nearest is None else '0' if nearest == 0
                else f'1..{distance}' if nearest <= distance else f'>{distance}')
        if row['label'] == 'none' and nearest == 0:
            raise ValueError('Annotated true anchor sampled as negative')
        counts[row['negative_type'] or row['label'], row['chrom'], row['strand'], band] += 1
    return {'policy': policy, 'near_boundary_distance': distance,
            'truth_anchors': len(truth),
            'interpretation': 'Annotation-relative negatives; annotations are not assumed complete.',
            'counts': [dict(category=c, chrom=chrom, strand=s, distance_to_truth=b, count=n)
                       for (c, chrom, s, b), n in sorted(counts.items())]}


def save_dataset(rows, output_path):
    """
    Converts dataset rows into a data frame and saves them as a CSV file.

    PARAMETERS
    ----------
    rows : list[dict]
        donor, acceptor, and negative dataset records to save
    output_path : pathlib.Path
        path at which the completed CSV file will be written
    
    RAISES
    ------
    ValueError
        if supplied collection of dataset rows is empty
    """

    dataframe = pd.DataFrame(rows)

    if dataframe.empty:
        raise ValueError("Refusing to save an empty dataset")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataframe.to_csv(output_path, index=False, mode="x")

    print(f"saved {len(dataframe)} rows to {output_path}")
    print("label counts:")
    print(dataframe["label"].value_counts().to_string())


def main(args):
    """
    Runs the complete pipeline for loading genomic data, extracting splice
    sites, sampling negative examples, and saving the finished dataset.

    PARAMETERS
    ----------
    args : argparse.Namespace
        command-line arguments given or default arguments
    """

    validate_args(args)

    rng = random.Random(args.seed)
    excluded_chroms = set(args.exclude_chrom)

    genome = load_genome(args.genome)

    db = load_annotation(
        annotation_path=args.annotation,
        database_path=args.database,
        rebuild_db=args.rebuild_db,
    )

    try:
        positive_rows, used_positions = extract_positive_examples(
            genome=genome,
            db=db,
            transcript_feature=args.transcript_feature,
            excluded_chroms=excluded_chroms,
            window=args.window,
        )
    finally:
        db.conn.close()

    if not positive_rows:
        raise ValueError(
            "No positive splice-site examples were extracted. "
            "Check the transcript feature name, chromosome IDs, and annotation."
        )

    print("checking canonical splice motifs:")

    donor_sequences = [
        row["sequence"]
        for row in positive_rows
        if row["label"] == "donor"
    ]

    acceptor_sequences = [
        row["sequence"]
        for row in positive_rows
        if row["label"] == "acceptor"
    ]

    donor_percentage = check_motif(
        donor_sequences,
        expected="GT",
        near_offset=args.window,
    )

    acceptor_percentage = check_motif(
        acceptor_sequences,
        expected="AG",
        near_offset=args.window,
    )

    if donor_percentage < 90 or acceptor_percentage < 90:
        print(
            "  warning: canonical motif percentages are below 90%. "
            "Review coordinate and strand handling before training a model."
        )

    negative_rows = generate_negative_examples(
        genome=genome,
        excluded_chroms=excluded_chroms,
        used_positions=used_positions,
        count=len(positive_rows),
        window=args.window,
        rng=rng,
        hard_negative_fraction=args.hard_negative_fraction,
        used_sequences={row["sequence"] for row in positive_rows},
        negative_policy=args.negative_policy,
        near_boundary_distance=args.near_boundary_distance,
        near_boundary_fraction=args.near_boundary_fraction,
    )
    audit_path = args.output.with_suffix('.sampling.json')
    with audit_path.open('x') as handle:
        audit = sampling_audit(positive_rows + negative_rows, used_positions,
                               args.negative_policy, args.near_boundary_distance)
        audit['near_boundary_fraction'] = args.near_boundary_fraction if args.negative_policy == 'near-boundary' else 0
        audit['hard_negative_fraction'] = args.hard_negative_fraction
        json.dump(audit, handle, indent=2)
        handle.write('\n')

    all_rows = positive_rows + negative_rows
    if args.species_id:
        for row in all_rows:
            row["species_id"] = args.species_id
            row["assembly_id"] = args.assembly_id

    # Shuffle deterministically so the CSV is not grouped entirely by label.
    rng.shuffle(all_rows)

    save_dataset(
        rows=all_rows,
        output_path=args.output,
    )


if __name__ == "__main__":
    main(parse_args())