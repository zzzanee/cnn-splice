"""
    File: test_dataset.py
    Description:
        Checks the FASTA/GFF3-to-dataset-to-feature workflow with synthetic
        temporary fixtures. No external datasets are required. Tests are skipped
        when dataset dependencies are unavailable.

    Example:
        python -m pytest -q tests/test_dataset.py

    Output:
        Test results; generated genomes, annotations, databases, and CSVs are
        confined to a temporary directory that is removed after the test.
"""

import csv
import importlib.util
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock

HAVE_DATA = all(importlib.util.find_spec(name) for name in ("Bio", "gffutils", "pandas", "numpy"))
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@unittest.skipUnless(HAVE_DATA, "requires dataset dependencies")
class DatasetTests(unittest.TestCase):
    """Checks dataset and feature generation with synthetic inputs."""

    def test_ambiguous_positive_windows_are_skipped_and_saved_counts_balance(self):
        """Filters N-containing windows on both strands without moving anchors."""
        from scripts import build_dataset

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rng = random.Random(42)
            sequence = list("".join(rng.choices("ACGT", k=2000)))
            sequence[200] = "N"  # Plus donor at 201.
            sequence[700] = "N"  # Minus acceptor at 701.
            (root / "genome.fa").write_text(">chr1\n" + "".join(sequence) + "\n")
            lines = ["##gff-version 3"]
            for ident, strand, start in (("plus", "+", 101), ("minus", "-", 601)):
                lines.extend([
                    f"chr1\ttest\tmRNA\t{start}\t{start + 299}\t.\t{strand}\t.\tID={ident}",
                    f"chr1\ttest\texon\t{start}\t{start + 99}\t.\t{strand}\t.\tParent={ident}",
                    f"chr1\ttest\texon\t{start + 200}\t{start + 299}\t.\t{strand}\t.\tParent={ident}",
                ])
            (root / "annotation.gff3").write_text("\n".join(lines) + "\n")
            output = root / "dataset.csv"
            command = [sys.executable, str(SCRIPTS / "build_dataset.py"),
                       "--genome", str(root / "genome.fa"),
                       "--annotation", str(root / "annotation.gff3"),
                       "--output", str(output), "--window", "8", "--rebuild-db"]
            result = subprocess.run(command, capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("skipped 2 positive windows with ambiguous bases", result.stdout)
            with output.open() as handle:
                rows = list(csv.DictReader(handle))
            positives = [row for row in rows if row["label"] != "none"]
            self.assertEqual(
                {(row["label"], row["strand"], int(row["position"])) for row in positives},
                {("acceptor", "+", 300), ("donor", "-", 800)},
            )
            self.assertEqual(sum(row["label"] == "none" for row in rows), len(positives))
            genome = build_dataset.load_genome(root / "genome.fa")
            for row in rows:
                self.assertEqual(len(row["sequence"]), 16)
                self.assertLessEqual(set(row["sequence"]), set("ACGT"))
                self.assertEqual(row["sequence"], build_dataset.get_window(
                    genome[row["chrom"]], int(row["position"]), row["strand"], 8))
            original = output.read_bytes()
            repeated = subprocess.run(command, capture_output=True, text=True, timeout=60)
            self.assertNotEqual(repeated.returncode, 0)
            self.assertIn("Dataset already exists", repeated.stderr)
            self.assertEqual(output.read_bytes(), original)
            command[command.index(str(output))] = str(root / "repeated.csv")
            repeated = subprocess.run(command, capture_output=True, text=True, timeout=60)
            self.assertEqual(repeated.returncode, 0, repeated.stdout + repeated.stderr)
            self.assertEqual((root / "repeated.csv").read_bytes(), original)

    def test_nested_transcripts_do_not_create_cross_parent_introns(self):
        """Only direct exon children define a parent's introns, not descendant RNA exons."""
        from scripts import build_dataset
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            annotation = root / 'annotation.gff3'
            annotation.write_text('\n'.join([
                '##gff-version 3',
                'chr\ttest\tprimary_transcript\t1\t900\t.\t+\t.\tID=primary',
                'chr\ttest\texon\t100\t200\t.\t+\t.\tParent=primary',
                'chr\ttest\texon\t800\t900\t.\t+\t.\tParent=primary',
                'chr\ttest\tmRNA\t300\t600\t.\t+\t.\tID=child;Parent=primary',
                'chr\ttest\texon\t300\t400\t.\t+\t.\tParent=child',
                'chr\ttest\texon\t500\t600\t.\t+\t.\tParent=child',
            ]) + '\n')
            db = build_dataset.load_annotation(annotation, root / 'annotation.gffdb', True)
            try:
                self.assertEqual(set(build_dataset.get_introns(db, 'primary_transcript,mRNA')),
                                 {('chr', '+', 201, 799), ('chr', '+', 401, 499)})
            finally:
                db.conn.close()

    def test_complete_truth_protected_before_positive_filtering(self):
        """Edge/ambiguous positives still protect their exact anchors, on both strands."""
        from Bio.Seq import Seq
        from Bio.SeqRecord import SeqRecord
        from scripts import build_dataset as b
        db = Mock()
        transcript = Mock(seqid='chr', strand='+')
        minus = Mock(seqid='chr', strand='-')
        db.features_of_type.return_value = [transcript, minus]
        db.children.side_effect = [
            [Mock(end=2), Mock(start=10)], [Mock(end=80), Mock(start=100)]]
        genome = {'chr': SeqRecord(Seq('N' * 120), id='chr')}
        rows, truth = b.extract_positive_examples(genome, db, 'mRNA', set(), 8)
        self.assertEqual(rows, [])
        self.assertEqual(truth, {('chr', '+', 3), ('chr', '+', 9),
                                 ('chr', '-', 81), ('chr', '-', 99)})

    def test_near_policy_protects_exact_sites_and_allows_neighbors(self):
        from Bio.Seq import Seq
        from Bio.SeqRecord import SeqRecord
        from scripts import build_dataset as b
        genome = {'chr': SeqRecord(Seq(''.join(random.Random(5).choices('ACGT', k=2000))), id='chr')}
        truth = {('chr', '+', 500), ('chr', '-', 1000)}
        for strand, anchor in [('+', 500), ('-', 1000)]:
            rng = Mock()
            rng.choices.return_value = ['chr']
            rng.choice.return_value = strand
            rng.randint.side_effect = [anchor, anchor + 1]
            rows = b.generate_negative_examples(genome, set(), truth, 1, 8, rng,
                                               hard_negative_fraction=0, negative_policy='near-boundary')
            self.assertEqual(rows[0]['position'], anchor + 1)
            self.assertEqual(rows[0]['strand'], strand)
        # The same genomic coordinate on the opposite strand is not this true site.
        rng = Mock()
        rng.choices.return_value = ['chr']
        rng.choice.return_value = '-'
        rng.randint.return_value = 500
        opposite = b.generate_negative_examples(genome, set(), truth, 1, 8, rng,
                                                hard_negative_fraction=0, negative_policy='near-boundary')
        self.assertEqual((opposite[0]['strand'], opposite[0]['position']), ('-', 500))
        def sample():
            return b.generate_negative_examples(genome, set(), truth, 40, 8, random.Random(42),
                                               negative_policy='near-boundary', near_boundary_distance=12)
        rows = sample()
        self.assertEqual(rows, sample())
        self.assertEqual({r['strand'] for r in rows}, {'+', '-'})
        self.assertEqual(sum(r['negative_type'] == 'near_boundary' for r in rows), 10)
        for row in rows:
            self.assertNotIn((row['chrom'], row['strand'], row['position']), truth)
            if row['negative_type'] == 'near_boundary':
                self.assertTrue(any(c == row['chrom'] and s == row['strand'] and
                                    1 <= abs(p - row['position']) <= 12 for c, s, p in truth))
        audit = b.sampling_audit(rows, truth, 'near-boundary', 12)
        self.assertEqual(sum(r['count'] for r in audit['counts']), 40)
        self.assertFalse(any(r['distance_to_truth'] == '0' for r in audit['counts']))
        with self.assertRaises(ValueError):
            b.generate_negative_examples(genome, set(), truth, 1, 8, random.Random(1),
                                         hard_negative_fraction=1, negative_policy='near-boundary')

    def test_ambiguous_negative_candidates_are_replaced(self):
        """Retries N-containing background and motif candidates in the same quotas."""
        from Bio.Seq import Seq
        from Bio.SeqRecord import SeqRecord
        from scripts import build_dataset

        sequence = list("A" * 260)
        anchors = [21, 61, 101, 141, 181, 221]
        windows = ["NACCTTGA", "CACCTTGA", "NCGTGTAA", "ACGTGTAA",
                   "NTCAGTCC", "GTCAGTCC"]
        for anchor, window in zip(anchors, windows):
            sequence[anchor - 1 - 4:anchor - 1 + 4] = window
        genome = {"chr1": SeqRecord(Seq("".join(sequence)), id="chr1")}
        rng = Mock()
        rng.choices.return_value = ["chr1"]
        rng.choice.return_value = "+"
        rng.randint.side_effect = anchors
        rows = build_dataset.generate_negative_examples(
            genome, set(), set(), count=3, window=4, rng=rng,
            hard_negative_fraction=2 / 3)
        self.assertEqual(rng.randint.call_count, 6)
        self.assertEqual([row["position"] for row in rows], [61, 141, 221])
        self.assertEqual([row["sequence"] for row in rows], windows[1::2])
        self.assertEqual([row["negative_type"] for row in rows],
                         ["background", "hard_donor_gt", "hard_acceptor_ag"])
        self.assertEqual(rows[1]["sequence"][4:6], "GT")
        self.assertEqual(rows[2]["sequence"][3:5], "AG")
        for row in rows:
            self.assertLessEqual(set(row["sequence"]), set("ACGT"))

    def test_ambiguous_negatives_retain_attempt_limit_failure(self):
        """An entirely ambiguous genome cannot silently produce fewer negatives."""
        from Bio.Seq import Seq
        from Bio.SeqRecord import SeqRecord
        from scripts import build_dataset

        genome = {"chr1": SeqRecord(Seq("N" * 100), id="chr1")}
        with self.assertRaisesRegex(RuntimeError, "Only generated 0 of the requested 1.*1000 attempts"):
            build_dataset.generate_negative_examples(
                genome, set(), set(), count=1, window=4,
                rng=random.Random(42), hard_negative_fraction=0)

    def test_build_both_strands_and_prepare_features(self):
        """Checks strand/coordinate conventions, reproducibility, and provenance retention."""
        from Bio.Seq import Seq

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rng = random.Random(42)
            genomes = {f"{i:03}": "".join(rng.choices("ACGT", k=2000)) for i in range(3)}
            (root / "genome.fa").write_text("".join(f">{chrom}\n{seq}\n" for chrom, seq in genomes.items()))
            lines = ["##gff-version 3"]
            for chrom in genomes:
                for strand, start, end in (("+", 101, 400), ("-", 601, 900)):
                    ident = f"{chrom}_{'plus' if strand == '+' else 'minus'}"
                    lines.append(f"{chrom}\ttest\tmRNA\t{start}\t{end}\t.\t{strand}\t.\tID={ident}")
                    for n, (a, b) in enumerate(((start, start + 99), (end - 99, end))):
                        lines.append(f"{chrom}\ttest\texon\t{a}\t{b}\t.\t{strand}\t.\tID={ident}_e{n};Parent={ident}")
            (root / "annotation.gff3").write_text("\n".join(lines) + "\n")

            def run(script, *args):
                """Runs a dataset workflow script against temporary fixtures."""
                result = subprocess.run([sys.executable, str(SCRIPTS / script), *map(str, args)],
                                        cwd=root, capture_output=True, text=True, timeout=60)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

            dataset = root / "dataset.csv"
            run("build_dataset.py", "--genome", root / "genome.fa", "--annotation", root / "annotation.gff3",
                "--output", dataset, "--window", "8", "--seed", "42", "--rebuild-db")
            with dataset.open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual({row["label"] for row in rows}, {"donor", "acceptor", "none"})
            positives = [row for row in rows if row["label"] != "none"]
            self.assertEqual(len(positives), 12)
            self.assertEqual(sum(row["label"] == "none" for row in rows), 12)
            self.assertEqual({row["strand"] for row in positives}, {"+", "-"})
            for row in rows:
                self.assertEqual(len(row["sequence"]), 16)
                sequence = genomes[row["chrom"]]
                position = int(row["position"])
                if row["strand"] == "+":
                    expected = sequence[position - 1 - 8:position - 1 + 8]
                else:
                    expected = str(Seq(sequence[position - 8:position + 8]).reverse_complement())
                self.assertEqual(row["sequence"], expected)

            original = dataset.read_bytes()
            run("build_dataset.py", "--genome", root / "genome.fa", "--annotation", root / "annotation.gff3",
                "--output", root / "repeated.csv", "--window", "8", "--seed", "42", "--rebuild-db")
            self.assertEqual((root / "repeated.csv").read_bytes(), original)
            for name in ('near_a.csv', 'near_b.csv'):
                run('build_dataset.py', '--genome', root / 'genome.fa',
                    '--annotation', root / 'annotation.gff3', '--output', root / name,
                    '--window', '8', '--seed', '42', '--negative-policy', 'near-boundary',
                    '--near-boundary-distance', '12')
            self.assertEqual((root / 'near_a.csv').read_bytes(), (root / 'near_b.csv').read_bytes())
            self.assertEqual((root / 'near_a.sampling.json').read_bytes(),
                             (root / 'near_b.sampling.json').read_bytes())
            features = root / "features.csv"
            run("build_features.py", "--input", dataset, "--output", features)
            with features.open() as handle:
                prepared = list(csv.DictReader(handle))
            self.assertEqual(len(prepared), len(rows))
            for source, target in zip(rows, prepared):
                for column in ("sequence", "label", "chrom", "strand", "position"):
                    self.assertEqual(source[column], target[column])
                self.assertTrue(target["sequence_group"])
