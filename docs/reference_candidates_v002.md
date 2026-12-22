# G01–G03 and release reference candidates

Use the [canonical reference table](../species_references.csv) with the existing reference CLI, selecting the species needed with `--species`. It combines all panels and available source metadata: RefSeq assemblies, annotation sources and reported releases or dates, archive directories, checksums and preflight results. The versioned species tables have been consolidated into this single inventory; the source ledgers remain historical provenance snapshots.

## How to use the panel

- *Caenorhabditis remanei* is the suggested first G01 feasibility candidate. It gives the *C. elegans* source model a close comparison in another species and has six nuclear chromosomes for chromosome-level grouping. The assembly study used transcript evidence for annotation, so an evaluation would still need to establish that its junction evidence is independent of the chosen labels. [Assembly and annotation study](https://academic.oup.com/genetics/article/214/4/769/5930520)
- The broader panel covers nearby and distant comparisons. Medaka adds a second teleost alongside the historical zebrafish reference. Chicken and chickadee give two bird lineages, and dog gives a mammal outside the rodent lineage. Arthropods, marine invertebrates, plants, algae and fungi extend the set across much deeper splits.
- Select one target and a species-level claim for G01. Before opening G02–G03 outcomes, freeze the source-only calibration, matched control, exact target and assembly, and the evidence plan. Keep candidates outside the pilot available for later review. A full-release support decision requires independent evidence for the species or scope claimed. [Research roadmap](roadmap.md)

## Local files and provenance

References use `genome.fna`, `annotation.gff3` and `reference_source.json` under `data/`. The plant references use `data/plant/` and the fungal references use `data/fungi/`. Copy these directories between checkouts to reuse the exact inputs, and verify them against the local SHA-256 values in the source ledger.

To reconstruct a pair, use the ledger's `archive_url`. The final directory component is the filename prefix for `_assembly_report.txt`, `_genomic.fna.gz` and `_genomic.gff.gz`. Verify all three against the recorded MD5 values before decompressing. RefSeq can refresh an annotation on the same assembly. A changed checksum requires the original archived file or a newly versioned reference entry.

Keep assembly-report rows whose sequence role is `assembled-molecule`, assigned molecule type is `Chromosome` or `Linkage Group`, and assembly unit is `Primary Assembly`. Use their RefSeq accessions to retain complete FASTA records and their GFF3 features and `##sequence-region` directives. Preserve record order, headers, line endings, other GFF3 directives and comments. This keeps the files in their upstream coordinate system and confines the reference to assembled nuclear molecules. The ledger gives SHA-256 checksums for the resulting pair. [NCBI RefSeq overview](https://www.ncbi.nlm.nih.gov/refseq/about/)

Run the existing preflight from the repository root with the project's Python dependencies installed.

```bash
python scripts/preflight_references.py --table species_references.csv \
  --output-dir results/reference_candidates_v002_preflight
```

Preflight checks file pairing, coordinates, direct exon-parent types, strands and scanner anchor orientation. The checks establish input compatibility. This acquisition assigns no training or evaluation roles and reports no model performance. Review submitter terms before bundling reference data in a release. [NCBI data-use policy](https://www.ncbi.nlm.nih.gov/home/about/policies/)
