# CNN Splice command-line guide

[Project overview](../README.md) · [Installation](#installation) · [Workflow](#workflow) · [Coordinates](#input-format-and-coordinates) · [Tests](#tests) · [Roadmap](roadmap.md)

CNN Splice trains neural networks to classify DNA windows as **none**, **donor**, or **acceptor**. Build labeled windows from a reference genome and annotation, then train one model per species or a pooled model from several species.

This is a research baseline, not a biologically validated splice-site predictor. Bring your own reference data and train a model; no datasets or pretrained weights are included.

## What's here

- Dataset construction from matching FASTA and GFF3 files, including background and motif-centered negative examples.
- Three shared-input architectures: the original CNN, a dilated/residual CNN, and a bidirectional GRU.
- A bounded, matched-cohort architecture/window comparison with validation-only screening and repeated-seed finalists.
- Reusable species datasets with explicit mitochondrial exclusions and input provenance.
- Per-species chromosome holdouts or pooled species holdouts, validation-based checkpoint selection, and held-out test metrics.
- Versioned model export and saved-model prediction on labeled or unlabeled CSV windows.
- Experimental both-strand FASTA scanning, validation-selected donor/acceptor thresholds, and continuous held-out interval evaluation.
- Synthetic tests for dataset construction, training, export, scanning, and leakage guards.
- Experiment-only longer-context, attention/pooling and hybrid-scanning studies, with recorded decisions and calibration diagnostics.

This is a set of command-line scripts, not a Python package or web service. Scanning is an **experimental research feature**, not a biologically validated predictor. See the [scanner workflow](scanner_pilot.md) and [pilot evidence/status](../experiments/scanner_pilot_v001/report.md). No pretrained weights are bundled.

## Installation

Use **Python 3.11 or newer** with **PyTorch >=2.2,<2.16**; 2.16 removed `torch.jit.script`, which the bundle format requires. Python 3.12 is a conservative choice for the current TorchScript-based export format.

Run commands from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell instead.

For NVIDIA GPUs, follow the [PyTorch installation instructions](https://pytorch.org/get-started/locally/) to install a compatible CUDA build before installing the requirements. The scripts offer CPU, CUDA, and Apple MPS device selection; CUDA has not been verified for this release. TorchScript is deprecated upstream, and Python 3.14+ may produce compatibility warnings.

### Moving to another machine

- Clone or extract a source ZIP into any directory; no original home directory or Conda installation is required. Revision metadata is `null` when Git or checkout metadata is unavailable. Create a new virtual environment on each machine rather than copying one.
- Reference genomes, prepared datasets and model bundles live in local storage. Use the [canonical reference table](../species_references.csv) for all 53 species, local FASTA/GFF3 paths, transcript features, exclusions and available source/checksum metadata. Blank provenance fields mean the information is not recorded, not verified. The versioned species tables have been retired; historical experiment records keep their original filenames, and new reproductions should use the canonical table with explicit species selection; `genomes_table.csv` is a legacy feature-table example, not a reference inventory. The [expanded reference catalog](reference_candidates_v003.md) and [G-stage reference catalog](reference_candidates_v002.md) explain candidate selection and reconstruction.
- CLI paths are relative to your working directory, except FASTA/GFF3 paths inside species tables, which are relative to the table. Keep table paths relative when sharing a project. Quote shell arguments containing spaces.
- New prepared datasets store source identities relative to their preparation directory. Move the references, table and prepared directory together, keeping their relative layout, to reuse them without rebuilding. Absolute paths on separate Windows drives cannot be made relative. Older preparation manifests retain their original absolute-path checks; rebuild those datasets at the new location rather than editing provenance.
- Training and architecture comparison default to `--device auto`: CUDA first, then Apple MPS, then CPU. Use an explicit `--device cuda`, `--device mps` or `--device cpu` to override; requesting an unavailable accelerator fails clearly. CPU timings will differ.
- Scanner/evaluator peak-memory fields are `null` where Unix RSS telemetry is unavailable (including Windows); this does not block prediction. Historical pilot supervisors and experiment replay drivers may still require POSIX utilities or Apple MPS. They are not part of the cross-platform application suite.

CI is configured to run the application tests on Linux, macOS and Windows with Python 3.12. Historical absolute paths under `experiments/` are frozen provenance, not installation requirements; see [research replay limitations](../experiments/README.md#what-a-clone-can-reproduce).

## Workflow

The examples require your own FASTA and GFF3 files. Replace the example paths, species and assembly IDs with yours.

### Prepare once, train per species or pooled

`scripts/train_multi.py` builds reusable datasets and supports both training modes. It uses the existing builder and trainer without downloading references.

Create `species.csv` in the repository root:

```csv
species_id,species_name,assembly_id,fasta_path,annotation_path,exclude_chroms
human,Homo sapiens,GRCh38,data/human/reference.fa,data/human/annotation.gff3,NC_012920.1
mouse,Mus musculus,GRCm39,data/mouse/reference.fa,data/mouse/annotation.gff,NC_005089.1
rat,Rattus norvegicus,mRatBN7_2,data/rat/reference.fa,data/rat/annotation.gff3,NC_001665.2
dog,Canis lupus familiaris,ROS_Cfam_1_0,data/dog/reference.fa,data/dog/annotation.gff3,NC_002008.4
```

The paths, assemblies and mitochondrial IDs above are examples, not verified references. Check that your FASTA and annotation match and that excluded IDs match your records exactly. Paths are relative to the table's directory. Quote fields containing commas using normal CSV quoting.

Use one assembly per species and a unique `species_id` for each row. Species and assembly IDs may contain letters, digits, underscores and hyphens, starting with a letter or digit.

Include the `exclude_chroms` column even if its cells are empty. Separate multiple record IDs with semicolons, for example `MT;mitochondrial_contig`. The script records these exclusions but does not identify mitochondria for you. Files ending in `.gff` must still contain supported GFF3 syntax; GFF2/GTF is not converted.

#### 1. Prepare datasets

```bash
python scripts/train_multi.py prepare \
  --table species.csv --prepared-dir data/prepared/mammals_v001 \
  --window 40 --seed 42 --hard-negative-fraction 0.5
```

This prepares all table rows without training. Add `--species human mouse` to prepare a subset. Each `<prepared-dir>/<species_id>/<assembly_id>/` contains `windows.csv`, `annotation.gffdb` and `manifest.json`.

Rows keep species/assembly IDs, chromosome names as text (including leading zeros), strand and original 1-based positions. Windows with ambiguous bases are skipped, not repaired. Skipped positives are counted; rejected negative candidates are replaced. The negative count still equals the retained positive count, or sampling fails at its attempt limit.

Preparation refuses to reuse an existing species/assembly directory, including a failed one. Use a new preparation root to rebuild or change settings. Failed runs keep their manifest. Training checks dataset hashes and table records, so keep those records and the relative reference layout unchanged when reusing datasets. It does not reread the raw references. All species in a pool need the same window size.

#### 2. Train per species

```bash
python scripts/train_multi.py per-species \
  --table species.csv --prepared-dir data/prepared/mammals_v001 \
  --species human mouse rat dog \
  --model-version cnn_v001 --output-dir artifacts --device cpu
```

Omit `--species` to train every species in the table. Jobs run one at a time, in table order, and stop on the first failure. Each uses the standalone trainer's chromosome holdouts: at least three chromosomes/contigs are needed, with all classes left in each split.

Bundles go to `artifacts/<species_id>/<assembly_id>/cnn_v001/`. Each bundle and run also gets a `preparation.json` with its source records. All selected output paths are checked before the first job starts.

#### 3. Train one pooled model

```bash
python scripts/train_multi.py pooled \
  --table species.csv --prepared-dir data/prepared/mammals_v001 \
  --pool-id mammals --model-version mammals_v001 \
  --train-species human mouse --validation-species rat --test-species dog \
  --output-dir artifacts --device cpu
```

This trains a single CNN on the selected training species. It does not combine independently trained weights. Supply at least one species in each group, with no species repeated or shared between groups. That requires at least three species overall; unlisted species are ignored. Individual species do not need three chromosomes in this mode.

Pooled chromosome names use `species_id/assembly_id/original_chrom` so different species can both have a chromosome named `1`. The prepared files and genomic coordinates are unchanged.

Conflicting labels for the same sequence cause an error. Sequences shared across splits are removed with **test > validation > train** priority, and removal counts are printed and saved per species. Duplicates within a split remain. Training stops if filtering empties a species or removes a class from a split.

To balance training species, the script samples the same number of rows from each, without replacement, using the smallest training dataset's count. It samples once with seed 42; larger species leave some rows unused. Validation and test data are not balanced. If sampling loses an entire training class, the run fails. Preparation uses `--seed`; training and shuffling default to seed 42 (override with `--training-seed`).

The default architecture remains the original CNN; `--architecture residual` or `--architecture bigru` selects another shared preset. All use the same cross-entropy loss. Validation macro F1 selects the checkpoint, then the selected model scores the test species **unless `--withhold-test` is supplied**. Use that flag for every candidate/seed during selection; it exports a normal inference bundle with `test_evaluated: false`, without test metrics. Choose groups and sampling settings before looking at test results; do not use test species to tune thresholds or pick another run. This command does not tune thresholds.

The bundle goes to `artifacts/pooled/mammals/mammals_v001/`, next to `mammals_v001_run/`. In this path, `pooled` and `mammals` identify the pool, not a reference assembly.

Metadata records source species/assemblies and hashes, preparation settings, seeds, species splits, overlap removals and balancing counts. Aggregate scores are in `test_metrics`; per-species scores are in `pooled_training.per_species_test_metrics`. Both are also saved in `test_metrics.json`. The bundle format, artifact checks and loader stay compatible with single-species models.

Pooled training holds the selected tables in memory. Plan for enough RAM; it does not write another combined dataset copy.

For example, evaluate the pooled model using the existing loader:

```bash
python scripts/train_cnn.py \
  --evaluate-bundle artifacts/pooled/mammals/mammals_v001 \
  --eval-features /path/to/independent_windows.csv \
  --eval-output-dir results/mammals_v001_independent --device cpu
```

Use a new model version for every run; existing datasets, runs and bundles are never overwritten. Both training commands accept `--withhold-test`, `--architecture`, `--training-seed`, `--epochs`, `--patience`, `--batch-size`, `--learning-rate`, `--cpu-threads` and `--log-every`. Per-species training accepts `--split-file` with exactly one selected species. See `--help` for defaults.

These models classify anchored windows. The separate experimental scanner applies them to continuous FASTA sequence; balanced-window metrics do not establish scanning accuracy. Their softmax scores are not calibrated biological probabilities. A species holdout is useful for experiments, but it does not establish cross-species biological validity; related sequences can still occur across splits.

### Build and train one species with one command

```bash
python scripts/build_model.py \
  --genome /path/to/genome.fna \
  --annotation /path/to/annotation.gff3 \
  --genome-id my_species --species-name "My species" \
  --assembly-id assembly_v1 --model-version cnn_v001 \
  --device auto
```

This imports the existing dataset builder and trainer directly; no separate feature-table step is needed. It builds the dataset, runs the trainer's validation and split checks, trains, and exports the model. Dataset and training options such as `--window`, `--hard-negative-fraction`, `--epochs`, and `--learning-rate` are available through `--help`. `--seed` controls dataset sampling; `--training-seed` controls training and defaults to 42.

Inputs must be FASTA and GFF3. A `.gff` file is accepted if its contents use GFF3 syntax. Older GFF/GTF formats are **not automatically converted**: convert them with a dedicated annotation tool first, preserving transcript/exon relationships.

The wrapper creates `artifacts/<genome-id>/<assembly-id>/<model-version>_pipeline/` containing the dataset, annotation database, and `manifest.json`. The manifest records source paths and SHA-256 hashes, settings, equivalent stage commands, output paths, and completion/failure status. Existing pipeline, run, or bundle directories are never overwritten. Failed runs retain their manifest and any partial outputs; use a new version to retry.

Add `--prepare-only` to build the dataset and inspect its class counts, motifs, and chromosome splits **without training**. This still reads and prepares the full dataset. After review, use `train_cnn.py` with the generated `splice_dataset.csv` as `--features` and the same identity settings to train it without rebuilding. The preparation manifest remains a record of that preparation-only invocation.

For finer control, the equivalent individual stages are described below.

### 1. Build labeled windows

Obtain a reference genome in FASTA format and a GFF3 annotation from the **same assembly and release**. Sequence IDs in the annotation must match the FASTA record IDs. The annotation must have transcript/exon relationships from which introns can be inferred.

```bash
python scripts/build_dataset.py \
  --genome /path/to/genome.fna \
  --annotation /path/to/annotation.gff3 \
  --output data/my_species/splice_dataset.csv \
  --window 40 --seed 42 --hard-negative-fraction 0.5 \
  --rebuild-db
```

- `--window 40` extracts **80-base** windows, not 81.
- Transcript features default to `mRNA`; use `--transcript-feature TYPE1,TYPE2` for explicit GFF3 exon-parent types. `train_multi.py prepare` also reads an optional `transcript_feature` table column. Run `preflight_references.py` first: it rejects unsupported exon parents rather than silently dropping their annotations.
- Repeat `--exclude-chrom ID` to exclude unsuitable sequences, such as a mitochondrial genome.
- The builder caches an annotation database next to the output. Use `--rebuild-db` when changing the annotation, or choose a separate cache with `--database`.
- The number of `none` examples equals the combined number of donor and acceptor examples. By default, half the negatives are GT/AG motif decoys and half are background samples. This is a sampled training distribution, not natural genomic prevalence.

Review the printed class counts and canonical-motif diagnostics before training. Keep source URLs, release identifiers, file hashes, exclusions, and the build command with your experiment; the builder does not enforce assembly provenance or independently validate biological labels.

### 2. Train and export

The dataset CSV can be passed directly to the trainer, despite the argument name `--features`:

```bash
python -u scripts/train_cnn.py \
  --features data/my_species/splice_dataset.csv \
  --genome-id my_species --species-name "My species" \
  --assembly-id assembly_v1 --model-version cnn_v001 \
  --device auto --epochs 20 --patience 4 \
  --batch-size 64 --learning-rate 0.001 --train
```

Training requires at least **three chromosomes or contigs**, and all three labels must remain in each split after overlap removal. The trainer automatically groups whole chromosomes into up to five size-balanced folds, using the first for test, the second for validation, and the rest for training. It removes exact-sequence overlap across splits with priority **test > validation > train**; duplicates within a split remain.

Validation macro F1 selects the best checkpoint and controls early stopping. The selected model is then evaluated on the test split. Preserve the CSV and recorded split assignments: changing the data can change the automatic holdouts. Keep test data out of subsequent tuning.

`--device auto` selects CUDA, then Apple MPS, then CPU. Use `--device cpu`, `--device cuda`, or `--device mps` to choose explicitly; an unavailable accelerator causes an error rather than a silent fallback. Exported bundles run on CPU regardless of the training device.

**Choose a new `--model-version` for every run.** Training refuses to reuse an existing run or bundle directory. Identity fields used in paths (`--genome-id`, `--assembly-id`, `--model-version`) accept letters, digits, underscores, and hyphens, beginning with a letter or digit.

Omitting `--train` inspects and prepares the dataset without training or exporting. It still loads, validates, splits, and prepares the full table; it is not a lightweight file check.

#### Optional feature table

```bash
python scripts/build_features.py \
  --input data/my_species/splice_dataset.csv \
  --output data/my_species/features.csv
```

This adds sequence-group identifiers and numeric sequence features. The CNN ignores the numeric feature columns and performs its own one-hot encoding, so this step is **not required** for CNN training. By default, genomic rows are retained; `--deduplicate-sequences` keeps one row per sequence-label pair.

### 3. Predict or evaluate saved models

Only load model bundles from trusted sources.

```bash
python scripts/train_cnn.py \
  --evaluate-bundle artifacts/my_species/assembly_v1/cnn_v001 \
  --eval-features /path/to/independent_windows.csv \
  --eval-output-dir results/cnn_v001_independent \
  --device cpu
```

The CSV needs a `sequence` column. Include `label` to calculate classification metrics; omit it for prediction only. Supply multiple paths after `--eval-features` to score several CSVs. Each input receives a results subdirectory, and the output root contains `summary.csv`.

Outputs include:

- `predictions.csv`: original row data, the scored sequence, predicted class, and `score_none`, `score_donor`, and `score_acceptor`.
- `skipped_rows.csv`: invalid rows and reasons, when present.
- `metrics.json`: processing counts and available metrics.
- `per_class.csv` and `confusion_matrix.png` for labeled inputs.

Scores are softmax outputs, **not calibrated biological probabilities**. Evaluation skips invalid rows by default; use `--invalid-sequences error` to reject them. Longer sequences are center-cropped when the length difference is even; `--no-crop` disables cropping. Short sequences and non-ACGT bases in the scored window are invalid. Check skipped-row counts before interpreting metrics.

Use independent held-out windows for performance estimates. Passing the training CSV to saved-model evaluation does not recreate the held-out test split—it scores the supplied rows, including training examples. This command classifies prepared windows. Use `scripts/scan_cnn.py` for experimental arbitrary-FASTA scanning, as described below.

## Architecture selection

All Python training entry points accept `--architecture cnn|residual|bigru` and
`--training-seed 42`. The default `cnn` is unchanged. `residual` uses six
32-channel dilated residual blocks and anchor/mean readout; `bigru` uses a
32-unit bidirectional GRU and anchor/final-state readout. Fixed versioned
construction presets are recorded in checkpoints, run configs, and bundles.
Encoding, label order, training, validation selection, and export stay shared.
The standalone trainer still needs only `scripts/train_cnn.py` and dependencies.
Old schema-1 TorchScript bundles remain loadable without architecture settings.

Select radius during dataset preparation (`--window W` means exactly `2W`
bases), not by padding a smaller table. For example:

```bash
python scripts/build_model.py --genome data/c_elegans/genome.fna \
  --annotation data/c_elegans/annotation.gff3 --genome-id c_elegans \
  --species-name "Caenorhabditis elegans" --assembly-id WBcel235 \
  --model-version residual_w80_v001 --window 80 --architecture residual --device mps
```

`train_multi.py per-species` and `pooled` accept the same architecture and seed
options. Prepare each desired radius into a separate immutable preparation root.
Pooled training retains its explicit species holdouts and balancing rules.

For validation-only experiments, use `train_cnn.py --train --validation-only`.
It saves `validation_model.ts`, checkpoints, and validation metrics in the run
folder, but does not score test examples or export a normal bundle. Optional
`--split-file splits.json` freezes chromosome assignments using a JSON object
with `test` and `validation` lists; the usual split checks still apply:

```json
{"test": ["NC_003283.11"], "validation": ["NC_003284.9"]}
```

These IDs are specific to the local c_elegans comparison, not defaults for other
genomes. Without this flag, existing automatic chromosome assignments are unchanged.
`--validation-only` belongs to the standalone trainer. Both trainers support
`--withhold-test` to export without test scoring. `train_multi.py per-species`
forwards a `--split-file` for one selected species; pooled training uses explicit
species groups instead of chromosome split files.

### Bounded local c_elegans comparison

```bash
# Always choose a new output directory; no downloads or other species.
mkdir -p results
nohup python -u scripts/compare_architectures.py \
  --output-dir results/architecture_comparison_v002 --device mps \
  > results/architecture_comparison_v002.launch.log 2>&1 < /dev/null &
```

This specific comparison requires the local `data/c_elegans/{features.csv,
genome.fna,annotation.gff3}` and prior
`artifacts/c_elegans/WBcel235/cnn_poc_v001/metadata.json`. It verifies all old
windows against FASTA and positive introns against GFF3, preserves the old
holdouts, and extracts real contexts at radii 20/40/80/160. The same eligible
anchors are retained at every radius after the union of conflicting-label and
cross-split exact-sequence removals. Original negative categories are not
resampled; the unknown historical sampling seed remains unknown.

Before preparation/training, `manifest.json` records inputs/code hashes, plan,
budget (four hours / eight GiB), and status. Twelve three-epoch screens use
fixed proportional 24k/12k training/validation subsets. The best screen and
radius-40 CNN baseline advance to full-cohort training with seeds 42/73/101,
up to 12 epochs and patience 3. Learning rate 0.001 and batch size 128 are fixed
for every candidate. Test data never enters checkpoint/configuration selection.
`frozen_selection.json` precedes test scoring and export of the selected seed
for each finalist. This is not an exhaustive tuning comparison.

Inspect `manifest.json`, `active_trial.json`, and persistent `*.log` files to
check progress; a launched job is not a completed experiment. The runner stops
on errors or budget exhaustion, retains partial artifacts, and never resumes
or overwrites a previous invocation. `experiments.csv`, `seed_summary.csv`, and
`report.md` separate screening, repeated-seed validation, and final tests.
Final bundles load through the normal `--evaluate-bundle` path. The old test
chromosome has already influenced development and is not an independent test.

## Input format and coordinates

Training CSVs require these columns:

| Column | Meaning |
| --- | --- |
| `sequence` | Uppercase A/C/G/T DNA, oriented in the direction of transcription. All training windows must share one even length of at least two bases. |
| `label` | Exactly `none`, `donor`, or `acceptor`. Training requires all three. |
| `chrom` | Reference chromosome or contig ID, used for holdouts. |
| `strand` | `+` or `-` on the reference genome. |
| `position` | Original 1-based genomic anchor coordinate. |

Additional columns, including the builder's intron coordinates and `negative_type`, may be retained. Identical sequences with conflicting labels are rejected, including across species in pooled training.

A donor anchor is the **first intronic base** in transcription order; an acceptor anchor is the **last intronic base**. Minus-strand windows are reverse-complemented. For a window of length `2W`, the anchor is at zero-based sequence index `W`; canonical donor `GT` is at `[W:W+2]`, and acceptor `AG` at `[W-1:W+1]`.

Custom evaluation windows must use the same orientation and centering. Evaluation normalizes sequence case and surrounding whitespace but does not infer strand orientation or move the anchor. Genomic metadata is optional for evaluation and is retained rather than independently verified.

## Training outputs

Training creates a bundle and a sibling run directory under `artifacts/` (change the root with `--output-dir`). The one-command wrapper also creates a pipeline directory:

```text
artifacts/<genome-id>/<assembly-id>/
  <model-version>_pipeline/  # Dataset, annotation DB, manifest (build_model.py only)
  <model-version>_run/      # Logs, configuration, checkpoints, history, diagnostic plots
  <model-version>/          # Exported model bundle
    model.ts
    weights.pt
    metadata.json
    training_history.csv
    test_per_class.csv
```

Keep the bundle files together. `metadata.json` records the input contract, label order, file and dataset hashes, chromosome assignments, architecture construction preset/settings, parameter count, training settings, and test metrics. Bundles use TorchScript (`model.ts`); `weights.pt` contains the corresponding model state.

Training checkpoints and logs are saved during the run, but the CLI does not provide a resume option. For remote training, `scripts/train_cnn.py` is self-contained: copy it, the input CSV, and install its dependencies on the training host.

## Results and limitations

### Development history: longer context, attention and hybrid scanning

The work after the mined-background baseline is now recorded in a
[step-by-step research summary](research_progress.md). The short version:
**the v006 mined-background, 32-channel, 320-base residual model remains the
supported research incumbent.** This is a research handoff, not a change to CLI
defaults, bundled weights or a biological validation claim.

We tried wider backbones and longer inputs, then local attention and pooling,
then a hybrid that uses 1,280 real bases where available and falls back to 320
near query ends or ambiguous context. Longer context gave useful gains, but
neither it nor the hybrid cleared every frozen safeguard. Attention and pooling
did not qualify for promotion; their later confirmation was stopped by the user
and has no aggregate conclusion.

The hybrid is the main research challenger. Across three training seeds, its
10 kb development-assessment mean donor/acceptor F1 improved by **4.26 percentage
points** against v006. It preserved short-model coverage, including identical
short-only behavior on 1 kb queries. A complete warm 10 kb request took about
**4.01 seconds**, versus **1.02 seconds** for v006 on the local Apple M3 MPS
setup. These are native, representative-seed timings, not browser or hosting
guarantees.

Why not replace the incumbent? In the matched-cohort seed-101 selection
comparison, acceptor recall fell by **3.87 points**, beyond the allowed two-point
loss. Better precision and ranking did not cancel that safeguard. The later
calibration review retained the original threshold procedure; its “accepted with
revisions” conclusion applies to the next research handoff, **not hybrid
promotion**. Original reports and unfavorable outcomes remain intact.

See the [hybrid report](../experiments/standard_hybrid_v009/report.md),
[calibration review](../experiments/standard_hybrid_v009/continuation/report.md)
and [subsequent foundation assessment](foundation_final_assessment.md).
All these panels are already-exposed development data. Repeated seeds are not
independent biological validation, and annotation-unmatched calls are not
verified biological errors. Historical runs need the retained local inputs and
weights. Use fresh output paths; never overwrite completed experiments.

### Completed architecture/window comparison

A local c_elegans WBcel235 comparison completed 12 screening runs, six full-cohort
repeats, and two frozen test evaluations on 2026-12-16 UTC. All radii used the
same 446,803 anchors and frozen chromosome assignments. Of the original 447,286
rows, three lacked valid largest-window context and 480 were removed by the
union of conflicting-label/cross-split overlap filters. No negatives were resampled.

Screening validation macro F1 (three epochs, seed 42, approximately 24k training
and 12k validation rows; **not full-cohort or test results**):

| Radius / total bases | Original CNN | Residual CNN | BiGRU |
|---|---:|---:|---:|
| 20 / 40 | 0.94497 | 0.94504 | 0.92939 |
| 40 / 80 | 0.95348 | 0.95429 | 0.93812 |
| 80 / 160 | 0.96218 | 0.96340 | 0.92905 |
| 160 / 320 | 0.95876 | 0.96424 | 0.92251 |

The screening winner and radius-40 CNN baseline advanced to full-cohort training
with seeds 42/73/101. The table reports the mean and sample standard deviation
across these three training seeds, not uncertainty across independent datasets. All used Adam, learning rate 0.001, batch size 128,
up to 12 epochs, and patience 3. Mean validation F1 chose the configuration;
the highest-validation seed of each finalist was frozen before test scoring.

| Configuration | Parameters | Validation macro F1, mean ± sample SD | Selected seed | Test macro F1 | Test accuracy |
|---|---:|---:|---:|---:|---:|
| **Residual CNN, radius 160** | 42,531 | **0.985247 ± 0.000636** | 42 | **0.977682** | **0.977452** |
| Original CNN, radius 40 | 167,155 | 0.965751 ± 0.000626 | 73 | 0.957850 | 0.957457 |

**Best tested configuration: residual CNN at radius 160 (320 bases).** This is
evidence for the combined architecture/window choice, not an isolated
architecture gain. BiGRUs received screening only; this does not rule out better
recurrent settings. The comparison did not establish that still larger windows
help or that the residual CNN beats radius 80 after equal full training.

The run took 40 minutes 36 seconds and produced about 571 MiB on an Apple M3,
16 GiB RAM, MPS, one CPU thread. Selected-run synthetic inference throughput was
about 25,700 windows/s for the winner versus 147,000 for the baseline (batch 128,
warm, synchronized MPS; excludes encoding and I/O). Maximum completed-child
process peak RSS was 1.46 GiB, a cumulative high-water mark, not isolated model
or training-device memory. Full timings, memory limits, per-class metrics,
average precision, confusion matrices, and hashes are in the local report and
machine-readable artifacts under `results/architecture_comparison_v001/`.
These ignored artifacts and source genomes are **not shipped with a clone**.

The winning normal bundle is
`results/architecture_comparison_v001/models/c_elegans/WBcel235/finalist_residual_w160_s42/`.
For a validation-only reproduction from the saved matched cohort:

```bash
E=results/architecture_comparison_v001
python scripts/train_cnn.py --train --validation-only \
  --features "$E/windows_w160.csv" --split-file "$E/splits.json" \
  --architecture residual --training-seed 42 --epochs 12 --patience 3 \
  --batch-size 128 --device mps --model-version residual_w160_reproduction_v001
```

Use a fresh model version. This command does not score test or create a normal
bundle. The bounded comparison runner performs normal export only after freezing
finalists. **The test chromosome, NC_003283.11, was used in earlier development;
it is not a fresh independent evaluation.** No settings were changed using its
new test scores.

### Exploratory pasted-query benchmark

The [bounded query benchmark](../experiments/query_benchmark_v002/report.md) compares
existing C. briggsae 80-base CNN and 320-base residual bundles on identical cropped
1/10/50/100 kb validation sequences, including end losses, complete warm requests,
CLI overhead and continuous-sequence quality. Residual MPS requests took roughly
0.08/1.1/5.6/11.4 seconds; the CPU residual matrix is explicitly partial after its
45-minute limit. Hosting, latency, concurrency, organisms and maximum length remain
undecided, so no automatic switching cutoff or deployment guarantee is proposed.
No website or restrictions on large-genome CLI scanning were added.

### Historical proof-of-concept baseline

An initial *Caenorhabditis elegans* WBcel235 run achieved **95.71% macro F1** and **95.66% accuracy** on 96,328 sampled windows from a held-out chromosome. These are results from one experiment, not a reproducibility guarantee or a genome-scanning accuracy estimate. The original annotation/build provenance is incomplete, and the result has not been independently reproduced.

Important limitations:

- Sampled negatives differ from real genomic prevalence; window-level precision/F1 does not establish genome-wide performance.
- Exact-sequence filtering removes duplicates across splits, not similar or homologous sequences.
- Annotation-derived labels can be incomplete or ambiguous. Software checks alone do not establish biological correctness.
- The baseline is genome-specific; transfer to other assemblies or species requires separate evaluation.
- Pooled models have species-level holdouts, but have not been biologically validated across species.
- Longer contexts, local attention/pooling and hybrid routing have development-only evidence under `experiments/standard_*`; none replaced the retained incumbent. The experimental interval pilot and later studies have deliberately narrow scope; no universal architecture winner or broad cross-species validity is established.

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q tests
```

Tests build small synthetic genomes in temporary directories; no downloads or pretrained weights are needed. They check dataset preparation, both training modes with all architectures, valid/invalid model settings, finite forward/backward passes at every tested radius, matched cohorts and overlap removal, validation-only selection, frozen finalization, export/reload and old-bundle compatibility, CSV evaluation, and overwrite protection. The standalone trainer is also tested outside the repository.

The newer experiment checks live beside their scripts rather than under `tests/`.
See the [research verification notes](research_progress.md#checks-for-this-commit-series)
for the tested groups and why continuation checks run in separate processes.
The historical scientific runs are not repeated by the normal test command.

CPU and Apple MPS have synthetic test coverage. MPS tests skip if the backend is unavailable. Development has been on Apple silicon; CUDA has not been verified.

## Source layout

```text
scripts/
  build_model.py     # One-command dataset construction and neural-network training
  build_dataset.py   # FASTA + GFF3 → labeled windows
  build_features.py  # Optional numeric features and sequence groups
  train_cnn.py       # Self-contained single-species trainer and saved-model evaluation
  train_multi.py     # Explicit table → reusable preparation → per-species or pooled training
  compare_architectures.py  # Bounded local c_elegans architecture/window comparison
  preflight_references.py   # Independent sequence/annotation/strand audit
  audit_training.py         # Actual dataset split and FASTA-context audit
  prepare_scan_reference.py # Complete supported annotation sites (not filtered windows)
  evaluate_intervals.py     # Validation selection / frozen test scanning
  scan_cnn.py               # Experimental arbitrary-FASTA scanner
  benchmark_queries.py      # Bounded local pasted-query timing and quality experiment
  run_scanner_pilot.py      # Sequential resource-bounded within-species pilot
  run_pooled_scanner_pilot.py # Audited pooled extension; current data blockers are reported
tests/               # Synthetic dataset and training-workflow tests
experiments/         # Versioned research scripts, contracts, reports and aggregate evidence
docs/research_progress.md # Development decisions from v007 through F04
```

Run any script with `--help` for its complete options. The scanner is an experimental repository release: no hosted release, service, weights, or biological validity guarantee is provided.

Datasets, annotations, model bundles, large experiment outputs, and local environments are excluded from Git. Back them up separately. Compact pilot plans, provenance and aggregate metrics are included under `experiments/scanner_pilot_v001/`; its report explicitly separates completed and blocked work.
