# Model comparison v005

This experiment compares splice-scanning models; it does not validate them for
biological use or change the application's defaults. Read `report.md` for the
decision and `measured_table.md` for the measurements. Comparison metrics are in
`results.csv`; the more verbose `results.json` stays local and ignored. The original
design is in `plan.md` and
`amendment_510.md`. The report also documents the time extension needed after sleep
interrupted a training job.

## Loading and scanning

Only load trusted artifacts. Hash checks detect modification, not malicious models.
This experiment deliberately uses **`cnn-splice-experimental-v1`**, not schema-1.
All models accept float32 A/C/G/T one-hot `[N,4,L]`; dense outputs are `[N,3,L]`,
anchored outputs `[N,3]`. Transformer base-ID conversion and SpliceBERT's validated
single-base tokenizer mapping plus CLS/SEP run inside the saved graph. No Hugging
Face package or remote code is needed to load a finished TorchScript artifact.
Optional transformers dependencies are needed only for BERT fitting/reconstruction.

```bash
python3 experiments/model_comparison_v005/scan.py \
  --artifact results/model_comparison_v005/trials/attention_s42/artifact \
  --thresholds results/model_comparison_v005/scans/attention_s42/tune/thresholds.json \
  --fasta YOUR_QUERY.fa --output-dir results/query_NEW --device mps
```

Use `dense_residual_s42`, `unet_s42`, `transformer_s42`, `residual_s42`,
`splicebert_s42` or `splicebert510_s42` instead. The510 variant uses510 real bases,
anchor255, token256 after CLS.320 uses anchor160, token161 after CLS. BERT adds
exactly two special tokens, no truncation, no padding; mean excludes both specials.
The CPU-only first320 BERT trace is preserved as `artifact_cpu_only_v1`; use the
repaired `artifact/`, not that forensic copy. `export_repair.json` explains why.

Dense inference really emits chunks, not repeated anchored windows. Both dense
models train on1344 bases, scoring only the middle1024. Default inference core1024;
`--core` may vary but must be a positive multiple of4 for U-Net. Full transcript-
oriented record grid: plus index=`position-1`, minus index=`record_length-position`.
Context starts align to that grid. CLI output is streamed in100kb anchor blocks,
retaining full-record context and the same grid across blocks; scores within a block
are strand/position ordered. Whole-record strings are still retained. A pasted crop starts its own grid; it is not
asserted to reproduce an original-reference U-Net grid phase. Coordinates never shift.
U-Net right-pads to grid4, then crops right; outputs affected by padding are excluded.

Default shared coverage requires a complete320-base ACGT context, even for dense
models with smaller native receptive fields; BERT510 requires510. Ambiguities are
not deleted or repaired. Dense zero encoding outside valid neighborhoods is masked
from scoring; training chunks containing ambiguity are rejected. Full-record-context
interval evaluation and cropped-query timing are separate. Coordinates are1-based,
inclusive, original strand. Scores are uncalibrated; unmatched calls are annotation-relative.

## Exact stages executed

From repository root (do NOT rerun into completed directories):

```bash
python3 experiments/model_comparison_v005/prepare.py
python3 experiments/model_comparison_v005/supervise.py \
  --models residual attention dense_residual unet transformer splicebert
python3 experiments/model_comparison_v005/prepare_long510.py
python3 experiments/model_comparison_v005/supervise.py --models splicebert510
python3 experiments/model_comparison_v005/supervise.py --models residual --seed 73
python3 experiments/model_comparison_v005/supervise.py --models residual --seed 101
```

Individual training commands/configs/logs and wall times live in `results/.../jobs/`.
The first validation job failed at the320 CPU-trace/MPS portability check. No fit
failed. Original logs/artifact were retained; the repaired scan was launched with:

```bash
python3 experiments/model_comparison_v005/job.py --name validation_remaining \
  --seconds 6000 python3 -u experiments/model_comparison_v005/evaluate.py \
  --stage validation --trials residual_s73 residual_s101 splicebert_s42 \
  splicebert510_s42 transformer_s42 unet_s42
```

Validation files completed before the failure were kept. The job records contain
the subsequent commands, seeds and time limits.

## Conditional full-cohort comparison

`midpoint.md` sets the rules for this follow-up before assessment. Both BERT lengths
failed the acceptor-recall gate, so the remaining compute went to a matched
full-data residual/attention comparison instead.
`prepare_full.py` freezes272,338 training and78,132 validation rows under
`results/model_comparison_v005/full_matched/`. It excludes eight historical none
rows conflicting with complete annotation (six train, one validation, one unscored
test), never relabels or resamples, and preserves all other mother-cohort rows.
The initial screen is unchanged. Compare full residual with full attention only.

```bash
python3 experiments/model_comparison_v005/prepare_full.py  # refuses existing data
F=results/model_comparison_v005/full_matched
python3 experiments/model_comparison_v005/job.py --name full_residual --seconds 900 \
  env CNN_SPLICE_EXPERIMENT_ROOT="$F" python3 -u experiments/model_comparison_v005/train.py \
  --model residual --seed 42 --epochs 12
# Same command with a fresh job name and --model attention for the matched fit.
# Then use the same environment root for evaluate.py, benchmark.py and verify.py.
```

The full comparison gets a separate data/selection manifest and the original frozen
panels. Seed42 stays representative; full-budget repeated seeds are not implied by
three-seed screening repeats. New full rows are separately labeled in results tables.

Host idle sleep interrupted the first full attention attempt after three epochs.
`extension.md` records the user's completion-only time extension. A from-scratch,
identical-recipe recovery lives at `full_matched/trials/attention_retry_s42`;
`attention_s42` remains the preserved incomplete attempt. Its exact training,
validation, benchmark, selection and assessment commands are in
`results/model_comparison_v005/completion_recovery.sh` and per-job states. The original
baseline-only selection is retained as `selection_manifest_baseline_only.json`.
The baseline assessment was already observed before infrastructure recovery; no
settings/data/threshold recipe changed, but the full pair is not a blind comparison.
No additional model or hyperparameter search was added under the extension.

## Reproduce in a fresh root

Local ignored assets are required: matching C. elegans FASTA/GFF3, the historical
matched320 cohort/splits/provenance and complete reference/preflight sites under
`results/architecture_comparison_v001` and `results/scanner_pilot_v001`. These do not
ship in a clone. Original negative-sampling seed/download provenance remain unknown;
this experiment retains and verifies the historical anchors rather than resampling.

```bash
export CNN_SPLICE_EXPERIMENT_ROOT=results/model_comparison_REPRO_NEW
export CNN_SPLICE_DEADLINE_UTC="$(python3 -c 'from datetime import datetime,timedelta,timezone; print((datetime.now(timezone.utc)+timedelta(hours=4)).isoformat())')"
mkdir "$CNN_SPLICE_EXPERIMENT_ROOT"
python3 -m pip install -r experiments/model_comparison_v005/requirements.txt
python3 -m pip install --target "$CNN_SPLICE_EXPERIMENT_ROOT/.optional" \
  -r experiments/model_comparison_v005/optional-requirements.txt --no-compile
curl -fL --max-time 180 \
  'https://zenodo.org/records/7995778/files/models.tar.gz?download=1' \
  -o "$CNN_SPLICE_EXPERIMENT_ROOT/splicebert_models.tar.gz"
```

Verify archive SHA256 `2d07fb041c3784a538559c368805ae84ca3daeb888772aa3bbe82f48dd576662`.
Extract **only** `models/SpliceBERT.510nt/` into `$CNN_SPLICE_EXPERIMENT_ROOT/pretrained/`
using Python `tarfile.extractall(..., filter='data')`, as recorded in acquisition evidence.
The loader verifies archive and all six checkpoint/tokenizer file hashes before use.
Published source: DOI10.5281/zenodo.7995778; record license CC-BY-4.0. No remote model
code executes. The initial320 trial deliberately tests a non-native length; the
published archive warns that510nt pretraining may not work well at other lengths.

Then execute the preparation/screen stages above. The environment root applies to
all tools; they refuse existing trial/data/scan destinations. Run validation, warm
benchmarks, then `evaluate.py --stage freeze`, then `--stage assessment --trials ...`
for the frozen finalists. Never use assessment to choose models, epochs or thresholds.
Use `job.py --name UNIQUE --seconds N COMMAND...` for bounded evaluation/benchmark jobs.
Training supervisor reserves30minutes before the shared deadline. Cached frozen-BERT
head repeats may use `train.py --cache-from SOURCE_TRIAL`; hashes, inputs, labels,
length and immutable backbone identity must match. That is not backbone fine-tuning.

```bash
python3 -m pytest -q tests experiments/model_comparison_v005/test_model_comparison_v005.py
python3 experiments/model_comparison_v005/benchmark.py --trial residual_s42 --device mps
python3 experiments/model_comparison_v005/evaluate.py --stage freeze
python3 experiments/model_comparison_v005/evaluate.py --stage assessment --trials residual_s42 SELECTED
python3 experiments/model_comparison_v005/verify.py
python3 experiments/model_comparison_v005/summarize.py
```

`freeze` refuses comparisons with different native eligible positions. The actual
panels are fixed in `prepare.py`/data manifest. `benchmark.py --coverage-radius 255`
adds separate shared510 timings; native timings and coverage remain separate.
Model loading, startup, reference lookup and disk I/O are excluded from warm requests;
encoding/token mapping, both strands, coverage and two profile call lists are included.
One complete warmup, three synchronized requests, one CPU thread; anchored batch128,
dense batch1/core1024.
Do not run benchmarks alongside training or other heavy experiment jobs.

A root-wide pytest run also discovers the preserved v004 historical supervisor tests.
Their absolute14:20:44Z cutoff is now expired; two fail independently of this code
(cutoff expectation and cleanup/permission behavior). They were reproduced and left
unchanged. Optional packages and job source snapshots are hidden directories so pytest
does not accidentally collect vendored dependency tests. Current production and new
experiment tests are runnable with the explicit command above; see recorded logs.
