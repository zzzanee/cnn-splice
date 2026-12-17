#!/bin/sh
# Historical reproduction recipe, repository root. Existing outputs must NOT be reused.
# For a new run, copy this experiment to a new version and change scanner_sampling_v002
# in these commands AND the two evidence scripts. Keep the original plan/evidence intact.
set -eu
python scripts/train_multi.py prepare --table species_references_v001.csv --species c_briggsae \
  --prepared-dir data/prepared/scanner_sampling_v002_legacy --window 160 --seed 42 \
  --hard-negative-fraction 0.5 --negative-policy legacy
python scripts/train_multi.py prepare --table species_references_v001.csv --species c_briggsae \
  --prepared-dir data/prepared/scanner_sampling_v002_near --window 160 --seed 42 \
  --hard-negative-fraction 0.5 --negative-policy near-boundary --near-boundary-distance 160
python experiments/scanner_sampling_v002/prepare_evidence.py
python scripts/audit_training.py \
  --features data/prepared/scanner_sampling_v002_near/c_briggsae/CGC2/windows.csv \
  --fasta data/c_briggsae/genome.fna --split-file results/scanner_pilot_v001/within/splits.json \
  --output-dir results/scanner_sampling_v002/audit_near_v002
# The legacy CSV matches the baseline metadata hash byte-for-byte; no baseline refit needed.
# Model construction, seed, split, optimizer and hyperparameters also match (report.md).
/usr/bin/time -l python scripts/train_multi.py per-species --table species_references_v001.csv \
  --species c_briggsae --prepared-dir data/prepared/scanner_sampling_v002_near \
  --split-file results/scanner_pilot_v001/within/splits.json --model-version residual_w160_s42_near \
  --output-dir results/scanner_sampling_v002/models --architecture residual --training-seed 42 \
  --epochs 20 --patience 4 --learning-rate 0.001 --batch-size 128 --cpu-threads 1 \
  --device mps --withhold-test --log-every 1000
/usr/bin/time -l python scripts/evaluate_intervals.py select \
  --bundle results/scanner_pilot_v001/within/models/c_briggsae/CGC2/residual_w160_s42 \
  --fasta data/c_briggsae/genome.fna --sites results/scanner_pilot_v001/within/reference_w160/sites.csv \
  --intervals experiments/scanner_sampling_v002/validation_intervals.csv \
  --output-dir results/scanner_sampling_v002/validation_legacy --device mps --batch-size 128 \
  --sensitive-recall 0.99 --selective-precision 0.90
/usr/bin/time -l python scripts/evaluate_intervals.py select \
  --bundle results/scanner_sampling_v002/models/c_briggsae/CGC2/residual_w160_s42_near \
  --fasta data/c_briggsae/genome.fna --sites results/scanner_pilot_v001/within/reference_w160/sites.csv \
  --intervals experiments/scanner_sampling_v002/validation_intervals.csv \
  --output-dir results/scanner_sampling_v002/validation_near --device mps --batch-size 128 \
  --sensitive-recall 0.99 --selective-precision 0.90
python experiments/scanner_sampling_v002/summarize.py
python -m pytest -q tests/test_dataset.py tests/test_multi.py
python -m pytest -q
# No test evaluation: chromosome V was already consulted. No fresh within-species test exists.
