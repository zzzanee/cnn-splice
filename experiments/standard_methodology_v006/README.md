# v006 reproduction and evidence

Start with `report.md` for the findings and `recipe.json` for the training handoff.
`panel_manifest.json` defines the data roles; `results.csv` has the metrics, and
`plan.md` records the rules set before evaluation. No application default or
previous artifact changed, and v007 has not been run.

Run commands from the repository root. You'll need torch, numpy, pandas,
scikit-learn, Biopython and psutil, plus the local v005 artifacts and reference with
matching hashes. Large files live under the ignored
`results/standard_methodology_v006/` directory.

For a new run, choose a fresh destination and time budget, and update the
experiment-local `ROOT` constants. Keep the study design, panel intervals and
selection rules unchanged. Never reuse a completed output directory or reset its
clock. MPS retraining may produce slightly different weights.

Original commands:

```bash
python3 -m pytest -q experiments/standard_methodology_v006/test_standard_methodology_v006.py
python3 experiments/standard_methodology_v006/supervise.py --seconds 900 prepare_retry \
  python3 -X faulthandler -u experiments/standard_methodology_v006/prepare.py
python3 -u experiments/standard_methodology_v006/execute.py
# execute.py bounds baseline, mining, fits, selection and assessment individually.
python3 experiments/standard_methodology_v006/supervise.py --seconds 600 verify \
  python3 -u experiments/standard_methodology_v006/finalize.py verify
python3 experiments/standard_methodology_v006/supervise.py --seconds 300 --final summarize \
  python3 -u experiments/standard_methodology_v006/finalize.py summarize
```

`jobs/*/state.json` records exact argv, PGID, actual budget, return status and sampled
RSS. `invocation.json` fixes the wall/monotonic clock. `audit.json` verifies reference,
cohort and old-model hashes. `pre_assessment_frozen.json` freezes artifact/policy and
selection-result identities before any assessment scoring. `trials/*/history.json`
records every epoch and both selectors; every epoch's portable weights are retained.
`evaluations/*/policy.json` binds five per-class profiles to a model SHA256. Tune,
selection and assessment arrays have identical eligible positions across models.

Evaluation is experiment-local, not a new production inference API:

```bash
python3 experiments/standard_methodology_v006/run.py baseline
python3 experiments/standard_methodology_v006/run.py fit --recipe ce --seed 42
python3 experiments/standard_methodology_v006/run.py choose
python3 experiments/standard_methodology_v006/run.py assess
```

These commands require fresh output paths and their preceding prerequisites; use
`execute.py`/the supervisor for bounded work, not unbounded detached fits.
For exact re-analysis without inference, use saved NPZ arrays plus
`common.calibrate` (tune only) / `common.evaluate` (frozen policies) and
`run.read_metrics`. `score_panel` + `models.load_artifact` provides reusable full-
reference both-strand scanning with the frozen panel eligibility masks.
Do not treat historical V or these X development panels as an untouched test.
Do not execute v007 automatically.
