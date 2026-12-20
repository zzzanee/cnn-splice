# Research records

[Current roadmap](../docs/roadmap.md) · [Research history](../docs/research_progress.md) · [F01–F04 findings](../docs/foundation_final_assessment.md)

## Where changes belong

- Put reusable CLI behavior in `scripts/` and synthetic regression checks in `tests/`. The application should not need an experiment directory to run.
- Keep a research-only comparison and its focused tests together in `experiments/<study>/`. Start the report with the question, result, limitations and decision. Keep clocks, worker cleanup and command logs in execution records.
- Treat finished studies as snapshots. Some completion records hash code and reports as well as outputs. Correct a finding in a linked follow-up, not by silently replacing files covered by those hashes.

## What a clone can reproduce

The [application tests](../docs/cli.md#tests) run without the historical data. To check the foundation diagnostics separately, run `python -m pytest -q experiments/foundation_*` from the repository root. With Node.js installed, `node experiments/foundation_runtime/test_browser.mjs` checks JavaScript logic without running a browser or loading weights.

A passing test is not a replay of the published measurements. For example, the [browser replay](foundation_runtime/manual_reproduction.md) needs additional local assets. Some historical recipes, logs and reports record absolute paths from the original machine. Treat those paths as provenance, not installation instructions. Resolve the equivalent file under your checkout and verify its recorded hash before reuse. If it is missing or differs, report the replay as unavailable.

For new runs, record repository-relative paths, input and output hashes, exact tool versions, the source revision and the command. Keep machine-specific roots in local configuration. Back up the referenced inputs and outputs separately from Git.

## Archive contents

Versioned experiments keep their code, focused tests, frozen plans, reports,
scientific metrics, model identities and compact decision/provenance records.
Reports describe development evidence unless they explicitly establish otherwise;
a successful experiment does not silently change application defaults.

Datasets, reference genomes, weights and large runtime outputs remain local under
`results/`, `data/` and `artifacts/`. A clone alone cannot reproduce their inference
or training; follow each experiment's README/report and verify its input hashes.

To avoid redundant repository bulk, exhaustive `artifact_index.json` inventories,
v005's full `results.json`, upstream README copy, raw API responses and inventory/progress snapshots,
v004's copied historical trainer source, and v006's verbose `manifest.json` also
remain local and ignored. v005's comparison metrics are kept in `results.csv`.
Links to these files in historical reports refer to the original local run records;
those records have not been deleted or rewritten. Retain them separately when
backing up an experiment. Compact results and handoff files remain versioned.

Private working plans under `docs/plans/` are local. Each committed experiment's
own `plan.md` records its frozen scientific protocol.
