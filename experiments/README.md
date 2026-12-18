# Research records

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
