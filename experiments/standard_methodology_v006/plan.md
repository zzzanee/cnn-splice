# v006 prospective plan

Invocation 2026-12-18T00:00:44Z; hard deadline 05:00:44Z; heavy work stops by 04:35:44Z. Only v006. No changes to defaults, old artifacts, or locked test outcomes. User pause/continue instruction applies only to a verified interruption; do not invent pauses.

## Question and comparison
Keep residual radius160, 320 bases, 32 channels, six dilations 1/2/4/8/16/32, anchor+mean. Reuse verified full v005 residual42 and attention42 (diagnostic only). Audit reference/data identities before scoring. Prior v003/v004 quota findings do not support a safe sampling promotion; do not repeat quotas.

## Frozen roles (before new outcomes)
C. elegans WBcel235 matching FASTA/GFF, complete supported annotation, original 1-based strand-aware intronic donor/acceptor coordinates, exact matching. Train I–IV only; X is development, V is historically exposed development and is not scored here. No local reference is claimed untouched without provenance proof; document independent-test requirements rather than repurpose historical regions.

X NC_003284.9, inclusive both strands, full-record context:
- Calibration: 1,000,001–1,200,000; 6,000,001–6,200,000; 11,000,001–11,200,000.
- Selection: 2,000,001–2,200,000; 7,000,001–7,200,000; 12,000,001–12,200,000.
- Assessment: 3,000,001–3,200,000; 9,000,001–9,200,000; 15,000,001–15,200,000.
- Checkpoint/screen subset: first 50kb of each selection interval (150kb). Larger confirmation uses all 600kb of selection and assessment per role.

All are development; original models used sampled X validation. Audit prior continuous panel overlap. New fits exclude sampled-window validation rows whose 320-base context touches these panels; remove exact context cross-role overlap from lower-priority role (assessment > selection > tune > training), and remove training matches. Freeze resulting eligibility and cohort manifests before fits. Describe panel site/gene density, intron lengths and motifs from annotation only, never model outcomes. The sites.csv definition excludes unsupported transcript semantics; unmatched calls are annotation-unmatched, not verified errors.

## Calibration and evaluation
Each model/selected checkpoint independently calibrates donor/acceptor on tune only: tied-score maximum F1, higher threshold wins ties; recall targets .70/.80/.90/.95 choose highest threshold achieving target. No motif gating; unsupported motif strata are null. Freeze thresholds before assessment. Report AP, P/R/F1, achieved recall, thresholds, annotation-unmatched/genomic kb, eligible positions, coverage and canonical/noncanonical strata pooled and regionally. Same eligibility across compared models. Distinguish threshold improvements from ranking improvements and recall transfer.

## Checkpoints and fits
Historical per-epoch weights are unavailable unless inventory proves otherwise. New fits retain every epoch. Exactly 12 epochs, Adam .001, batch128, float32 MPS, one CPU thread; fixed training example/update budget and common sampled validation. Seed42 screens: CE control; focal gamma2 only; difficult-background mining only with CE. Same seed/order; mining replaces at most 25% of existing training `none` rows with model-mined training-chromosome negatives, category counts preserved. Exclude complete supported positives, cross-role sequences, duplicate/ambiguous contexts; cap regional concentration; record motif/distance/category composition and uncertainty. If valid mining cannot be established, report it unavailable, not an improvised quota intervention.

Within each fit compare maximum sampled-window macro F1 vs continuous mean class AP on the fixed 150kb selection subset. Ties favor earlier epochs. Continuous selector requires each class AP >= window selector minus .02; use window selector if none qualify. No threshold-based epoch selection and no assessment access. Full 600kb selection compares selected procedures. Minimum useful mean AP gain .01 OR mean maximum-F1 gain .01; require neither class AP/F1 loss >.02, per-class recall loss <=.02, each class and pooled unmatched increase <=10% (zero baseline permits zero), no region class F1 loss >.03. Fixed balanced profile is the promotion profile; target-recall comparisons diagnostic. Continuous selection alone may be strongest candidate; baseline is CE/window selection. Attention cannot advance.

Choose the strongest eligible procedure on selection only, tie by mean AP then mean F1, then simpler control. Freeze the choice before assessment. Confirm strongest candidate vs matched CE control on seeds73/101 if projected time permits (both seeds required for a new recommendation). If no candidate qualifies, stop optional repeats scientifically; still report all prespecified seed42 screens and paired checkpoint comparison. Advancement requires positive paired mean gain for both repeats, all safety gates on pooled assessment for every seed, median warm complete 10kb both-strand native MPS request <=5s, and no >10% slowdown. Otherwise retain control; do not select a best seed.

## Execution bounds and handoff
Serial owned process groups, supervisor wall+monotonic cutoff, per-job timeout, <=6GiB sampled group RSS, >=30GiB free disk, incremental logs/history/status/checkpoints. Measure real throughput on baseline scan and first epoch; reject work unlikely to finish. Save interrupted/failed attempts as incomplete. Owned temporary caffeinate permitted. Final tests/reload/cleanup bounded by deadline. Save machine-readable panels, recipe, frozen thresholds, selection, hashes and exact commands; no v007 execution. No cloud/download/upload/commit/push, architecture changes, unrelated refactors, or production-source changes.
