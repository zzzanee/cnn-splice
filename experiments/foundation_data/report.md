# F03 — Data foundations audit

**Completed diagnostic; retain exact v006 mined32 seed42 and unchanged policies. No new independent C. elegans validation source is established.** F01/F02 handoffs verified before work; no fits, new data, annotation/dataset/weight/default edits, sealed outcomes, downloads or uploads. F04 may proceed after this report/recipe/completion verify. User-approved F03 ceiling 2h30 from session start2026-12-19T02:52:58Z; actual completion clock is in `completion.json`.

## 1. Inventory, provenance and identity

Six local reference pairs: **C. elegans WBcel235**, **C. briggsae CGC2/CaeNDR20261102**, **fly GCF_000001215.4/FlyBase6.54**, **zebrafish GRCz11/Ensembl116**, **mouse GRCm39/Ensembl116**, **Arabidopsis TAIR10/Ensembl Plants63**. All raw pair hashes match the historical inventory. Five have source manifests; **C. elegans original acquisition/provider and annotation release remain unknown**. Matching local bytes/coordinate anchors is not provider authentication or evidence that the annotation is complete. Other-species inspection was limited to provenance, hashes, names/sizes and recorded exposure; no new sequence/label/prediction analysis.

The concise [role/exposure ledger](role_exposure_ledger.md) maps every resource family to actual uses, reference versions, exclusions and possible future roles. `inventory.json` gives hashes/bytes and prepared/reference/artifact/literature inventory. Historical features, radius-specific windows, matched cohorts, dense chunks, mining outputs and repeated model scores are mostly **derivatives of the same references**, not extra biological samples. There is no local human reference/annotation or reproduced SpliceAI/SPLAM comparison. Fly preflight is blocked by mixed-strand trans-splicing; mouse pooled training is blocked by19 dual-role physical anchors; neither is evidence of a completed pooled fit.

**Discrepancies:** old prose incorrectly authorizes v009 test opening; the current protocol permits v014 only. `test` paths and `test_evaluated=false` metadata cannot establish untouched status (the latter can mean only trainer-window tests were withheld). Fly's failed historical inventory omitted a source-manifest hash; current hash is newly recorded, while its raw pair hashes still match. The fly underscore path is a safe accession alias, not an assembly substitution. No reference-byte mismatch or incompatible local annotation version was found in the supported comparisons; absent C. elegans release metadata remains unresolved, not silently filled in.

**External reproducibility:** a clone lacks ignored references, historical feature/prepared CSVs, weights, policies, arrays and some plans. Absolute local paths, original unfiltered inputs, incomplete acquisition history and an incompletely locked Python/Torch environment are additional barriers. Required next deliverable is a portable artifact manifest/path map and environment record; no artifacts were copied/uploaded here.

## 2. Raw rows versus independent evidence

Fresh counters on the exact existing cohorts:

| Cohort | Raw rows | Unique320 contexts | Duplicate excess | None / donor / acceptor | Conflicting sequence labels / physical anchors |
|---|---:|---:|---:|---|---|
| v006 original train |272,286|271,506|780|136,853 /67,746 /67,687|0 /0|
| v006 mined train |272,286|271,506|780|136,853 /67,746 /67,687|0 /0|
| Sampled checkpoint validation |69,986|69,882|104|36,422 /16,815 /16,749|0 /0|

Every supplied window in all three cohorts independently matches the local FASTA at its exact strand-aware coordinate; no duplicate physical rows. Zero train/checkpoint exact matches at320,258,80 or40 centered bases. This is useful contamination evidence, **not** approximate homology or biological independence. No homology clusters/alignments supporting family-separated evaluation were found; no claim of a measured leakage inflation or absence of leakage is warranted.

Training windows cover87,131,520 base-occurrences but their physical flanks union covers44,087,787 bases across I–IV (overlapping/adjacent intervals merged across strands). There are60,349 such connected components; these are **not independent biological units**. Both strands can share physical DNA. Introns connect donor/acceptor observations; transcript isoforms share sites and gene families can cross chromosomes. The reference manifest records139,901 duplicate transcript-site occurrences removed into225,213 unique sites. Exact deduplication is appropriate but does not make the remaining sites independent.

Nine preselected200kb X panels provide1.8Mb of genomic span, three blocks per role on **one chromosome in one reference assembly**, not nine independent genomes. Each role has1.2million strand-position opportunities/class before crop ends. Three seeds, multiple profiles, nested1/2/10kb crops and repeated stage reuse do not multiply biological replication. X spans17,718,942nt: panels cover10.16% of X, not a random genome-wide sample. Gene density22.5–43/100kb and intron range40–20,089nt describe these panels, not all target genomes.

Fresh X annotation counters find28–41 same-strand gene features containing sites/panel. Top five gene features account for29.4–49.2% of gene-site memberships; these memberships can overlap and exclude sites outside `gene` features, so they are not a unique partition of sites. Transcript-site occurrences range468–1,002 versus357–584 unique sites/panel. Example: assessment region1 has937 transcript occurrences for357 unique sites. Counts of annotated sites therefore overstate the number of unrelated biological questions.

All sampled checkpoint320 flanks are disjoint from the continuous panels; inherited exact-context masks have zero cross-role exclusions. v007 uses a slightly different cohort (11 train/88 checkpoint rows removed), already documented, not a hidden model-only comparison. Continuous checkpoint selection in v006 explicitly reuses the first50kb of each selection block; that selector is not independent selection evidence. The retained window-selected incumbent uses its separate sampled checkpoint role. Historical X outcomes are still development even after repartitioning.

## 3. Training population versus exhaustive deployment

The retained training cohort is50.26% none and49.74% annotated sites; each positive class is about24.9%. The full X panels contain4,045 annotated class-sites over3.6million strand-positions (~0.1124% combined annotation prevalence). Assessment alone has634 donors and628 acceptors over1.2million opportunities/class. This is a substantial distribution shift, but **matching deployment prevalence is not established as optimal** and unannotated does not mean verified negative.

Training none sources:69,101 background,34,250 hard-AG,33,502 hard-GT. Among136,853 none rows,46,474 have donor-GT and47,904 acceptor-AG (overlap possible). Canonical positives:67,096/67,746 donors and67,436/67,687 acceptors; noncanonical donors650 and acceptors251 are represented, but sparsely. X panel motif opportunities are20,274–20,981/class per400,000 strand-positions, with179–293 annotations/class/panel. Motif-only population is therefore also unlike the sampled training mixture, but it is not the authorized exhaustive scanner.

Mining replaced12,000 background rows while preserving row/class/source/motif counts, and doubled top-ten100kb-cell row concentration5,993→11,972/272,286. Caps limit concentration; they do not erase it. No training none row coincides with any supported same-strand annotated donor/acceptor anchor in the audited I–IV reference. Near-boundary representation is **not absent**; exact counters are below.

| Existing none source | Rows | Within40nt of either supported same-strand boundary | Within160nt |
|---|---:|---:|---:|
| Background |69,101|8,948|17,470|
| Hard-AG |34,250|21|4,992|
| Hard-GT |33,502|12|4,644|

Thus27,106/136,853 existing none rows are within160nt, and8,981 within40nt. Some are inherited relative to expanded supported annotation; mining supplies many near-boundary background rows (historical mined distances min1/median5nt). Statements that the current training set contains no near-site negatives, or that another near-boundary quota must fix the errors, are unsupported. Historical failed quota experiments remain failed.

## 4. What F02 systematic disagreements do—and do not—show

All696 shared discrepancy records across tune/select/assessment were reconstructed from original saved member arrays and frozen balanced policies; assessment counts exactly recover114 shared misses and100 shared unmatched calls. `systematic_disagreements.json` records every exact strand-position, three scores/thresholds, canonical status, transcript multiplicity, same-strand gene feature membership, distances and exact training40/80/320-context matches. No labels were changed.

- **Context availability versus supply:**96/114 shared assessment misses have real1280nt available within their10kb query, but **all three v006 models received only320nt**.94 of those96 are canonical. Long-context availability does not establish a model limitation *despite having seen*1280nt. F02's wording about ample context must be read as eligibility, not supplied input. Other long models' aggregate gains do not prove they recover these same sites; a predeclared same-site comparison remains useful later.
- **Annotation inconsistency/incompleteness:**112/114 shared misses are canonical;28 occur in multiple annotated transcripts;106 lie inside a same-strand `gene` feature. Consensus cannot invalidate these labels. Of100 shared unmatched calls,20 lie in a same-strand gene feature,80 do not; this does not prove intergenic biology (feature-type/gene-boundary scope matters) or annotation error. No independent junction evidence, alternate verified annotation release or curated negative truth exists locally to adjudicate them.
- **Training representation:**none of the214 assessment shared discrepancies has an exact40/80/320 training-context match. No supported boundary is mislabeled none in these training rows. This argues against exact-context memorization/obvious anchor collisions explaining these discrepancies, not against approximate homology, underrepresented subtypes or shared sampling bias. Canonical prevalence rules out rare noncanonical motifs as the explanation for most counts.
- **Regional heterogeneity:**all regions contribute; assessment region2 contributes45/114 shared misses. Gene concentration and regional class/motif/site mix vary. Three blocks cannot establish a causal regional mechanism or a genome-wide interval estimate.
- **Calibration/thresholds:**shared misses are below each model's own tune-frozen threshold, not necessarily poorly ranked. F01 demonstrates that thresholds can trade recall for unmatched calls and transfer differently by region. F02's mean rescues4/114 misses and retains100/100 shared calls. Neither diagnoses irreducible error nor proves different heads/calibration will fix it; no new threshold is selected here.
- **Neighbour/peak-suppression explanation:**0/100 shared unmatched calls coincide with either same-strand annotated class; none is within2nt, only4 within40nt,21 within160nt and32 within320nt. Thus most shared calls are not immediate annotation neighbours. This weakens a specific "true-site adjacent duplicates dominate shared unmatched calls" story; it does not test all possible NMS effects and is no authorization to suppress calls.

**Conclusion:** systematic shared disagreement is real, but the proportions due to incomplete labels, learned limitations, training representation, region, threshold or missing supplied context are **not identified** by the current evidence. Do not treat model agreement, high score or annotation absence as biological truth.

## 5. Independent validation and prospective development feasibility

**Same-species independent validation: insufficient current resources.** I–IV trained, X repeatedly checkpoint/tune/selection/assessment-exposed, V already opened historically. A held-out chromosome is not automatically homology-independent. A new crop or resampled old windows cannot restore pristine outcomes; seeds are not replacement biological data. No credible unconsulted C. elegans source/access record was found, so no new prospective-unseen local role was manufactured.

**Cross-species:**D. rerio has recorded provenance/preflight but no model predictions/prepared cohort; it remains a credible *candidate* reserved cross-species source, subject to complete access-history/task/freeze checks. It cannot certify C. elegans generalization, annotation correctness, human performance or broad-species validity. Arabidopsis is another unmodeled domain, not an interchangeable test set. No sealed outcomes were opened; neither candidate was consumed for development.

Needed from user: target species/task and acceptable claims; original C. elegans provider/annotation release if recoverable; independently held-out same-species reference/annotation or assay with acquisition/access history, biological group IDs/homology information and compatible coordinate contract; ideally orthogonal junction evidence/curation for discrepancies. For human superiority, a human benchmark and published-model comparable split/annotation/metrics are a separate project. Do not substitute unrelated preflight-only species.

Can proceed without these: software correctness, runtime/export/browser smoke tests, artifact portability, transparent exposed-development diagnostics, and later explicitly exploratory controlled training after a revised frozen plan. Cannot claim independent biological performance, verified specificity/false-positive rates, calibrated biological probability, clinical validity, or published-model superiority.

## 6. Recommendation and F04 handoff

**Roadmap revision recommended, not implemented:**before B01, settle target/evidence claims, portable provenance and prospective common B01–B03 roles; predeclare how new-fit assessment stays closed and avoid outcome-selected calibration rescue. Audit/orthogonal adjudication of shared errors has higher decision value than a bundle of new heads/normalization. Lack of pristine data need not forbid all exploratory fitting, but it forbids representing B03 on exposed panels as independent confirmation.

**One possible B02 contrast, conditional and not authorized here:**re-mine the same12,000 capped background slots with the current verified v006 miner instead of the historical residual, preserving original class/source/motif counts, spatial caps and total update budget. Evaluate a prespecified training-defined background subgroup, not these known X error positions. v006 demonstrates large value from one historical mining pass; current residual shared canonical calls make refreshed hardness a plausible test. This is weaker evidence than a causal attribution. Do not add more ratios/focal/near-site sweeps or use unmatched assessment calls as negative labels. If matched row provenance, contamination guards, update budgets or fixed prospective roles cannot be guaranteed, **skip B02**. Do not expand mining before preserving/curating annotation uncertainty. B01 can remain a single normalization-only conventional control question *after* foundation review, not automatic execution.

F04 retains exact v00632-channel320nt seed42; hybrid and mean3 remain research-only. Data validity does not block bounded synthetic native/runtime checks. No application changes or model export claims are made by F03.

## Verification, reproduction and limits

```sh
# From repository root; immutable local historical files required.
python experiments/foundation_data/audit.py
python experiments/foundation_data/verify.py
python -m pytest -q experiments/foundation_data/test_audit.py
```

For a new execution, first allocate a fresh authorized output path/clock and point the script constants there; do not overwrite completed outputs. During this session, jobs used `supervise.py --seconds <bound> <unique_name> ...`, enforcing wall/monotonic cutoff, owned-group cleanup,6GiB sampled-group RSS/30GiB free-disk bounds. Outputs may be regenerated only in a fresh authorized copy; no training entrypoint exists.

Independent CSV-count/identity/conservation verification passed; focused tests2 passed. It also reverified all31 F01/F02 completed-output hashes and every retained v006 model/policy. One initial inventory attempt failed because fly's failed historical record lacks `source_sha256`; failure preserved, reader now explicitly records that absence/current hash rather than assuming completeness. No scientific job interrupted or outcomes altered. Raw reference hashes verified, all cohort windows checked, all shared-assessment IDs conserved. Approximate homology, external authenticity, true negatives and annotation completeness remain unverified; no claim substitutes for those missing resources. Completion file records exact elapsed, job states and zero live owned jobs.
