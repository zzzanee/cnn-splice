# R01 — Evidence continuity and same-site saved-score replay

**Decision: retain v006 mined32 seed42 and every original policy. R01 is complete; skip B01–B03 by default.** The earlier long-model ranking improvements do reach some of the same v006 disagreements, but come with new losses. This is exposed-development evidence, not a causal context experiment, label adjudication, independent validation or model promotion.

**Next owner decision:** accept this evidence/role handoff and authorize G01's one-species pilot feasibility review, or request specific missing provenance/evidence first. W01 is independently available with separate authorization. Do not make a pilot wait for a better C. elegans score. Neither successor ran here.

## 1. Source continuity and what remains unknown

F01–F04 completed-output bindings, recipe chain and the retained control verified. [provenance.json](provenance.json) records **159 existing files**, relative paths, SHA-256s, sizes, model metadata/configurations, original policies, score-array identities, reference/panel/cohort identities, current package versions and missing-evidence notes. No required replay input was missing or mismatched.

Only the explicitly allowed sibling README and raw FASTA/GFF3 were read outside this repository. Both reference files are byte-identical between `../splice-finder/data/raw/` and `data/c_elegans/`:

| File | SHA-256 |
|---|---|
| `genome.fna` | `739d1fb774ef9f5a2de12fd16de3e559201d00d69502b7013d820584d9369220` |
| `annotation.gff3` | `8d5ee9ffb5d33868b28f9c4471dacf6d014139dc04563cac2836cf4e96455544` |

The sibling README **reports NCBI WBcel235 GCF_000002985.6**. That assembly report and the versioned chromosome accessions support continuity of these local files; they do **not** establish the upstream annotation release, original download/acquisition history, unfiltered source bytes, provider authenticity or annotation completeness. The supplied GFF3 begins with serialized sequence-region/remark information, not a recovered release/acquisition record. No release number was inferred from an assembly accession or RefSeq feature source.

Still required for stronger biological claims: original acquisition/release records if recoverable; compatible orthogonal junction/curated annotation evidence; documented independent same-species resources/access history and biological/homology grouping. None was acquired or substituted with another run. A clone lacks the ignored weights, references, cohorts and arrays; backup/authorized transfer of these exact local artifacts remains necessary. Current versions do not reconstruct a fully locked historical environment.

## 2. Which saved comparisons are interpretable?

| Evidence | Valid comparison | Important restriction |
|---|---|---|
| Original v006 seeds42/73/101 | Same assembly/coordinates/labels, each seed's frozen tune policy | 320nt actually supplied; original cohort differs from v007 |
| Matched v007 short vs long, 12-epoch pairs | Same matched training/checkpoint population and common eligible assessment positions | Short320nt versus long1280nt also changes depth/dilations/receptive field; not context alone |
| v006 vs long | Scanner/development diagnostic on common positions, reported separately | Cross-cohort: v007 removed11 train/88 checkpoint rows; not an isolated architecture effect |
| v009/v009b hybrid | Historical routed performance and frozen safeguard evidence | Short fallback is not a long-model prediction; incompatible branch scores cannot be pooled for AP |
| F04 | Existing unchanged-graph runtime/parity evidence | Synthetic/device evidence, not biological validation; no new timing/inference in R01 |

Array hashes were verified against the historical v009 freeze bound by F01; v009b's manifest was bound by its verified recipe. Model, weights, metadata, original policy and reference identities match. We reused F03's verified real-context/motif/reference audit instead of repeating it. `replay.py` independently joined by **assembly, chromosome, crop start/end, exact1-based position, strand and class**, including shuffled-order tests. Duplicate IDs, identity/label/mask conflicts and nonfinite/out-of-range scores are rejected. The assembly field identifies the reported local reference, not independently authenticated upstream provenance.

All calculations below use three exposed assessment blocks on X, fixed nonoverlapping10kb crops and each model/seed's **original balanced thresholds**. No new policy was selected. `metrics.csv` retains every threshold, class/region/seed and supported motif stratum, AP/top-k, frozen precision/recall/F1, unmatched/genomic-kb, coverage and excluded annotations. Unsupported strata remain unavailable. `transitions.csv` includes every regional/class/seed contingency table and the separate cross-cohort comparisons.

## 3. Exact reconciliation of F02 disagreements

The full strand-aware identity sets, saved member scores and original thresholds agree exactly with F02 counts and F03's per-site ledger. [disagreement_counts.csv](disagreement_counts.csv) gives region/class denominators; [disagreement_sites.csv](disagreement_sites.csv) gives214 sites ×3 seeds =642 records, with masks and actual model inputs.

| Shared v006 assessment discrepancy | Total, short-eligible | Long-eligible | Short-only |
|---|---:|---:|---:|
| Annotated sites missed by every seed |114|96|18|
| Annotation-unmatched calls made by every seed |100|83|17|

**v006 always received320nt.** Having1280nt available inside a query is not having supplied it to v006. On short-only sites the long score/call/input fields are unavailable; no fallback score is counted as long. The original1231 eligible annotations become1107 on the common long-eligible population (557 donor,550 acceptor); the complete panels contain1262 annotations. Per class, common eligibility is1,046,520/1,200,000 strand-positions (87.21%); native320 crop eligibility is96.81%. Excluded query ends are unscored, not negatives/misses.

### Same disagreements, matched short versus long

Counts combine donor and acceptor **class-sites**, not independent biological samples. The column names below mean call membership, not context eligibility; all rows here are long-eligible. Both/neither/short-only/long-only are exhaustive.

| Seed | Set | N | Both call | Neither | Short calls only | Long calls only |
|---:|---|---:|---:|---:|---:|---:|
|42|Shared misses|96|3|61|3|29|
|73|Shared misses|96|6|54|1|35|
|101|Shared misses|96|5|57|4|30|
|42|Shared unmatched calls|83|34|14|30|5|
|73|Shared unmatched calls|83|35|14|30|4|
|101|Shared unmatched calls|83|30|12|39|2|

Thus the long models call32/96,41/96 and35/96 of the shared v006 misses, versus6/96,7/96 and9/96 for the matched short models. Across long seeds,54/96 are called by at least one,18/96 by all, and42/96 by none. These are **threshold-defined recoveries conditioned on v006 failures**, not proof that extra context caused recovery or that any annotation is correct.

Long models retain39/83,39/83 and32/83 of the long-eligible shared unmatched calls. Across seeds,51/83 are retained by at least one long model,20/83 by all and32/83 by none. Removing an annotation-unmatched call does not establish improved biological specificity; retaining it does not establish a false positive. The remaining18 misses/17 calls have no cropped long-model comparison.

## 4. Full common population: gains and new losses

Looking only at the shared failures would hide adverse changes. The full common population contains2,093,040 class-position opportunities (1,046,520 physical strand-positions ×2 classes). Complete full-population both/neither/short-only/long-only tables are in `transitions.csv`, split by annotated/unannotated status, class, region and seed.

| Seed | Annotated sites called by short, lost by long | Newly called annotations | Short unmatched calls removed | New long unmatched calls |
|---:|---:|---:|---:|---:|
|42|40|112|131|64|
|73|45|110|140|88|
|101|57|86|166|72|

For example, seed101 acceptor TP is468→467/550 despite improved ranking and fewer unmatched calls128→71. Regional net annotation losses also occur: seed42 donor assessment region1 loses3, and seed101 acceptor region1 loses2. Gross gains are not universal recovery and do not erase the historical **selection** acceptor recall failure473→451/568. R01 did not reopen policy search, relax that safeguard or change the v009 verdict.

### Separate ranking and frozen operating point

Values are mean donor/acceptor deltas for each paired seed on the full common population; decimal units, not percentages.

| Seed | AP delta, long−matched | Top-k hit-rate delta | Frozen F1 delta | Frozen recall delta |
|---:|---:|---:|---:|---:|
|42|+0.046342|+0.056884|+0.064229|+0.065283|
|73|+0.039410|+0.055929|+0.053315|+0.058531|
|101|+0.030795|+0.052282|+0.051086|+0.026021|
|Mean|+0.038849|+0.055032|+0.056210|+0.049945|

**Separate cross-cohort v006 comparison:** across-seed/class mean long−v006 AP+0.036684, top-k+0.048093, frozen F1+0.047604, recall+0.036661. These are not routed hybrid F1 values. No scores from different models/branches were pooled into a ranking scale. No matched-budget threshold diagnostic was needed or used.

Independent checks reproduce216 common-population F01 ranking rows and54 regional long-branch frozen operating rows, including unsupported strata, within CSV precision. Transition marginals independently reproduce TP and unmatched counts. Summary values and cross-seed overlap are in [summary.json](summary.json).

**Uncertainty:** three deliberately selected blocks from one chromosome/reference, not independent genomes; seeds repeat the same biology. All historical X outcomes, including this replay, remain exposed development. No defensible genome-wide uncertainty interval or causal context estimate follows from these counts. Biological causes of the214 discrepancies remain unresolved.

## 5. Conditional B01–B03 role freeze and recommendation

[roles.json](roles.json) binds exact unchanged control/cohort/policy hashes, coordinate/eligibility identities, training order/budget/optimizer/checkpoint/calibration rules, seed42 screen sequence, paired73/101 confirmation, allowed contrasts, numerical safeguards and first permitted access to each new-fit outcome. It is a design freeze **for owner review**, not authorization.

- **Default: do not run the B branch.** A controlled future normalization screen is interpretable as development work, but nothing here demonstrates normalization is the missing mechanism or that a better C. elegans score changes transfer feasibility.
- If separately approved after feasibility review, B01 is one precisely specified BatchNorm-only insertion with unchanged activation order and original mined320 data/updates. No architecture/head/optimizer bundle or retries.
- Conditional B02 is only current-v006 mining into the same12000 historical replacement slots, with unchanged source/motif/class/spatial counts and update budget. The frozen manifest's **actual** motif quotas, not its unfulfilled requested quotas, define the control. Missing slot provenance or incompatible guards means skip. Known X discrepancies cannot become training labels/examples.
- B03 can confirm only one frozen qualifying candidate with necessary paired controls. New-fit assessment remains closed until the final candidate/control/policies are fixed and all selection gates pass. If no challenger exists, verify and retain without fitting. This would still be development confirmation, never independent validation.
- Historical drivers inspect selection every epoch and write old paths. Do not run them as-is. A separately authorized worker must use fresh paths, preserve the sampled-window checkpoint rule, forbid unauthorized outcome access and verify exact-control compatibility before reuse.

**Concrete reason to reconsider B work later:** G01 identifies a particular feasible pilot/control question for which one conventional baseline contrast would change the decision. R01's rescue counts alone are not that reason. Keep v006 for the web-first preview and feasibility review now.

D. rerio remains a reserved candidate, Arabidopsis an unmodeled domain; neither was opened, hashed afresh or scored. No other-species resources were inspected. G01 still needs a species-level claim/roster, data rights, compatible labels, access/exposure history, source-only calibration/matched control, evidence of whole-species/assembly separation, and honest independent-evidence/device limitations. Mammals/birds are examples, not authorized data or supported groups.

## 6. Checks, reproduction and execution record

Read-only local verification, requiring the exact ignored historical inputs:

```sh
python3 experiments/research_bridge/verify.py
python3 -m pytest -q experiments/research_bridge/test_replay.py
```

Tests are synthetic: shuffled full-key joins; assembly/chromosome/crop/class/label/mask mismatch rejection; missing/duplicate IDs; nonfinite scores; exact strand-aware crop boundaries; no short-only fallback counted as long; transition/marginal conservation; unsupported strata unavailable rather than zero. No trained model is loaded.

For an explicitly authorized **fresh** replay, copy the R01 scripts into a new versioned experiment directory, write its frozen plan before arrays, and set `ROOT` in `provenance.py` and `owned.ROOT` in `supervise.py` to a fresh results directory with a fresh invocation clock. `HERE` resolves from the copied scripts. Run provenance, bounded replay, focused tests and `verify.py --record` there; never overwrite this completed snapshot, old foundation outputs, clocks or original artifacts. The supervisor reuses the existing owned-process-group implementation (hash-bound in its original F03 completion), enforcing earlier wall/monotonic limits,6GiB sampled group RSS,30GiB free disk, cleanup and the25-minute heavy-work reserve.

Scientific replay completed in approximately51s with peak sampled group RSS2.09GiB. Initial verifier attempts exposed two verifier-only issues: unsupported-stratum F1 must be unavailable rather than computed zero, and mixed pooled/numeric CSV region IDs need a consistent join type. Both failed logs are preserved under `results/research_bridge/jobs/`; fixes did not alter saved predictions, policies, scientific metrics or prior outputs. A focused unsupported-stratum regression was added.

Final focused tests: **4 passed**; independent saved-evidence verification and read-only reload passed; `git diff --check` passed. The application-wide suite was not rerun because application code/defaults were unchanged. Bounded-job states, unchanged-input/output hashes, time accounting and zero-owned-worker/guard cleanup are recorded in `verification.json` and `completion.json`. The first clock capture followed initial inspection, so the invocation start is conservatively backdated10min rather than falsely reported as exact; its deadline was never reset. The four-hour cap is a ceiling, not a target: this work ends early because the requested saved-evidence questions are answered and new biological evidence is unavailable.

**Not done:** fits, new inference, recalibration, annotation edits, foundation audit reruns, external acquisition, broad model/annotation audit, browser/product work, reserve access, commits/pushes or any next stage. Original weights, datasets, policies and defaults remain unchanged.
