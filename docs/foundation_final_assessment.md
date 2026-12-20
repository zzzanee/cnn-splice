# Final foundation assessment — F01–F04

**Recommendation: retain v006 mined32 seed42 and its original policies. Do not begin B01–B03 automatically.** Complete evidence/provenance/role decisions before substantial new training. Local-browser deployment of the existing graph is now demonstrated on one Apple M3/Chrome configuration; biological generalization is not.

F03/F04 session start2026-12-19T02:52:58Z; absolute deadline07:52:58Z. F03 completed03:01:11.752765Z after verified F01/F02 handoffs; F04 completed03:24:05.777382Z after verified F03 handoff. Final verification/documentation/cleanup has the remaining global reserve, well above30min. Final session completion records exact final elapsed and cleanup. Neither stage needed its full ceiling. No fits, altered annotations/datasets/original weights/defaults, architecture/training-recipe changes, locked outcomes, dataset downloads, sequence/artifact uploads, cloud/paid compute, commits/pushes or B-stage execution. Only isolated dependency packages were downloaded for ONNX/browser diagnostics.

## Evidence map

| Stage | High-confidence observation | What it does not establish |
|---|---|---|
|[F01 evaluation](../experiments/foundation_evaluation/report.md)|Historical identities/counts replay; long-context ranking and mean routed F1 improve, but frozen acceptor-recall loss is real.|Unseen-region performance, a new calibration policy, or a causal architecture explanation.|
|[F02 errors](../experiments/foundation_errors/report.md)|Shared misses/unmatched calls persist across seeds; mean3 improves average metrics but retains most systematic disagreements and fails safeguards.|Biological truth, irreducible error, a qualified ensemble scanner or ensemble latency.|
|[F03 data](../experiments/foundation_data/report.md)|Six local reference pairs match historical hashes; exact training/cohort coordinates verify; evidence is related/exposed, with uncertain C. elegans annotation provenance.|Approximate-homology independence, annotation completeness, verified negative truth or a fresh C. elegans test.|
|[F04 runtime](../experiments/foundation_runtime/report.md)|Unchanged ONNX graph passes native/WASM/WebGPU fixture parity; independently measured complete local-browser scans are feasible on M3 Chrome.|Biological accuracy, broad device/browser compatibility, total cold-WAN time or isolated GPU peak RAM.|

**Terminology:**“measured” includes independently verified/reused historical evidence, identified by stage. “Interpretation” is a research judgment, not another measured result. “Hypothesis” remains untested. Annotation-unmatched calls are not confirmed biological errors. Assessment panels remain exposed development.

## 1. What have we established with high confidence?

**Measured:**F01 verifies1,763 historical identities and exactly reproduces the seed101 matched10kb selection acceptor result473/568→451/568, unmatched157→94, regional TP deltas−17/+1/−6. Better precision/F1 and lower recall coexist; the safeguard failure was not a counting illusion. Common-long-eligible assessment mean AP gains are+.036684 versus v006 and+.038849 versus matched short; deterministic top-k gains+.048093/+.055032 agree. These are development comparisons, not an isolated effect of extra bases alone.

F02 verifies114/1,231 eligible assessment annotations missed by all three v006 seeds, and100 annotation-unmatched strand-positions called by all three. Mean3 rescues4/114 misses and retains100/100 shared calls. Average assessment gains+.015493 AP/+.020511 F1 versus mean member metrics are real, but different from gains versus representative seed42 (+.008234/+.011823); acceptor unmatched102→124 violates the10% safeguard. Only5/18 member×role×crop predictive checks pass.

F03 verifies all supplied original/mined/checkpoint windows against the FASTA, with zero conflicting context labels/physical anchors and no supported same-strand annotation anchor mislabeled none. All six raw reference-pair hashes match historical records. There is no demonstrated widespread label corruption in the supported C. elegans cohort.

F04 demonstrates actual browser inference: unchanged model exported to ONNX, fixture score/mask/coordinate/call parity passed, and runtime logs place all33 optimized WebGPU nodes on the non-fallback Apple GPU, all30 WASM nodes on CPU. No production app change was needed for this diagnostic.

## 2. What remains uncertain or speculative?

**Unknown:**independent same-species accuracy, annotation completeness, biological specificity, probability calibration, approximate homology leakage/magnitude, population representativeness, regional versus seed versus threshold causal variance, long-context mechanism, and the optimal training distribution. There is no orthogonal junction evidence or second verified C. elegans annotation release locally to adjudicate disagreements.

**Untested hypotheses:**normalization improves stability; binary heads fix threshold transfer; more realistic negative ratios help; repeated/current-model mining helps; the long-context gain is a composition/gene-density prior; pairing/NMS improves valid calls; dense inference can preserve quality; mixed precision/quantization gives a worthwhile speed benefit. These cannot be promoted from plausible mechanisms into measured facts.

**Deployment unknowns:**Safari/Firefox/mobile/Windows/Android behavior; cold page/network download; worker/UI responsiveness; isolated full browser/GPU peak RAM; long-context/ensemble browser costs. One successful local device does not settle those questions.

## 3. What is the largest demonstrated limitation?

**Interpretation, with a measured basis:**the largest limitation on trustworthy *research decisions* is that the absolute performance evidence is repeatedly exposed, biologically dependent C. elegans development data without a proven independent same-species reserve and with incomplete annotation provenance. The supported model may be useful; we cannot yet quantify how useful on independent biological inputs.

The largest observed residual groups are shared canonical misses/unmatched calls, not merely one unlucky seed. That does **not** establish data quality as their cause. Distinguish “our evidence cannot adjudicate the cause” from “the data are wrong.” The largest measured execution cost is repeated windowed inference, not model download size or Python string slicing.

## 4. How trustworthy are current performance measurements?

**Strong for their narrow definition:**counts, identities, exact strand-aware coordinates, masks, tuned thresholds and repeated operating results reproduce. AP/top-k, frozen operating point, regional/seed stability and request cost should remain four separate scorecard axes. An unsupported-stratum precision presentation defect in F02 was corrected to unavailable with originals/failure preserved; supported metrics/policies did not change.

**Limited for generalization:**three blocks per role on X, reused across many studies, do not support a genome-wide independent-confidence claim. Seeds are stochastic repeats of the same biological evidence. Exact-context guards do not remove related genes. New-fit outcomes can be kept prospectively closed, but historical knowledge still makes these panels development. Matched comparisons are useful; they are not automatically immune to differential memorization or other data dependence.

Full-reference scores must remain separate from cropped-query timing/quality. Crop coverage is68.10% for1kb and96.81% for10kb; unscored query ends are not negatives or misses. Literature comparability requires the same biological cohort, site definitions, masks and metric protocol—not just adding a statistic named top-k.

## 5. How trustworthy and representative are the datasets?

**Measured integrity:**272,286 mined training rows correspond to271,506 unique320nt contexts (780 duplicate excess);69,986 checkpoint rows to69,882 contexts (104 excess). No duplicate physical anchors or sequence-label conflict was found. No exact train/checkpoint matches at40/80/258/320 centered bases were found. These are useful checks, not homology separation.

**Measured dependence:**87.13million training flank base-occurrences union into44.09million physical bases across I–IV. Transcript isoforms share sites; donor/acceptor endpoints share introns; nearby windows share DNA; chromosome-separated paralogs remain possible. The reference records139,901 duplicate transcript-site occurrences removed into225,213 unique sites. Connected interval components cannot be substituted for an effective biological sample size.

**Representativeness:**nine preselected200kb X blocks cover1.8Mb (~10.16% of X), not random genomic sampling. Top five same-strand gene features account for29.4–49.2% of gene-site memberships within panels; memberships are not a unique partition. Three regions/role are more evidence than one but not three independent genomes. Rare noncanonical strata are too small for broad conclusions. Other-species resources have different tasks/exposures and cannot be pooled into a same-species evidence count.

**Provenance:**C. elegans WBcel235 bytes/versioned chromosome identities agree across the experiments; original acquisition/provider and annotation release remain unknown. The other five pairs have recorded source/release manifests, not independent provider authentication. Original unfiltered upstream records are absent. Ignored artifacts, absolute paths and incompletely locked environments prevent reproduction from a clone alone. See the [complete role/exposure ledger](../experiments/foundation_data/role_exposure_ledger.md).

## 6. What can we conclude about F02 systematic errors?

**Measured:**114 shared misses are9.26% of1,231 eligible annotations and54.55% of average-member missed count209.100 shared unmatched calls are25.38% of the394-position union, not100 verified false positives.112/114 shared misses and all100 shared calls are canonical.28 shared misses occur in multiple annotated transcripts;106 lie in same-strand `gene` features. Only20 shared unmatched calls lie within such features; feature-type/annotation scope prevents equating the rest with proven intergenic mistakes.

**Critical context correction:**96/114 shared misses have1280nt available inside their10kb query, including94 canonical sites, but the v006 models actually received **320nt only**. Long-context availability cannot be used to claim that these models failed despite seeing1280nt. No new same-site long-model rescue fraction was measured here. Aggregate long-model gains leave that specific question open.

None of the214 shared assessment discrepancies exactly matches40/80/320 training contexts. No shared unmatched call is within2nt of either same-strand annotated class; only4 within40nt,21 within160nt and32 within320nt. Immediate true-site-neighbour duplicates therefore do not explain most of this shared-call group. This is not an NMS experiment or proof that every call is distant from all possible biology.

**Interpretation:**random training variation alone is insufficient to explain the common disagreement pattern; shared model/data/annotation/threshold effects remain. Threshold membership is not ranking failure. F01 shows calibration and regional transfer trade-offs; F02 averaging cannot identify an irreducible floor. Current evidence cannot apportion the causes among incomplete annotations, shared learned limitations, representation, regional mix, calibration or missing supplied context. Do not correct labels, mine known assessment calls as negatives, or treat ensemble consensus as truth.

## 7. Is additional model training scientifically justified yet?

**Not as the next substantial investment or a claim of independently validated progress.** First decide the target/claims, recover/package provenance, and freeze the common B01–B03 roles, outcome-access sequence, controls and decision rules. No new training was authorized/executed in this session.

**Conditionally yes for later exploratory causal comparisons:**once those prerequisites are explicit, a bounded single-variable study on exposed development can answer a narrower question even without a pristine release test. Do not promise that B03 on the same development data provides independent biological confirmation. Normalization alone is a reasonable conventional first control question—not an evidence-established cure or a bundled head/activation redesign. A verified retain/skip is valid.

## 8. Are current deployment objectives realistic?

**Measured, narrowly yes:**complete synthetic10kb both-strand warm medians on this M3 are native MPS0.9498s, native one-thread CPU26.6422s, browser WASM CPU10.9884s and browser WebGPU1.7483s. Browser1kb medians are0.7719s CPU/0.0985s WebGPU. Parity includes exact strand-aware ends/ambiguity/calls, not just a backbone benchmark. WebGPU was separately measured and verified, not inferred from MPS.

ONNX graph178,334bytes raw/159,733 gzipped. Actual measured shared browser runtime25,617,632bytes raw/6,069,087 gzipped; model+runtime6,228,820 gzipped bytes (~5.94MiB). Runtime delivery dominates model delivery. Fresh session creation~0.25s locally excludes page/WAN cold start; early GPU shader work adds first-run overhead. CPU-only is functional but not demonstrated sub5s for10kb. The user has not imposed that native MPS target on browser CPU.

A separate browser10kb replay spends~92.7% in `session.run` (upload/inference/download), versus~99.5% WASM; native forward also dominates. Stage sums are not substituted for complete-request timing. Bounded windows help memory; JS heap/native RSS/driver allocations are not isolated GPU peak RAM. Headless Chrome is proof of one local browser path, not a production website or universal compatibility.

## 9. Which directions have strongest supporting evidence?

1. **Evidence governance/provenance and independent validation design:**directly addresses a demonstrated limitation in every accuracy claim.
2. **Orthogonal adjudication of shared disagreements, with a predeclared same-site context diagnostic:**high information value; existing consensus cannot adjudicate labels. Long supplied context should be tested, not assumed.
3. **Controlled data representation work:**v006's capped background mining has the strongest existing successful data intervention, but current training already includes near-site negatives and no mislabeled supported anchors were found.
4. **Shared-compute/runtime research if CPU/download/device requirements warrant it:**measured inference dominance supports investigating redundancy; exact dense parity/quality is not yet established.
5. **Single-change conventional training controls after evidence/role freeze:**scientifically plausible and cheaper to interpret than another architecture bundle; no predicted gain is established.

## 10. What should be deferred or abandoned?

**Defer:**binary-head/normalization bundles, broad architecture/width/context sweeps, multiscale features, pairing/NMS/confidence routing, mixed-precision/compression sweeps, a deployed ensemble/Max product, and human published-model superiority claims. They need a specific question, comparable cohort, preserved safeguards and resource/latency plan.

**Abandon as rationales, not necessarily techniques:**“three seeds are independent biology”; “unmatched means false”; “consensus fixes truth”; “all shared failures saw long context”; “single softmax necessarily makes independent threshold decisions invalid”; “batch both strands gives free2×compute”; “exact deduplication proves no homology”; “top-k alone makes literature comparisons fair”; and “a dense readout replacement preserves current weights exactly.” These claims are unsupported or incorrect.

Do not abandon long context merely because a threshold failed, nor adopt an outcome-rescued threshold merely because ranking improved. Keep both observations and safeguards.

## 11. Does B01–B03 remain appropriate?

**The single-variable screen→one data contrast→paired confirmation structure remains sensible. Its immediate priority and evidence interpretation need revision before authorization.** Recommend an explicit evidence/role freeze and discrepancy-adjudication decision before B01, not automatic training first. This report recommends changes; it does not edit/execute the roadmap or relax gates.

- **B01:**at most the already proposed isolated normalization/decay/regularization controls after common roles/sequence freeze; no combined binary heads+normalization or activation-order change.
- **B02:**at most one conditional contrast: re-mine the same12,000 capped background slots with the current v006 miner rather than the historical residual, holding class/source/motif counts, spatial caps, eligibility and update budget fixed. Existing X discrepancies cannot become training labels. Annotation uncertainty and exact control provenance must be preserved. Otherwise skip. More ratios/mining rounds/focal/near-site sweeps are not authorized by this recommendation.
- **B03:**paired seeds/regions with prospective new-fit outcome freeze; call it development confirmation, not independent biological validation. If the target is an independent release claim, a credible independent source must exist before that claim—not be fabricated by renaming the assessment panel.

D. rerio remains a provenance/preflight-only **candidate cross-species** reserve with no recorded model predictions, subject to a task-specific freeze/access audit. It is not a replacement C. elegans test. Arabidopsis is another unmodeled domain, not interchangeable same-species evidence. Neither was consumed here.

## 12. What decisions/data/resources are needed from the user?

1. **Target and claim:**C. elegans local scanner, cross-species tool, or eventual human comparative benchmark? These are different data projects.
2. **C. elegans original provenance:**provider/accession/download history and annotation release if recoverable; otherwise explicitly accept the local-reference-only identity limitation.
3. **Independent evidence:**previously unconsulted same-species reference/annotation or independent assay/junction evidence, acquisition/access history, biological grouping/homology information and coordinate compatibility. Orthogonal evidence is particularly valuable for the214 shared discrepancies; another copy/crop of the same annotation cannot settle them.
4. **Validation governance:**which candidate resources must remain sealed, who controls access, and what frozen claim they can support. A user-supplied claim of “unused” needs exposure history, not just missing model files.
5. **Deployment budgets/devices:**required browsers, mobile/desktop, maximum sequence length, acceptable CPU wait, cold download size and whether cross-origin isolation/worker hosting is available. GPU success here does not decide these product constraints.
6. **Next authorization:**approve/revise evidence-first priorities and a narrowly frozen next study; no B-stage execution is implied by this assessment.

Artifact portability, correctness tests, exposed-development reporting and runtime smoke tests can proceed without new biological data. Independent accuracy/specificity, biological probability, human superiority and clinical claims cannot.

## 13. One additional five-hour session: what first and why?

**Prioritize an evidence/decision session, not another fit sweep.** Before it starts, request recoverable provenance/access records and any orthogonal annotation/junction evidence. First freeze target/claims and reserve roles without opening test outcomes; package a portable identity/path/environment manifest. Then adjudicate a prospectively specified sample of the shared discrepancies against genuinely independent available evidence, including controls from annotated/recovered and unmatched/nonshared populations to avoid selecting only dramatic examples.

If no orthogonal resource is supplied, do not spend five hours speculating about labels. A useful bounded fallback is a predeclared same-site replay of verified short and long saved scores, with common eligibility, frozen policies and matched-ranking diagnostics, to ask whether *actually supplied* context explains some shared320nt misses. This is a recommended new authorization, not performed here or a causal isolation of context/depth/readout. Finish by freezing one next discriminating comparison or a justified skip. Its value is narrowing the cause of systematic limitations before spending substantially more compute.

## Ranked priorities

Efforts are planning estimates, not promises or approved budgets; acquisition time is separate.

|Rank|Research question|Supporting evidence|Expected value|Estimated effort|Prerequisites|Confidence|
|---:|---|---|---|---|---|---|
|1|What independent same-species claim can we defensibly test, and with what provenance/access controls?|All I–IV/X/V roles exposed/trained; unknown annotation release; only cross-species candidates remain.|Very high: enables interpretable future decisions/release claims.|2–5h design/packaging; acquiring evidence unknown.|User target, access history, candidate evidence.|High|
|2|Which shared disagreements survive independent annotation/assay adjudication?|114 shared misses,100 shared calls; mean3 barely changes them; canonical majority.|Very high: separates label uncertainty from meaningful model failures.|3–5h focused pilot if evidence exists; broader curation longer.|Orthogonal compatible evidence, preregistered case/control sample.|High for value; cause unknown|
|3|Do verified long-model scores recover the same320nt shared misses, beyond threshold effects?|96/114 have long context available but v006 saw320nt; aggregate long ranking gains.|High diagnostic value; narrows representation/context questions without fits.|1–3h saved-score study.|Separate authorization, matched identities/eligibility, predeclared metrics.|High for value; mechanistic conclusion limited|
|4|Can prospective calibration/region transfer be evaluated without outcome rescue?|Exact473→451 acceptor loss and17/22 net losses in one region; tune-transfer alternatives failed.|High: ranking gains need a reliable policy.|2–5h design/replay, new evidence may take longer.|Common future-fit roles, frozen procedures/targets, no safeguard relaxation.|High|
|5|Does refreshing current-model hardness in the same capped12,000 background slots help?|v006 mining's large historical benefit; shared canonical calls; existing near-site negatives already present.|Medium–high, conditional single data contrast.|Up to4h B02 proposal, not yet approved.|Evidence freeze, annotation uncertainty, matched budgets/quotas/control.|Moderate|
|6|Does normalization alone improve the current baseline/stability?|Conventional untested control; no measured remedy established.|Medium; interpretable conventional baseline.|Up to4h B01 proposal, not yet approved.|Foundation review, frozen B01–B03 roles/sequence, exact control.|Moderate|
|7|Can redundant inference be reduced while preserving required quality/coverage?|Forward/session work dominates; CPU10kb~11s browser; mean readout blocks simple exact conversion.|High if CPU/low-end targets demand it; lower urgency on measured WebGPU.|2–5h focused efficiency design/prototype later; training redesign longer.|Explicit device/latency budget; separate parity/quality plan.|High for bottleneck, moderate for solution|
|8|How portable is browser execution and what is true cold/memory cost?|Chrome WebGPU1.75s; runtime~6.07MB gzip; other devices/cold/GPU peak unknown.|Medium–high for deployment planning, not model selection.|2–5h/device matrix pilot.|User browser/device/hosting budgets; local devices.|High|
|9|Do compression, ensemble, binary heads or multiscale features improve a qualified scanner?|Mean3 improves ranking but fails safeguards; others untested or domain-specific capability leads.|Uncertain; defer broad sweeps.|Several separately bounded studies.|Resolve higher-priority evidence/cost questions and freeze one contrast.|High confidence in deferral|

## Independent reassessment of the original Opus proposals

Classification concerns the stated proposal/claim, not whether it is standard elsewhere. “Supported” does not authorize implementation. Major proposals and mechanistic assertions are separated where needed.

|Proposal/claim|Classification|Assessment after F01–F04|
|---|---|---|
|Normalization alone reduces seed instability|**Still plausible**|Not tested; seed/regional/calibration effects are not causally separated. Conventional controlled question, not proven fix.|
|Post-add ReLU means residual branch can only add signal|**Contradicted**|The second convolution is signed and can subtract before the final ReLU. Identity-path nonlinearity is real; “only add” is not. No pre-activation change tested.|
|Independent binary heads needed for mouse dual-role labels|**Supported** as a representation concern|Existing exclusive-class audit cannot represent19 dual-role anchors. Multiple possible representations exist; no automatic architecture authorization.|
|Independent thresholding is inherently inconsistent with a3-way softmax; binary heads likely explain every recall failure|**Contradicted** as necessity; remedy **still plausible**|Thresholding class marginals is mathematically legitimate for mutually exclusive classes. Coupling exists, but does not identify the cause of calibration transfer. No C. elegans physical dual-label conflict found.|
|Bundle binary heads+normalization as a clean first experiment|**Premature**|Changes two mechanisms and prevents attribution; current plans correctly isolate variables.|
|Negative distribution/mining is promising|**Supported** as a research lead|v006 demonstrated strong mining benefit and audit confirms prevalence/source differences; no evidence that simply matching scan priors is optimal.|
|More/current-model mining or changed negative ratios/focal loss will help|**Still plausible**, ratio/focal sweeps **premature**|One conditional fixed-slot refreshed-miner contrast is defensible. Current set already has27,106 none rows within160nt; “no near negatives” is false. Focal loss can act on hard examples even in balanced data; “nothing to do” was not a valid explanation of its prior failure.|
|v005 dense accuracy result is confounded|**Supported**|Readout, positive exposure and update budgets changed; does not isolate inference format as the cause. Historical verdict remains unchanged.|
|Dense/shared computation is the main runtime opportunity|**Supported** as an efficiency hypothesis|Native/browser profiling measures inference dominance. Exact speed/quality gains of a rewrite remain untested.|
|Sliding box mean preserves existing scanner/parity and solves short-query coverage|**Premature**|Changing padded/global features changes the learned function; it is model research requiring matched quality/coverage checks, not an exact weight-preserving rewrite. No implementation here.|
|Both strands in one pass provide free2×compute reduction|**Contradicted**|Batching may reduce dispatch overhead; both orientations still require computation absent a proven equivariance/reuse method.|
|ONNX/browser should be checked early|**Supported and completed narrowly**|Same graph exports/checks/runs on local native ORT, Chrome WASM and actual WebGPU. No broad-device conclusion.|
|Mixed precision gives straightforward~2×MPS/WebGPU throughput|**Not yet assessed**|fp16 feature availability is not a measured speedup or quality guarantee. No dtype change/quantization tested.|
|Python slicing/encoding may dominate|**Contradicted for this measured setup**|Native encoding~4% MPS replay; browser~7% GPU/~0.4% WASM; forward/session work dominates.|
|Post-hoc pairing/junction model addresses unmatched calls|**Still plausible / premature**|No verified false-positive identities or general intron-pairing truth; trans-splicing/annotation scope matter. Do not discard unpaired calls as known errors.|
|Confidence cascade gets long-model quality at~1% cost|**Premature**|No evidence the short top1% contains the needed long-model rescues; routing can lose recall and mixes score scales.|
|Multiscale features / wider normalized long model|**Not yet assessed; defer**|Capacity, normalization, depth and context mechanisms are not isolated; current evidence does not prove capacity is the bottleneck.|
|Long-context gain is a regional composition prior|**Still plausible**|Aggregate gains are real; mean/readout/RF/depth/context remain confounded. No causal ablation here.|
|LR schedule, decay, smoothing, clipping, EMA/SWA improve baseline|**Still plausible**|Untested. Earlier selected checkpoints do not prove LR stagnation; confident annotation-unmatched calls do not establish miscalibrated biological probability. Isolate one change.|
|Existing-seed ensemble is cheap/free and resolves seed noise|**Supported only as diagnostic gain; contradicted as a sufficient/free remedy**|F02 measured average gains but shared misses/calls persist and safeguards fail; complete ensemble latency remains unmeasured.|
|Separate ranking/calibration/stability gates; quantify transfer|**Supported**|F01 exact replay shows why distinctions matter. Do not widen safeguards after outcomes or replace frozen-policy validation with matched-operating-point diagnostics.|
|Three seeds support thin uncertainty; add biological/block-aware evidence|**Supported with limits**|More seeds do not create new regions. New paired uncertainty methods need defensible biological units; no genome-wide interval from these three blocks.|
|Add top-k to enable published comparisons|**Supported as a metric; insufficient for comparability**|F01 implemented deterministic masked top-k. Species/cohort/split/annotation/mask comparability is still missing.|
|NMS will address dominant near-site shared errors|**Not supported for the stated shared-call explanation**|0/100 shared unmatched calls within2nt, only4 within40nt of known same-strand sites. Other NMS effects untested; defer policy change.|
|Chromosome/exact separation leaves possible homology leakage|**Supported as an unresolved concern**|No approximate-homology evidence. Claiming every absolute metric is optimistic by a measured amount, or relative comparisons are unaffected, goes beyond current evidence.|
|SpliceAI/SPLAM superiority is undefined without human benchmark/protocol|**Supported**|No local human dataset or reproduced comparable baseline. Current nematode development is not evidence of human superiority.|
|Naive RC augmentation/jitter preserve current anchored labels|**Contradicted / caveat supported**|Current inputs are transcript-oriented fixed-anchor windows; naive unchanged-label transforms do not preserve the coordinate/label contract. No augmentation experiment run.|

## Final decision and saved verification

Retain exact [F04 recipe](../experiments/foundation_runtime/recipe.json), model SHA256 `41fbaa119fa9cfc0ad89aa9b49bbf2c821d72bffe18e5d208fc00775b8f8eabc`, original balanced thresholds donor0.9764421582/acceptor0.9899303913, and all original recall profiles. Hybrid and mean3 remain research-only. No historical verdict or numerical safeguard was revised.

F03 independent CSV counts/reference windows/identity/conservation checks passed; focused tests2 passed. F04 provider/identity/parity checks passed; Python focused tests2 and Node assertions passed; application+foundation regression193 passed,140 known warnings,2 subtests in110.38s. F01/F02 completed outputs remained unchanged. Stage completion files bind reports/recipes/results and record zero owned workers/guards; final session verification binds this assessment/progress and confirms cleanup before the deadline.

**Bottom line:**the current scanner can run locally in a real browser on the measured hardware. The next substantial accuracy improvement is not yet attributable to a particular architecture or training recipe. The highest-value next step is to make systematic disagreements and independent evidence interpretable, then authorize one discriminating comparison—not continue incremental experiments without resolving what their measurements can mean.
