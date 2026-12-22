# Research progress: beyond the mined-background baseline

This page follows the experiments after v006, in the order they were handed off.
The detailed reports keep the original decisions and numbers; this is the shorter
version of what we tried and what we learned. None of this work changed the
production scanner defaults.

## Where we landed

**Keep v006 as the supported research incumbent. Keep the unchanged hybrid as
our main research challenger, not a replacement scanner.** The later review
accepted a revised research direction; it did not reverse the original failed
gate or authorize deployment. v010 has not started.

| Step | What changed | Where that left us |
| --- | --- | --- |
| v007 screen | Wider backbones and longer real input windows | 1,280 bases looked promising; retain v006 pending repeats |
| v007 confirmation | Paired seeds and a larger training budget | Gains repeated, but seed-101 acceptor recall failed a safeguard |
| v008 | Local attention and pooling at 320 bases | Neither passed the screen; retain v006 |
| v008 continuation | Additional fits, stopped by the user | Incomplete; no confirmation conclusion |
| v009 | Long-context routing with short-context fallback | Better 10 kb results, but not all mandatory gates passed |
| v009b | Calibration-transfer and comparison review | Original calibration retained; hybrid stays research-only |

These are different questions, not a leaderboard. A model can rank sites better
while a particular threshold still misses too many acceptors. It can also improve
a long scan while needing a fallback to cover a short query.

## 1. v007: try a wider backbone and more real context

We compared wider residual networks and 640/1,280-base inputs with a fresh
320-base control. Every model saw the same eligible training rows, so the
comparison did not quietly swap in an easier dataset.

The 1,280-base candidate was the strongest screen: on the development assessment
panels, mean donor/acceptor AP rose by about 5.02 percentage points and mean F1
by 6.24 points. A warm 10 kb scan took about 3.92 seconds on the local Apple M3
MPS setup, versus 1.06 seconds for the control. The trade-off matters: a
1,280-base model cannot score a 1 kb query at all.

That was a useful lead, not enough evidence to replace the incumbent. This
first run had only one training seed for each candidate, so the handoff kept the
v006 mined-background, 32-channel, 320-base residual model.

- [Original screen report](../experiments/standard_residual_v007/report.md)
- [Retained recipe](../experiments/standard_residual_v007/recipe.json)

## 2. v007 confirmation: the gains repeat, but a safeguard fails

A separately authorized continuation added paired seeds 73 and 101 and an
18-epoch seed-42 check. Across the three 12-epoch assessment pairs, the longer
model improved mean AP by 4.27 points and mean F1 by 5.65 points. Training longer
picked the same earlier checkpoints, rather than producing a new improvement.

We still kept v006. On seed 101's selection panel, acceptor recall fell from
83.00% to 80.13%, beyond the predeclared two-point allowance. Better average
scores did not cancel that failure, and thresholds were not adjusted afterward
to make it disappear.

- [Confirmation report](../experiments/standard_residual_v007/confirmation/report.md)
- [Confirmation handoff](../experiments/standard_residual_v007/confirmation/recipe.json)

## 3. v008: test attention and local pooling without changing the input

Next we kept the 320-base backbone and compared local attention and local mean
pooling with the matched no-attention control. Neither candidate passed the
frozen screen. Attention increased acceptor annotation-unmatched calls beyond
the allowance; pooling also fell short of the minimum useful average gain.
Neither was promoted.

The diagnostic tables go beyond a single F1 score: they include achieved recall,
canonical and noncanonical sites, intron/exon lengths, regions and high-scoring
annotation discrepancies. Those breakdowns help explain the results, but they
are not new rules for choosing a winner after seeing the outcomes.

- [Attention/pooling report](../experiments/standard_context_v008/report.md)
- [Unchanged incumbent recipe](../experiments/standard_context_v008/recipe.json)

## 4. v008 continuation: stopped, not confirmed

The follow-up completed the seed-73 control, pooling and attention fits, then
stopped at the user's request. The seed-101 control reached five complete epochs
but did not finish. The planned repeats and frozen assessment were incomplete,
so there is no aggregate confirmation result and no change to the handoff.

The continuation scripts are preserved to explain what ran, not as an instruction
to resume it. Incremental checkpoints and the stop record remain in the ignored
local results directory.

- [Stopped-run report](../experiments/standard_context_v008/confirmation/report.md)

## 5. v009: keep long context where it fits, fall back near query ends

The hybrid uses a real 1,280-base window when one is available, otherwise a real
320-base window, otherwise an explicit unscored position. It does not pad missing
DNA, average the models or switch on a confidence score. This preserves the
short model's coverage, including on 1 kb queries.

Across three seeds, assessment 10 kb mean F1 improved by 4.26 points against the
v006 incumbent. The complete warm request took about 4.01 seconds locally,
compared with 1.02 seconds for v006. Direct-inference checks agreed with saved-score
replay, and boundary/ambiguity tests checked both strands and fallback behavior.
No models were trained in this stage.

The original decision was still to retain v006: mandatory matched-control gates
included a seed-101 acceptor-recall failure. Differences between the v006 and
v007 training cohorts also mean their scanner comparison cannot isolate an
architecture effect. The hybrid remains research-only.

- [Hybrid report](../experiments/standard_hybrid_v009/report.md)
- [Run stages and output index](../experiments/standard_hybrid_v009/README.md)
- [Original retained recipe](../experiments/standard_hybrid_v009/recipe.json)

## 6. v009b: separate better ranking from a reliable operating point

The supplementary review reconstructed the original results and asked whether
calibration or the comparison design explained the rejection. Its classification
was **“accepted with revisions” for the research handoff**, not acceptance of the
hybrid as a supported replacement. The original v009 report and verdict stand.

Three alternative threshold procedures were compared using only held-out tuning
regions to choose a procedure. That choice still favored the original pooled
maximum-F1 calibration. One alternative passed all exposed predictive checks,
but failed the predeclared tuning-transfer checks. Picking it just because its
later results looked better would have been an after-the-fact rescue.

The review also separates three comparisons:

- **A: actual hybrid against v006.** This asks whether the proposed scanner
  improves on the incumbent. All 18 baseline predictive checks passed.
- **B: matched hybrid against its matched short model.** This asks about adding
  long context within the matched cohort. Seventeen of 18 checks passed; the
  seed-101 selection acceptor-recall failure remains.
- **C: actual hybrid against the other cohort's short model.** This is useful
  diagnostic evidence, but not an isolated test of routing. On a 1 kb query,
  each hybrid runs only its own short model, so differences there predate long
  routing. The review proposes reporting C without making it a separate veto;
  this does not remove the failure in B.

The practical lesson is that improved ranking and a stable threshold are not the
same thing. On the seed-101 matched 10 kb selection comparison, the hybrid found
451 of 568 acceptors versus the short model's 473, while producing fewer
annotation-unmatched calls. Its acceptor ranking improved, but its chosen
operating point lost 3.87 recall points. That is still outside the two-point
allowance. A descriptive threshold that looks good on those known outcomes is
not a newly validated calibration policy.

The next proposed study should separate longer input from the wider anchor
receptive field, keep the short fallback and numerical safeguards, and examine
calibration transfer on prospectively separated development data. The amendments
need user review and separate authorization; this commit does not start that
study or change the local plan sheets.

- [Supplementary review](../experiments/standard_hybrid_v009/continuation/report.md)
- [Exact handoff and proposed amendments](../experiments/standard_hybrid_v009/continuation/recipe.json)
- [Supplementary stages and output index](../experiments/standard_hybrid_v009/continuation/README.md)

## Checks for this commit series

The existing code was tested again while preparing these commits; the historical
reports above retain their original test counts and run clocks. Current checks:

- Main regression group, including v005–v009 contracts: **258 passed**, plus two
  subtests. There were 179 warnings, including the known TorchScript/Python 3.14
  compatibility warning.
- Residual confirmation contracts, in a separate process: **3 passed**.
- Supplementary calibration/diagnostic contracts, in a separate process:
  **5 passed**.

Use separate pytest processes for the latter groups. These experiment scripts
use generic module names such as `study` and `run`; collecting every experiment
together can bind the wrong module. The normal application suite remains
`python -m pytest -q tests` as described in the main README. No new training or full
scientific replay was run to prepare the commits, and the old native timings
were not remeasured.

## Reading these results

“Assessment” here means an already-exposed development panel, not an untouched
biological test. Annotation-unmatched calls are discrepancies with the reference
annotation, not verified biological mistakes. Data, model weights and large score
arrays stay outside Git; the checked-in code and summaries are not a standalone
reproduction bundle. Completed run paths and clocks must not be reused for a new
experiment.

## 7. F01/F02: evaluation foundations and shared-error diagnostic

A separately authorized two-stage session completed F01, verified its handoff,
then completed F02 without training, changing defaults or opening locked outcomes.
The historical conclusions above remain unchanged; **retain v006 mined32 seed42**.

F01 verified1,763 inherited identities and exactly reproduced the seed101 matched
10kb selection acceptor result473/568→451/568, unmatched157→94 and regional TP
deltas−17/+1/−6. Deterministic top-k agrees with the better long-context ranking;
the frozen recall safeguard still fails. Ranking, operating point, regional/seed
stability and deployment now have separate reusable scorecard definitions.

F02 averaged existing v006 seeds42/73/101, applying the original threshold
procedure on tune only before frozen evaluation. Assessment mean AP improves
+.015493 and F1+.020511 against mean member metrics; versus representative seed42,
+.008234 AP/+.011823 F1. This is diagnostic, not promotion: acceptor unmatched
102→124 exceeds the10% safeguard and three-model latency is unmeasured.

On10kb assessment,114/1,231 eligible annotations are missed by all three seeds;
100 annotation-unmatched positions are called by all three. Mean3 rescues only4
of those114 misses and retains all100 shared calls. Shared canonical errors with
ample context dominate counts; neither annotation mistakes nor their causal
mechanism has been established. Query-end exclusions remain unscored, not misses.

One independent F02 check found unsupported motif-stratum precision0 instead of
unavailable. The local diagnostic was corrected and tested; pre-fix sources,
outputs and failed check are preserved. Supported metrics/counts/policies did not
change. F01 regression211 passed plus2 subtests, calibration diagnostics5 passed
separately; final F02 application/focused regression189 passed plus2 subtests.

**Next proposed authorization is F03, not executed here**, then F04 and review
before B01. Prospective evidence/data provenance is the main research-decision
limitation; do not rescue calibration on the same exposed panels, relax safeguards
or interpret ensembling as an oracle/latency result.

- [F01 report and handoff](../experiments/foundation_evaluation/report.md)
- [F02 report and handoff](../experiments/foundation_errors/report.md)
- [Consolidated seven-question assessment](foundation_research_assessment.md)

## 8. F03/F04: data audit and actual local-browser feasibility

A separately authorized session completed F03 then F04 without training, changing
original data/weights/defaults or opening locked outcomes. F01/F02 handoffs and the
F03 handoff were verified before proceeding. **Retain v006 mined32 seed42 and its
original policies. Stop for foundation review before B01.** Recommendations below
are not authorization or edits to the B01–B03 roadmap.

F03 verified all six reference-pair hashes and every supplied original/mined/
checkpoint window against the local reference. The mined training set has272,286
rows/271,506 unique320nt contexts; checkpoint validation69,986/69,882. No conflicting
sequence labels, duplicate physical anchors or supported annotation anchors labeled
none were found. Exact matches do not establish approximate-homology independence.
C. elegans provider/annotation-release provenance remains incomplete. I–IV trained,
X repeatedly exposed and V historically opened leave no proven independent local
same-species test. Zebrafish remains a conditional reserved cross-species candidate,
not a substitute C. elegans validation set; its outcomes were not opened.

F02 shared disagreements remain unexplained biologically. A crucial distinction:
96/114 shared assessment misses have1280nt available in their query, but the v006
models **actually received320nt only**. All100 shared unmatched calls are canonical;
none is within2nt of either known same-strand annotated class. Current training
already includes27,106 none rows within160nt of supported boundaries. Neither
consensus nor annotation absence establishes truth; no annotation was corrected.

F04 exported the unchanged model to ONNX and measured actual headless Chrome159
WASM CPU and WebGPU on Apple M3. Fixture score/mask/coordinate/frozen-call parity
passed. Logs confirm all GPU nodes on WebGpuExecutionProvider with CPU fallback
disabled and a non-fallback Metal3 adapter. Warm complete10kb both-strand medians:
native MPS0.950s, native one-thread CPU26.642s, browser WASM10.988s, browser
WebGPU1.748s. One warmup/three repetitions; synthetic inputs, not biological
validation or cross-device guarantees. Forward/session inference dominates request
time; actual browser runtime is6,069,087bytes gzipped versus159,733 for the ONNX
model. CPU responsiveness, other browsers/devices, full cold-WAN startup and isolated
GPU peak RAM remain unmeasured. Only isolated dependency packages were downloaded;
all browser assets were served locally and no sequences/artifacts uploaded.

Focused F03/F04 checks and Node assertions passed; application+foundation regression
**193 passed,140 known warnings,2 subtests** in110.38s. Failed dependency/runner
attempts and initial successful timing outputs are preserved. All owned processes
and browser guards were terminated; final verification/clock hashes are saved.

The consolidated assessment recommends evidence/provenance/role decisions and
orthogonal adjudication of shared disagreements before substantial new fits. A
later single-variable training control remains plausible; the only conditional
B02 contrast is refreshing the same capped12,000 background slots with the current
miner, otherwise skip. No evidence identifies a particular architecture/training
recipe as the next cure, and no B-stage was begun.

- [F03 report and handoff](../experiments/foundation_data/report.md)
- [F03 resource/role ledger](../experiments/foundation_data/role_exposure_ledger.md)
- [F04 report and handoff](../experiments/foundation_runtime/report.md)
- [Fresh local replay instructions](../experiments/foundation_runtime/manual_reproduction.md)
- [Final thirteen-question F01–F04 assessment and Opus reassessment](foundation_final_assessment.md)

## 9. R01: source continuity and same-site saved-score replay

**Retain v006 mined32 seed42 and its original policies; skip baseline training by
default.** The named splice-finder FASTA/GFF3 are byte-identical to the local
C. elegans references. Its README reports NCBI WBcel235 GCF_000002985.6, but the
upstream annotation release and original acquisition record remain unknown.

Exact identity joins reproduce the114 shared v006 misses and100 shared unmatched
calls. Of these,96 misses and83 calls are long-context eligible; v006 itself saw
only320nt. Long models recover32/41/35 of those96 misses across seeds42/73/101,
but lose40/45/57 annotations called by the matched short models across the full
common population. Better ranking and net gains do not imply universal recovery,
a causal effect of context alone, correct labels or independent validation.

R01 preserves the failed historical recall safeguard, freezes conditional
B01–B03 roles/access order and records the missing evidence instead of fitting
replacements. No new inference, training, reserve access or next stage occurred.
Owner review and a separately authorized one-species G01 feasibility review are
next; W01 remains independent. A better C. elegans score is not a prerequisite.

- [R01 report, limitations and reproduction](../experiments/research_bridge/report.md)
- [Portable identity manifest](../experiments/research_bridge/provenance.json)
- [Conditional development role freeze](../experiments/research_bridge/roles.json)
