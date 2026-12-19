# Research progress: beyond the mined-background baseline

This page follows the experiments after v006, in the order they were handed off.
The detailed reports keep the original decisions and numbers; this is the shorter
version of what we tried and what we learned. None of this work changed the
production scanner defaults.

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

## Reading these results

“Assessment” here means an already-exposed development panel, not an untouched
biological test. Annotation-unmatched calls are discrepancies with the reference
annotation, not verified biological mistakes. Data, model weights and large score
arrays stay outside Git; the checked-in code and summaries are not a standalone
reproduction bundle. Completed run paths and clocks must not be reused for a new
experiment.
