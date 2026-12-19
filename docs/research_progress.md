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

## Reading these results

“Assessment” here means an already-exposed development panel, not an untouched
biological test. Annotation-unmatched calls are discrepancies with the reference
annotation, not verified biological mistakes. Data, model weights and large score
arrays stay outside Git; the checked-in code and summaries are not a standalone
reproduction bundle. Completed run paths and clocks must not be reused for a new
experiment.
