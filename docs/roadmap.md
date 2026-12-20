# From a command-line experiment to a local research tool

The goal is to let someone paste DNA or one FASTA record, explore candidate sites and export results without sending their sequence to a server. The long-term question is whether this helps with poorly annotated species. **No taxonomic group is supported yet.**

The [CLI](cli.md) works today. The [F01–F04 studies](foundation_final_assessment.md) are complete. The steps below are plans, not completed experiments or release commitments.

## Next three milestones

1. **R01 — Finish the evidence handoff.** Document which source files can be identified, what remains unknown about the annotation release, and which saved results can be compared. Distinguish context actually used from context merely available. Record missing evidence instead of replacing it with a new run. Keep v006 as the development reference.
2. **W01 — Build a local research preview.** Start with one clearly labeled *C. elegans* development model. Show the backend, progress, cancellation and coverage. Distinguish unscored regions, no calls and failures. Let users adjust cutoffs without repeating inference. Export the visible calls with model and policy identifiers and applied settings, not the pasted input. Check keyboard access, local-only network behavior, stale results and CPU fallback. Reject non-finite scores explicitly: the historical F04 tolerance check alone can miss `NaN`. W01 can proceed independently while evidence questions are open.
3. **G01 — Check whether one pilot is feasible.** Inventory existing resources, licensing, provenance, previous use and compatibility. Identify what is missing for a credible transfer claim without inspecting reserved outcomes. A result for one species is not evidence for an entire group. If the necessary evidence is unavailable, keep the preview narrow.

**Review point:** decide what claim is worth pursuing, what evidence is available, and whether any new baseline work would change that decision. Do not make the pilot wait for a better *C. elegans* score.

## Conditional work

| Stage | Decision |
|---|---|
| B01–B03 · Development baseline | Skip by default. Revisit only for a specific unresolved question. If the reference changes, review the pilot plan again before using it. |
| G02–G03 · Transfer and scope | Proceed only with an approved, feasible pilot. Report results and limitations per species. Keep unsupported groups unavailable. |
| v014 · Independent review | Agree on scope, acceptance criteria and authorized evidence before opening any reserve. Reused development panels cannot become independent tests. |
| v015 · Release readiness | Check the exact candidate, policy and interface together, including cold startup, responsiveness, privacy and device limitations. A separate release decision is required. |

Without independent evidence for the stated use, keep the product labeled as a research preview. A successful browser benchmark is not biological validation.

## Learning and longer-term work

Exploring PyTorch is a goal in its own right. Keep learning experiments separate from the release checklist: a useful comparison can end with no change to the product. Revisit context, architecture or runtime changes when a specific question or measured limitation warrants them. **Lite and Max wait until after deployment**, and only if actual use justifies maintaining more than one experience.

For completed work, see the [research history](research_progress.md). For the distinction between reusable code, experiments and local artifacts, see [research records](../experiments/README.md).
