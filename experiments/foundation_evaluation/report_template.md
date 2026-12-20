# Four-part predictive scorecard

1. **Ranking:** exact cohort/eligible strand-position IDs, branch/scale, per-class AP and top-k (k=positives, deterministic position/strand tie rule), supported motif strata, denominators; no mixed-branch AP.
2. **Operating point:** tune-only policy path/hash, frozen class/profile thresholds, precision, achieved recall, F1, TP/unmatched, unmatched/genomic kb; eligible and all-annotation recall, exclusions; matched-recall/budget strictly descriptive, never new policy.
3. **Regional/seed stability:** matched roles/cohorts, paired raw deltas, region/seed ranges, leave-one-region-out sensitivity, independent-unit limitations; separate .01 useful gain and .02 recall safeguard, no retrospective gate changes.
4. **Deployment:** complete both-strand request, native coverage/query ends, hardware/backend/precision, synchronized warm repetitions and median, startup separate; replay is not inference latency, MPS is not WebGPU.

End with supported/inconclusive/unavailable claims, exposure/provenance limits, retained incumbent and exact next-stage handoff.
