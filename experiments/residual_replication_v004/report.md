# Residual replication v004

**Keep the historical residual42 recommendation.** Four fits completed, including
controls with a fixed validation cohort. Both near-boundary sampling quotas failed
at least one annotation-unmatched-call safety check, despite improving F1.

Read **[results.md](results.md)** for the comparisons, decisions, artifact identities,
reproduction commands and limitations. All results use previously consulted
development regions; there is no untouched C. briggsae test set.

The final suite passed 184 tests and two subtests, with 140 upstream warnings.
All owned jobs finished and were cleaned up. No architecture or default changed.
The original design is in `plan.md`; run and recovery records are in `status.md`
and `manifest.json`.
