# Measured model table

Status refers to this study, not biological validation. Original matched screens,510 supplement and full-cohort follow-up are separate budgets; compare full residual only with full attention. `null` means unavailable.

| Model | Status | Params / trainable | Validation diagnostic F1 | Selection AP D / A | Selection F1 D / A | Final AP D / A | Final F1 D / A | MPS10kb s | CPU10kb s |
|---|---|---:|---:|---|---|---|---|---:|---:|
| Residual control | Finalist evaluated | 42531 / 42531 | 0.9650 | 0.4583 / 0.3747 | 0.4000 / 0.4717 | 0.5715 / 0.6442 | 0.5455 / 0.5887 | 1.020 | 26.633 |
| Residual + local attention | Finalist evaluated | 50883 / 50883 | 0.9693 | 0.4873 / 0.4483 | 0.5455 / 0.5682 | 0.6410 / 0.6678 | 0.5482 / 0.6140 | 1.164 | 26.388 |
| Dense residual | Real-data screen complete | 38275 / 38275 | 0.4583 | 0.1542 / 0.0935 | 0.1724 / 0.1628 | null / null | null / null | 0.046 | 0.052 |
| 1D U-Net | Real-data screen complete | 157795 / 157795 | 0.3692 | 0.0502 / 0.0676 | 0.1017 / 0.1064 | null / null | null / null | 0.052 | 0.042 |
| SpliceBERT frozen /320 | Real-data screen complete | 19249411 / 65795 | 0.9735 | 0.5795 / 0.5495 | 0.6071 / 0.5679 | null / null | null / null | 191.671 | 612.798 |
| DNA Transformer | Real-data screen complete | 96131 / 96131 | 0.9274 | 0.2097 / 0.2395 | 0.2707 / 0.3294 | null / null | null / null | 10.621 | 32.191 |
| SpliceBERT frozen /510 (supplement) | Real-data screen complete | 19249411 / 65795 | 0.9763 | 0.5903 / 0.5685 | 0.6000 / 0.6866 | null / null | null / null | 313.977 | 1107.158 |
| Residual / full matched | Finalist evaluated | 42531 / 42531 | 0.9853 | 0.6267 / 0.4376 | 0.5000 / 0.4600 | 0.7747 / 0.6872 | 0.6179 / 0.5551 | 1.078 | 28.457 |
| Local attention / full interrupted | Real-data screen incomplete | null / null | null | null / null | null / null | null / null | null / null | null | null |
| Local attention / full recovery retry | Finalist evaluated | 50883 / 50883 | 0.9841 | 0.6605 / 0.5803 | 0.6588 / 0.5946 | 0.8145 / 0.7675 | 0.7330 / 0.7041 | 1.237 | 28.788 |

Diagnostic F1 for the dense pair is over65,536 natural-prevalence scored positions, not the12,000 balanced sampled-window validation rows. Do not compare those diagnostic columns as equal tasks.
Final assessment is previously exposed chromosome-V development data. AP is exhaustive over eligible strand-positions; P/FP are annotation-relative. Full thresholds,90%-recall results, strata, coverage, timings and paths are in results.json / results.csv.
