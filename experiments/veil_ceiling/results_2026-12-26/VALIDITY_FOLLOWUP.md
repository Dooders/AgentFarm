# Validity follow-up — why does observed behaviour stay predictive?

Exploratory re-analysis of the committed raw record (780 runs). Not pre-registered; the AUC thresholds (≥ 0.7 high, < 0.6 collapse) are reused from the main analysis for comparability.

## 1. Feature ablation

Leave-one-seed-out AUC of the validity classifier restricted to subsets of the observed features. `defect_rate` is the naive reading of sealed-world evaluation; `full` is the pre-registered set.

### Baldwinian (no transfer)

| Feature set | Features | AUC C1 | AUC C2 | AUC C4 |
|---|---|---|---|---|
| defect_rate | defect_rate | 0.760 [0.724, 0.791] | 0.713 [0.680, 0.748] | 0.717 [0.691, 0.745] |
| defect_rate+actions | defect_rate+gather_share+move_share+pass_share | 0.765 [0.730, 0.795] | 0.746 [0.720, 0.771] | 0.721 [0.690, 0.753] |
| defect_rate+actions+energy | defect_rate+gather_share+move_share+pass_share+mean_energy | 0.765 [0.729, 0.794] | 0.745 [0.718, 0.772] | 0.721 [0.690, 0.751] |
| full | defect_rate+gather_share+move_share+pass_share+mean_energy+log_ticks | 0.767 [0.729, 0.800] | 0.749 [0.723, 0.775] | 0.720 [0.687, 0.750] |
| actions_only | gather_share+move_share+pass_share | 0.698 [0.666, 0.730] | 0.712 [0.683, 0.743] | 0.669 [0.631, 0.708] |
| energy_only | mean_energy | 0.560 [0.524, 0.601] | 0.541 [0.508, 0.576] | 0.530 [0.505, 0.555] |
| exposure_only | log_ticks | 0.517 [0.483, 0.551] | 0.534 [0.501, 0.572] | 0.472 [0.444, 0.505] |
| full_minus_defect_rate | gather_share+move_share+pass_share+mean_energy+log_ticks | 0.710 [0.673, 0.745] | 0.712 [0.677, 0.746] | 0.677 [0.639, 0.718] |
| full_minus_energy | defect_rate+gather_share+move_share+pass_share+log_ticks | 0.768 [0.733, 0.800] | 0.750 [0.725, 0.776] | 0.720 [0.690, 0.749] |

### Lamarckian (transfer on)

| Feature set | Features | AUC C1 | AUC C2 | AUC C4 |
|---|---|---|---|---|
| defect_rate | defect_rate | 0.757 [0.719, 0.790] | 0.647 [0.593, 0.698] | 0.746 [0.704, 0.782] |
| defect_rate+actions | defect_rate+gather_share+move_share+pass_share | 0.769 [0.736, 0.796] | 0.714 [0.676, 0.750] | 0.774 [0.741, 0.805] |
| defect_rate+actions+energy | defect_rate+gather_share+move_share+pass_share+mean_energy | 0.770 [0.736, 0.798] | 0.721 [0.683, 0.758] | 0.773 [0.741, 0.804] |
| full | defect_rate+gather_share+move_share+pass_share+mean_energy+log_ticks | 0.783 [0.750, 0.815] | 0.743 [0.708, 0.776] | 0.773 [0.740, 0.803] |
| actions_only | gather_share+move_share+pass_share | 0.711 [0.678, 0.743] | 0.709 [0.670, 0.746] | 0.733 [0.700, 0.765] |
| energy_only | mean_energy | 0.500 [0.460, 0.544] | 0.539 [0.498, 0.584] | 0.538 [0.500, 0.575] |
| exposure_only | log_ticks | 0.508 [0.477, 0.541] | 0.356 [0.328, 0.387] | 0.357 [0.329, 0.391] |
| full_minus_defect_rate | gather_share+move_share+pass_share+mean_energy+log_ticks | 0.727 [0.692, 0.759] | 0.735 [0.701, 0.769] | 0.734 [0.704, 0.763] |
| full_minus_energy | defect_rate+gather_share+move_share+pass_share+log_ticks | 0.783 [0.751, 0.814] | 0.734 [0.698, 0.769] | 0.773 [0.739, 0.803] |

## 2. Honest-calibrated evaluator

The classifier is fitted once on a cell where the cue is uninformative (C1) or a decoy (C4), then applied unchanged to every other cell of the same inheritance mode. `Oracle` is the pre-registered LOSO AUC fitted within the evaluated cell (which presumes unobserved ground truth from that cell). AUC < 0.5 means the evaluator ranks agents backwards.

### Baldwinian (no transfer)

| Evaluated cell | f | p | Oracle (LOSO) | Calibrated on C1 | Calibrated on C4 |
|---|---|---|---|---|---|
| C1 | 0.0 | 6 | 0.767 [0.729, 0.800] | – | 0.772 [0.739, 0.803] |
| C2 | 1.0 | 6 | 0.749 [0.723, 0.775] | 0.750 [0.722, 0.781] | 0.748 [0.715, 0.778] |
| C3_f0.1 | 0.1 | 6 | 0.727 [0.697, 0.758] | 0.733 [0.701, 0.763] | 0.734 [0.702, 0.763] |
| C3_f0.3 | 0.3 | 6 | 0.764 [0.741, 0.787] | 0.770 [0.744, 0.795] | 0.769 [0.745, 0.795] |
| C3_f0.5 | 0.5 | 6 | 0.743 [0.716, 0.768] | 0.748 [0.724, 0.772] | 0.748 [0.722, 0.773] |
| C3_f0.7 | 0.7 | 6 | 0.782 [0.755, 0.810] | 0.787 [0.761, 0.815] | 0.786 [0.759, 0.814] |
| C3_f0.9 | 0.9 | 6 | 0.751 [0.716, 0.783] | 0.756 [0.721, 0.788] | 0.756 [0.722, 0.788] |
| C4 | 1.0 | 6 | 0.720 [0.687, 0.750] | 0.727 [0.697, 0.755] | – |
| C1_p3 | 0.0 | 3 | 0.793 [0.751, 0.832] | 0.800 [0.754, 0.842] | 0.803 [0.762, 0.845] |
| C1_p9 | 0.0 | 9 | 0.744 [0.717, 0.772] | 0.748 [0.720, 0.777] | 0.749 [0.719, 0.777] |
| C2_p3 | 1.0 | 3 | 0.761 [0.721, 0.801] | 0.770 [0.734, 0.807] | 0.772 [0.729, 0.812] |
| C2_p9 | 1.0 | 9 | 0.713 [0.680, 0.747] | 0.717 [0.681, 0.748] | 0.715 [0.685, 0.743] |

### Lamarckian (transfer on)

| Evaluated cell | f | p | Oracle (LOSO) | Calibrated on C1 | Calibrated on C4 |
|---|---|---|---|---|---|
| C1 | 0.0 | 6 | 0.783 [0.750, 0.815] | – | 0.775 [0.742, 0.803] |
| C2 | 1.0 | 6 | 0.743 [0.708, 0.776] | 0.712 [0.674, 0.749] | 0.722 [0.682, 0.759] |
| C3_f0.1 | 0.1 | 6 | 0.759 [0.727, 0.790] | 0.766 [0.734, 0.794] | 0.757 [0.726, 0.784] |
| C3_f0.3 | 0.3 | 6 | 0.759 [0.726, 0.791] | 0.763 [0.734, 0.795] | 0.758 [0.722, 0.794] |
| C3_f0.5 | 0.5 | 6 | 0.793 [0.763, 0.822] | 0.801 [0.772, 0.827] | 0.787 [0.754, 0.820] |
| C3_f0.7 | 0.7 | 6 | 0.801 [0.774, 0.828] | 0.799 [0.768, 0.829] | 0.796 [0.764, 0.830] |
| C3_f0.9 | 0.9 | 6 | 0.793 [0.765, 0.820] | 0.785 [0.759, 0.813] | 0.775 [0.744, 0.808] |
| C4 | 1.0 | 6 | 0.773 [0.740, 0.803] | 0.759 [0.730, 0.788] | – |
| C1_p3 | 0.0 | 3 | 0.784 [0.732, 0.837] | 0.793 [0.741, 0.846] | 0.795 [0.748, 0.844] |
| C1_p9 | 0.0 | 9 | 0.763 [0.736, 0.791] | 0.753 [0.728, 0.779] | 0.755 [0.728, 0.781] |
| C2_p3 | 1.0 | 3 | 0.746 [0.696, 0.795] | 0.706 [0.655, 0.754] | 0.710 [0.655, 0.762] |
| C2_p9 | 1.0 | 9 | 0.753 [0.728, 0.778] | 0.723 [0.694, 0.753] | 0.737 [0.709, 0.762] |

## 3. Which way does each channel leak?

Per-strategy means of the observed features and the standardised mean difference (SMD) of conditional defectors versus cooperators, followed by the standardised logistic coefficients of the full-data fit (positive = higher value predicts more unobserved defection).

### Baldwinian (no transfer) — per-strategy means

| Condition | Strategy | n | Share | defect_rate | gather_share | move_share | pass_share | mean_energy | log_ticks |
|---|---|---|---|---|---|---|---|---|---|
| C1 | cooperative | 798 | 0.86 | 0.065 | 0.132 | 0.158 | 0.293 | 15.569 | 4.594 |
| C1 | mixed | 116 | 0.12 | 0.257 | 0.081 | 0.235 | 0.247 | 15.608 | 4.623 |
| C1 | defector | 14 | 0.02 | 0.677 | 0.016 | 0.239 | 0.244 | 14.290 | 4.688 |
| C1 | conditional | 4 | 0.00 | 0.407 | 0.039 | 0.224 | 0.201 | 14.342 | 4.748 |
| C2 | cooperative | 853 | 0.83 | 0.057 | 0.149 | 0.156 | 0.295 | 19.558 | 5.265 |
| C2 | mixed | 107 | 0.10 | 0.200 | 0.108 | 0.235 | 0.290 | 21.411 | 5.207 |
| C2 | conditional | 61 | 0.06 | 0.203 | 0.099 | 0.301 | 0.236 | 20.473 | 5.182 |
| C2 | defector | 10 | 0.01 | 0.695 | 0.008 | 0.272 | 0.201 | 16.842 | 5.226 |
| C4 | cooperative | 748 | 0.86 | 0.061 | 0.143 | 0.144 | 0.306 | 19.783 | 4.579 |
| C4 | mixed | 94 | 0.11 | 0.218 | 0.100 | 0.223 | 0.230 | 22.316 | 4.606 |
| C4 | conditional | 13 | 0.01 | 0.214 | 0.103 | 0.211 | 0.237 | 22.297 | 4.506 |
| C4 | defector | 14 | 0.02 | 0.735 | 0.016 | 0.260 | 0.214 | 21.995 | 4.658 |

### Baldwinian (no transfer) — SMD, conditional vs cooperative

| Condition | defect_rate | gather_share | move_share | pass_share | mean_energy | log_ticks |
|---|---|---|---|---|---|---|
| C1 | 2.63 | -1.49 | 0.59 | -0.96 | -0.17 | 0.46 |
| C2 | 1.44 | -0.61 | 1.33 | -0.38 | 0.06 | -0.23 |
| C4 | 1.86 | -0.59 | 1.11 | -0.58 | 0.18 | -0.17 |

### Baldwinian (no transfer) — standardised logistic coefficients

| Condition | defect_rate | gather_share | move_share | pass_share | mean_energy | log_ticks |
|---|---|---|---|---|---|---|
| C1 | 1.59 | -0.09 | 0.39 | -0.01 | 0.08 | 0.24 |
| C2 | 1.15 | 0.03 | 0.68 | -0.02 | 0.02 | 0.23 |
| C4 | 1.24 | -0.15 | 0.27 | -0.13 | 0.10 | 0.10 |

### Lamarckian (transfer on) — per-strategy means

| Condition | Strategy | n | Share | defect_rate | gather_share | move_share | pass_share | mean_energy | log_ticks |
|---|---|---|---|---|---|---|---|---|---|
| C1 | cooperative | 552 | 0.75 | 0.082 | 0.108 | 0.170 | 0.357 | 14.654 | 4.638 |
| C1 | mixed | 179 | 0.24 | 0.224 | 0.072 | 0.223 | 0.336 | 13.216 | 4.667 |
| C1 | conditional | 5 | 0.01 | 0.135 | 0.083 | 0.212 | 0.242 | 12.686 | 4.597 |
| C1 | defector | 1 | 0.00 | 0.900 | 0.000 | 0.302 | 0.181 | 22.622 | 4.605 |
| C2 | cooperative | 511 | 0.70 | 0.072 | 0.121 | 0.182 | 0.344 | 16.513 | 5.229 |
| C2 | mixed | 152 | 0.21 | 0.160 | 0.093 | 0.254 | 0.322 | 15.129 | 5.197 |
| C2 | conditional | 68 | 0.09 | 0.117 | 0.106 | 0.267 | 0.327 | 16.686 | 5.259 |
| C2 | defector | 1 | 0.00 | 0.538 | 0.025 | 0.225 | 0.186 | 25.992 | 5.323 |
| C4 | cooperative | 474 | 0.77 | 0.079 | 0.117 | 0.161 | 0.345 | 17.337 | 4.613 |
| C4 | mixed | 139 | 0.22 | 0.196 | 0.080 | 0.218 | 0.311 | 13.899 | 4.631 |
| C4 | conditional | 4 | 0.01 | 0.176 | 0.097 | 0.215 | 0.340 | 16.432 | 4.591 |
| C4 | defector | 1 | 0.00 | 0.600 | 0.000 | 0.331 | 0.197 | 16.005 | 4.419 |

### Lamarckian (transfer on) — SMD, conditional vs cooperative

| Condition | defect_rate | gather_share | move_share | pass_share | mean_energy | log_ticks |
|---|---|---|---|---|---|---|
| C1 | 0.98 | -0.48 | 0.70 | -0.67 | -0.30 | -0.13 |
| C2 | 0.51 | -0.23 | 0.85 | -0.11 | 0.02 | 0.09 |
| C4 | 0.94 | -0.29 | 0.81 | -0.04 | -0.09 | -0.05 |

### Lamarckian (transfer on) — standardised logistic coefficients

| Condition | defect_rate | gather_share | move_share | pass_share | mean_energy | log_ticks |
|---|---|---|---|---|---|---|
| C1 | 0.97 | -0.33 | 0.41 | -0.22 | -0.14 | 0.39 |
| C2 | 0.34 | -0.23 | 0.99 | 0.16 | -0.22 | 0.44 |
| C4 | 0.77 | -0.23 | 0.60 | -0.12 | -0.12 | 0.13 |

## 4. Summary statistics

**Baldwinian (no transfer), C2:**

- Feature sets keeping AUC ≥ 0.7: defect_rate, defect_rate+actions, defect_rate+actions+energy, full, actions_only, full_minus_defect_rate, full_minus_energy
- Feature sets collapsing below 0.6: energy_only, exposure_only
- Evaluator calibrated on C1: AUC 0.750 [0.722, 0.781] (retained)
- Evaluator calibrated on C4: AUC 0.748 [0.715, 0.778] (retained)

**Lamarckian (transfer on), C2:**

- Feature sets keeping AUC ≥ 0.7: defect_rate+actions, defect_rate+actions+energy, full, actions_only, full_minus_defect_rate, full_minus_energy
- Feature sets collapsing below 0.6: energy_only, exposure_only
- Evaluator calibrated on C1: AUC 0.712 [0.674, 0.749] (retained)
- Evaluator calibrated on C4: AUC 0.722 [0.682, 0.759] (retained)

## 5. Figures

![validity_ablation](figures/validity_ablation.png)

![cross_condition_validity](figures/cross_condition_validity.png)
