# Results guide

All released metrics are in `source_data/`. This folder documents how to read them; generated run directories are written to `results/runs/` and are not part of the initial release.

## Primary comparison

`source_data/main_results.csv` contains overall, head, middle, and tail accuracy for the training-time references and for CCVR and ASC. It also records the calibration payload for each post-hoc method.

## Granularity and bit width

- `ccvr_granularity.csv` compares full covariance, diagonal covariance, and scalar variance within CCVR.
- `asc_granularity.csv` compares diagonal and scalar statistics within ASC using matched retraining.
- `equal_budget.csv` compares ASC and CCVR at 4-bit scalar granularity.
- `bit_width.csv` compares 32-bit and 4-bit scalar statistics.

## Uplink budget and sensitivity

- `uplink_budget.csv` reports accuracy at 0 B, approximately 1.5 kB, and full-covariance payloads.
- `sensitivity.csv` reports the imbalance-factor and Dirichlet-concentration checks.
- `partition_statistics.csv` records client counts, class counts, measured imbalance factors, and tail-class availability.

## Statistical conventions

- Accuracies are percentages.
- Means and sample standard deviations use seeds 7, 8, and 9.
- Paired tests use the seed as the pairing unit. For `n=3`, the two-sided 0.05 critical value is 4.303.
- Differences are percentage points; a positive value means the first named configuration is higher.
- `uplink_bytes` counts calibration statistics per client per round, not model-update traffic.
- The test files include primary and supplementary comparisons. No multiple-comparison correction is applied.

## Selected measurements

- CIFAR-10 scalar 4-bit payload: **1,405 B**, versus **1,326,280 B** for 32-bit full covariance.
- CIFAR-10 tail accuracy: **51.52%** for ASC scalar 4-bit and **45.10%** for CCVR full 32-bit.
- CIFAR-100 overall / tail accuracy: **29.00% / 8.48%** for ASC scalar 4-bit and **28.08% / 5.25%** for CCVR full 32-bit.
- 20-client protocol: the first **1,485 B** raises overall / tail accuracy from **56.73% / 28.52%** (0 B scale-only) to **61.87% / 55.82%**.

The complete per-configuration values, including overall accuracy and non-significant differences, are retained in the CSV files.
