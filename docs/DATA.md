# Data and result files

## Public datasets

- CIFAR-10: <https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz>
- CIFAR-100: <https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz>
- Dataset page: <https://www.cs.toronto.edu/~kriz/cifar.html>

The raw archives and generated client partitions are not stored in this repository. The scripts in `baselines/LongTailLib/dataset/` download the data and write per-client partitions.

## Partition construction

The training split follows an exponential long-tailed distribution:

```text
N_k = N_0 * rho^k,   rho = IF^(-1/(K-1))
```

where `IF` is the imbalance factor and `K` is the number of classes. Client partitions use a Dirichlet distribution with concentration `alpha`. The released experiments cover:

| Dataset | Clients | Classes | Train samples | Measured IF | Alpha |
|---|---:|---:|---:|---:|---:|
| CIFAR-10 | 10 | 10 | 11,165 | 90.14 | 0.1 |
| CIFAR-10 | 10 | 10 | 11,164 | 104.19 | 0.5 |
| CIFAR-10 | 20 | 10 | 11,160 | 93.94 | 0.5 |
| CIFAR-10 | 10 | 10 | 12,597 | 52.59 | 0.1 |
| CIFAR-100 | 10 | 100 | 9,801 | 150.67 | 0.1 |

The test sets remain balanced: 1,000 images per CIFAR-10 class and 100 per CIFAR-100 class.

## Aggregate files

All accuracy values are percentages. `mean` and `sd` denote the sample mean and sample standard deviation over seeds 7, 8, and 9. Uplink is decimal bytes per client per calibration round.

| File | Contents |
|---|---|
| `main_results.csv` | Overall, head, middle, and tail accuracy for the primary comparison |
| `calibration_payload.csv` | Per-client calibration payload for each statistic and bit width |
| `ccvr_granularity.csv` | CCVR full, diagonal, and scalar configurations |
| `asc_granularity.csv` | ASC diagonal and scalar configurations |
| `equal_budget.csv` | ASC and CCVR compared at the 4-bit scalar budget |
| `bit_width.csv` | ASC scalar statistics at 32 and 4 bits |
| `uplink_budget.csv` | Accuracy associated with successive uplink budgets |
| `sensitivity.csv` | Imbalance-factor and Dirichlet-concentration checks |
| `spectral_criteria.csv` | Covariance energy discarded by diagonal and isotropic approximations |
| `paired_tests.csv` | Seed-paired differences and t statistics |
| `partition_statistics.csv` | Client, class, sample, and imbalance statistics |
| `run_manifest_cross_protocol.csv` | Seed-level records for the 20-client protocol |
| `run_manifest_zero_upload.csv` | Seed-level records for the 0-byte reference |

The CSV files are aggregated releases. Raw training logs, HDF5 files, checkpoints, and generated partitions are intentionally excluded because they are large and machine-specific. They can be regenerated with the supplied code.

## Metric definitions

- **Overall**: accuracy over the balanced test set.
- **Head / middle / tail**: accuracy over class groups ordered by global training count and split 50% / 30% / 20% by class count.
- **Uplink**: bytes uploaded per client in one calibration round. It covers class statistics only, not model updates.
- **Delta**: percentage-point difference. A positive value means the first named configuration is higher.

## Randomness and tests

The released comparisons use seeds 7, 8, and 9. Paired tests use the seed as the pairing unit (`n=3`), with a two-sided 0.05 critical value of 4.303. The test files include both primary and supplementary comparisons; no multiple-comparison correction is applied.

## Regeneration

See [`USAGE.md`](USAGE.md) for partition generation, training commands, protocol runners, and figure regeneration.
