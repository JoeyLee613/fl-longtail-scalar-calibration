# Source data

This folder contains the aggregated measurements used by the released figures and summaries. Values are percentages unless a column name states otherwise. Each accuracy row is a mean over seeds 7, 8, and 9, with sample standard deviation in the adjacent `_sd` column.

## Files

- `main_results.csv`: primary comparison across FedAvg, FedProx, MOON, FedLC, CCVR, and ASC.
- `calibration_payload.csv`: per-client calibration bytes for every statistic and bit width.
- `ccvr_granularity.csv`: CCVR full-covariance, diagonal, and scalar configurations.
- `asc_granularity.csv`: ASC diagonal and scalar configurations under matched retraining.
- `equal_budget.csv`: ASC and CCVR compared at the same 4-bit scalar payload.
- `bit_width.csv`: 32-bit and 4-bit ASC scalar statistics.
- `uplink_budget.csv`: accuracy at 0 B, approximately 1.5 kB, and full-covariance payloads.
- `sensitivity.csv`: imbalance-factor and Dirichlet-concentration checks.
- `spectral_criteria.csv`: Frobenius-energy fractions discarded by diagonal and isotropic approximations.
- `paired_tests.csv`: paired seed-level differences and t statistics. `significant=1` means `|t| > 4.303` for `n=3` at a two-sided 0.05 level.
- `partition_statistics.csv`: class counts, measured imbalance factors, and tail-class availability.
- `run_manifest_cross_protocol.csv`: seed-level records for the 20-client protocol.
- `run_manifest_zero_upload.csv`: seed-level records for the 0-byte scale-only reference.

## Provenance

The aggregate files are derived from the run logs and result files produced by the code in this repository. The raw logs, HDF5 files, model checkpoints, and generated client partitions are not included. See `docs/DATA.md` for partition construction and `docs/USAGE.md` for regeneration commands.

## Conventions

- `CIFAR-10` and `CIFAR-100` refer to the public datasets.
- `full`, `diagonal`, and `scalar` denote the per-class covariance statistic uploaded by a client.
- `4-bit` and `32-bit` denote the quantisation width of the uploaded statistic.
- `uplink_bytes` is decimal bytes per client per calibration round and excludes model updates.
- An empty cell means that the quantity was not measured or is not applicable.
