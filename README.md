# Federated Long-Tailed Calibration with Scalar Class Statistics

This repository contains a compact implementation of **Aligned Scalar Calibration (ASC)** for federated long-tailed classification, together with matched CCVR baselines, aggregated experimental data, and scripts that regenerate the released figures.

ASC replaces a per-class full covariance with a quantised scalar variance while retaining class means and counts. The code supports full, diagonal, and scalar statistics, so the communication–accuracy relationship can be measured under a common calibration pipeline.

## What is included

- Federated training and post-hoc calibration code.
- FedAvg, FedProx, MOON, FedLC, CCVR, and ASC implementations.
- Aggregated source data for all released comparisons.
- Per-run manifests for the 20-client and zero-uplink protocols.
- Scripts for data preparation, training, analysis, and figure generation.

## Key measurements

- On CIFAR-10, ASC uses **1,405 bytes per client per calibration round**, compared with **1,326,280 bytes** for 32-bit full covariance: a **944-fold** reduction in calibration uplink.
- Tail accuracy is **6.42** and **3.23** percentage points higher than the full-covariance default on CIFAR-10 and CIFAR-100, respectively.
- Reducing scalar statistics from 32 bits to 4 bits produces no measurable accuracy change in the two evaluated protocols.
- Under the 20-client protocol, the first **1.5 kB** of client statistics accounts for most of the measured gain; increasing the payload to full covariance adds little overall accuracy and reduces tail accuracy.

The CSV files include overall, head, middle, and tail accuracy, so both the gains and the associated accuracy changes can be checked directly.

## Repository layout

```text
.
├── baselines/
│   └── LongTailLib/          # minimal FedLTLib runtime used by the experiments
├── code/
│   ├── run_cross_protocol.py # 20-client protocol runner
│   ├── run_zero_upload.py    # 0-byte scale-only reference
│   ├── fl_lt_true.py         # standalone long-tailed federated simulator
│   ├── spectral_criteria.py  # covariance-energy analysis
│   └── make_figures.py       # regenerates both released figures
├── source_data/              # aggregated metrics, tests, and run manifests
├── results/                  # result guide and statistical conventions
├── figures/                  # released PNG figures
├── docs/
│   ├── USAGE.md              # setup and run commands
│   └── DATA.md               # datasets, partitions, and data dictionary
├── requirements.txt
├── THIRD_PARTY_NOTICES.md
└── README.md
```

## Environment

The experiments were run on CPU with Python 3.12.5. Install the frozen dependencies with:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

The reported runs used eight CPU threads. A GPU is optional.

## Quick start

CIFAR-10 and CIFAR-100 are downloaded by the partition scripts.

```bash
cd baselines/LongTailLib/dataset
python generate_Cifar10.py noniid balance dir longtail global 100 0.1 10
```

Run one ASC calibration job:

```bash
cd ../system
python main.py -data Cifar10-IF100-α0.1-global-NC10 \
  -algo ASC -m cnn -fd 256 -gr 40 -ls 5 -nc 10 -jr 1.0 \
  -lr 0.02 -dev cpu -did 0 -seed 7 -eg 10 \
  --asc_gran scalar --asc_bits 4 --asc_num_vr 2000
```

Run the 20-client protocol or the 0-byte reference from the repository root:

```bash
python code/run_cross_protocol.py --dry-run
python code/run_cross_protocol.py

python code/run_zero_upload.py --dry-run
python code/run_zero_upload.py
```

See [`docs/USAGE.md`](docs/USAGE.md) for dataset generation, CCVR commands, output locations, and figure regeneration.

## Data and results

- [`docs/DATA.md`](docs/DATA.md) describes the public datasets, partition construction, seeds, and the CSV data dictionary.
- [`source_data/`](source_data/) contains the aggregated measurements and run manifests.
- [`results/README.md`](results/README.md) documents metrics, units, and statistical conventions.
- [`figures/`](figures/) contains the two released PNG figures.

Raw CIFAR archives, generated client partitions, checkpoints, and HDF5 result files are not included. They can be regenerated with the scripts in `baselines/LongTailLib/dataset/` and `code/`.

## Scope

This is a research code release, not a production federated-learning system. The measured communication ratios cover the calibration-statistic uplink per client per round; they do not include model-update traffic during federated training. The zero-uplink condition is a scale-only reference, not a reproduction of FedNPC. ASC and CCVR share the optimiser, learning rate, epoch count, and warm-start initialisation, but retain their implementation-specific mini-batch sizes.

## Third-party code

`baselines/LongTailLib/` is derived from **FedLTLib: A Comprehensive Benchmark for Federated Long-Tail Learning**, distributed under the MIT License. See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). The ASC server/client path, scalar-statistic accounting, protocol runners, and analysis scripts are original to this repository.

## Contact

GitHub: [@JoeyLee613](https://github.com/JoeyLee613)
