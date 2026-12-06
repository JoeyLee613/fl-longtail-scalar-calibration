# Usage

## 1. Install

From the repository root:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

The reported experiments used Python 3.12.5, PyTorch 2.5.1 (CPU), eight CPU threads, and seeds 7, 8, and 9.

## 2. Generate client partitions

CIFAR-10 and CIFAR-100 are downloaded automatically by the partition scripts. The scripts also accept a pre-downloaded copy under each output directory's `rawdata/` folder.

```bash
cd baselines/LongTailLib/dataset

# 10 clients, IF=100, Dirichlet alpha=0.1
python generate_Cifar10.py noniid balance dir longtail global 100 0.1 10

# 20 clients, IF=100, Dirichlet alpha=0.5
python generate_Cifar10.py noniid balance dir longtail global 100 0.5 20

# CIFAR-100, 10 clients, IF=100, alpha=0.1
python generate_Cifar100.py noniid balance dir longtail global 100 0.1 10

# CIFAR-10, 10 clients, IF=50, alpha=0.1
python generate_Cifar10.py noniid balance dir longtail global 50 0.1 10
```

The output directory is named from the arguments, for example:

```text
Cifar10-IF100-α0.1-global-NC10
Cifar10-IF100-α0.5-global-NC20
Cifar100-IF100-α0.1-global-NC10
```

## 3. Run a single method

Change to the system directory:

```bash
cd baselines/LongTailLib/system
```

### ASC, scalar 4-bit

```bash
python main.py -data Cifar10-IF100-α0.1-global-NC10 \
  -algo ASC -m cnn -fd 256 -gr 40 -ls 5 -nc 10 -jr 1.0 \
  -lr 0.02 -dev cpu -did 0 -seed 7 -eg 10 \
  --asc_gran scalar --asc_bits 4 --asc_num_vr 2000 \
  --asc_head_opt sgd --asc_head_lr 0.001 --asc_head_epochs 10 \
  --asc_head_init global
```

### ASC, diagonal 4-bit

```bash
python main.py -data Cifar10-IF100-α0.1-global-NC10 \
  -algo ASC -m cnn -fd 256 -gr 40 -ls 5 -nc 10 -jr 1.0 \
  -lr 0.02 -dev cpu -did 0 -seed 7 -eg 10 \
  --asc_gran diag --asc_bits 4 --asc_num_vr 2000 \
  --asc_head_opt sgd --asc_head_lr 0.001 --asc_head_epochs 10 \
  --asc_head_init global
```

### CCVR, full covariance 32-bit

```bash
python main.py -data Cifar10-IF100-α0.1-global-NC10 \
  -algo CCVR -m cnn -fd 256 -gr 40 -ls 5 -nc 10 -jr 1.0 \
  -lr 0.02 -dev cpu -did 0 -seed 7 -eg 10 \
  --ccvr_gran full --ccvr_bits 32
```

### CCVR, scalar 4-bit

```bash
python main.py -data Cifar10-IF100-α0.1-global-NC10 \
  -algo CCVR -m cnn -fd 256 -gr 40 -ls 5 -nc 10 -jr 1.0 \
  -lr 0.02 -dev cpu -did 0 -seed 7 -eg 10 \
  --ccvr_gran scalar --ccvr_bits 4
```

Use `-algo FedAvg`, `FedProx`, `MOON`, or `FedLC` for the training-time references.

## 4. Run the protocol scripts

Both scripts operate on the 20-client CIFAR-10 partition with `IF=100` and `alpha=0.5`. Generate it first:

```bash
cd baselines/LongTailLib/dataset
python generate_Cifar10.py noniid balance dir longtail global 100 0.5 20
```

From the repository root:

```bash
# Inspect the planned commands without running them
python code/run_cross_protocol.py --dry-run

# Run all unfinished configurations and seeds
python code/run_cross_protocol.py

# Run the 0-byte scale-only reference
python code/run_zero_upload.py --dry-run
python code/run_zero_upload.py
```

Outputs are written to:

```text
results/runs/cross_protocol/
results/runs/zero_upload/
```

Each run directory contains `config.yaml`, `command.txt`, `stdout.log`, `metrics.json`, and the result file when available. A `manifest.tsv` records run status and seed-level accuracy.

## 5. Regenerate figures

The released figures can be regenerated from the CSV files only:

```bash
python code/make_figures.py
```

Outputs:

```text
figures/head_mid_tail.png
figures/granularity_frontier.png
```

## 6. Spectral analysis

`code/spectral_criteria.py` computes the fraction of covariance energy discarded by diagonal and isotropic approximations. It requires a generated partition and a trained result file:

```bash
python code/spectral_criteria.py --datasets Cifar10-IF100-α0.1-global-NC10
```

Outputs are written under `results/`.

## 7. Common issues

- **Dataset not found**: run the partition script first; `main.py` reads `../dataset/<dataset>/config.json`.
- **CUDA unavailable**: use `-dev cpu`; all released runs used CPU.
- **Long run time**: the 20-client runner starts one process per configuration and seed. Use `--dry-run` first and run subsets with `--only`.
- **Different CPU count**: set `TORCH_THREADS` to control PyTorch threads.
- **Windows console encoding**: use a UTF-8 terminal if directory names containing `α` are displayed incorrectly.
