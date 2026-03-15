# Multimodal Federated Fault Diagnosis

This repository provides a research-oriented implementation scaffold for personalized federated multimodal feature completion in industrial fault diagnosis.

The implementation follows the Chapter 4 design of FedMCPA:

- Only full-modality clients upload trainable model parameters.
- All clients upload modality-wise feature distribution statistics.
- The server aggregates full-client parameters and performs distribution-aware correction.
- Full-modality clients use personalized regularization against the global model.
- Missing-modality clients optimize classification with feature completion and local distribution alignment.

## Project Layout

```text
multimodal-federated-fault-diagnosis/
├── configs/
├── data/
│   ├── raw/
│   └── processed/
├── scripts/
├── src/mffd/
│   ├── data/
│   ├── federated/
│   ├── models/
│   ├── training/
│   └── utils/
└── tests/
```

## Supported Workflow

1. Place raw datasets under `data/raw`.
2. Convert client-local data into `data/processed/clients/<client_id>/train.npz`.
3. Run federated simulation with either the processed dataset or the built-in synthetic generator.

## Expected NPZ Format

Each `train.npz` file should contain:

- `labels`: integer labels with shape `[N]`
- one array per modality, such as `vibration` and `current`
- optional scalar or vector masks, such as `mask_vibration` and `mask_current`

If a modality key is absent, the loader treats that modality as missing for the client and inserts a zero placeholder tensor with the configured input dimension.

## Quick Start

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the default experiment:

```bash
python scripts/run_fedmcpa.py --config configs/fedmcpa_default.yaml
```

The default configuration uses synthetic multimodal clients so the code can be executed before raw industrial data is fully prepared.

## Chapter 4 Benchmark

The repository also includes a benchmark runner aligned with the Section 4.4 experiment description.

It supports:

- 6-node federated setups with 3 full-modality nodes and 3 missing-modality nodes
- Dirichlet non-IID label partitioning with configurable alpha
- 1D-CNN encoders and personalized multimodal completion
- Baselines: `Local Only`, `Zero Imputation + FedAvg`, `FedAvg`, `FedProx`, `FedAvg + Fine-tune`, and `FedMCPA`
- Repeated runs with mean and standard deviation reporting for full-node accuracy, missing-node accuracy, overall accuracy, and macro F1

Run the benchmark with:

```bash
python scripts/run_ch4_benchmark.py --config configs/ch4_benchmark.yaml
```

If you later preprocess a real dataset into a centralized NPZ file with keys `labels`, `vibration`, and `current`, you can switch `data.source` to `npz` and set `data.centralized_npz` in the benchmark config.

## Notes About The Downloaded Dataset

The Mendeley dataset archive has been downloaded into `data/raw`. On this machine, Windows built-in archive readers reported ZIP compatibility issues, so you may need 7-Zip or a Python-based unzip utility to inspect the archive structure reliably.

