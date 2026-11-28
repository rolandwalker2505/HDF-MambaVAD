
# HDF-MambaVAD

### A Hybrid Dual-Branch Mamba Framework for Unsupervised Video Anomaly Detection

HDF-MambaVAD is a two-stage, object-centric framework for **unsupervised video anomaly detection**. The model is trained only on normal videos and detects anomalous events using optical-flow reconstruction and future-frame prediction errors.

This framework was developed as an undergraduate research project under faculty supervision at **Ho Chi Minh City Open University (HCMCOU), Vietnam**, during the 2025–2026 academic year.

This repository contains the implementation, experimental configurations, and evaluation procedures developed during the project.

## Method Overview

HDF-MambaVAD consists of two stages:

### Stage 1: Motion Reconstruction

- Decomposes optical flow into magnitude and direction components.
- Encodes the two components using separate branches.
- Applies magnitude-guided feature fusion.
- Uses an EMA-based vector-quantised bottleneck to learn compact normal-motion representations.
- Reconstructs optical flow through a progressive decoder.

### Stage 2: Future-Frame Prediction

- Processes RGB frames and reconstructed optical flow using two VMamba branches.
- Fuses appearance and motion features using iAFF.
- Uses Lite CONASkip to dynamically control decoder skip information.
- Predicts the next RGB frame from historical RGB and motion sequences.

The final anomaly score combines normalised optical-flow reconstruction and future-frame prediction errors.

## Key Architectural Components

- Two-stage, object-centric reconstruction and prediction framework.
- Disentangled magnitude–direction optical-flow modelling.
- Magnitude-guided motion feature fusion.
- EMA-based vector-quantised motion bottleneck.
- Dual-branch VMamba prediction network.
- iAFF-based appearance–motion feature fusion.
- Lite CONASkip with reconstruction-error-based pseudo-labels.

## Results

Frame-level Area Under the Receiver Operating Characteristic Curve (AUROC) with a temporal history length of `L = 16`:

| Dataset | Frame-level AUROC |
|---|---:|
| UCSD Ped2 | **98.57%** |
| CUHK Avenue | **92.50%** |
| ShanghaiTech | **74.07%** |

The reported results were obtained from experiments conducted as part of the undergraduate research project.

## Awards and Recognition

**Third Prize — Student Scientific Research Competition (2025–2026)**

- **Institution:** Ho Chi Minh City Open University, Vietnam.
- **Award date:** 26 June 2026.
- **Research project:** HDF-MambaVAD: A Hybrid Dual-Branch Mamba Framework for Unsupervised Video Anomaly Detection.

[Award Certificate](https://drive.google.com/file/d/1kMPhA3bfHUeY2wI0E8IfJlzZYwFSatge/view?usp=sharing)

## Datasets and Preprocessing

The framework was evaluated on three video anomaly detection benchmarks:

- UCSD Ped2
- CUHK Avenue
- ShanghaiTech

The preprocessing pipeline:

1. Detects foreground objects using Cascade R-CNN.
2. Extracts optical flow using FlowNet2.0.
3. Crops RGB and optical-flow regions around detected objects.
4. Resizes object crops to `32 × 32`.
5. Constructs object-level spatio-temporal cubes.

Preprocessing scripts are located in:

```text
pre_process/
├── extract_bboxes.py
├── extract_flows.py
└── extract_samples.py
```

The datasets are not included in this repository.

## Configuration

The main configuration files are:

```text
cfgs/ml_memAE_sc_cfg.yaml
cfgs/cfg.yaml
```

Update the dataset and device settings before training:

```yaml
dataset_base_dir: ./data
dataset_name: avenue
device: cuda:0
```

Supported dataset names:

```text
ped2
avenue
shanghaitech
```

## Training

### Stage 1: Motion Reconstruction

Configure:

```text
cfgs/ml_memAE_sc_cfg.yaml
```

Run:

```bash
python s1_train_edited.py
```

The best checkpoint is saved to:

```text
ckpt/<stage1_experiment>/best.pth
```

### Stage 2: Future-Frame Prediction

Set the Stage 1 checkpoint in `cfgs/cfg.yaml`:

```yaml
ML_MemAE_SC_pretrained: ./ckpt/<stage1_experiment>/best.pth
```

Run:

```bash
python train_edited.py
```

The Stage 1 reconstructor remains frozen while the VMamba predictor and Lite CONASkip classifier are trained.

## Evaluation

Run the evaluation script with the corresponding model checkpoint and configuration file:

```bash
python eval_edited.py \
    --model_save_path ./ckpt/<stage2_experiment>/best.pth \
    --cfg_file ./log/<stage2_experiment>/cfg.yaml
```

The evaluation pipeline:

1. Computes optical-flow reconstruction and future-frame prediction errors.
2. Normalises the errors using statistics obtained from normal training data.
3. Aggregates object-level anomaly scores through frame-level max pooling.
4. Computes and reports frame-level AUROC.

## Requirements

The main dependencies include:

- Python 3.10+
- PyTorch
- CUDA
- OpenCV
- NumPy
- SciPy
- scikit-learn
- PyYAML
- tqdm
- TensorBoardX
- joblib
- VMamba selective-scan dependencies

## Code Attribution

HDF-MambaVAD was developed from and substantially modifies the official [HF2VAD](https://github.com/LiUzHiAn/hf2vad) implementation.

The main modifications include:

- Magnitude–direction optical-flow reconstruction.
- Magnitude-guided feature fusion.
- EMA-based vector quantisation.
- Dual-branch VMamba prediction.
- iAFF-based feature fusion.
- Lite CONASkip.
- Revised training, evaluation, and anomaly-scoring procedures.

Third-party components remain subject to their original licences and copyright notices.

## Acknowledgements

This project builds upon the research and open-source implementations of:

- [HF2VAD](https://github.com/LiUzHiAn/hf2vad)
- [VADMamba](https://github.com/jLooo/VADMamba)

The author gratefully acknowledges the guidance and academic support provided during the undergraduate research project at Ho Chi Minh City Open University.

