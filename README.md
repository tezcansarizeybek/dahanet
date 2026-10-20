# DAHANet

Code for the paper *Uncertainty-aware selective attention in dynamic adaptive hybrid networks for image classification* (A. T. Sarizeybek, F. Sarac, under review).

DAHANet is a small hybrid CNN with window attention. Each of its four stages has an auxiliary classifier, and the entropy and top-2 margin of that prediction decide, image by image, whether the stage runs its Decision-oriented Attention (DoA) module. Confident images skip the module, uncertain ones get it. The routing thresholds are learned during training and kept fixed at test time, so there is nothing to tune per dataset.

![Architecture](results/figures/architecture.png)

## Results

All models were trained from scratch with the same pipeline. Model selection uses a validation split and the test split is evaluated once. Numbers are test accuracy (%), mean ± std over three seeds.

| Dataset | DAHANet | Best baseline (ours, same protocol) | DoA computation skipped |
|---|---|---|---|
| CIFAR-10 | 95.37 ± 0.16 | 95.21 ± 0.06 (MobileViT-XS) | 74% |
| CIFAR-100 | 79.23 ± 0.03 | 77.03 ± 0.13 (MobileViT-XS) | 53% |
| Tiny-ImageNet | 65.78 ± 0.08 | 65.48 ± 0.21 (EfficientNet-B0) | 40% |
| Oxford Flowers-102 | 95.98 ± 0.35 (DAHANet-S) | 96.66 ± 0.17 (EfficientNet-B0) | 66% |
| Brain MRI | 94.38 ± 0.27 (DAHANet-S) | 95.58 ± 0.62 (ShuffleNetV2) | 74% |
| Chest CT | 80.95 ± 3.98 (DAHANet-S) | 88.15 ± 3.21 (MobileViT-XS) | 37% |

At the same expected cost, uncertainty routing of the seed-0 models is more accurate than random routing on CIFAR-10, CIFAR-100 and Tiny-ImageNet (by 0.24, 1.05 and 0.49 points). The full tables, ablations, latency measurements and the external Brain MRI evaluation are in [`results/`](results).

## Setup

```bash
pip install -r requirements.txt
```

Tested with Python 3.13, PyTorch 2.13 and CUDA 13.0.

## Data

Put the datasets under one directory (`data/` by default, or pass `--root`):

```
data/
  cifar/, mnist/          downloaded automatically by torchvision
  tiny-imagenet-200/      http://cs231n.stanford.edu/tiny-imagenet-200.zip
  flowers/flowers-102/    jpg/ and imagelabels.mat from the Oxford Flowers-102 page
  brain_mri/Training, Testing      https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
  chest_ct/train, valid, test      https://www.kaggle.com/datasets/mohamedhanyyy/chest-ctscan-images
```

The splits are fixed and do not depend on the seed. For CIFAR, MNIST and Tiny-ImageNet, 10% of the official training set is held out for validation; Flowers-102 is split 50/25/25. In the two medical datasets, near-duplicate images are grouped by a 256-bit difference hash and no group spans two splits. The resulting file lists are in [`splits/`](splits).

## Training

```bash
python train.py --dataset cifar100 --model dahanet --seed 0 1 2
python train.py --dataset brain_mri --model dahanet_s --seed 0
python train.py --dataset cifar10 --model local doa linear resnet18 efficientnet_b0
```

Models:

| Name | Description |
|---|---|
| `dahanet` | DoA module with uncertainty routing (6.0 M parameters) |
| `dahanet_s` | same model with about 0.7x the stage widths (3.0 M), used for the small datasets |
| `doa` | DoA module for every image |
| `local`, `baseline` | backbone with / without window attention, no DoA |
| `local_aux` | `local` with the auxiliary heads and their losses, no DoA |
| `se`, `cbam`, `linear` | a static attention module in place of DoA |
| any `timm` name, `shufflenet_v2_x1_0` | baselines, trained from scratch |

The schedules of the paper are the defaults in `train.py`. A run writes `config.json`, `history.json`, `best.pt`, `test_metrics.json` and `test_predictions.npz` to `runs/<dataset>/<model>/seed<k>/` and resumes from `last.pt` if it was interrupted. With `--val-only` the test split is never touched, which is how the schedule and the width were chosen on the small datasets. These runs are kept apart in `runs/selection/`.

[`scripts/reproduce.sh`](scripts/reproduce.sh) lists every command behind the paper.

## Analysis

```bash
python analyze.py summary      # accuracy, F1, AUC, ECE over seeds and paired t-tests
python analyze.py macs         # routed fraction and best / average / worst MACs per image
python analyze.py latency      # GPU and CPU latency at batch size 1, throughput at batch size 64
python analyze.py sweep        # scaled thresholds against random routing at the same rates
python analyze.py figures      # routing and entropy plots, training curves, reliability diagrams
python analyze.py external     # Brain MRI models on images from PMRAM and BDNeuro-MRI
```