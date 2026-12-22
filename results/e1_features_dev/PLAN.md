# Plan: E1 option 1 development — frozen backbone features + federated linear head

**Written:** 2026-11-23, before any run of this grid. Exploratory (development seeds 115–117). It decides whether the feature setting enters the conference paper (RQ1); a confirmation on unused seeds, with its own preregistration, follows only if it passes.

## Setting

- Features: penultimate layer of an ImageNet-pretrained ResNet-18 (torchvision `IMAGENET1K_V1`, public, frozen), images resized to 224 × 224 (`scripts/extract_backbone_features.py`). Same partitions, clients and labels as the pixel grids. Datasets `bloodmnist_r18` and `cifar10_r18`, 512 features.
- The federated model is the logistic head on those features, so S_R is computed exactly as on pixels.
- 10 clients, clients 0 and 1 Byzantine, the 19 attack cells, root 100, server step parity (`--server_steps median`), 300 rounds.
- Systems: `tri_all` (frozen configuration, with per-client logs), `cos_bin` (best single signal under parity on the pixel grids), `ceiling_fedavg10` (no attack).
- 246 jobs (`jobs.txt`), PC, 16 processes.

## Pilot already seen (seed 115, α = 0.5, 30 rounds, BloodMNIST)

`tri_all` accuracy 0.78–0.81 on features against 0.60–0.68 on pixels. AUC of S_R on features: 1.00 (gaussian noise), 0.90 (trim), 0.87 (Krum), but 0.49 (sign flipping), 0.41 (label flipping) and 0.36 (FLTrust-aligned). The server cosine is about unchanged.

## Criterion (fixed now)

The feature setting **goes** to the confirmation if both hold, on BloodMNIST features:
1. the mean no-attack ceiling at H = 250 is above the pixel logistic ceiling on the same partitions (`results/horizon300/raw/bloodmnist/ceiling_fedavg10`, seeds 72–76, native root; sanity: the features help);
2. `tri_all` − `cos_bin`, averaged over the 19 cells and the 3 seeds at H = 250, is ≥ 0.

Otherwise the conference paper is written without the feature setting. CIFAR-10 features are reported descriptively and do not enter the criterion (there is no pixel logistic reference for them in this repository).

## Also reported (descriptive)

- Per-attack AUC of each signal (`scripts/signal_auc.py`) on both datasets.
- Curves by round, to fix the primary horizon of the confirmation for each dataset by the rule used for BloodMNIST pixels (where the curves level off), before the confirmation runs.
- Server time per round of `tri_all`.
