"""
Frozen public backbone + federated linear head (E1, option 1).

Maps every image of an existing partition (`data/processed/<dataset>/<split>/client_i`,
`server_val`) to the penultimate-layer features of an ImageNet-pretrained ResNet-18
(torchvision `IMAGENET1K_V1`, public, never trained on client data), and writes the same layout
under `data/processed/<dataset>_r18/<split>/`. Client membership, labels and order are unchanged,
so every partition and seed of the pixel grid maps one to one onto the feature grid. The logistic
model (and therefore S_R) then runs on 512 features instead of pixels.

Images are resized to 224 × 224 (bilinear) and normalized with the ImageNet statistics. Identical
images across splits are extracted once (deduplicated by their bytes).

Usage:
  venv/bin/python -m scripts.extract_backbone_features --datasets bloodmnist cifar10 \\
      --splits non_iid non_iid_a0.1 non_iid_a0.05
"""

import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def build_backbone(device):
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = torch.nn.Identity()
    return model.eval().to(device)


@torch.no_grad()
def extract(model, X: np.ndarray, device, batch: int = 256) -> np.ndarray:
    out = []
    for i in range(0, len(X), batch):
        x = torch.from_numpy(np.ascontiguousarray(X[i:i + batch])).float()
        if x.shape[-1] == 1:
            x = x.repeat(1, 1, 1, 3)
        x = x.permute(0, 3, 1, 2)
        x = F.interpolate(x, size=224, mode="bilinear", align_corners=False)
        x = ((x - MEAN) / STD).to(device)
        out.append(model(x).cpu().numpy().astype(np.float32))
    return np.concatenate(out)


def files_of(base: str):
    for d in sorted(os.listdir(base)):
        for name in ("X_train", "X_test", "X"):
            f = os.path.join(base, d, f"{name}.npy")
            if os.path.exists(f):
                yield d, name, f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["bloodmnist", "cifar10"])
    ap.add_argument("--splits", nargs="+", default=["non_iid", "non_iid_a0.1", "non_iid_a0.05"])
    ap.add_argument("--data_root", default="data/processed")
    ap.add_argument("--suffix", default="_r18")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    model = build_backbone(device)
    for dataset in args.datasets:
        t0 = time.time()
        jobs = [(split, d, name, f) for split in args.splits
                for d, name, f in files_of(os.path.join(args.data_root, dataset, split))]
        arrays = {f: np.load(f) for *_, f in jobs}
        keys = {f: [hashlib.sha1(x.tobytes()).digest() for x in a] for f, a in arrays.items()}
        unique = {}
        for f, a in arrays.items():
            for k, x in zip(keys[f], a):
                unique.setdefault(k, x)
        order = list(unique)
        feats = extract(model, np.stack([unique[k] for k in order]), device)
        index = {k: i for i, k in enumerate(order)}
        for split, d, name, f in jobs:
            dst = os.path.join(args.data_root, dataset + args.suffix, split, d)
            os.makedirs(dst, exist_ok=True)
            np.save(os.path.join(dst, f"{name}.npy"), feats[[index[k] for k in keys[f]]])
            y_name = {"X_train": "y_train", "X_test": "y_test", "X": "y"}[name]
            np.save(os.path.join(dst, f"{y_name}.npy"), np.load(os.path.join(os.path.dirname(f), f"{y_name}.npy")))
        meta = dict(backbone="torchvision resnet18 IMAGENET1K_V1", resize=224, features=feats.shape[1],
                    unique_images=len(order), files=len(jobs), device=device, seconds=round(time.time() - t0, 1))
        with open(os.path.join(args.data_root, dataset + args.suffix, "FEATURES.json"), "w") as fh:
            json.dump(meta, fh, indent=2)
        print(dataset, meta, flush=True)


if __name__ == "__main__":
    main()
