"""
HypB multi-dataset replication: Fashion-MNIST and SVHN.

Trains one ResNet-18 per dataset, caches test logits, then runs the same
temperature sweep as the CIFAR-10 experiment: constant 0-1 test error,
varying Bayes proxy, analytical prediction overlay.

Run (from repo root, one at a time):
    python src/hypB_multidataset.py --dataset fashion_mnist
    python src/hypB_multidataset.py --dataset svhn

Time on RTX 5070: Fashion-MNIST ~20-25 min, SVHN ~35-45 min (first run).
Re-runs use cached logits and finish in seconds.
"""

import os
import sys
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import (
    set_seed, bayes_proxy, predict_beta_analytical,
    expected_calibration_error, neg_log_likelihood, brier_score,
)

REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
NUM_WORKERS = 0 if os.name == "nt" else 2

T_GRID = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]

# ── Per-dataset binary split definitions ──────────────────────────────
# Fashion-MNIST classes: 0 T-shirt/top, 1 Trouser, 2 Pullover, 3 Dress,
#   4 Coat, 5 Sandal, 6 Shirt, 7 Sneaker, 8 Bag, 9 Ankle boot
# Split follows Ishida et al. Sec 5.3: upper-body garments vs rest.
DATASET_SPLITS = {
    "fashion_mnist": {
        "garments_vs_other": {"pos": [0, 2, 3, 4, 6], "neg": [1, 5, 7, 8, 9]},
        "first5_vs_last5":   {"pos": [0, 1, 2, 3, 4], "neg": [5, 6, 7, 8, 9]},
    },
    "svhn": {
        "odd_vs_even":       {"pos": [1, 3, 5, 7, 9], "neg": [0, 2, 4, 6, 8]},
        "first5_vs_last5":   {"pos": [0, 1, 2, 3, 4], "neg": [5, 6, 7, 8, 9]},
    },
}


def build_resnet18(in_channels=3):
    model = torchvision.models.resnet18(weights=None, num_classes=10)
    model.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1,
                            padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


def get_loaders(dataset):
    data_dir = os.path.join(REPO_ROOT, "data")
    if dataset == "fashion_mnist":
        mean, std = (0.2860,), (0.3530,)
        tf_train = T.Compose([T.RandomCrop(28, padding=2), T.RandomHorizontalFlip(),
                              T.ToTensor(), T.Normalize(mean, std)])
        tf_test = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
        train_ds = torchvision.datasets.FashionMNIST(data_dir, train=True,
                                                     download=True, transform=tf_train)
        test_ds = torchvision.datasets.FashionMNIST(data_dir, train=False,
                                                    download=True, transform=tf_test)
        in_ch = 1
    elif dataset == "svhn":
        mean = (0.4377, 0.4438, 0.4728)
        std = (0.1980, 0.2010, 0.1970)
        tf_train = T.Compose([T.RandomCrop(32, padding=4),
                              T.ToTensor(), T.Normalize(mean, std)])
        tf_test = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
        train_ds = torchvision.datasets.SVHN(data_dir, split="train",
                                             download=True, transform=tf_train)
        test_ds = torchvision.datasets.SVHN(data_dir, split="test",
                                            download=True, transform=tf_test)
        in_ch = 3
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False,
                             num_workers=NUM_WORKERS, pin_memory=True)
    return train_loader, test_loader, in_ch


def train_and_cache_logits(dataset, epochs=100):
    """Train one ResNet-18 and cache raw test logits. Returns (logits, labels)."""
    logits_path = os.path.join(RESULTS_DIR, f"{dataset}_test_logits.npy")
    labels_path = os.path.join(RESULTS_DIR, f"{dataset}_test_labels.npy")

    if os.path.exists(logits_path) and os.path.exists(labels_path):
        print(f"[{dataset}] Loading cached logits...")
        return np.load(logits_path), np.load(labels_path)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[{dataset}] Training ResNet-18 on {device} ({epochs} epochs)...")

    train_loader, test_loader, in_ch = get_loaders(dataset)
    set_seed(42)
    model = build_resnet18(in_channels=in_ch).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            F.cross_entropy(model(x), y).backward()
            opt.step()
        sched.step()
        if epoch % 10 == 0 or epoch == 1:
            model.eval()
            correct, total = 0, 0
            with torch.no_grad():
                for x, y in test_loader:
                    correct += (model(x.to(device)).argmax(1) == y.to(device)).sum().item()
                    total += y.size(0)
            print(f"  [epoch {epoch:3d}/{epochs}] test_acc = {correct/total:.4f}")

    model.eval()
    all_logits, all_y = [], []
    with torch.no_grad():
        for x, y in test_loader:
            all_logits.append(model(x.to(device)).cpu().numpy())
            all_y.append(np.asarray(y))
    logits = np.concatenate(all_logits)
    labels = np.concatenate(all_y)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    np.save(logits_path, logits)
    np.save(labels_path, labels)
    print(f"[{dataset}] Cached logits -> {logits_path}")
    return logits, labels


def sigmoid(z):
    z = np.clip(z, -60, 60)
    return 1.0 / (1.0 + np.exp(-z))


def sweep_split(logits_10c, labels_10c, pos_idx, neg_idx):
    """Temperature sweep for one binary split."""
    from scipy.special import logsumexp
    ell = (logsumexp(logits_10c[:, pos_idx].astype(np.float64), axis=1)
           - logsumexp(logits_10c[:, neg_idx].astype(np.float64), axis=1))
    y = np.isin(labels_10c, pos_idx).astype(np.float64)

    rows = []
    for t in T_GRID:
        p = np.clip(sigmoid(ell / t), 1e-9, 1 - 1e-9)
        err = float(((p >= 0.5).astype(float) != y).mean())
        rows.append(dict(
            T=float(t),
            test_err=err,
            beta_proxy=bayes_proxy(p),
            beta_predicted=predict_beta_analytical(ell, t),
            gap=bayes_proxy(p) - err,
            ECE=expected_calibration_error(p, y),
            NLL=neg_log_likelihood(p, y),
            Brier=brier_score(p, y),
        ))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True,
                        choices=["fashion_mnist", "svhn"])
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()

    os.makedirs(FIG_DIR, exist_ok=True)
    logits, labels = train_and_cache_logits(args.dataset, args.epochs)

    acc = (logits.argmax(1) == labels).mean()
    print(f"\n[{args.dataset}] 10-class test acc: {acc:.4f}\n")

    all_results = {}
    for split_name, split in DATASET_SPLITS[args.dataset].items():
        rows = sweep_split(logits, labels, split["pos"], split["neg"])
        all_results[split_name] = rows

        print(f"--- {args.dataset} / {split_name} ---")
        print(f"  {'T':>5s}  {'err':>8s}  {'B(pT)':>8s}  {'B_pred':>8s}  {'gap':>9s}  {'ECE':>7s}")
        for r in rows:
            print(f"  {r['T']:5.2f}  {r['test_err']:8.5f}  {r['beta_proxy']:8.5f}  "
                  f"{r['beta_predicted']:8.5f}  {r['gap']:+9.5f}  {r['ECE']:7.5f}")
        print()

        # Figure
        Ts = [r["T"] for r in rows]
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(Ts, [r["beta_proxy"] for r in rows], "o-", ms=5, label="B(pT) empirical")
        ax.plot(Ts, [r["beta_predicted"] for r in rows], "s--", ms=4, alpha=0.8,
                label="B(T) analytical prediction")
        ax.plot(Ts, [r["test_err"] for r in rows], "^-", ms=5, color="tab:green",
                label="Test error (fixed)")
        ax.set_xlabel("Temperature T")
        ax.set_ylabel("Value")
        ax.set_title(f"HypB: {args.dataset} / {split_name}")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, f"hypB_{args.dataset}_{split_name}.png"), dpi=150)
        plt.close(fig)

    # Key numbers
    print("=" * 55)
    print(f"KEY NUMBERS ({args.dataset})")
    print("=" * 55)
    for split_name, rows in all_results.items():
        errs = [r["test_err"] for r in rows]
        betas = [r["beta_proxy"] for r in rows]
        preds = [abs(r["beta_proxy"] - r["beta_predicted"]) for r in rows]
        print(f"{split_name}:")
        print(f"  test_err = {errs[0]:.4f}, variation = {max(errs)-min(errs):.6f}")
        print(f"  B range  = [{min(betas):.4f}, {max(betas):.4f}]  "
              f"ratio = {max(betas)/max(min(betas),1e-9):.0f}x")
        print(f"  max |B - B_pred| = {max(preds):.2e}")

    out_path = os.path.join(RESULTS_DIR, f"hypB_{args.dataset}_results.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
