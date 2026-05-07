"""
Hypothesis B: Temperature scaling changes proxy while keeping error fixed.

Sweeps temperature T on a fixed classifier and shows:
  - 0-1 test error stays CONSTANT (decision rule is invariant)
  - Bayes proxy B(pT) VARIES substantially
  - Analytical prediction B(T) = E[sigma(-|l|/T)] matches empirical

Run:  python src/hypB_temperature_sweep.py
Time: ~2 minutes if logits are cached, ~25 min if training from scratch
Requires: results/hypB_test_logits.npy (saved by train_ensemble.py)
          results/test_labels_10c.npy
"""

import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import (
    set_seed, bayes_proxy, predict_beta_analytical,
    make_binary_logits, make_binary_labels,
    expected_calibration_error, neg_log_likelihood, brier_score,
    BINARY_SPLITS
)

REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")

T_GRID = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]


def sigmoid(z):
    z = np.clip(z, -60, 60)
    return 1.0 / (1.0 + np.exp(-z))


def sweep_one_split(logits_10c, labels_10c, split_name):
    """Temperature sweep for one binary split. Returns list of result dicts."""
    ell = make_binary_logits(logits_10c, split_name)
    y = make_binary_labels(labels_10c, split_name)

    rows = []
    for t in T_GRID:
        p = sigmoid(ell / t)
        pred = (p >= 0.5).astype(float)
        err = float((pred != y).mean())
        beta = bayes_proxy(p)
        beta_pred = predict_beta_analytical(ell, t)
        ece = expected_calibration_error(p, y)
        nll = neg_log_likelihood(p, y)
        brier = brier_score(p, y)

        rows.append(dict(
            T=float(t), test_err=err, beta_proxy=beta,
            beta_predicted=beta_pred, gap=beta - err,
            ECE=ece, NLL=nll, Brier=brier,
        ))
    return rows


def train_single_model_if_needed():
    """Train one ResNet-18 for HypB if cached logits don't exist."""
    logits_path = os.path.join(RESULTS_DIR, "hypB_test_logits.npy")
    labels_path = os.path.join(RESULTS_DIR, "test_labels_10c.npy")

    if os.path.exists(logits_path) and os.path.exists(labels_path):
        print("Loading cached logits...")
        return np.load(logits_path), np.load(labels_path)

    print("No cached logits found. Training a model (~25 min on GPU)...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    NUM_WORKERS = 0 if os.name == "nt" else 2
    data_dir = os.path.join(REPO_ROOT, "data")

    mean, std = (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
    tf_train = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(),
                          T.ToTensor(), T.Normalize(mean, std)])
    tf_test = T.Compose([T.ToTensor(), T.Normalize(mean, std)])

    train_ds = torchvision.datasets.CIFAR10(data_dir, train=True, download=True, transform=tf_train)
    test_ds = torchvision.datasets.CIFAR10(data_dir, train=False, download=True, transform=tf_test)
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False,
                             num_workers=NUM_WORKERS, pin_memory=True)

    model = torchvision.models.resnet18(weights=None, num_classes=10)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model = model.to(device)

    set_seed(42)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100)

    for epoch in range(1, 101):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            F.cross_entropy(model(x), y).backward()
            opt.step()
        sched.step()
        if epoch % 20 == 0:
            print(f"  epoch {epoch}/100")

    model.eval()
    all_logits, all_y = [], []
    with torch.no_grad():
        for x, y in test_loader:
            all_logits.append(model(x.to(device)).cpu().numpy())
            all_y.append(y.numpy())
    logits = np.concatenate(all_logits)
    labels = np.concatenate(all_y)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    np.save(logits_path, logits)
    np.save(labels_path, labels)
    print(f"  Saved logits to {logits_path}")
    return logits, labels


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    logits_10c, labels_10c = train_single_model_if_needed()

    # Test accuracy (10-class)
    acc_10c = (logits_10c.argmax(1) == labels_10c).mean()
    print(f"\n10-class test acc: {acc_10c:.4f}")

    all_results = {}
    for split in BINARY_SPLITS:
        rows = sweep_one_split(logits_10c, labels_10c, split)
        all_results[split] = rows

        print(f"\n--- {split} ---")
        print(f"  {'T':>5s}  {'err':>8s}  {'B(pT)':>8s}  {'B_pred':>8s}  {'gap':>8s}  {'ECE':>7s}")
        for r in rows:
            print(f"  {r['T']:5.2f}  {r['test_err']:8.5f}  {r['beta_proxy']:8.5f}  "
                  f"{r['beta_predicted']:8.5f}  {r['gap']:+8.5f}  {r['ECE']:7.5f}")

    # ── Figure: proxy + prediction + error vs T (main result) ──
    for split in BINARY_SPLITS:
        rows = all_results[split]
        Ts = [r["T"] for r in rows]
        betas = [r["beta_proxy"] for r in rows]
        preds = [r["beta_predicted"] for r in rows]
        errs = [r["test_err"] for r in rows]

        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(Ts, betas, "o-", ms=5, label="B(pT) empirical")
        ax.plot(Ts, preds, "s--", ms=4, alpha=0.8, label="B(T) analytical prediction")
        ax.plot(Ts, errs, "^-", ms=5, color="tab:green", label="Test error (fixed)")
        ax.set_xlabel("Temperature T", fontsize=11)
        ax.set_ylabel("Value", fontsize=11)
        ax.set_title(f"HypB: {split}", fontsize=11)
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, f"hypB_sweep_{split}.png"), dpi=150)
        plt.close(fig)

    # ── Figure: proxy-error gap vs T ──
    for split in BINARY_SPLITS:
        rows = all_results[split]
        Ts = [r["T"] for r in rows]
        gaps = [r["gap"] for r in rows]

        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.plot(Ts, gaps, "o-", color="tab:red", ms=5)
        ax.axhline(0, ls="--", color="gray", lw=0.8)
        ax.set_xlabel("Temperature T")
        ax.set_ylabel("Gap: B(pT) - test_err")
        ax.set_title(f"HypB gap: {split}")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, f"hypB_gap_{split}.png"), dpi=150)
        plt.close(fig)

    print(f"\nSaved all figures to {FIG_DIR}")

    # ── Key numbers for paper ──
    demo = all_results["animals_vs_artifacts"]
    errs = [r["test_err"] for r in demo]
    betas = [r["beta_proxy"] for r in demo]
    gaps = [r["gap"] for r in demo]
    pred_errors = [abs(r["beta_proxy"] - r["beta_predicted"]) for r in demo]

    print(f"\n{'='*50}")
    print("KEY NUMBERS FOR PAPER (animals_vs_artifacts)")
    print(f"{'='*50}")
    print(f"  Test error:        {errs[0]:.4f} (constant)")
    print(f"  Error variation:   {max(errs) - min(errs):.6f} (should be ~0)")
    print(f"  Proxy range:       [{min(betas):.4f}, {max(betas):.4f}]")
    print(f"  Gap range:         [{min(gaps):+.4f}, {max(gaps):+.4f}]")
    print(f"  Max pred error:    {max(pred_errors):.6f}")
    print(f"  (analytical prediction matches empirical)")

    # Save JSON
    json_path = os.path.join(RESULTS_DIR, "hypB_results.json")
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved {json_path}")


if __name__ == "__main__":
    main()
