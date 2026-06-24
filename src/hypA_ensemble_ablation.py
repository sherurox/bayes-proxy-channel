"""
HypA ensemble-size ablation.

Question: does B(ref) converge to a stable value as the ensemble improves,
or does it keep shrinking? If it keeps shrinking, then "the ensemble
posterior" is not a stable reference for the Bayes error -- the proxy
depends on ensemble size, i.e., on the channel.

This script retrains the 5 ensemble members with the SAME seeds as
train_ensemble.py (100..104), but this time saves each member's calibrated
test probabilities individually. It then computes B(ref_K) for cumulative
ensembles K = 1, 2, 3, 4, 5 across the four CIFAR-10 binary splits, and
compares each against B(human) from CIFAR-10H.

Run:  python src/hypA_ensemble_ablation.py
Time: ~75 min on RTX 5070 (retrains 5 x 200 epochs).
      Re-runs use cached per-member probs and finish in seconds.
"""

import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import bayes_proxy, make_binary_probs, BINARY_SPLITS, fit_temperature_multiclass

# Reuse model/data/training code from train_ensemble.py to keep one source of truth
from train_ensemble import build_resnet18, get_loaders, train_one, get_logits

REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
MEMBER_DIR = os.path.join(RESULTS_DIR, "members")

ENSEMBLE_SIZE = 5


def get_member_probs():
    """Train (or load cached) per-member calibrated test probabilities."""
    os.makedirs(MEMBER_DIR, exist_ok=True)
    member_paths = [os.path.join(MEMBER_DIR, f"member_{k}_probs.npy")
                    for k in range(ENSEMBLE_SIZE)]
    labels_path = os.path.join(RESULTS_DIR, "test_labels_10c.npy")

    if all(os.path.exists(p) for p in member_paths) and os.path.exists(labels_path):
        print("Loading cached per-member probabilities...")
        probs = [np.load(p) for p in member_paths]
        labels = np.load(labels_path)
        return probs, labels

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Per-member probs not cached. Retraining {ENSEMBLE_SIZE} members on {device}.")
    print("(Same seeds as train_ensemble.py, ~75 min total)\n")

    train_loader, val_loader, test_loader = get_loaders()
    probs = []
    test_y = None

    for k in range(ENSEMBLE_SIZE):
        print(f"\n{'='*50}\n  MEMBER {k+1}/{ENSEMBLE_SIZE}\n{'='*50}")
        model, val_acc = train_one(train_loader, val_loader, device, k)
        print(f"    best val_acc = {val_acc:.4f}")

        val_logits, val_y = get_logits(model, val_loader, device)
        T_star = fit_temperature_multiclass(val_logits, val_y, device)
        print(f"    T* = {T_star:.4f}")

        test_logits, test_y = get_logits(model, test_loader, device)
        member_probs = F.softmax(test_logits / T_star, dim=1).numpy().astype(np.float32)
        np.save(os.path.join(MEMBER_DIR, f"member_{k}_probs.npy"), member_probs)
        probs.append(member_probs)

    labels = test_y.numpy().astype(np.int32)
    np.save(os.path.join(RESULTS_DIR, "test_labels_10c.npy"), labels)
    return probs, labels


def load_human_probs():
    """Load CIFAR-10H human vote fractions (cloned by hypA_channel_analysis.py)."""
    c10h = os.path.join(REPO_ROOT, "cifar-10h", "data", "cifar10h-probs.npy")
    if not os.path.exists(c10h):
        import subprocess
        subprocess.check_call(["git", "clone", "--depth", "1",
                               "https://github.com/jcpeterson/cifar-10h.git",
                               os.path.join(REPO_ROOT, "cifar-10h")])
    return np.load(c10h)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    member_probs, labels = get_member_probs()
    human_probs = load_human_probs()

    results = {}
    print(f"\n{'Split':<24s} {'K':>2s} {'B(ref_K)':>10s} {'acc_K':>8s}")
    print("-" * 50)

    for split in BINARY_SPLITS:
        per_k = []
        for K in range(1, ENSEMBLE_SIZE + 1):
            pK = np.mean(member_probs[:K], axis=0)          # cumulative ensemble
            c = make_binary_probs(pK, split)
            beta = bayes_proxy(c)

            # binary accuracy of the K-ensemble for context
            y_bin = make_binary_probs(np.eye(10)[labels], split)  # one-hot -> binary label
            acc = float(((c >= 0.5).astype(float) == y_bin).mean())

            per_k.append(dict(K=K, beta_ref=beta, binary_acc=acc))
            print(f"{split:<24s} {K:>2d} {beta:>10.6f} {acc:>8.4f}")

        u = make_binary_probs(human_probs, split)
        beta_human = bayes_proxy(u)
        results[split] = dict(per_k=per_k, beta_human=beta_human)
        print(f"{split:<24s}  H {beta_human:>10.6f}   (human)")
        print()

    # ── Figure: B(ref_K) vs K, one line per split, human as dashed hline ──
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    colors = plt.cm.tab10(np.linspace(0, 1, len(results)))
    for (split, d), col in zip(results.items(), colors):
        Ks = [r["K"] for r in d["per_k"]]
        betas = [r["beta_ref"] for r in d["per_k"]]
        ax.plot(Ks, betas, "o-", color=col, label=f"{split} (ref)")
        ax.axhline(d["beta_human"], color=col, ls=":", lw=1.2, alpha=0.7)
    ax.set_xlabel("Ensemble size K")
    ax.set_ylabel("Bayes-error proxy B")
    ax.set_xticks(range(1, ENSEMBLE_SIZE + 1))
    ax.set_title("HypA ablation: B(ref) vs ensemble size\n(dotted lines = human channel B(u) per split)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig_path = os.path.join(FIG_DIR, "hypA_ensemble_ablation.png")
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"Saved {fig_path}")

    out_path = os.path.join(RESULTS_DIR, "hypA_ablation_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {out_path}")

    # ── Interpretation hint ──
    print("\nWhat to look for:")
    print("  If B(ref_K) keeps changing with K (no plateau), the 'reference")
    print("  posterior' is itself channel-dependent -- supporting the reframed HypA.")


if __name__ == "__main__":
    main()
