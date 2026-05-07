"""
Hypothesis A: Human aggregation channel compresses Bayes-error proxy.

Compares β(u) from CIFAR-10H vote fractions vs β(c) from ensemble posterior.
Also checks Ishida et al. Prop. 3.6 bias bound.

Run:  python src/hypA_channel_analysis.py
Time: ~2 minutes (no GPU needed, just loads data and computes)
Requires: results/p10_test_ensemble.npy (from train_ensemble.py)
"""

import os
import sys
import json
import subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import (
    bayes_proxy, make_binary_probs, bootstrap_ci,
    ishida_prop36_bound, BINARY_SPLITS
)

REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")


def load_cifar10h():
    """Download CIFAR-10H if needed. Returns (human_probs, median_annotators)."""
    c10h_dir = os.path.join(REPO_ROOT, "cifar-10h")

    if not os.path.exists(c10h_dir):
        print("Downloading CIFAR-10H...")
        subprocess.check_call([
            "git", "clone", "--depth", "1",
            "https://github.com/jcpeterson/cifar-10h.git", c10h_dir
        ])

    probs = np.load(os.path.join(c10h_dir, "data", "cifar10h-probs.npy"))    # (10000, 10)
    counts = np.load(os.path.join(c10h_dir, "data", "cifar10h-counts.npy"))   # (10000, 10)
    total = counts.sum(axis=1)
    median_m = int(np.median(total))
    print(f"CIFAR-10H loaded: {probs.shape}, median votes/image = {median_m}")
    return probs, median_m


def main():
    os.makedirs(FIG_DIR, exist_ok=True)

    # ── Load data ──
    ens_path = os.path.join(RESULTS_DIR, "p10_test_ensemble.npy")
    if not os.path.exists(ens_path):
        print(f"ERROR: {ens_path} not found.")
        print("Run `python src/train_ensemble.py` first.")
        sys.exit(1)

    p10_ens = np.load(ens_path)         # (10000, 10) ensemble posteriors
    human_probs, median_m = load_cifar10h()  # (10000, 10) human vote fractions
    n = human_probs.shape[0]

    # ── Prop 3.6 bound ──
    bound = ishida_prop36_bound(n=n, m=median_m)
    print(f"\nIshida Prop. 3.6 bound: {bound:.6f}  (n={n}, m={median_m})")

    # ── Per-split analysis ──
    print(f"\n{'Split':<25s} {'B(human)':>10s} {'B(ref)':>10s} "
          f"{'Gap':>10s} {'Rel%':>8s} {'>3.6?':>6s}")
    print("-" * 75)

    results = {}
    for split in BINARY_SPLITS:
        u = make_binary_probs(human_probs, split)
        c = make_binary_probs(p10_ens, split)

        bu = bayes_proxy(u)
        bc = bayes_proxy(c)
        bu_mean, bu_lo, bu_hi = bootstrap_ci(np.minimum(u, 1 - u))
        bc_mean, bc_lo, bc_hi = bootstrap_ci(np.minimum(c, 1 - c))

        gap = bu - bc
        rel = gap / max(bc, 1e-9) * 100
        exceeds = abs(gap) > bound

        results[split] = dict(
            beta_human=bu, beta_human_ci=[bu_lo, bu_hi],
            beta_ref=bc, beta_ref_ci=[bc_lo, bc_hi],
            gap=gap, relative_pct=rel, exceeds_prop36=bool(exceeds),
        )
        print(f"{split:<25s} {bu:>10.6f} {bc:>10.6f} "
              f"{gap:>10.6f} {rel:>7.1f}% {'YES' if exceeds else 'no':>6s}")

    # ── Figure 1: Scatter u(x) vs c(x) ──
    for split in BINARY_SPLITS:
        u = make_binary_probs(human_probs, split)
        c = make_binary_probs(p10_ens, split)

        fig, ax = plt.subplots(figsize=(5, 5))
        ax.scatter(c, u, s=1, alpha=0.12, rasterized=True, color="tab:blue")
        ax.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.5)
        ax.set_xlabel("Reference posterior c(x)", fontsize=10)
        ax.set_ylabel("Human vote fraction u(x)", fontsize=10)
        ax.set_title(f"HypA scatter: {split}", fontsize=10)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, f"hypA_scatter_{split}.png"), dpi=150)
        plt.close(fig)

    print(f"\nSaved scatter plots to {FIG_DIR}")

    # ── Figure 2: Bar chart ──
    splits = list(results.keys())
    bu_vals = [results[s]["beta_human"] for s in splits]
    bc_vals = [results[s]["beta_ref"] for s in splits]

    x = np.arange(len(splits))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - 0.18, bc_vals, 0.35, label="Reference c(x)", color="tab:blue")
    ax.bar(x + 0.18, bu_vals, 0.35, label="Human u(x)", color="tab:orange")
    ax.axhline(bound, color="red", ls=":", lw=1, label=f"Prop 3.6 bound ({bound:.4f})")
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("_", "\n") for s in splits], fontsize=8)
    ax.set_ylabel("Bayes-error proxy B(z)")
    ax.set_title("HypA: Proxy compression under human aggregation channel")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "hypA_bar_comparison.png"), dpi=150)
    plt.close(fig)
    print(f"Saved bar chart")

    # ── Save JSON ──
    out = dict(prop36_bound=bound, n=n, median_m=median_m, splits=results)
    json_path = os.path.join(RESULTS_DIR, "hypA_results.json")
    with open(json_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved results to {json_path}")


if __name__ == "__main__":
    main()
