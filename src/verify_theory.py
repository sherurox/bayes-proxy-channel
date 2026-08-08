"""
Verify the Gaussian closed-form theory against real logits.

For each cached dataset, fit the symmetric Gaussian logit model (mu, s) to
the binary logits, then overlay the closed form
    beta(T) ~ Phi(-lambda*mu / sqrt(T^2 + lambda^2 s^2))
on the EXACT empirical proxy beta(T) = E[sigma(-|l|/T)].

This demonstrates Theorem 3 (Gaussian closed form) holds on real data,
not just synthetic.

Run:  python src/verify_theory.py
Time: seconds (uses cached logits)
"""

import os
import sys
import json
import numpy as np
from scipy.stats import norm
from scipy.special import expit, logsumexp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import bayes_proxy, CIFAR10_CLASSES, BINARY_SPLITS

REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")

LAMBDA = np.sqrt(np.pi / 8)  # probit matching constant
T_GRID = np.array([0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0])

# Datasets and their cached logit files + one representative split each
DATASETS = {
    "cifar10": {
        "logits": "hypB_test_logits.npy",
        "labels": "test_labels_10c.npy",
        "split": "animals_vs_artifacts",
        "pos": [CIFAR10_CLASSES.index(c) for c in BINARY_SPLITS["animals_vs_artifacts"]["pos"]],
        "neg": [CIFAR10_CLASSES.index(c) for c in BINARY_SPLITS["animals_vs_artifacts"]["neg"]],
    },
    "fashion_mnist": {
        "logits": "fashion_mnist_test_logits.npy",
        "labels": "fashion_mnist_test_labels.npy",
        "split": "garments_vs_other",
        "pos": [0, 2, 3, 4, 6], "neg": [1, 5, 7, 8, 9],
    },
    "svhn": {
        "logits": "svhn_test_logits.npy",
        "labels": "svhn_test_labels.npy",
        "split": "odd_vs_even",
        "pos": [1, 3, 5, 7, 9], "neg": [0, 2, 4, 6, 8],
    },
}


def binary_logits(logits_10c, pos, neg):
    return (logsumexp(logits_10c[:, pos].astype(np.float64), axis=1)
            - logsumexp(logits_10c[:, neg].astype(np.float64), axis=1))


def beta_exact(ell, T):
    """Exact model-free proxy: E[sigma(-|l|/T)]."""
    return float(np.mean(expit(-np.abs(ell) / T)))


def beta_closed(mu, s, T):
    """Gaussian closed form (Theorem 3)."""
    return float(norm.cdf(-LAMBDA * mu / np.sqrt(T**2 + LAMBDA**2 * s**2)))


def fit_gaussian_logit_model(ell):
    """
    Fit symmetric 2-Gaussian model. By symmetry, |l| ~ folded; we estimate
    mu = mean(|l|) and s = std of l within a class.
    For a symmetric mixture, E[|l|] approx mu (when well separated) and
    the within-class std is estimated by sign-aligning.
    """
    # Align by predicted sign, then estimate per-class mean and spread.
    pos_mask = ell >= 0
    neg_mask = ~pos_mask
    # mean separation: average of |mean| on each side
    mu_pos = ell[pos_mask].mean() if pos_mask.any() else 0.0
    mu_neg = -ell[neg_mask].mean() if neg_mask.any() else 0.0
    mu = 0.5 * (mu_pos + mu_neg)
    # within-class spread: pooled std after centering each side at its mean
    centered = np.concatenate([
        ell[pos_mask] - mu_pos if pos_mask.any() else np.array([]),
        ell[neg_mask] + mu_neg if neg_mask.any() else np.array([]),
    ])
    s = centered.std()
    return mu, s


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    summary = {}

    for ax, (name, cfg) in zip(axes, DATASETS.items()):
        logits_path = os.path.join(RESULTS_DIR, cfg["logits"])
        if not os.path.exists(logits_path):
            ax.set_title(f"{name}: logits not found")
            print(f"[skip] {logits_path} missing")
            continue

        logits = np.load(logits_path)
        ell = binary_logits(logits, cfg["pos"], cfg["neg"])

        mu, s = fit_gaussian_logit_model(ell)
        snr = mu / s

        emp = [beta_exact(ell, T) for T in T_GRID]
        clo = [beta_closed(mu, s, T) for T in T_GRID]
        max_err = max(abs(e - c) for e, c in zip(emp, clo))

        summary[name] = dict(mu=mu, s=s, snr=snr, max_abs_err=max_err,
                             split=cfg["split"])

        ax.plot(T_GRID, emp, "o-", ms=5, label="empirical  E[σ(-|ℓ|/T)]")
        ax.plot(T_GRID, clo, "s--", ms=4, alpha=0.85,
                label="closed form  Φ(-λμ/√(T²+λ²s²))")
        ax.set_xlabel("Temperature T")
        ax.set_ylabel("β(T)")
        ax.set_title(f"{name} / {cfg['split']}\nμ={mu:.2f}, s={s:.2f}, "
                     f"SNR={snr:.2f}, max err={max_err:.4f}")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    fig.suptitle("Theorem 2 verification: Gaussian closed form vs exact proxy on real logits",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path = os.path.join(FIG_DIR, "theory_verification.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}\n")

    print(f"{'Dataset':<16s} {'split':<22s} {'mu':>6s} {'s':>6s} {'SNR':>6s} {'max_err':>9s}")
    print("-" * 72)
    for name, d in summary.items():
        print(f"{name:<16s} {d['split']:<22s} {d['mu']:>6.2f} {d['s']:>6.2f} "
              f"{d['snr']:>6.2f} {d['max_abs_err']:>9.5f}")

    with open(os.path.join(RESULTS_DIR, "theory_verification.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {os.path.join(RESULTS_DIR, 'theory_verification.json')}")
    print("\nInterpretation: if max_err is small (< ~0.02), the 2-parameter")
    print("closed form captures the entire proxy curve from just mu and s.")


if __name__ == "__main__":
    main()
