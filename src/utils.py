"""
Shared utilities for Bayes-error proxy channel experiments.
Every metric, helper, and constant is defined here ONCE.
"""

import numpy as np
import torch
import torch.nn.functional as F
from typing import Tuple


# ── Bayes-error proxy functionals ──────────────────────────────────────────

def bayes_proxy(p: np.ndarray) -> float:
    """β(z) = E[min(z, 1-z)] — the Ishida et al. (ICLR 2023) estimator."""
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-9, 1 - 1e-9)
    return float(np.mean(np.minimum(p, 1.0 - p)))


# ── Ishida et al. Proposition 3.6 bias bound ──────────────────────────────

def ishida_prop36_bound(n: int, m: int) -> float:
    """
    |β - E[β̃]| ≤ 1/(2√m) + √(log(2n√m) / (2m))
    n = number of test instances, m = annotators per instance.
    """
    return 1.0 / (2.0 * np.sqrt(m)) + np.sqrt(np.log(2.0 * n * np.sqrt(m)) / (2.0 * m))


# ── Calibration metrics ───────────────────────────────────────────────────

def expected_calibration_error(probs, labels, n_bins=15):
    """Binary ECE."""
    probs = np.asarray(probs, dtype=np.float64).ravel()
    labels = np.asarray(labels, dtype=np.float64).ravel()
    conf = np.maximum(probs, 1.0 - probs)
    correct = ((probs >= 0.5).astype(float) == labels).astype(float)
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (conf >= edges[i]) & (conf < edges[i + 1]) if i < n_bins - 1 else (conf >= edges[i])
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def neg_log_likelihood(probs, labels, eps=1e-7):
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1 - eps)
    y = np.asarray(labels, dtype=np.float64)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def brier_score(probs, labels):
    return float(((np.asarray(probs) - np.asarray(labels)) ** 2).mean())


# ── Bootstrap CI ──────────────────────────────────────────────────────────

def bootstrap_ci(values, n_boot=2000, alpha=0.05, seed=42):
    """Returns (mean, ci_lower, ci_upper)."""
    values = np.asarray(values, dtype=np.float64).ravel()
    rng = np.random.default_rng(seed)
    n = len(values)
    boots = np.array([values[rng.integers(0, n, size=n)].mean() for _ in range(n_boot)])
    return float(values.mean()), float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


# ── Temperature scaling ──────────────────────────────────────────────────

def fit_temperature_multiclass(logits: torch.Tensor, labels: torch.Tensor, device="cpu"):
    """Fit optimal T* by minimizing NLL on validation set. Returns float."""
    logits = logits.to(device).detach()
    labels = labels.to(device).long().detach()
    T = torch.ones(1, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([T], lr=0.05, max_iter=200, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / T.clamp(min=1e-4), labels)
        loss.backward()
        return loss
    opt.step(closure)
    return float(T.detach().cpu().item())


# ── Analytical β(T) prediction ────────────────────────────────────────────

def predict_beta_analytical(logits_binary: np.ndarray, T: float) -> float:
    """
    β(T) = E[σ(-|ℓ|/T)]  where σ is sigmoid.
    This follows from min(σ(z), 1-σ(z)) = σ(-|z|).
    """
    z = -np.abs(np.asarray(logits_binary, dtype=np.float64)) / max(T, 1e-9)
    z = np.clip(z, -60, 60)
    return float(np.mean(1.0 / (1.0 + np.exp(-z))))


# ── CIFAR-10 binary split definitions ─────────────────────────────────────

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

BINARY_SPLITS = {
    "animals_vs_artifacts": {
        "pos": ["cat", "deer", "dog", "frog", "horse"],
        "neg": ["airplane", "automobile", "bird", "ship", "truck"],
    },
    "land_vs_other": {
        "pos": ["automobile", "truck", "cat", "deer", "dog", "horse"],
        "neg": ["airplane", "ship", "bird", "frog"],
    },
    "odd_vs_even": {
        "pos": ["airplane", "bird", "deer", "frog", "ship"],
        "neg": ["automobile", "cat", "dog", "horse", "truck"],
    },
    "first5_vs_last5": {
        "pos": ["airplane", "automobile", "bird", "cat", "deer"],
        "neg": ["dog", "frog", "horse", "ship", "truck"],
    },
}

_NAME2IDX = {c: i for i, c in enumerate(CIFAR10_CLASSES)}


def make_binary_probs(probs_10c: np.ndarray, split_name: str) -> np.ndarray:
    """Sum 10-class probs for positive classes → binary P(pos)."""
    pos_idx = [_NAME2IDX[c] for c in BINARY_SPLITS[split_name]["pos"]]
    return np.clip(probs_10c[:, pos_idx].sum(axis=1), 0.0, 1.0)


def make_binary_labels(labels_10c: np.ndarray, split_name: str) -> np.ndarray:
    """Convert 10-class labels to binary {0, 1}."""
    pos_idx = set(_NAME2IDX[c] for c in BINARY_SPLITS[split_name]["pos"])
    return np.array([1.0 if int(y) in pos_idx else 0.0 for y in labels_10c])


def make_binary_logits(logits_10c: np.ndarray, split_name: str) -> np.ndarray:
    """Convert 10-class logits to binary logit via logsumexp."""
    from scipy.special import logsumexp
    pos_idx = [_NAME2IDX[c] for c in BINARY_SPLITS[split_name]["pos"]]
    neg_idx = [_NAME2IDX[c] for c in BINARY_SPLITS[split_name]["neg"]]
    return logsumexp(logits_10c[:, pos_idx], axis=1) - logsumexp(logits_10c[:, neg_idx], axis=1)


# ── Reproducibility ───────────────────────────────────────────────────────

def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
