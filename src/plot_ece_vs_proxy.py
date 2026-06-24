"""
Figure: calibration quality (ECE) and the Bayes proxy are different objectives.

Uses the EXISTING results/hypB_results.json -- no training, runs in ~2 seconds.

For each split, plots ECE(T) and B(pT) on twin axes. The key visual:
ECE has a minimum near T ~ 1.25 (the well-calibrated point), while the
proxy B(pT) rises monotonically straight through it. A model can be at
its best-calibrated temperature and still report a proxy value that is
arbitrary relative to other calibration choices.

Run:  python src/plot_ece_vs_proxy.py
"""

import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")


def main():
    in_path = os.path.join(RESULTS_DIR, "hypB_results.json")
    if not os.path.exists(in_path):
        print(f"ERROR: {in_path} not found. Run hypB_temperature_sweep.py first.")
        sys.exit(1)

    with open(in_path) as f:
        hypB = json.load(f)

    os.makedirs(FIG_DIR, exist_ok=True)

    # ── 2x2 grid: one panel per split ──
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    axes = axes.ravel()

    for ax, (split, rows) in zip(axes, hypB.items()):
        Ts = [r["T"] for r in rows]
        eces = [r["ECE"] for r in rows]
        betas = [r["beta_proxy"] for r in rows]

        T_min_ece = Ts[int(np.argmin(eces))]

        l1, = ax.plot(Ts, betas, "o-", color="tab:blue", ms=4, label="B(pT) proxy")
        ax.set_xlabel("Temperature T")
        ax.set_ylabel("B(pT)", color="tab:blue")
        ax.tick_params(axis="y", labelcolor="tab:blue")

        ax2 = ax.twinx()
        l2, = ax2.plot(Ts, eces, "s--", color="tab:red", ms=4, label="ECE")
        ax2.set_ylabel("ECE", color="tab:red")
        ax2.tick_params(axis="y", labelcolor="tab:red")

        ax.axvline(T_min_ece, color="gray", ls=":", lw=1.2)
        ax.annotate(f"best calibration\nT = {T_min_ece:.2f}",
                    xy=(T_min_ece, max(betas) * 0.55),
                    fontsize=8, color="gray", ha="left")

        ax.set_title(split.replace("_", " "), fontsize=10)
        ax.legend(handles=[l1, l2], fontsize=8, loc="upper left")
        ax.grid(alpha=0.25)

    fig.suptitle("Calibration quality (ECE) vs Bayes proxy: distinct objectives\n"
                 "ECE reaches its minimum while the proxy keeps rising", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = os.path.join(FIG_DIR, "ece_vs_proxy_decoupling.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")

    # ── Print the table backing the claim ──
    print(f"\n{'Split':<24s} {'T @ min ECE':>11s} {'min ECE':>9s} "
          f"{'B at that T':>12s} {'B at T=0.25':>12s} {'B at T=5.0':>11s}")
    print("-" * 84)
    for split, rows in hypB.items():
        Ts = [r["T"] for r in rows]
        eces = [r["ECE"] for r in rows]
        betas = [r["beta_proxy"] for r in rows]
        i = int(np.argmin(eces))
        print(f"{split:<24s} {Ts[i]:>11.2f} {eces[i]:>9.5f} "
              f"{betas[i]:>12.5f} {betas[0]:>12.5f} {betas[-1]:>11.5f}")
    print("\nClaim for the paper: even at the best-calibrated temperature, the")
    print("proxy value is an artifact of the calibration choice, since equally")
    print("valid calibration states yield proxies spanning the full range above.")


if __name__ == "__main__":
    main()
