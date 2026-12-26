# The Calibration Channel Determines the Bayes-Error Proxy

**An Exact Law for Temperature-Induced Distortion**

**Author:** Shreyas Pradeepkumar Khandale  
**Affiliation:** School of Computing, Binghamton University (SUNY)  
**Paper:** [arXiv:2607.18162](https://arxiv.org/abs/2607.18162)  
**Venue:** Accepted poster (non-archival), [NeurIPS 2026 TAE (Trust-AI-Eval) Workshop](https://neurips.cc/virtual/2026/178281)  
**Author page:** [shreyas-khandale.netlify.app](https://shreyas-khandale.netlify.app/)

---

## Overview

The soft-label Bayes-error estimator `β(z) = E[min(z, 1−z)]` of
[Ishida et al. (ICLR 2023)](https://github.com/takashiishida/irreducible)
estimates the irreducible error of a binary task directly from probability-valued
labels. [Ushio et al. (2025)](https://arxiv.org/abs/2505.20761) showed that this
estimator is fragile when the probabilities are not the true posterior — even
perfectly calibrated soft labels can give a substantially inaccurate estimate — and
proposed isotonic calibration as a consistent remedy.

This repository **complements** that line of work by characterizing **exactly how**
the most common post-hoc calibration map — temperature scaling — distorts the proxy.

The key results:

- **An exact, model-free identity** reducing the temperature-scaled proxy to the
  classifier's *margin* distribution.
- **A bijection theorem:** holding a classifier completely fixed — same decisions,
  same test error — temperature alone can drive the proxy to *any* value in `(0, ½)`.
- **A two-parameter Gaussian closed form** for the entire proxy-versus-temperature
  curve, validated to within `0.018` across three datasets.
- **Empirical validation** on CIFAR-10, Fashion-MNIST, and SVHN (eight binary tasks):
  the proxy varies by **56×–980×** at constant test error.

The practical message: a Bayes-error proxy is interpretable only together with the
mechanism that produced its probabilities.

---

## Key Result at a Glance

| Dataset | Task | Test error (fixed) | β(T) range | Ratio |
|---|---|---|---|---|
| Fashion-MNIST | garments vs. rest | 0.0015 | [0.0001625, 0.1593] | **980×** |
| SVHN | odd vs. even | 0.0149 | [0.001189, 0.1843] | 155× |
| CIFAR-10 | animals vs. artifacts | 0.0145 | [0.001458, 0.1897] | 130× |

The test error is constant to six decimal places across every temperature; only the
proxy moves. The closed form `β(T) ≈ Φ(−λμ / √(T² + λ²s²))` reproduces these curves
from just two fitted parameters. (Full eight-task table in the paper.)

---

## Repository Structure

```
src/
  utils.py                    Shared functions: proxy, ECE/NLL, temperature fns, bootstrap CIs
  train_ensemble.py           Train 5× ResNet-18 on CIFAR-10 (Step 1)
  hypA_channel_analysis.py    Human-aggregation channel: CIFAR-10H vs. ensemble
  hypA_ensemble_ablation.py   Proxy vs. ensemble size (K = 1…5) + human channel
  hypB_temperature_sweep.py   Calibration channel: temperature sweep (the main result)
  hypB_multidataset.py        Temperature sweep across CIFAR-10, Fashion-MNIST, SVHN
  plot_ece_vs_proxy.py        ECE-vs-proxy decoupling figure
  verify_theory.py            Fit Gaussian (μ, s) and overlay the closed form on real logits
configs/
  default.yaml                Hyperparameters and split definitions
scripts/
  run_all.sh                  End-to-end reproduction
results/
  *.json                      Numerical results (proxy ranges, theory verification)
  figures/                    Publication figures
docs/
  preliminary_results.pdf     Project write-up
```

> **Note on data and weights.** Datasets (CIFAR-10, Fashion-MNIST, SVHN, CIFAR-10H)
> and trained model weights are intentionally excluded from version control. The
> datasets download automatically on first run via `torchvision`; CIFAR-10H is
> available from the [original repository](https://github.com/jcpeterson/cifar-10h).

---

## Reproducing the Results

Tested on Windows (PowerShell) with an RTX 5070 Laptop GPU. A CUDA GPU is needed only
for training the ensemble; all analysis steps run on CPU in minutes using cached logits.

### Setup

```powershell
git clone https://github.com/sherurox/bayes-proxy-channel.git
cd bayes-proxy-channel
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Workflow

```powershell
# Step 1 — Train the CIFAR-10 ensemble (~60–90 min on GPU; produces logits)
python src/train_ensemble.py

# Step 2 — Calibration channel: the main temperature-distortion result
python src/hypB_temperature_sweep.py      # CIFAR-10
python src/hypB_multidataset.py           # adds Fashion-MNIST and SVHN

# Step 3 — Validate the closed-form theory against the real logits
python src/verify_theory.py

# Step 4 — Supporting analyses
python src/hypA_channel_analysis.py       # human vs. model channel
python src/hypA_ensemble_ablation.py      # proxy vs. ensemble size
python src/plot_ece_vs_proxy.py           # calibration-vs-proxy decoupling
```

Or run everything end to end:

```bash
bash scripts/run_all.sh
```

### Outputs

| File | Contents |
|---|---|
| `results/hypB_results.json` | Temperature sweep: test error and proxy per task |
| `results/theory_verification.json` | Fitted (μ, s) and closed-form error per dataset |
| `results/hypA_ablation_results.json` | Proxy vs. ensemble size, plus human channel |
| `results/figures/theory_verification.png` | Closed form overlaid on the empirical proxy |
| `results/figures/ece_vs_proxy_decoupling.png` | ECE minimum does not stabilize the proxy |

---

## Method in Brief

1. Train a fixed binary classifier; temperature scaling `p_T(x) = σ(ℓ(x)/T)` leaves
   its decisions — and its 0–1 test error — exactly unchanged.
2. Sweep `T` and evaluate `β(T) = E[min(p_T, 1−p_T)]`.
3. A margin-folding identity reduces this to `β(T) = E[σ(−|ℓ|/T)]`, exact for any
   classifier; under a Gaussian logit model it admits the closed form above.
4. Empirically, `β` traverses orders of magnitude while accuracy is pinned — the proxy
   is a property of the (task, channel) pair, not the task alone.

---

## References

1. Ishida, Yamane, Charoenphakdee, Niu, Sugiyama. *Is the performance of my deep
   network too good to be true? A direct approach to estimating the Bayes error in
   binary classification.* ICLR 2023.
2. Ushio, Ishida, Sugiyama. *Practical estimation of the optimal classification error
   with soft labels and calibration.* arXiv:2505.20761, 2025.
3. Guo, Pleiss, Sun, Weinberger. *On calibration of modern neural networks.* ICML 2017.
4. Jeong, Cardone, Dytso. *Demystifying the optimal performance of multi-class
   classification.* NeurIPS 2023.
5. Peterson, Battleday, Griffiths, Russakovsky. *Human uncertainty makes classification
   more robust.* ICCV 2019.
6. Lakshminarayanan, Pritzel, Blundell. *Simple and scalable predictive uncertainty
   estimation using deep ensembles.* NeurIPS 2017.
7. Cover, Hart. *Nearest neighbor pattern classification.* IEEE Trans. Information
   Theory, 1967.
8. Berisha, Wisler, Hero, Spanias. *Empirically estimable classification bounds based
   on a nonparametric divergence measure.* IEEE Trans. Signal Processing, 2016.
9. Sekeh, Oselio, Hero. *Learning to bound the multi-class Bayes error.* IEEE Trans.
   Signal Processing, 2020.

**Datasets & models:** CIFAR-10 (Krizhevsky 2009), Fashion-MNIST (Xiao et al. 2017),
SVHN (Netzer et al. 2011), ResNet (He et al. 2016), CIFAR-10H (Peterson et al. 2019).

---

## Citation

```bibtex
@misc{khandale2026calibration,
  title         = {The Calibration Channel Determines the Bayes-Error Proxy:
                   An Exact Law for Temperature-Induced Distortion},
  author        = {Khandale, Shreyas Pradeepkumar},
  year          = {2026},
  eprint        = {2607.18162},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG}
}
```
