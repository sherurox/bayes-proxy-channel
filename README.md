# Channel Dependence of Bayes-Error Proxies

**Authors:** Shreyas P. Khandale, Adnan Siraj Rakin  
**Affiliation:** School of Computing, Binghamton University (SUNY)

## What This Does

We show that the Bayes-error proxy `β(z) = E[min(z, 1-z)]` from
[Ishida et al. (ICLR 2023)](https://github.com/takashiishida/irreducible)
is **not an intrinsic task property** — it depends on the channel that
produces the probability signal `z`.

## Repo Structure

```
src/
  utils.py                  ← all shared functions (defined ONCE)
  train_ensemble.py         ← Step 1: train 5 ResNet-18 models on CIFAR-10
  hypA_channel_analysis.py  ← Step 2: human aggregation channel (CIFAR-10H)
  hypB_temperature_sweep.py ← Step 3: calibration channel (temperature sweep)
configs/
  default.yaml
results/                    ← generated outputs go here
  figures/                  ← plots
docs/
  preliminary_results.pdf   ← pitch document
```

## Quick Start (Windows PowerShell)

```powershell
# 1. Clone and setup
cd C:\Users\YourName\Projects
git clone https://github.com/sherurox/bayes-proxy-channel.git
cd bayes-proxy-channel
pip install -r requirements.txt

# 2. Train ensemble (~60-90 min on RTX 5070)
python src/train_ensemble.py

# 3. Run HypA (~2 min, no GPU needed)
python src/hypA_channel_analysis.py

# 4. Run HypB (~2 min with cached logits)
python src/hypB_temperature_sweep.py

# 5. Check results
dir results\figures\
```

## Expected Outputs

After all three scripts:
- `results/p10_test_ensemble.npy` — ensemble probabilities (10000 x 10)
- `results/hypA_results.json` — proxy gaps for 4 binary splits
- `results/hypB_results.json` — temperature sweep data
- `results/figures/` — all publication-quality plots

## References

- Ishida et al., ICLR 2023 (target paper)
- Peterson et al., ICCV 2019 (CIFAR-10H)
- Guo et al., ICML 2017 (calibration)
