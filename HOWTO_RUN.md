# HOW TO RUN — Step by Step on Windows (HP Omen RTX 5070)

## SETUP (one time, ~5 min)

Open PowerShell. Run these one at a time (NOT with &&):

```powershell
cd C:\Users\YourName\Projects
git clone https://github.com/sherurox/bayes-proxy-channel.git
cd bayes-proxy-channel
pip install -r requirements.txt
pip install scipy
```

Verify GPU is detected:
```powershell
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```
Should print `True` and `NVIDIA GeForce RTX 5070`.


## STEP 1: Train Ensemble (~60-90 min)

```powershell
python src/train_ensemble.py
```

What happens:
- Downloads CIFAR-10 (~170MB, first time only)
- Trains 5 ResNet-18 models, 200 epochs each
- Each model takes ~12-18 min on RTX 5070
- Progress prints every 10 epochs

What to expect on screen:
```
Device: cuda
Ensemble: 5 models x 200 epochs
==================================================
  MEMBER 1/5
==================================================
    [epoch  10/200]  val_acc = 0.8234  best = 0.8234
    [epoch  20/200]  val_acc = 0.8856  best = 0.8856
    ...
    [epoch 200/200]  val_acc = 0.9412  best = 0.9438
    T* = 1.2345
```

Expected final numbers:
- Each member val_acc: 0.93 - 0.95
- Temperatures T*: 0.8 - 1.5 (varies per member)
- Ensemble 10-class test acc: 0.94 - 0.96

Files created:
- results/p10_test_ensemble.npy (ensemble probabilities)
- results/hypB_test_logits.npy (logits from member 1, for HypB)
- results/test_labels_10c.npy (test labels)
- results/ensemble_meta.json (metadata)


## STEP 2: Run HypA (~2 min, no GPU needed)

```powershell
python src/hypA_channel_analysis.py
```

What happens:
- Clones CIFAR-10H repo from GitHub (~first time)
- Loads human vote fractions and ensemble posteriors
- Computes proxy for 4 binary splits
- Generates scatter plots and bar chart

What to expect on screen:
```
Ishida Prop. 3.6 bound: 0.XXXXXX  (n=10000, m=51)

Split                      B(human)     B(ref)        Gap    Rel%   >3.6?
---------------------------------------------------------------------------
animals_vs_artifacts        0.01XXXX   0.0XXXXX   -0.XXXXXX  -9X.X%    YES
first5_vs_last5             0.03XXXX   0.2XXXXX   -0.XXXXXX  -8X.X%    YES
land_vs_other               0.01XXXX   0.1XXXXX   -0.XXXXXX  -9X.X%    YES
odd_vs_even                 0.02XXXX   0.1XXXXX   -0.XXXXXX  -8X.X%    YES
```

KEY THING TO CHECK: The ">3.6?" column should say YES for all splits.
This means the gap EXCEEDS what Ishida's Prop 3.6 predicts from
finite-sample effects alone — evidence of genuine channel distortion.

Files created:
- results/figures/hypA_scatter_*.png (4 scatter plots)
- results/figures/hypA_bar_comparison.png (bar chart)
- results/hypA_results.json


## STEP 3: Run HypB (~2 min with cached logits)

```powershell
python src/hypB_temperature_sweep.py
```

What happens:
- Loads cached logits from Step 1
- Sweeps 11 temperature values per binary split
- Computes empirical proxy + analytical prediction

What to expect on screen:
```
--- animals_vs_artifacts ---
      T       err     B(pT)    B_pred       gap      ECE
   0.25   0.0XXXX   0.00XXX   0.00XXX   -0.0XXXX  0.XXXXX
   0.50   0.0XXXX   0.0XXXX   0.0XXXX   -0.0XXXX  0.XXXXX
   1.00   0.0XXXX   0.0XXXX   0.0XXXX   +0.0XXXX  0.XXXXX
   ...
   5.00   0.0XXXX   0.2XXXX   0.2XXXX   +0.1XXXX  0.XXXXX
```

KEY THINGS TO CHECK:
1. The "err" column should be CONSTANT (same value for all T)
2. The "B(pT)" column should INCREASE as T increases
3. "B_pred" should closely match "B(pT)" (analytical prediction works)
4. "gap" goes from negative to positive (proxy crosses the error)

Files created:
- results/figures/hypB_sweep_*.png (4 sweep plots)
- results/figures/hypB_gap_*.png (4 gap plots)
- results/hypB_results.json


## WHAT TO SHARE WITH ME AFTER RUNNING

Send me these files:
1. results/ensemble_meta.json
2. results/hypA_results.json
3. results/hypB_results.json
4. One screenshot of the terminal output for each step

That's it. I'll review the numbers and we plan next steps.


## TROUBLESHOOTING

"CUDA out of memory":
  - Close other GPU apps (games, browsers with GPU acceleration)
  - Reduce batch size: edit BATCH_SIZE = 128 in train_ensemble.py

"ModuleNotFoundError: No module named 'scipy'":
  - Run: pip install scipy

"git clone fails" (for CIFAR-10H):
  - Install git: https://git-scm.com/download/win
  - Or manually download from https://github.com/jcpeterson/cifar-10h

"num_workers error":
  - Already handled (set to 0 on Windows), but if issues persist,
    search for NUM_WORKERS in the script and set to 0
