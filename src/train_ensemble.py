"""
Train calibrated ResNet-18 ensemble on CIFAR-10.
Outputs: p10_test_ensemble.npy, test_labels_10c.npy, ensemble_meta.json

Run:  python src/train_ensemble.py
Time: ~60-90 min on RTX 5070 (5 models x 200 epochs)
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset

# Add src/ to path so utils imports work
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import set_seed, fit_temperature_multiclass


# ── Config ────────────────────────────────────────────────────────────────

ENSEMBLE_SIZE = 5
EPOCHS = 200
BATCH_SIZE = 256
LR = 0.1
WEIGHT_DECAY = 5e-4
VAL_SIZE = 5000
SEED = 42
# Windows: num_workers=0 avoids multiprocessing errors
NUM_WORKERS = 0 if os.name == "nt" else 2
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


# ── Model ─────────────────────────────────────────────────────────────────

def build_resnet18():
    """ResNet-18 adapted for 32x32 CIFAR images."""
    model = torchvision.models.resnet18(weights=None, num_classes=10)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


# ── Data ──────────────────────────────────────────────────────────────────

def get_loaders():
    mean, std = (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)

    tf_train = T.Compose([
        T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(),
        T.ToTensor(), T.Normalize(mean, std),
    ])
    tf_test = T.Compose([T.ToTensor(), T.Normalize(mean, std)])

    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")

    train_full = torchvision.datasets.CIFAR10(data_dir, train=True, download=True, transform=tf_train)
    val_base = torchvision.datasets.CIFAR10(data_dir, train=True, download=False, transform=tf_test)
    test_ds = torchvision.datasets.CIFAR10(data_dir, train=False, download=True, transform=tf_test)

    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(train_full))

    train_loader = DataLoader(Subset(train_full, idx[VAL_SIZE:]),
                              batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(Subset(val_base, idx[:VAL_SIZE]),
                            batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=NUM_WORKERS, pin_memory=True)

    return train_loader, val_loader, test_loader


# ── Training ──────────────────────────────────────────────────────────────

def train_one(train_loader, val_loader, device, member_id):
    """Train a single ResNet-18. Returns (model_on_device, best_val_acc)."""
    set_seed(100 + member_id)
    model = build_resnet18().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_acc, best_state = 0.0, None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
        scheduler.step()

        # Validate every 10 epochs (faster)
        if epoch % 10 == 0 or epoch == EPOCHS:
            model.eval()
            correct = 0
            with torch.no_grad():
                for x, y in val_loader:
                    correct += (model(x.to(device)).argmax(1) == y.to(device)).sum().item()
            acc = correct / len(val_loader.dataset)
            if acc > best_acc:
                best_acc = acc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            print(f"    [epoch {epoch:3d}/{EPOCHS}]  val_acc = {acc:.4f}  best = {best_acc:.4f}")

    model.load_state_dict(best_state)
    return model.to(device), best_acc


@torch.no_grad()
def get_logits(model, loader, device):
    model.eval()
    all_logits, all_y = [], []
    for x, y in loader:
        all_logits.append(model(x.to(device)).cpu())
        all_y.append(y)
    return torch.cat(all_logits), torch.cat(all_y)


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Ensemble: {ENSEMBLE_SIZE} models x {EPOCHS} epochs")
    print(f"This will take ~60-90 min on RTX 5070\n")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    train_loader, val_loader, test_loader = get_loaders()

    all_test_probs = []
    member_accs = []
    temperatures = []

    for k in range(ENSEMBLE_SIZE):
        print(f"\n{'='*50}")
        print(f"  MEMBER {k+1}/{ENSEMBLE_SIZE}")
        print(f"{'='*50}")

        model, val_acc = train_one(train_loader, val_loader, device, k)
        member_accs.append(val_acc)

        # Temperature scaling on val set
        val_logits, val_y = get_logits(model, val_loader, device)
        T_star = fit_temperature_multiclass(val_logits, val_y, device)
        temperatures.append(T_star)
        print(f"    T* = {T_star:.4f}")

        # Calibrated test probs
        test_logits, test_y = get_logits(model, test_loader, device)
        test_probs = F.softmax(test_logits / T_star, dim=1).numpy()
        all_test_probs.append(test_probs)

        # Also save raw logits (needed for HypB)
        if k == 0:
            np.save(os.path.join(OUTPUT_DIR, "hypB_test_logits.npy"), test_logits.numpy())

    # Ensemble average
    p10_ensemble = np.mean(all_test_probs, axis=0)  # (10000, 10)
    labels_10c = test_y.numpy()

    # Ensemble accuracy
    ens_acc = (p10_ensemble.argmax(1) == labels_10c).mean()

    # Save
    np.save(os.path.join(OUTPUT_DIR, "p10_test_ensemble.npy"), p10_ensemble.astype(np.float32))
    np.save(os.path.join(OUTPUT_DIR, "test_labels_10c.npy"), labels_10c.astype(np.int32))

    meta = {
        "ensemble_size": ENSEMBLE_SIZE,
        "epochs": EPOCHS,
        "member_val_accs": member_accs,
        "temperatures": temperatures,
        "ensemble_test_acc_10c": float(ens_acc),
    }
    with open(os.path.join(OUTPUT_DIR, "ensemble_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n{'='*50}")
    print(f"  DONE")
    print(f"{'='*50}")
    print(f"  Val accs:      {[f'{a:.4f}' for a in member_accs]}")
    print(f"  Temperatures:  {[f'{t:.4f}' for t in temperatures]}")
    print(f"  Ensemble acc:  {ens_acc:.4f}")
    print(f"  Saved to:      {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
