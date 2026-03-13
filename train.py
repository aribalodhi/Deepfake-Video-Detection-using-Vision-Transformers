"""
Training Script - Deepfake Video Detection with ViT
Includes: mixed-precision, LR scheduling, early stopping, AUC tracking
"""

import os
import time
import argparse
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix

from model   import CViT, VideoDeepfakeDetector, build_model
from dataset import get_dataloaders, get_dfdc_dataloaders, SyntheticDeepfakeDataset
from torch.utils.data import DataLoader


# ----------------------- Config -----------------------

def get_args():
    p = argparse.ArgumentParser("Deepfake ViT Trainer")
    p.add_argument("--data_dir",   type=str,   default="./data/FaceForensics++")
    p.add_argument("--output_dir", type=str,   default="./checkpoints")
    p.add_argument("--epochs",     type=int,   default=20)
    p.add_argument("--batch_size", type=int,   default=8)
    p.add_argument("--lr",         type=float, default=1e-4)
    p.add_argument("--num_frames", type=int,   default=10)
    p.add_argument("--img_size",   type=int,   default=224)
    p.add_argument("--num_workers",type=int,   default=4)
    p.add_argument("--patience",   type=int,   default=5)
    p.add_argument("--dataset",    type=str,   default="ffpp",
                   choices=["ffpp", "dfdc"],
                   help="Choose dataset backend")
    p.add_argument("--dfdc_max_videos", type=int, default=None,
                   help="Optional cap on DFDC videos for quick experiments")
    p.add_argument("--demo_mode",  action="store_true",
                   help="Use synthetic data (no FF++ needed)")
    return p.parse_args()


# ----------------------- Metrics ----------------------

class AverageMeter:
    def __init__(self): self.reset()
    def reset(self): self.val = self.avg = self.sum = self.count = 0
    def update(self, val, n=1):
        self.val   = val
        self.sum  += val * n
        self.count += n
        self.avg   = self.sum / self.count


def compute_metrics(all_labels, all_probs, all_preds):
    labels_arr = np.array(all_labels)
    probs_arr  = np.array(all_probs)
    preds_arr  = np.array(all_preds)

    # roc_auc_score fails when only one class is present; guard to keep training running.
    if np.unique(labels_arr).size < 2:
        auc = float("nan")
    else:
        auc = roc_auc_score(labels_arr, probs_arr)

    acc = (preds_arr == labels_arr).mean()
    cm  = confusion_matrix(labels_arr, preds_arr)
    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)
    return {
        "auc": auc,
        "acc": acc,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp + 1e-8),
        "recall":    tp / (tp + fn + 1e-8),
    }


# ----------------------- Train/Val Loops --------------

def train_one_epoch(model, loader, criterion, optimizer, scaler, device, epoch):
    model.train()
    loss_meter = AverageMeter()
    all_labels, all_probs, all_preds = [], [], []

    for step, (frames, labels) in enumerate(loader):
        frames  = frames.to(device)    # (B, T, C, H, W)
        labels  = labels.to(device)

        optimizer.zero_grad()
        with autocast():
            B, T, C, H, W = frames.shape
            frames_flat = frames.view(B * T, C, H, W)
            logits = model(frames_flat)           # (B*T, 2)
            logits = logits.view(B, T, 2).mean(1) # (B, 2)
            loss   = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        probs = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
        preds = logits.argmax(1).detach().cpu().numpy()

        loss_meter.update(loss.item(), frames.size(0))
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs)
        all_preds.extend(preds)

        if step % 20 == 0:
            print(f"  Epoch {epoch} | Step {step}/{len(loader)} | Loss {loss_meter.avg:.4f}")

    metrics = compute_metrics(all_labels, all_probs, all_preds)
    metrics["loss"] = loss_meter.avg
    return metrics


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    loss_meter = AverageMeter()
    all_labels, all_probs, all_preds = [], [], []

    for frames, labels in loader:
        frames = frames.to(device)
        labels = labels.to(device)

        B, T, C, H, W = frames.shape
        frames_flat = frames.view(B * T, C, H, W)
        logits = model(frames_flat).view(B, T, 2).mean(1)
        loss   = criterion(logits, labels)

        probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        preds = logits.argmax(1).cpu().numpy()

        loss_meter.update(loss.item(), frames.size(0))
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs)
        all_preds.extend(preds)

    metrics = compute_metrics(all_labels, all_probs, all_preds)
    metrics["loss"] = loss_meter.avg
    return metrics


# ----------------------- Main -------------------------

def main():
    args = get_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*50}")
    print("  Deepfake Video Detection - Vision Transformer")
    print(f"  Device : {device}")
    print(f"  Epochs : {args.epochs}")
    mode_label = "DEMO (synthetic)" if args.demo_mode else ("DFDC (Kaggle)" if args.dataset == "dfdc" else "FaceForensics++")
    print(f"  Mode   : {mode_label}")
    print(f"{'='*50}\n")

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # -- Dataset --
    if args.demo_mode:
        print("[INFO] Demo mode: using synthetic dataset")
        train_ds = SyntheticDeepfakeDataset(200, args.num_frames)
        val_ds   = SyntheticDeepfakeDataset(60,  args.num_frames)
        test_ds  = SyntheticDeepfakeDataset(60,  args.num_frames)
        train_loader = DataLoader(train_ds, args.batch_size, shuffle=True,  num_workers=0)
        val_loader   = DataLoader(val_ds,   args.batch_size, shuffle=False, num_workers=0)
        test_loader  = DataLoader(test_ds,  args.batch_size, shuffle=False, num_workers=0)
    elif args.dataset == "dfdc":
        print("[INFO] Using DFDC dataset from Kaggle")
        loaders      = get_dfdc_dataloaders(args.data_dir, args.batch_size,
                                            args.num_frames, args.img_size,
                                            args.num_workers, max_videos=args.dfdc_max_videos)
        train_loader = loaders["train"]
        val_loader   = loaders["val"]
        test_loader  = loaders["test"]
    else:
        loaders      = get_dataloaders(args.data_dir, args.batch_size,
                                       args.num_frames, args.img_size, args.num_workers)
        train_loader = loaders["train"]
        val_loader   = loaders["val"]
        test_loader  = loaders["test"]

    # -- Model --
    model = build_model().to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[Model] CViT - {total_params:,} parameters\n")

    # -- Loss, Optimizer, Scheduler --
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler    = GradScaler()

    # -- Training Loop --
    best_auc      = 0.0
    patience_cnt  = 0
    history       = {"train": [], "val": []}

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        print(f"\n-- Epoch {epoch}/{args.epochs} --")

        train_m = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device, epoch)
        val_m   = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        history["train"].append(train_m)
        history["val"].append(val_m)

        print(f"\n  [Train] Loss:{train_m['loss']:.4f}  AUC:{train_m['auc']:.4f}  ACC:{train_m['acc']:.4f}")
        print(f"  [Val]   Loss:{val_m['loss']:.4f}  AUC:{val_m['auc']:.4f}  ACC:{val_m['acc']:.4f}")
        print(f"  Elapsed: {time.time()-t0:.1f}s")

        # Save best
        if val_m["auc"] > best_auc:
            best_auc     = val_m["auc"]
            patience_cnt = 0
            ckpt = {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "best_auc": best_auc,
                "args": vars(args),
            }
            torch.save(ckpt, f"{args.output_dir}/best_model.pth")
            print(f"  Saved best model (AUC: {best_auc:.4f})")
        else:
            patience_cnt += 1
            if patience_cnt >= args.patience:
                print(f"\n[Early Stop] No improvement for {args.patience} epochs.")
                break

    # -- Test Evaluation --
    print("\n" + "="*50)
    print("  FINAL TEST EVALUATION")
    print("="*50)
    ckpt = torch.load(f"{args.output_dir}/best_model.pth", map_location=device)
    model.load_state_dict(ckpt["model_state"])
    test_m = evaluate(model, test_loader, criterion, device)
    print(f"\n  AUC       : {test_m['auc']:.4f}")
    print(f"  Accuracy  : {test_m['acc']:.4f}")
    print(f"  Precision : {test_m['precision']:.4f}")
    print(f"  Recall    : {test_m['recall']:.4f}")
    print(f"  TP:{test_m['tp']}  TN:{test_m['tn']}  FP:{test_m['fp']}  FN:{test_m['fn']}")
    print("="*50)

    # Save history
    torch.save(history, f"{args.output_dir}/training_history.pth")
    print(f"\n[Done] Checkpoints saved to: {args.output_dir}/")


if __name__ == "__main__":
    main()
