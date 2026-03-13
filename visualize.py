"""
Visualization Script — Training curves, ROC, Confusion Matrix, Attention Maps
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path
from sklearn.metrics import roc_curve, auc, confusion_matrix

import torch
import torch.nn.functional as F

from model   import build_model
from dataset import SyntheticDeepfakeDataset, get_transforms
from torch.utils.data import DataLoader


# ─── Plot Training History ───────────────────────────

def plot_training_history(history_path, save_dir="./plots"):
    Path(save_dir).mkdir(exist_ok=True)
    history = torch.load(history_path)

    epochs     = range(1, len(history["train"]) + 1)
    train_auc  = [m["auc"]  for m in history["train"]]
    val_auc    = [m["auc"]  for m in history["val"]]
    train_loss = [m["loss"] for m in history["train"]]
    val_loss   = [m["loss"] for m in history["val"]]
    train_acc  = [m["acc"]  for m in history["train"]]
    val_acc    = [m["acc"]  for m in history["val"]]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("Deepfake ViT — Training History", fontsize=14, fontweight="bold")

    for ax, (tr, vl, title) in zip(axes, [
        (train_loss, val_loss, "Loss"),
        (train_auc,  val_auc,  "AUC"),
        (train_acc,  val_acc,  "Accuracy"),
    ]):
        ax.plot(epochs, tr, "b-o", label="Train", markersize=4)
        ax.plot(epochs, vl, "r-o", label="Val",   markersize=4)
        ax.set_title(title); ax.set_xlabel("Epoch"); ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{save_dir}/training_history.png", dpi=150)
    print(f"[Saved] {save_dir}/training_history.png")
    plt.show()


# ─── ROC Curve ──────────────────────────────────────

def plot_roc_curve(labels, probs, save_dir="./plots"):
    Path(save_dir).mkdir(exist_ok=True)
    fpr, tpr, _ = roc_curve(labels, probs)
    roc_auc     = auc(fpr, tpr)

    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, "b-", lw=2, label=f"ROC AUC = {roc_auc:.4f}")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.fill_between(fpr, tpr, alpha=0.1, color="blue")
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC Curve — Deepfake Detection", fontweight="bold")
    plt.legend(); plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/roc_curve.png", dpi=150)
    print(f"[Saved] {save_dir}/roc_curve.png")
    plt.show()


# ─── Confusion Matrix ────────────────────────────────

def plot_confusion_matrix(labels, preds, save_dir="./plots"):
    Path(save_dir).mkdir(exist_ok=True)
    cm = confusion_matrix(labels, preds)

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["REAL", "FAKE"],
                yticklabels=["REAL", "FAKE"],
                linewidths=0.5)
    plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.title("Confusion Matrix — Deepfake Detection", fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{save_dir}/confusion_matrix.png", dpi=150)
    print(f"[Saved] {save_dir}/confusion_matrix.png")
    plt.show()


# ─── Frame Score Timeline ────────────────────────────

def plot_frame_scores(frame_scores, video_name="sample_video", save_dir="./plots"):
    Path(save_dir).mkdir(exist_ok=True)
    frames = range(1, len(frame_scores) + 1)

    plt.figure(figsize=(10, 4))
    plt.bar(frames, frame_scores,
            color=["#e74c3c" if s >= 0.5 else "#2ecc71" for s in frame_scores],
            alpha=0.8, edgecolor="black", linewidth=0.5)
    plt.axhline(0.5, color="orange", linestyle="--", lw=1.5, label="Threshold = 0.5")
    plt.xlabel("Frame"); plt.ylabel("P(Fake)")
    plt.title(f"Per-Frame Deepfake Probability — {video_name}", fontweight="bold")
    plt.ylim(0, 1); plt.legend(); plt.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(f"{save_dir}/frame_scores_{video_name}.png", dpi=150)
    print(f"[Saved] {save_dir}/frame_scores_{video_name}.png")
    plt.show()


# ─── Full Evaluation Dashboard ───────────────────────

def run_full_evaluation(weights_path=None, save_dir="./plots"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = build_model().to(device)

    if weights_path and Path(weights_path).exists():
        ckpt = torch.load(weights_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
    model.eval()

    # Synthetic test set
    ds     = SyntheticDeepfakeDataset(200, num_frames=10)
    loader = DataLoader(ds, batch_size=16, num_workers=0)

    all_labels, all_probs, all_preds = [], [], []

    with torch.no_grad():
        for frames, labels in loader:
            B, T, C, H, W = frames.shape
            frames_flat = frames.view(B * T, C, H, W).to(device)
            logits = model(frames_flat).view(B, T, 2).mean(1)
            probs  = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            preds  = logits.argmax(1).cpu().numpy()

            all_labels.extend(labels.numpy())
            all_probs.extend(probs)
            all_preds.extend(preds)

    plot_roc_curve(all_labels, all_probs, save_dir)
    plot_confusion_matrix(all_labels, all_preds, save_dir)

    # Demo frame scores
    demo_scores = list(np.random.beta(5, 2, 10))   # Simulated high-fake-prob video
    plot_frame_scores(demo_scores, "demo_fake_video", save_dir)


if __name__ == "__main__":
    run_full_evaluation(weights_path="checkpoints/best_model.pth")
