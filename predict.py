"""
Inference Script - Deepfake Detection
Usage:
    # Single video
    python predict.py --video path/to/video.mp4 --weights checkpoints/best_model.pth

    # Folder of videos
    python predict.py --video_dir path/to/videos/ --weights checkpoints/best_model.pth
"""

import os
import cv2
import argparse
import numpy as np
from pathlib import Path
from PIL import Image

import torch
import torch.nn.functional as F
from torchvision import transforms

from model   import build_model
from dataset import extract_frames, get_transforms


def load_model(weights_path, device):
    model = build_model().to(device)
    if weights_path and Path(weights_path).exists():
        ckpt = torch.load(weights_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        print(f"[OK] Loaded weights from {weights_path}")
    else:
        print("[!] No weights found - using random init (for testing only)")
    model.eval()
    return model


@torch.no_grad()
def predict_video(model, video_path, num_frames=10, img_size=224, device="cpu"):
    """
    Predict whether a video is REAL or FAKE.

    Returns:
        dict: {
            'label': 'FAKE' or 'REAL',
            'confidence': float (0-1, probability of FAKE),
            'frame_scores': list of per-frame fake probabilities
        }
    """
    transform = get_transforms("val", img_size)
    frames    = extract_frames(video_path, num_frames, img_size)

    if not frames:
        return {"label": "ERROR", "confidence": 0.0, "frame_scores": []}

    while len(frames) < num_frames:
        frames.append(frames[-1])
    frames = frames[:num_frames]

    tensors = torch.stack([transform(f) for f in frames]).to(device)  # (T, C, H, W)

    # Keep per-frame probabilities for interpretability, but decide using
    # the same logit-level aggregation as training (average logits then softmax).
    logits = model(tensors)                               # (T, 2)
    frame_probs = F.softmax(logits, dim=1)[:, 1]          # (T,) per-frame P(fake)

    video_logits = logits.mean(dim=0, keepdim=True)       # (1, 2) aggregate like training
    video_prob   = F.softmax(video_logits, dim=1)[0, 1].item()

    label = "FAKE" if video_prob >= 0.5 else "REAL"

    return {
        "label":        label,
        "confidence":   float(video_prob),
        "frame_scores": frame_probs.cpu().numpy().tolist(),
    }


def print_result(video_path, result):
    bar_len    = 40
    confidence = result["confidence"]
    filled     = int(bar_len * confidence)
    bar        = "#" * filled + "-" * (bar_len - filled)

    label  = result["label"]
    verdict = "FAKE" if label == "FAKE" else "REAL"
    color   = "\033[91m" if label == "FAKE" else "\033[92m"
    reset   = "\033[0m"

    print(f"\n{'-'*60}")
    print(f"  File       : {Path(video_path).name}")
    print(f"  Verdict    : {color}{verdict}{reset}")
    print(f"  Fake Prob  : {confidence:.2%}")
    print(f"  [{bar}] {confidence:.2%}")
    print(f"  Frame scores: {[f'{s:.2f}' for s in result['frame_scores']]}")
    print(f"{'-'*60}")


def main():
    parser = argparse.ArgumentParser("Deepfake Detector - Inference")
    parser.add_argument("--video",      type=str, default=None, help="Single video path")
    parser.add_argument("--video_dir",  type=str, default=None, help="Folder of videos")
    parser.add_argument("--weights",    type=str, default="checkpoints/best_model.pth")
    parser.add_argument("--num_frames", type=int, default=10)
    parser.add_argument("--img_size",   type=int, default=224)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = load_model(args.weights, device)

    videos = []
    if args.video:
        videos = [args.video]
    elif args.video_dir:
        ext    = [".mp4", ".avi", ".mov", ".mkv"]
        videos = [str(p) for p in Path(args.video_dir).glob("*")
                  if p.suffix.lower() in ext]
    else:
        # Demo mode - run on webcam snapshot
        print("[Demo] No video specified. Running synthetic test...")
        demo_tensor = torch.randn(10, 3, 224, 224).to(device)
        with torch.no_grad():
            logits = model(demo_tensor)
            probs  = torch.softmax(logits, dim=1)[:, 1]
        print(f"  Demo frame scores: {probs.cpu().numpy().round(3)}")
        print(f"  Avg fake prob: {probs.mean().item():.3f}")
        return

    print(f"\nProcessing {len(videos)} video(s) on {device}...")
    results = []
    for vp in videos:
        r = predict_video(model, vp, args.num_frames, args.img_size, device)
        print_result(vp, r)
        results.append((vp, r))

    if len(results) > 1:
        fakes = sum(1 for _, r in results if r["label"] == "FAKE")
        print(f"\n[Summary] {fakes}/{len(results)} videos classified as FAKE")


if __name__ == "__main__":
    main()
