"""
Dataset Loader for FaceForensics++ (FF++)
Supports: Deepfakes, Face2Face, FaceSwap, NeuralTextures manipulations
Dataset: https://github.com/ondyari/FaceForensics
"""

import os
import cv2
import json
import random
import numpy as np
from pathlib import Path
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from typing import List, Tuple


# ─────────────────────────────────────────────
# FF++ Directory Structure Expected:
#
# data/FaceForensics++/
# ├── original_sequences/
# │   └── youtube/c23/videos/*.mp4
# ├── manipulated_sequences/
# │   ├── Deepfakes/c23/videos/*.mp4
# │   ├── Face2Face/c23/videos/*.mp4
# │   ├── FaceSwap/c23/videos/*.mp4
# │   └── NeuralTextures/c23/videos/*.mp4
# └── splits/
#     ├── train.json
#     ├── val.json
#     └── test.json
# ─────────────────────────────────────────────

MANIPULATIONS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]
COMPRESSION   = "c23"   # c0=raw, c23=light, c40=heavy


def get_transforms(split="train", img_size=224):
    if split == "train":
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2,
                                   saturation=0.1, hue=0.05),
            transforms.RandomGrayscale(p=0.05),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])


def extract_frames(video_path, num_frames=10, img_size=224):
    """Extract evenly-spaced frames from a video file."""
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total == 0:
        cap.release()
        return []

    indices = np.linspace(0, total - 1, num_frames, dtype=int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(frame))
    cap.release()
    return frames


class FaceForensicsDataset(Dataset):
    """
    FaceForensics++ Dataset for deepfake detection.
    Label 0 = REAL, Label 1 = FAKE
    """

    def __init__(self, root_dir, split="train", num_frames=10,
                 img_size=224, manipulations=None):
        """
        Args:
            root_dir (str): Path to FaceForensics++ root directory
            split (str): 'train', 'val', or 'test'
            num_frames (int): Frames to sample per video
            img_size (int): Resize dimension
            manipulations (list): Which manipulations to include
        """
        self.root_dir    = Path(root_dir)
        self.split       = split
        self.num_frames  = num_frames
        self.transform   = get_transforms(split, img_size)
        self.manipulations = manipulations or MANIPULATIONS

        self.samples = []   # list of (video_path, label)
        self._load_split()

    def _load_split(self):
        split_file = self.root_dir / "splits" / f"{self.split}.json"

        if split_file.exists():
            with open(split_file) as f:
                video_ids = json.load(f)
        else:
            # Auto-discover if no split file
            print(f"[Warning] No split file found at {split_file}. Auto-discovering videos.")
            video_ids = self._auto_discover()

        # Real videos
        real_dir = self.root_dir / "original_sequences" / "youtube" / COMPRESSION / "videos"
        for vid_id in video_ids:
            p = real_dir / f"{vid_id}.mp4"
            if p.exists():
                self.samples.append((p, 0))

        # Fake videos
        for manip in self.manipulations:
            fake_dir = self.root_dir / "manipulated_sequences" / manip / COMPRESSION / "videos"
            for vid_id in video_ids:
                p = fake_dir / f"{vid_id}.mp4"
                if p.exists():
                    self.samples.append((p, 1))

        print(f"[{self.split}] Loaded {len(self.samples)} videos "
              f"({sum(1 for _,l in self.samples if l==0)} real, "
              f"{sum(1 for _,l in self.samples if l==1)} fake)")

    def _auto_discover(self):
        real_dir = self.root_dir / "original_sequences" / "youtube" / COMPRESSION / "videos"
        if not real_dir.exists():
            return []
        all_ids = [p.stem for p in real_dir.glob("*.mp4")]
        random.shuffle(all_ids)
        n = len(all_ids)
        if self.split == "train":
            return all_ids[:int(0.7 * n)]
        elif self.split == "val":
            return all_ids[int(0.7 * n):int(0.85 * n)]
        else:
            return all_ids[int(0.85 * n):]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        video_path, label = self.samples[idx]
        frames = extract_frames(video_path, self.num_frames)

        if not frames:
            # Fallback: return black frames
            frames = [Image.fromarray(np.zeros((224, 224, 3), dtype=np.uint8))
                      for _ in range(self.num_frames)]

        # Pad if fewer frames extracted
        while len(frames) < self.num_frames:
            frames.append(frames[-1])
        frames = frames[:self.num_frames]

        tensor_frames = torch.stack([self.transform(f) for f in frames])  # (T, C, H, W)
        return tensor_frames, torch.tensor(label, dtype=torch.long)


def get_dataloaders(root_dir, batch_size=8, num_frames=10,
                    img_size=224, num_workers=4):
    """Returns train/val/test DataLoaders for FF++."""
    loaders = {}
    for split in ["train", "val", "test"]:
        ds = FaceForensicsDataset(root_dir, split=split,
                                  num_frames=num_frames, img_size=img_size)
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=True,
            drop_last=(split == "train")
        )
    return loaders


# ─────────────────────────────────────────────
# DFDC (Kaggle) Dataset
# ─────────────────────────────────────────────

class DFDCDataset(Dataset):
    """
    Deepfake Detection Challenge (DFDC) dataset loader.
    Expects extracted parts containing metadata.json that maps video names to
    labels ("REAL" or "FAKE").
    """
    def __init__(self, samples: List[Tuple[Path, int]], split="train",
                 num_frames=10, img_size=224):
        self.samples     = samples
        self.split       = split
        self.num_frames  = num_frames
        self.transform   = get_transforms("train" if split == "train" else "val",
                                          img_size)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        video_path, label = self.samples[idx]
        frames = extract_frames(video_path, self.num_frames)

        if not frames:
            frames = [Image.fromarray(np.zeros((224, 224, 3), dtype=np.uint8))
                      for _ in range(self.num_frames)]

        while len(frames) < self.num_frames:
            frames.append(frames[-1])
        frames = frames[:self.num_frames]

        tensor_frames = torch.stack([self.transform(f) for f in frames])
        return tensor_frames, torch.tensor(label, dtype=torch.long)


def _index_dfdc_samples(root_dir: Path) -> List[Tuple[Path, int]]:
    """Scan DFDC extraction tree for metadata.json files and collect samples."""
    samples: List[Tuple[Path, int]] = []
    meta_files = list(root_dir.rglob("metadata.json"))
    if not meta_files:
        print(f"[Warning] No metadata.json found under {root_dir}")
        return samples

    for meta_path in meta_files:
        with open(meta_path) as f:
            meta = json.load(f)
        base = meta_path.parent
        for vid_name, info in meta.items():
            label_str = info.get("label", "").lower()
            label = 1 if label_str == "fake" else 0
            vp = base / vid_name
            if vp.exists():
                samples.append((vp, label))
    return samples


def get_dfdc_dataloaders(root_dir, batch_size=8, num_frames=10,
                         img_size=224, num_workers=4, seed=42,
                         max_videos=None):
    """
    Build train/val/test DataLoaders for DFDC.
    Splits: 70/15/15 deterministic shuffle.
    """
    root_dir = Path(root_dir)
    all_samples = _index_dfdc_samples(root_dir)
    if max_videos:
        all_samples = all_samples[:max_videos]

    rng = random.Random(seed)
    rng.shuffle(all_samples)

    n = len(all_samples)
    train_end = int(0.70 * n)
    val_end   = int(0.85 * n)

    splits = {
        "train": all_samples[:train_end],
        "val":   all_samples[train_end:val_end],
        "test":  all_samples[val_end:],
    }

    loaders = {}
    for split, samples in splits.items():
        ds = DFDCDataset(samples, split=split, num_frames=num_frames,
                         img_size=img_size)
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=True,
            drop_last=(split == "train")
        )
    return loaders


# ─────────────────────────────────────────────
# Demo mode: synthetic dataset for testing
# without real FF++ download
# ─────────────────────────────────────────────

class SyntheticDeepfakeDataset(Dataset):
    """
    Synthetic dataset for testing the pipeline without real videos.
    Generates random tensors labeled REAL or FAKE.
    """
    def __init__(self, num_samples=200, num_frames=10, img_size=224):
        self.num_samples = num_samples
        self.num_frames  = num_frames
        self.img_size    = img_size

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        label = idx % 2   # alternate real/fake
        frames = torch.randn(self.num_frames, 3, self.img_size, self.img_size)
        if label == 1:    # add subtle noise pattern to "fake" samples
            frames += 0.1 * torch.randn_like(frames)
        return frames, torch.tensor(label, dtype=torch.long)


if __name__ == "__main__":
    # Quick test with synthetic data
    ds = SyntheticDeepfakeDataset(num_samples=16, num_frames=4)
    loader = DataLoader(ds, batch_size=4)
    frames, labels = next(iter(loader))
    print(f"Frames shape: {frames.shape}")   # (4, 4, 3, 224, 224)
    print(f"Labels: {labels}")
