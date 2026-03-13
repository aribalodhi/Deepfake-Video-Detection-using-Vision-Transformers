"""
Deepfake Video Detection using Vision Transformers (ViT)
Model Architecture: CViT (Convolutional Vision Transformer)
"""

import torch
import torch.nn as nn
from torchvision import models
from transformers import ViTModel, ViTConfig


class PatchEmbedding(nn.Module):
    """Extracts local CNN features before feeding to ViT"""
    def __init__(self, in_channels=3, embed_dim=768):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),                          # 112x112
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),                          # 56x56
        )
        # Project CNN output to embed_dim patches (14x14 patches)
        self.proj = nn.Conv2d(128, embed_dim, kernel_size=4, stride=4)  # 14x14

    def forward(self, x):
        x = self.cnn(x)       # (B, 128, 56, 56)
        x = self.proj(x)      # (B, embed_dim, 14, 14)
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)   # (B, 196, embed_dim)
        return x


class CViT(nn.Module):
    """
    Convolutional Vision Transformer for Deepfake Detection.
    CNN extracts local texture artifacts → ViT captures global inconsistencies.
    """
    def __init__(self, num_classes=2, embed_dim=768, num_heads=12,
                 num_layers=6, mlp_ratio=4.0, dropout=0.1):
        super().__init__()

        self.patch_embed = PatchEmbedding(embed_dim=embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 197, embed_dim))  # 196 patches + 1 cls
        self.pos_drop = nn.Dropout(p=dropout)

        # Transformer Encoder Layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(embed_dim)

        # Classification Head
        self.head = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)                          # (B, 196, embed_dim)

        cls = self.cls_token.expand(B, -1, -1)           # (B, 1, embed_dim)
        x = torch.cat([cls, x], dim=1)                   # (B, 197, embed_dim)
        x = self.pos_drop(x + self.pos_embed)

        x = self.transformer(x)                          # (B, 197, embed_dim)
        x = self.norm(x)

        cls_out = x[:, 0]                                # CLS token → global representation
        return self.head(cls_out)                        # (B, num_classes)


class VideoDeepfakeDetector(nn.Module):
    """
    Frame-level detector with video-level aggregation.
    Processes multiple frames per video and averages predictions.
    """
    def __init__(self, frame_model: CViT):
        super().__init__()
        self.frame_model = frame_model

    def forward(self, frames):
        """
        Args:
            frames: (B, T, C, H, W) — batch of videos with T frames each
        Returns:
            video_logits: (B, 2) — aggregated prediction per video
        """
        B, T, C, H, W = frames.shape
        frames_flat = frames.view(B * T, C, H, W)         # (B*T, C, H, W)
        logits = self.frame_model(frames_flat)             # (B*T, 2)
        logits = logits.view(B, T, -1)                    # (B, T, 2)
        video_logits = logits.mean(dim=1)                 # (B, 2) — mean over frames
        return video_logits


def build_model(pretrained_backbone=True, num_classes=2):
    model = CViT(num_classes=num_classes)
    return model


if __name__ == "__main__":
    model = build_model()
    dummy = torch.randn(2, 3, 224, 224)
    out = model(dummy)
    print(f"Model output shape: {out.shape}")
    total = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total:,}")
