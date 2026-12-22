import timm
import torch
import torch.nn as nn


class EdgeStudent(nn.Module):
    def __init__(self, tab_dim: int, teacher_emb_dim: int = 384, pretrained: bool = True):
        super().__init__()
        self.backbone = timm.create_model(
            "mobilenetv3_small_100",
            pretrained=pretrained,
            num_classes=0,
            global_pool="",
        )
        feat_dim = self.backbone.num_features

        self.patch_attn = nn.Sequential(
            nn.Conv2d(feat_dim, 64, kernel_size=1),
            nn.Tanh(),
            nn.Conv2d(64, 1, kernel_size=1),
        )
        self.img_proj = nn.Sequential(
            nn.Linear(feat_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.15),
        )
        self.tab_net = nn.Sequential(
            nn.Linear(tab_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 64),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(128 + 64, 64),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )
        self.feat_proj = nn.Linear(128, teacher_emb_dim)

    def forward(self, image: torch.Tensor, tab: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f = self.backbone.forward_features(image)  # [B, C, 7, 7]
        b, c, h, w = f.shape
        attn_logits = self.patch_attn(f).view(b, h * w)
        attn_w = torch.softmax(attn_logits, dim=1)
        attn_map = attn_w.view(b, h, w)

        pooled = (f.view(b, c, h * w) * attn_w.unsqueeze(1)).sum(dim=2) + 0.5 * f.mean(dim=(2, 3))
        img_emb = self.img_proj(pooled)
        tab_emb = self.tab_net(tab)
        logit = self.head(torch.cat([img_emb, tab_emb], dim=1)).squeeze(-1)
        return logit, attn_map, img_emb


class OnnxStudent(nn.Module):
    """Thin wrapper for ONNX export: returns (prob, attn_map) without training heads."""

    def __init__(self, student: EdgeStudent):
        super().__init__()
        self.student = student

    def forward(self, image: torch.Tensor, tab: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logit, attn_map, _ = self.student(image, tab)
        prob = torch.sigmoid(logit).unsqueeze(-1)
        return prob, attn_map
