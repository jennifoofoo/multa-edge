import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

GRID = 32


class ContextBlock(nn.Module):
    """Lightweight depthwise-7x7 + pointwise residual block with global context."""

    def __init__(self, dim):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim, bias=False)
        self.bn = nn.BatchNorm2d(dim)
        self.pw1 = nn.Conv2d(dim, dim * 2, kernel_size=1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(dim * 2, dim, kernel_size=1)

    def forward(self, x):
        h = self.bn(self.dw(x))
        h = self.pw2(self.act(self.pw1(h)))
        return x + h


class PatchStudent(nn.Module):
    """Compact multi-scale FPN student outputting L2-normalized [B, 1024, D] patch features."""

    def __init__(self, backbone="mobilenetv3_small_100", out_dim=384, mid_dim=160, n_blocks=2, pretrained=True):
        super().__init__()
        self.backbone_name = backbone
        self.out_dim = out_dim
        self.mid_dim = mid_dim
        self.n_blocks = n_blocks

        # Pick strides (8, 16, 32)
        if backbone.startswith("edgenext") or backbone.startswith("convnext") or backbone.startswith("fastvit"):
            out_indices = (1, 2, 3)
        else:
            out_indices = (2, 3, 4)

        self.net = timm.create_model(backbone, pretrained=pretrained, features_only=True, out_indices=out_indices)
        chs = self.net.feature_info.channels()

        c8, c16, c32 = 48, 96, 144
        self.p8 = nn.Sequential(nn.Conv2d(chs[0], c8, 1, bias=False), nn.BatchNorm2d(c8), nn.GELU())
        self.p16 = nn.Sequential(nn.Conv2d(chs[1], c16, 1, bias=False), nn.BatchNorm2d(c16), nn.GELU())
        self.p32 = nn.Sequential(nn.Conv2d(chs[2], c32, 1, bias=False), nn.BatchNorm2d(c32), nn.GELU())

        self.fuse = nn.Sequential(
            nn.Conv2d(c8 + c16 + c32, mid_dim, 1, bias=False),
            nn.BatchNorm2d(mid_dim),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(*[ContextBlock(mid_dim) for _ in range(n_blocks)])
        self.head = nn.Conv2d(mid_dim, out_dim, kernel_size=1)

    def forward(self, x):
        f8, f16, f32 = self.net(x)
        m8 = F.interpolate(self.p8(f8), size=(GRID, GRID), mode="bilinear", align_corners=False)
        m16 = F.interpolate(self.p16(f16), size=(GRID, GRID), mode="bilinear", align_corners=False)
        m32 = F.interpolate(self.p32(f32), size=(GRID, GRID), mode="bilinear", align_corners=False)
        h = self.fuse(torch.cat([m8, m16, m32], dim=1))
        h = self.blocks(h)
        out = self.head(h)  # (B, out_dim, 32, 32)
        out = out.flatten(2).transpose(1, 2)  # (B, 1024, out_dim)
        return F.normalize(out, dim=-1)


class EvaPatchStudent(nn.Module):
    """Compact EVA-02 Tiny ViT-patch14 student outputting L2-normalized [B, 1024, D] patch features."""

    def __init__(self, out_dim=384, n_blocks=9, pretrained=True):
        super().__init__()
        self.out_dim = out_dim
        self.n_blocks = n_blocks
        self.net = timm.create_model(
            "eva02_tiny_patch14_336.mim_in22k_ft_in1k",
            pretrained=pretrained,
            img_size=448,
            num_classes=0,
        )
        self.net.blocks = nn.ModuleList(list(self.net.blocks)[:n_blocks])
        rope = self.net.rope.get_embed()
        self.register_buffer("rope_fp16", rope.half())
        self.net.rope = None
        self.proj = nn.Linear(192, out_dim)

    def forward(self, x):
        x = self.net.patch_embed(x)
        x, _ = self.net._pos_embed(x)
        rope = self.rope_fp16.float()
        for blk in self.net.blocks:
            x = blk(x, rope=rope)
        x = self.net.norm(x)
        return F.normalize(self.proj(x[:, 1:]), dim=-1)

