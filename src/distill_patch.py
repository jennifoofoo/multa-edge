import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from fewshot_eval import DEVICE, SIZE, Teacher, evaluate
from patch_student import EvaPatchStudent, PatchStudent

VAL_CATEGORIES = ["macaroni1", "macaroni2", "capsules", "candle"]


class UnlabeledPhotoDataset(Dataset):
    def __init__(self, paths, min_scale=0.35):
        self.paths = paths
        self.tf = transforms.Compose([
            transforms.RandomResizedCrop(SIZE, scale=(min_scale, 1.0), ratio=(0.8, 1.25)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.25),
            transforms.RandomApply([transforms.RandomRotation(25, fill=128)], p=0.6),
            transforms.RandomApply([transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.04)], p=0.7),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 1.2))], p=0.25),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        for _ in range(3):
            try:
                im = Image.open(self.paths[idx]).convert("RGB")
                return self.tf(im)
            except Exception:
                idx = random.randint(0, len(self.paths) - 1)
        return torch.zeros(3, SIZE, SIZE)


def val_score(model, visa_dir):
    model.eval()
    res = {c: evaluate(model, visa_dir / c, k=10) for c in VAL_CATEGORIES}
    mean_auc = float(np.mean([res[c]["auc"] for c in VAL_CATEGORIES]))
    mean_hit = float(np.mean([res[c]["hit_rate"] for c in VAL_CATEGORIES]))
    res["mean"] = {"auc": mean_auc, "hit_rate": mean_hit}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="mobilenetv3_small_100")
    ap.add_argument("--mid-dim", type=int, default=160)
    ap.add_argument("--n-blocks", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--steps-per-epoch", type=int, default=450)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--resume", type=Path, help="Optional checkpoint to resume from")
    ap.add_argument("--fg-weight", type=float, default=0.0, help="Extra weight on non-background outlier patches")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    manifest = json.loads(Path("data/cache/distill_train_manifest.json").read_text())
    # Balance sources so COCO diverse scenes & VisA pcb close-ups are not drowned out by TudoBonus
    all_paths = manifest["paths"]
    coco = [p for p in all_paths if "data/coco/" in p]
    caltech = [p for p in all_paths if "data/caltech101/" in p]
    tudo = [p for p in all_paths if "data/tudobonus/" in p]
    pcb = [p for p in all_paths if "data/visa/" in p]
    paths = coco * 4 + caltech + tudo[:5000] + pcb * 2
    print(f"Training {args.backbone} (mid={args.mid_dim}, blocks={args.n_blocks}) on {len(paths)} balanced samples (from {len(all_paths)} unique)...")

    teacher = Teacher().eval().to(DEVICE)
    for p in teacher.parameters():
        p.requires_grad_(False)

    if args.backbone == "eva02_tiny":
        student = EvaPatchStudent(out_dim=384, n_blocks=args.n_blocks, pretrained=True).to(DEVICE)
    else:
        student = PatchStudent(
            backbone=args.backbone, out_dim=384, mid_dim=args.mid_dim, n_blocks=args.n_blocks, pretrained=True
        ).to(DEVICE)
    if args.resume and args.resume.exists():
        ck = torch.load(args.resume, map_location=DEVICE, weights_only=False)
        student.load_state_dict(ck["state_dict"])
        print(f"Resumed weights from {args.resume}")
    n_params = sum(p.numel() for p in student.parameters())
    print(f"Student params: {n_params/1e6:.3f}M (est FP32 ONNX: {n_params*4/1e6:.2f} MB)")

    dl = DataLoader(
        UnlabeledPhotoDataset(paths),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )

    total_steps = args.epochs * args.steps_per_epoch
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE == "cuda"))

    visa_dir = Path("data/visa")
    best_score = -1.0
    history = []

    step = 0
    for ep in range(1, args.epochs + 1):
        student.train()
        t0 = time.perf_counter()
        loss_sum = 0.0
        cos_sum = 0.0
        n_batches = 0

        for xb in dl:
            xb = xb.to(DEVICE, non_blocking=True)
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(DEVICE == "cuda")):
                t_feats = teacher(xb)  # (B, 1024, 384)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(DEVICE == "cuda")):
                s_feats = student(xb)  # (B, 1024, 384)
                cos_sim = (s_feats * t_feats).sum(dim=-1)
                if args.fg_weight > 0:
                    t_mean = F.normalize(t_feats.mean(dim=1, keepdim=True), dim=-1)
                    sal = (1.0 - (t_feats * t_mean).sum(dim=-1)).clamp(0.0, 1.0)
                    w = 1.0 + args.fg_weight * sal
                    w = w / w.mean(dim=1, keepdim=True)
                    loss_cos = (w * (1.0 - cos_sim)).mean()
                else:
                    loss_cos = (1.0 - cos_sim).mean()

                # Cross-image relational geometry loss (PatchCore nearest-neighbor geometry)
                flat_s = s_feats.reshape(-1, 384)
                flat_t = t_feats.reshape(-1, 384)
                idx = torch.randint(0, flat_s.shape[0], (256,), device=DEVICE)
                gs = flat_s[idx] @ flat_s[idx].T
                gt = flat_t[idx] @ flat_t[idx].T
                loss_rel = F.smooth_l1_loss(gs, gt)

                # Intra-image spatial contrast loss (teaches sharp local defect vs background contrast)
                i_idx = torch.randint(0, 1024, (128,), device=DEVICE)
                si = s_feats[:, i_idx, :]  # (B, 128, 384)
                ti = t_feats[:, i_idx, :]
                loss_intra = F.smooth_l1_loss(si @ si.transpose(1, 2), ti @ ti.transpose(1, 2))

                loss = loss_cos + 0.5 * loss_rel + 0.5 * loss_intra

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()

            loss_sum += float(loss.item())
            cos_sum += float(cos_sim.mean().item())
            n_batches += 1
            step += 1
            if n_batches >= args.steps_per_epoch:
                break

        dt = time.perf_counter() - t0
        val = val_score(student, visa_dir)
        v_auc, v_hit = val["mean"]["auc"], val["mean"]["hit_rate"]
        combo = 0.5 * v_auc + 0.5 * v_hit
        print(
            f"Ep {ep}/{args.epochs} ({dt:.1f}s) | loss={loss_sum/n_batches:.4f} cos={cos_sum/n_batches:.4f} | "
            f"VAL AUC={v_auc:.3f} hit={v_hit:.1%} "
            f"(mac1={val['macaroni1']['auc']:.3f}/{val['macaroni1']['hit_rate']:.0%}, "
            f"mac2={val['macaroni2']['auc']:.3f}/{val['macaroni2']['hit_rate']:.0%}, "
            f"cap={val['capsules']['auc']:.3f}/{val['capsules']['hit_rate']:.0%}, "
            f"can={val['candle']['auc']:.3f}/{val['candle']['hit_rate']:.0%})"
        )
        history.append({"epoch": ep, "loss": loss_sum / n_batches, "cos": cos_sum / n_batches, "val": val})
        if combo > best_score:
            best_score = combo
            args.out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "backbone": args.backbone,
                    "mid_dim": args.mid_dim,
                    "n_blocks": args.n_blocks,
                    "out_dim": 384,
                    "state_dict": student.state_dict(),
                    "val": val,
                    "history": history,
                },
                args.out,
            )
            print(f"  -> saved new best checkpoint to {args.out} (combo={combo:.4f})")


if __name__ == "__main__":
    main()
