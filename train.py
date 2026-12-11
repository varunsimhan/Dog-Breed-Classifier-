"""Train a dog-breed classifier.

Pretrained backbones use two phases:
  1. 'head'     - backbone frozen, only the new classifier layer is trained (fast, stable)
  2. 'finetune' - whole network unfrozen with a ~10x smaller learning rate
The from-scratch baseline (simple_cnn, or --no_pretrained) trains everything in one phase.
The checkpoint with the best validation accuracy is kept, then evaluated on the test split.

Usage:
  python train.py --arch efficientnet_b0
  python train.py --arch resnet50
  python train.py --arch simple_cnn --epochs_head 0 --epochs_ft 40   # baseline
"""
import argparse
import json
import os
import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

import evaluate as ev
from config import IMG_SIZE, PROC_DIR, RUNS_DIR, SEED
from data import make_loaders
from models import ARCHS, build_model, count_params, set_backbone_trainable


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--arch", default="efficientnet_b0", choices=ARCHS)
    p.add_argument("--data_dir", type=Path, default=PROC_DIR)
    p.add_argument("--run_name", default=None, help="output folder name under runs/ (default: arch)")
    p.add_argument("--img_size", type=int, default=IMG_SIZE)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--epochs_head", type=int, default=5, help="phase 1 epochs (frozen backbone)")
    p.add_argument("--epochs_ft", type=int, default=20, help="phase 2 epochs (full fine-tuning)")
    p.add_argument("--lr_head", type=float, default=1e-3)
    p.add_argument("--lr_ft", type=float, default=1e-4)
    p.add_argument("--lr_scratch", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--patience", type=int, default=7, help="early-stopping patience (epochs)")
    p.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    p.add_argument("--no_pretrained", action="store_true", help="random init (ablation)")
    p.add_argument("--no_amp", action="store_true", help="disable mixed precision")
    p.add_argument("--device", default=None, help="cuda | cpu (default: auto)")
    p.add_argument("--seed", type=int, default=SEED)
    return p.parse_args(argv)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None, use_amp=False):
    training = optimizer is not None
    model.train(training)
    loss_sum, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in tqdm(loader, desc="train" if training else "val  ", leave=False):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            loss_sum += loss.item() * x.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            n += x.size(0)
    return loss_sum / n, correct / n


def plot_history(history, path):
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a, key, title in ((ax[0], "loss", "Loss"), (ax[1], "acc", "Accuracy")):
        a.plot(ep, [h[f"train_{key}"] for h in history], label="train")
        a.plot(ep, [h[f"val_{key}"] for h in history], label="validation")
        for prev, cur in zip(history[:-1], history[1:]):
            if cur["phase"] != prev["phase"]:
                a.axvline(cur["epoch"] - 0.5, color="grey", ls="--", lw=1)
        a.set_xlabel("epoch")
        a.set_title(title)
        a.grid(alpha=0.3)
        a.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    args = parse_args(argv)
    set_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = device.type == "cuda" and not args.no_amp
    run_dir = RUNS_DIR / (args.run_name or args.arch)
    run_dir.mkdir(parents=True, exist_ok=True)

    ds, loaders, class_names = make_loaders(args.data_dir, args.img_size, args.batch_size,
                                            args.workers, pin_memory=device.type == "cuda")
    print(f"device={device} amp={use_amp} | classes={class_names}")
    print({k: len(v) for k, v in ds.items()}, "images (train/val/test)")

    pretrained = not args.no_pretrained and args.arch != "simple_cnn"
    model = build_model(args.arch, len(class_names), pretrained=pretrained, dropout=args.dropout).to(device)
    total_params = count_params(model)

    if pretrained:
        phases = []
        if args.epochs_head > 0:
            phases.append({"name": "head", "epochs": args.epochs_head, "lr": args.lr_head, "freeze": True})
        phases.append({"name": "finetune", "epochs": args.epochs_ft, "lr": args.lr_ft, "freeze": False})
    else:
        phases = [{"name": "scratch", "epochs": args.epochs_head + args.epochs_ft,
                   "lr": args.lr_scratch, "freeze": False}]

    train_criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    val_criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best = {"val_acc": -1.0, "val_loss": float("inf"), "epoch": 0}
    history, epoch = [], 0
    t0 = time.time()
    for ph in phases:
        set_backbone_trainable(model, args.arch, not ph["freeze"])
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=ph["lr"], weight_decay=args.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, ph["epochs"]))
        n_train = sum(p.numel() for p in params)
        print(f"\n=== phase '{ph['name']}': {ph['epochs']} epochs, lr={ph['lr']:g}, "
              f"trainable params={n_train:,} / {total_params:,}")
        stale = 0
        for _ in range(ph["epochs"]):
            epoch += 1
            tr_loss, tr_acc = run_epoch(model, loaders["train"], train_criterion, device, opt, scaler, use_amp)
            va_loss, va_acc = run_epoch(model, loaders["val"], val_criterion, device, use_amp=use_amp)
            sched.step()
            history.append({"epoch": epoch, "phase": ph["name"], "lr": opt.param_groups[0]["lr"],
                            "train_loss": tr_loss, "train_acc": tr_acc, "val_loss": va_loss, "val_acc": va_acc})
            improved = va_acc > best["val_acc"] or (va_acc == best["val_acc"] and va_loss < best["val_loss"])
            if improved:
                best.update(val_acc=va_acc, val_loss=va_loss, epoch=epoch)
                torch.save({"state_dict": model.state_dict(), "arch": args.arch, "class_names": class_names,
                            "img_size": args.img_size, "dropout": args.dropout}, run_dir / "best.pt")
                stale = 0
            else:
                stale += 1
            print(f"epoch {epoch:3d} [{ph['name']:<8}] train {tr_loss:.3f}/{tr_acc:.3f} | "
                  f"val {va_loss:.3f}/{va_acc:.3f}{'  *best*' if improved else ''}")
            if not ph["freeze"] and stale >= args.patience:
                print(f"early stopping (no val improvement for {args.patience} epochs)")
                break

    train_time = time.time() - t0
    json.dump(history, open(run_dir / "history.json", "w"), indent=2)
    plot_history(history, run_dir / "curves.png")
    json.dump({
        "arch": args.arch, "pretrained": pretrained, "params_millions": round(total_params / 1e6, 2),
        "train_time_sec": round(train_time, 1), "best_epoch": best["epoch"],
        "best_val_acc": best["val_acc"], "device": str(device),
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
    }, open(run_dir / "train_info.json", "w"), indent=2)
    print(f"\nTraining done in {train_time / 60:.1f} min | best val acc {best['val_acc']:.4f} at epoch {best['epoch']}")

    ev.run_evaluation(run_dir, args.data_dir, split="test", batch_size=args.batch_size,
                      workers=args.workers, device=device)


if __name__ == "__main__":
    main()
