"""Evaluate a trained run on the held-out test split (or on your own external photos).

Outputs (inside runs/<name>/):
  metrics.json, classification_report.txt, confusion_matrix.png,
  misclassified.png, predictions.csv
For --split val or --folder the file names get a suffix (e.g. metrics_external.json).

Usage:
  python evaluate.py --run runs/efficientnet_b0
  python evaluate.py --run runs/efficientnet_b0 --folder my_photos   # my_photos/<breed>/*.jpg
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets
from tqdm import tqdm

from config import PROC_DIR, pretty
from data import eval_tfms
from models import load_checkpoint


def pick_device(name=None):
    if name is not None and not isinstance(name, str):
        return name
    return torch.device(name or ("cuda" if torch.cuda.is_available() else "cpu"))


def load_dataset(folder, class_names, img_size):
    """ImageFolder whose labels follow the model's class order (folders may be a subset)."""
    ds = datasets.ImageFolder(folder, eval_tfms(img_size))
    unknown = [c for c in ds.classes if c not in class_names]
    if unknown:
        raise SystemExit(f"Folders {unknown} are not classes of this model: {class_names}")
    idx = {c: i for i, c in enumerate(class_names)}
    ds.samples = [(p, idx[ds.classes[t]]) for p, t in ds.samples]
    ds.targets = [t for _, t in ds.samples]
    return ds


@torch.no_grad()
def predict_loader(model, loader, device):
    model.eval()
    probs, ys = [], []
    for x, y in tqdm(loader, desc="evaluating", leave=False):
        probs.append(torch.softmax(model(x.to(device)), dim=1).cpu())
        ys.append(y)
    return torch.cat(probs).numpy(), torch.cat(ys).numpy()


def expected_calibration_error(probs, y, bins=10):
    """ECE: average gap between confidence and accuracy (lower = better calibrated)."""
    conf, pred = probs.max(1), probs.argmax(1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def plot_confusion(cm, names, path, title):
    n = len(names)
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(1.2 + 0.95 * n, 1.0 + 0.85 * n))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_yticklabels(names)
    ax.set_xlabel("Predicted breed")
    ax.set_ylabel("True breed")
    ax.set_title(title)
    for i in range(n):
        for j in range(n):
            if cm[i, j]:
                ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center", fontsize=8,
                        color="white" if norm[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, label="row-normalised")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_errors(samples, y, pred, conf, names, path, max_n=12):
    wrong = np.where(pred != y)[0]
    if len(wrong) == 0:
        return
    wrong = wrong[np.argsort(-conf[wrong])][:max_n]  # most confident mistakes first
    cols = 4
    rows = int(np.ceil(len(wrong) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.4 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, i in zip(axes, wrong):
        ax.imshow(Image.open(samples[i][0]).convert("RGB"))
        ax.set_title(f"true: {names[y[i]]}\npred: {names[pred[i]]} ({conf[i]:.0%})", fontsize=9)
    fig.suptitle("Most confident misclassifications", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run_evaluation(run_dir, data_dir=PROC_DIR, split="test", folder=None, batch_size=32, workers=2, device=None):
    run_dir = Path(run_dir)
    device = pick_device(device)
    model, ckpt = load_checkpoint(run_dir / "best.pt", device)
    class_names = ckpt["class_names"]
    if folder:
        path, tag = Path(folder), "external"
    else:
        path, tag = Path(data_dir) / split, split
    suffix = "" if tag == "test" else f"_{tag}"

    ds = load_dataset(path, class_names, ckpt["img_size"])
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers)
    probs, y = predict_loader(model, loader, device)
    pred, conf = probs.argmax(1), probs.max(1)

    C = len(class_names)
    labels = list(range(C))
    names = [pretty(c) for c in class_names]
    k = min(3, C)
    topk_idx = np.argsort(-probs, axis=1)[:, :k]
    rep = classification_report(y, pred, labels=labels, target_names=names, zero_division=0, output_dict=True)
    rep_txt = classification_report(y, pred, labels=labels, target_names=names, zero_division=0, digits=3)
    cm = confusion_matrix(y, pred, labels=labels)

    selective = []
    for t in (0.5, 0.6, 0.7, 0.8, 0.9):
        m = conf >= t
        selective.append({
            "threshold": t,
            "coverage": float(m.mean()),
            "accuracy": float((pred[m] == y[m]).mean()) if m.any() else None,
        })

    metrics = {
        "split": tag,
        "n_images": int(len(y)),
        "accuracy": float((pred == y).mean()),
        f"top{k}_accuracy": float(np.mean([y[i] in topk_idx[i] for i in range(len(y))])),
        "macro_precision": rep["macro avg"]["precision"],
        "macro_recall": rep["macro avg"]["recall"],
        "macro_f1": rep["macro avg"]["f1-score"],
        "weighted_f1": rep["weighted avg"]["f1-score"],
        "ece": expected_calibration_error(probs, y),
        "per_class": {n: {m: rep[n][m] for m in ("precision", "recall", "f1-score", "support")} for n in names},
        "selective_prediction": selective,
    }
    info_file = run_dir / "train_info.json"
    if info_file.exists():
        metrics["training"] = json.load(open(info_file))

    with open(run_dir / f"metrics{suffix}.json", "w") as f:
        json.dump(metrics, f, indent=2)
    with open(run_dir / f"classification_report{suffix}.txt", "w") as f:
        f.write(rep_txt)
    with open(run_dir / f"predictions{suffix}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "true", "pred", "confidence"])
        for (p, _), t, q, c in zip(ds.samples, y, pred, conf):
            w.writerow([p, class_names[t], class_names[q], f"{c:.4f}"])
    plot_confusion(cm, names, run_dir / f"confusion_matrix{suffix}.png",
                   f"{ckpt['arch']} - {tag} set (accuracy {metrics['accuracy']:.1%})")
    plot_errors(ds.samples, y, pred, conf, names, run_dir / f"misclassified{suffix}.png")

    print(f"\n[{tag}] {len(y)} images | accuracy {metrics['accuracy']:.4f} | top-{k} {metrics[f'top{k}_accuracy']:.4f} "
          f"| macro-F1 {metrics['macro_f1']:.4f} | ECE {metrics['ece']:.4f}")
    print(rep_txt)
    print("Confidence threshold -> coverage / accuracy on answered images:")
    for s in selective:
        acc = "n/a" if s["accuracy"] is None else f"{s['accuracy']:.3f}"
        print(f"  >= {s['threshold']:.1f}: coverage {s['coverage']:.2f}, accuracy {acc}")
    print(f"Saved results to {run_dir}")
    return metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="e.g. runs/efficientnet_b0")
    ap.add_argument("--data_dir", type=Path, default=PROC_DIR)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--folder", type=Path, default=None, help="external ImageFolder (breed sub-folders)")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    run_evaluation(a.run, a.data_dir, a.split, a.folder, a.batch_size, a.workers, a.device)


if __name__ == "__main__":
    main()
