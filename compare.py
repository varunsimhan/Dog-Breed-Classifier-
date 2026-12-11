"""Collect runs/*/metrics.json into one comparison table (runs/comparison.md + .png).

Usage:  python compare.py
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import RUNS_DIR


def main():
    rows = []
    for d in sorted(p for p in RUNS_DIR.iterdir() if p.is_dir()):
        f = d / "metrics.json"
        if not f.exists():
            continue
        m = json.load(open(f))
        t = m.get("training", {})
        top_key = next((k for k in m if k.startswith("top") and k.endswith("_accuracy")), None)
        rows.append({
            "run": d.name, "arch": t.get("arch", "?"), "pretrained": t.get("pretrained", "?"),
            "params": t.get("params_millions", float("nan")), "minutes": t.get("train_time_sec", 0) / 60,
            "acc": m["accuracy"], "top3": m.get(top_key, float("nan")), "f1": m["macro_f1"], "ece": m["ece"],
        })
    if not rows:
        raise SystemExit("No runs with metrics.json found. Train a model first.")

    lines = ["| run | pretrained | params (M) | train min | test acc | top-3 acc | macro-F1 | ECE |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['run']} | {r['pretrained']} | {r['params']} | {r['minutes']:.1f} | "
                     f"{r['acc']:.3f} | {r['top3']:.3f} | {r['f1']:.3f} | {r['ece']:.3f} |")
    table = "\n".join(lines)
    (RUNS_DIR / "comparison.md").write_text(table + "\n")
    print(table)

    fig, ax = plt.subplots(figsize=(1.8 * len(rows) + 3, 4))
    xs = range(len(rows))
    ax.bar([x - 0.2 for x in xs], [r["acc"] for r in rows], width=0.4, label="test accuracy")
    ax.bar([x + 0.2 for x in xs], [r["f1"] for r in rows], width=0.4, label="macro-F1")
    ax.set_xticks(list(xs))
    ax.set_xticklabels([r["run"] for r in rows], rotation=20)
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(RUNS_DIR / "comparison.png", dpi=150)
    print(f"\nSaved {RUNS_DIR / 'comparison.md'} and comparison.png")


if __name__ == "__main__":
    main()
