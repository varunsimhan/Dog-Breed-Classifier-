"""End-to-end sanity check on tiny SYNTHETIC data (no dataset download, no GPU, ~1-2 min on CPU).

It fabricates a mini 'Stanford Dogs'-style folder tree (coloured images + bounding-box XML),
then runs prepare_data -> train (from scratch) -> evaluate -> inference -> Grad-CAM.
Use it to confirm your Python environment works before the real run.

Usage:  python smoke_test.py
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from config import BREEDS, ROOT, RUNS_DIR

PY = sys.executable
RUN_NAME = "smoke_test"


def make_fake_dataset(raw: Path, per_class: int = 20) -> None:
    rng = np.random.default_rng(0)
    for k, breed in enumerate(BREEDS):
        wnid = f"n{90000000 + k}"
        img_dir = raw / "Images" / f"{wnid}-{breed}"
        ann_dir = raw / "Annotation" / f"{wnid}-{breed}"
        img_dir.mkdir(parents=True, exist_ok=True)
        ann_dir.mkdir(parents=True, exist_ok=True)
        base = rng.integers(40, 220, size=3)
        for i in range(per_class):
            arr = np.clip(base + rng.normal(0, 25, size=(120, 160, 3)), 0, 255).astype(np.uint8)
            arr[30:90, 40:120] = np.clip(255 - base, 0, 255)  # a 'dog' block with a class-specific colour
            stem = f"{wnid}_{i}"
            Image.fromarray(arr).save(img_dir / f"{stem}.jpg")
            (ann_dir / stem).write_text(
                "<annotation><object><bndbox><xmin>40</xmin><ymin>30</ymin>"
                "<xmax>120</xmax><ymax>90</ymax></bndbox></object></annotation>")


def run(*cmd) -> None:
    print("\n$", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, cwd=ROOT)


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="dogs_smoke_"))
    try:
        raw, proc = tmp / "raw", tmp / "processed"
        make_fake_dataset(raw)
        run(PY, "prepare_data.py", "--raw_dir", raw, "--out_dir", proc)
        run(PY, "train.py", "--arch", "simple_cnn", "--data_dir", proc, "--run_name", RUN_NAME,
            "--epochs_head", "0", "--epochs_ft", "3", "--img_size", "96", "--batch_size", "16", "--workers", "0")
        sample = next((proc / "test").rglob("*.jpg"))
        cam = tmp / "cam.png"
        run(PY, "inference.py", "--image", sample, "--run", RUNS_DIR / RUN_NAME, "--save_cam", cam)
        assert cam.exists(), "Grad-CAM image was not written"
        print("\nSMOKE TEST PASSED - the pipeline works end to end.")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.rmtree(RUNS_DIR / RUN_NAME, ignore_errors=True)


if __name__ == "__main__":
    main()
