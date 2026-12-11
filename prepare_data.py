"""Build train/val/test ImageFolder directories for the selected breeds.

* Finds the Stanford Dogs `Images/` and `Annotation/` folders inside --raw_dir.
* Stratified (per-breed) random split, 70/15/15 by default, fixed seed -> reproducible.
* Optionally crops each photo to the annotated dog bounding box (+margin).
* Writes data/processed/{train,val,test}/<breed>/*.jpg, splits.csv and summary.json.

Usage:  python prepare_data.py            # with bounding-box crop (default)
        python prepare_data.py --no_crop  # keep full photos
"""
import argparse
import csv
import json
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

from config import BREEDS, PROC_DIR, RAW_DIR, SEED, SPLIT_RATIOS

IMG_EXTS = {".jpg", ".jpeg", ".png"}


def find_dir(root: Path, name: str):
    if (root / name).is_dir():
        return root / name
    for p in root.rglob(name):
        if p.is_dir():
            return p
    return None


def resolve_breeds(images_root: Path, breeds):
    lookup = {
        d.name.split("-", 1)[1].lower(): d
        for d in images_root.iterdir()
        if d.is_dir() and "-" in d.name
    }
    found, missing = {}, []
    for b in breeds:
        if b.lower() in lookup:
            found[b] = lookup[b.lower()]
        else:
            missing.append(b)
    if missing:
        raise SystemExit(
            f"Breed folder(s) not found in {images_root}: {missing}\n"
            f"Available examples: {sorted(lookup)[:8]} ... (edit BREEDS in config.py)"
        )
    return found


def read_bbox(ann_file: Path):
    """Union of all <bndbox> in a Stanford Dogs annotation file (some photos have >1 dog)."""
    if not ann_file.exists():
        return None
    try:
        boxes = []
        for obj in ET.parse(ann_file).getroot().findall("object"):
            bb = obj.find("bndbox")
            boxes.append([int(float(bb.find(k).text)) for k in ("xmin", "ymin", "xmax", "ymax")])
        if not boxes:
            return None
        return (
            min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes),
        )
    except (ET.ParseError, AttributeError, ValueError, TypeError):
        return None


def crop_with_margin(img: Image.Image, box, margin: float) -> Image.Image:
    w, h = img.size
    x0, y0, x1, y1 = box
    mw, mh = (x1 - x0) * margin, (y1 - y0) * margin
    return img.crop((max(0, int(x0 - mw)), max(0, int(y0 - mh)),
                     min(w, int(x1 + mw)), min(h, int(y1 + mh))))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--raw_dir", type=Path, default=RAW_DIR)
    ap.add_argument("--out_dir", type=Path, default=PROC_DIR)
    ap.add_argument("--breeds", nargs="+", default=BREEDS)
    ap.add_argument("--no_crop", action="store_true", help="do not crop to the bounding box")
    ap.add_argument("--margin", type=float, default=0.15, help="extra context around the box")
    ap.add_argument("--max_side", type=int, default=512, help="downscale so the longer side <= this")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    images_root = find_dir(args.raw_dir, "Images")
    if images_root is None:
        raise SystemExit(f"No 'Images' folder under {args.raw_dir}. Run download_data.py first.")
    ann_root = find_dir(args.raw_dir, "Annotation")
    use_crop = not args.no_crop
    if use_crop and ann_root is None:
        print("[warn] No 'Annotation' folder found -> using full images (no cropping).")
        use_crop = False
    if not 5 <= len(args.breeds) <= 10:
        print(f"[note] {len(args.breeds)} breeds selected (the brief suggests 5-10).")

    breed_dirs = resolve_breeds(images_root, args.breeds)
    for split in ("train", "val", "test"):
        shutil.rmtree(args.out_dir / split, ignore_errors=True)

    rng = random.Random(args.seed)
    manifest, summary = [], {}
    for breed, folder in breed_dirs.items():
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS)
        rng.shuffle(files)
        n = len(files)
        n_tr = round(n * SPLIT_RATIOS[0])
        n_va = round(n * SPLIT_RATIOS[1])
        parts = {"train": files[:n_tr], "val": files[n_tr:n_tr + n_va], "test": files[n_tr + n_va:]}
        summary[breed] = {"total": n}
        for split, items in parts.items():
            out = args.out_dir / split / breed
            out.mkdir(parents=True, exist_ok=True)
            kept = 0
            for src in items:
                try:
                    img = Image.open(src).convert("RGB")
                except Exception as e:  # corrupt / unreadable file
                    print(f"[warn] skipping {src.name}: {e}")
                    continue
                if use_crop:
                    box = read_bbox(ann_root / folder.name / src.stem)
                    if box is not None:
                        img = crop_with_margin(img, box, args.margin)
                img.thumbnail((args.max_side, args.max_side))
                dst = out / f"{src.stem}.jpg"
                img.save(dst, quality=95)
                manifest.append((split, breed, str(src), str(dst)))
                kept += 1
            summary[breed][split] = kept

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "splits.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "breed", "source", "processed"])
        w.writerows(manifest)
    with open(args.out_dir / "summary.json", "w") as f:
        json.dump({"cropped_to_bbox": use_crop, "margin": args.margin, "seed": args.seed,
                   "per_breed": summary}, f, indent=2)

    print(f"\n{'breed':<22}{'total':>7}{'train':>7}{'val':>6}{'test':>6}")
    tot = {"total": 0, "train": 0, "val": 0, "test": 0}
    for b, s in summary.items():
        print(f"{b:<22}{s['total']:>7}{s['train']:>7}{s['val']:>6}{s['test']:>6}")
        for k in tot:
            tot[k] += s[k]
    print(f"{'TOTAL':<22}{tot['total']:>7}{tot['train']:>7}{tot['val']:>6}{tot['test']:>6}")
    print(f"\nbbox crop: {use_crop} | output: {args.out_dir}\nNext: python train.py --arch efficientnet_b0")


if __name__ == "__main__":
    main()
