"""Download the Stanford Dogs dataset and extract ONLY the breeds listed in config.BREEDS.

Official source : http://vision.stanford.edu/aditya86/ImageNetDogs/  (images.tar ~750 MB)
Kaggle fallback : kaggle datasets download -d jessicali9530/stanford-dogs-dataset
                  then unzip anywhere inside data/raw/ -- prepare_data.py finds the
                  Images/ and Annotation/ folders automatically.

Usage:  python download_data.py
"""
import argparse
import shutil
import tarfile
import urllib.request
from pathlib import Path

from config import BREEDS, RAW_DIR

BASE_URL = "http://vision.stanford.edu/aditya86/ImageNetDogs"
ARCHIVES = ["images.tar", "annotation.tar"]


def download(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] {dest.name} already downloaded")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")

    def progress(blocks, block_size, total):
        if total > 0:
            pct = min(100.0, blocks * block_size * 100 / total)
            print(f"\r  {dest.name}: {pct:5.1f}%", end="", flush=True)

    print(f"Downloading {url}")
    urllib.request.urlretrieve(url, tmp, progress)
    tmp.rename(dest)
    print()


def extract_selected(tar_path: Path, out_dir: Path, breeds) -> int:
    """Extract only files whose folder is 'nXXXXXXXX-<breed>' for a selected breed."""
    wanted = {b.lower() for b in breeds}
    count = 0
    with tarfile.open(tar_path) as tar:
        for member in tar:
            if not member.isfile():
                continue
            name = member.name[2:] if member.name.startswith("./") else member.name
            parts = name.split("/")  # e.g. Images / n02085620-Chihuahua / n02085620_10074.jpg
            if len(parts) != 3 or "-" not in parts[1]:
                continue
            if parts[1].split("-", 1)[1].lower() not in wanted:
                continue
            dest = out_dir / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as src, open(dest, "wb") as dst:
                shutil.copyfileobj(src, dst)
            count += 1
    return count


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", type=Path, default=RAW_DIR)
    ap.add_argument("--delete_archives", action="store_true", help="remove the .tar files afterwards")
    args = ap.parse_args()

    archive_dir = args.out / "_archives"
    for name in ARCHIVES:
        download(f"{BASE_URL}/{name}", archive_dir / name)
    for name in ARCHIVES:
        n = extract_selected(archive_dir / name, args.out, BREEDS)
        print(f"Extracted {n} files from {name} for {len(BREEDS)} breeds -> {args.out}")
    if args.delete_archives:
        shutil.rmtree(archive_dir, ignore_errors=True)
    print("Done. Next: python prepare_data.py")


if __name__ == "__main__":
    main()
