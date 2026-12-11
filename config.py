"""Central configuration for the dog-breed classification project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"          # extracted Stanford Dogs (Images/ + Annotation/)
PROC_DIR = ROOT / "data" / "processed"   # train/val/test ImageFolder built by prepare_data.py
RUNS_DIR = ROOT / "runs"                 # one sub-folder per trained model

# The 8 selected breeds. Names must match the text after the "nXXXXXXXX-" prefix of the
# Stanford Dogs folder names (case-insensitive). Pick any 5-10 breeds you like.
# This set deliberately mixes very distinct breeds (pug, Chihuahua, beagle) with
# look-alike pairs (golden vs Labrador retriever, German shepherd vs Siberian husky)
# so the confusion matrix is interesting.
BREEDS = [
    "Chihuahua",
    "golden_retriever",
    "Labrador_retriever",
    "German_shepherd",
    "Siberian_husky",
    "pug",
    "beagle",
    "Pomeranian",
]

IMG_SIZE = 224
SEED = 42
SPLIT_RATIOS = (0.70, 0.15, 0.15)  # train / val / test
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def pretty(name: str) -> str:
    """'golden_retriever' -> 'Golden retriever'."""
    s = name.replace("_", " ")
    return s[:1].upper() + s[1:]
