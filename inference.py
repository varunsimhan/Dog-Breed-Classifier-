"""Single-image inference with an 'uncertain' option and Grad-CAM explanation.

Usage:
  python inference.py --image dog.jpg --run runs/efficientnet_b0 --save_cam cam.png
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import to_pil_image

from config import IMAGENET_MEAN, IMAGENET_STD, RUNS_DIR, pretty
from data import eval_tfms
from gradcam import GradCAM, overlay
from models import cam_target_layer, load_checkpoint


def denormalize(t: torch.Tensor) -> Image.Image:
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return to_pil_image((t * std + mean).clamp(0, 1))


class Classifier:
    def __init__(self, run_dir, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, ckpt = load_checkpoint(Path(run_dir) / "best.pt", self.device)
        self.arch = ckpt["arch"]
        self.class_names = ckpt["class_names"]
        self.tfm = eval_tfms(ckpt["img_size"])
        self.gradcam = GradCAM(self.model, cam_target_layer(self.model, self.arch))

    def _prep(self, img: Image.Image) -> torch.Tensor:
        return self.tfm(img.convert("RGB")).unsqueeze(0).to(self.device)

    def predict(self, img: Image.Image, topk: int = 3, threshold: float = 0.6) -> dict:
        """Top-k breeds. 'uncertain' is True when the best probability is below `threshold`
        (the photo may show a mixed breed, an unsupported breed, or a poor-quality image)."""
        with torch.no_grad():
            probs = F.softmax(self.model(self._prep(img)), dim=1)[0].cpu().numpy()
        order = np.argsort(-probs)[:topk]
        top = [(self.class_names[i], float(probs[i])) for i in order]
        return {"top": top, "label": top[0][0], "confidence": top[0][1],
                "uncertain": top[0][1] < threshold}

    def explain(self, img: Image.Image, class_idx=None) -> Image.Image:
        """Grad-CAM overlay (on the centre-cropped 224x224 view the network actually sees)."""
        x = self._prep(img)
        cam, _, _ = self.gradcam(x, class_idx)
        return overlay(denormalize(x[0].cpu()), cam)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--run", type=Path, default=RUNS_DIR / "efficientnet_b0")
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--threshold", type=float, default=0.6)
    ap.add_argument("--save_cam", type=Path, default=None, help="write Grad-CAM overlay to this PNG")
    a = ap.parse_args()

    clf = Classifier(a.run)
    img = Image.open(a.image)
    res = clf.predict(img, a.topk, a.threshold)
    for name, p in res["top"]:
        print(f"{pretty(name):<22}{p:6.1%}")
    if res["uncertain"]:
        print(f"\nLow confidence (< {a.threshold:.0%}): possibly a mixed breed, an unsupported breed "
              f"or an unclear photo. Treat this result as unreliable.")
    else:
        print(f"\nPredicted breed: {pretty(res['label'])} ({res['confidence']:.1%})")
    if a.save_cam:
        clf.explain(img).save(a.save_cam)
        print(f"Grad-CAM saved to {a.save_cam}")


if __name__ == "__main__":
    main()
