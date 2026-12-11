"""Gradio web demo: upload a dog photo -> breed, confidence, Grad-CAM and breed notes.

Usage:  python app.py --run runs/efficientnet_b0 [--share]
"""
import argparse
import json
from pathlib import Path

import gradio as gr

from config import ROOT, RUNS_DIR, pretty
from inference import Classifier

DISCLAIMER = (
    "Decision-support demo for the supported breeds only. It cannot recognise other breeds, "
    "mixed breeds, or non-dogs, and it is **not** a diagnostic tool - confirm the breed with a "
    "veterinarian or a DNA test, especially before any medical decision."
)


def build_demo(clf: Classifier, info: dict) -> gr.Interface:
    supported = ", ".join(pretty(n) for n in clf.class_names)

    def run(img, threshold):
        if img is None:
            return None, None, "Please upload a photo."
        res = clf.predict(img, topk=3, threshold=threshold)
        cam = clf.explain(img)
        scores = {pretty(n): p for n, p in res["top"]}
        if res["uncertain"]:
            md = (f"### Low confidence ({res['confidence']:.0%})\n"
                  "The model is not sure. This may be a mixed breed, a breed outside the supported list, "
                  "or an unclear photo. Try a clear, side-on photo of one dog.")
        else:
            notes = info.get(res["label"], {}).get("health_notes", [])
            md = f"### {pretty(res['label'])} - {res['confidence']:.0%} confidence\n"
            if notes:
                md += "**Commonly reported breed predispositions (information only):**\n" + \
                      "\n".join(f"- {n}" for n in notes)
        return scores, cam, md

    return gr.Interface(
        fn=run,
        inputs=[gr.Image(type="pil", label="Dog photo"),
                gr.Slider(0.3, 0.95, value=0.6, step=0.05, label="Minimum confidence to report a breed")],
        outputs=[gr.Label(num_top_classes=3, label="Top predictions"),
                 gr.Image(label="Where the model looked (Grad-CAM)"),
                 gr.Markdown()],
        title="Dog Breed Classifier for Pet & Veterinary Use",
        description=f"Supported breeds: {supported}.\n\n{DISCLAIMER}",
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=RUNS_DIR / "efficientnet_b0")
    ap.add_argument("--share", action="store_true", help="create a public gradio.live link")
    a = ap.parse_args()
    info = json.load(open(ROOT / "breed_info.json"))
    build_demo(Classifier(a.run), info).launch(share=a.share)


if __name__ == "__main__":
    main()
