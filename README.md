# Deep Neural Network-Based Animal Breed Classification System

Dog-breed classification for **pet and veterinary applications**, built on a selected 8-breed subset of the
**Stanford Dogs** dataset. The system uses transfer learning with CNNs (EfficientNet-B0 / ResNet-50 /
MobileNetV3), compares against a from-scratch CNN baseline, explains predictions with **Grad-CAM**,
reports calibration and "abstain when unsure" behaviour, and ships with a **Gradio web demo**.

## 1. Problem and application context

Breed identification supports several real workflows:

| Setting | How a breed classifier helps |
|---|---|
| Veterinary clinics / intake | Pre-fills the breed field in patient records; flags breed-linked risks to screen for (e.g. hip dysplasia in large breeds, airway disease in brachycephalic breeds) |
| Shelters and adoption | Gives a first-pass breed label for unlabelled strays (a visual guess, not ground truth) |
| Pet apps / insurance | Breed-specific care tips, onboarding, and form auto-fill |

The system is deliberately built as **decision support**: it reports a confidence, says "uncertain" below a
threshold, and shows *where* it looked (Grad-CAM) so a human can sanity-check it.

## 2. Dataset and breed selection

* **Stanford Dogs** (Khosla et al., 2011): 20,580 images, 120 breeds, with bounding-box annotations.
  Source: <http://vision.stanford.edu/aditya86/ImageNetDogs/> (Kaggle mirror: `jessicali9530/stanford-dogs-dataset`).
* **Selected breeds (8)** - edit `BREEDS` in `config.py` to use any 5-10:
  Chihuahua, Golden retriever, Labrador retriever, German shepherd, Siberian husky, Pug, Beagle, Pomeranian.
  The set mixes visually distinct breeds with look-alike pairs (golden vs Labrador, shepherd vs husky) to make
  the evaluation informative. Each breed has roughly 150-220 images (about 1,400-1,500 in total).
* **Splits:** stratified per breed, 70 / 15 / 15 (train / val / test), fixed seed, saved in `data/processed/splits.csv`.
* **Preprocessing:** crop to the annotated bounding box (+15% margin, optional via `--no_crop`), downscale to
  <= 512 px, then resize to 224 x 224 at train/test time with ImageNet normalisation.

## 3. Pipeline

```
download_data.py -> prepare_data.py -> train.py -> evaluate.py -> inference.py / app.py
  (selected         (crop, split,      (transfer     (metrics,      (top-k, "uncertain",
   breeds only)      ImageFolder)       learning)     confusion,     Grad-CAM, web demo)
                                                      calibration)
```

## 4. Method

* **Augmentation (train only):** random-resized crop (scale 0.6-1), horizontal flip, rotation +-15 deg, colour jitter,
  random erasing.
* **Models:** `efficientnet_b0` (default), `resnet50`, `mobilenet_v3_large` (all ImageNet-pretrained, new
  dropout + linear head) and `simple_cnn` (4-block CNN trained from scratch as a baseline).
* **Two-phase transfer learning:** (1) freeze the backbone and train only the new head (5 epochs, lr 1e-3);
  (2) unfreeze everything and fine-tune (up to 20 epochs, lr 1e-4, cosine decay, early stopping with patience 7).
* **Optimisation:** AdamW (weight decay 0.01), cross-entropy with label smoothing 0.1, mixed precision on GPU.
  The best-validation-accuracy checkpoint is kept.
* **Evaluation (test split, never used for model selection):** accuracy, top-3 accuracy, per-class
  precision / recall / F1, macro-F1, confusion matrix, **expected calibration error (ECE)**, and a
  **selective-prediction table** (coverage vs accuracy at confidence thresholds 0.5-0.9).
* **Explainability:** Grad-CAM heat-maps from the last convolutional stage.

## 5. Quick start

```bash
pip install -r requirements.txt

python smoke_test.py                 # 1-2 min, synthetic data: checks your setup works

python download_data.py              # ~750 MB download, extracts only the selected breeds
python prepare_data.py               # builds data/processed/{train,val,test}/<breed>/
python train.py --arch efficientnet_b0     # trains + evaluates; outputs in runs/efficientnet_b0/

# optional: model comparison (for the report)
python train.py --arch resnet50
python train.py --arch mobilenet_v3_large
python train.py --arch simple_cnn --epochs_head 0 --epochs_ft 40        # from-scratch baseline
python train.py --arch efficientnet_b0 --no_pretrained --run_name effnet_scratch   # ablation
python compare.py                    # runs/comparison.md + comparison.png

python inference.py --image dog.jpg --run runs/efficientnet_b0 --save_cam cam.png
python app.py --run runs/efficientnet_b0          # web demo (add --share for a public link)
```

**Google Colab:** open `notebooks/colab_pipeline.ipynb`, set Runtime > GPU, upload the project zip and run all cells.
A T4 GPU trains EfficientNet-B0 in a few minutes. CPU-only also works, just slower (use `--epochs_ft 8`).

If `download_data.py` cannot reach the Stanford server, get the dataset from Kaggle, unzip it anywhere under
`data/raw/`, and continue with `prepare_data.py` (it locates `Images/` and `Annotation/` automatically).

## 6. Outputs (per run, in `runs/<name>/`)

`best.pt` (checkpoint) | `curves.png` (loss/accuracy) | `metrics.json` | `classification_report.txt` |
`confusion_matrix.png` | `misclassified.png` (most confident mistakes) | `predictions.csv` | `history.json` | `train_info.json`

## 7. Files

| File | Purpose |
|---|---|
| `config.py` | Paths, breed list, constants |
| `download_data.py`, `prepare_data.py`, `data.py` | Data acquisition, splitting/cropping, transforms and loaders |
| `models.py` | Architectures, freezing logic, checkpoint loading |
| `train.py`, `evaluate.py` | Training loop; metrics, confusion matrix, calibration |
| `gradcam.py`, `inference.py`, `app.py` | Explainability, single-image inference, web demo |
| `compare.py`, `smoke_test.py`, `breed_info.json` | Run comparison, synthetic pipeline test, demo breed notes |

## 8. Results (fill in after your run)

| Model | Pretrained | Params (M) | Test acc | Top-3 | Macro-F1 | ECE |
|---|---|---|---|---|---|---|
| simple_cnn | no | | | | | |
| mobilenet_v3_large | ImageNet | | | | | |
| resnet50 | ImageNet | | | | | |
| efficientnet_b0 | ImageNet | | | | | |

`python compare.py` generates this table in `runs/comparison.md`. Also include `curves.png`,
`confusion_matrix.png` and a few Grad-CAM examples in the report.

## 9. Limitations and responsible use (include these in the report)

1. **Pretraining overlap.** Stanford Dogs images were taken from ImageNet, and the torchvision weights were
   pretrained on ImageNet-1k, so the backbones have likely seen some of your test images. Test accuracy is
   therefore **optimistic**. Check generalisation on your own photos:
   `python evaluate.py --run runs/efficientnet_b0 --folder my_photos` (with `my_photos/<breed>/*.jpg`,
   folder names matching `config.BREEDS`). The from-scratch baseline is not affected by this overlap.
2. **Small test set.** About 220 test images, so one photo is roughly 0.5 points of accuracy and the 95% interval
   is a few points wide. Differences of 1-2 points between models are not meaningful.
3. **Closed-set.** The model must pick one of the 8 breeds, even for a poodle or a cat. The confidence
   threshold reduces, but does not remove, this problem.
4. **Mixed breeds and visual ambiguity.** Visual breed labels are guesses; only a DNA test is ground truth.
5. **Bounding-box mismatch.** Training on box-cropped photos is optimistic compared with full photos from real users.
   For deployment, add a dog detector (e.g. YOLO) in front of the classifier or train with `--no_crop`.
6. **Not a diagnostic tool.** The health notes in `breed_info.json` are general, commonly reported
   predispositions for information only.

## 10. Future work

More breeds or a species-level stage (dog vs cat), a detector + classifier pipeline, ONNX/TFLite export for
mobile, test-time augmentation, out-of-distribution detection, and evaluation on clinic-quality photos.

## References

* Khosla et al., *Novel Dataset for Fine-Grained Image Categorization*, CVPR-FGVC Workshop, 2011 (Stanford Dogs).
* Tan & Le, *EfficientNet*, ICML 2019. | He et al., *Deep Residual Learning*, CVPR 2016. | Howard et al., *Searching for MobileNetV3*, ICCV 2019.
* Selvaraju et al., *Grad-CAM*, ICCV 2017.
