# Part 2 — Baseline Detector

**Summary.** A COCO-pretrained YOLO11n trained for 40 epochs on the cleaned, leak-free split reaches
**mAP@0.5 = 0.885 / mAP@0.5:0.95 = 0.548** on validation. On construction-site images only, which are closest to a factory gate,
no_helmet mAP@0.5 falls from **0.905 to 0.673**. This measures the classroom shortcut found in Part 1.
At the chosen shipping threshold, **conf = 0.18**, the model catches **66% of bare heads with 61% precision** per frame.
That is not good enough for a single-frame product, and the gap is addressed by tracking (Part 5) and the error analysis (Part 3).

---

## 1. Setup

| Item | Value |
|---|---|
| Model | YOLO11n (Ultralytics 8.4.125), COCO-pretrained, 2.58 M parameters, 6.4 GFLOPs |
| Why this model | Smallest current YOLO. Part 4 must run on an edge box, so the baseline starts small. |
| Classes | `0 helmet`, `1 no_helmet` (head with / without a hard hat) |
| Data | Cleaned split from Part 1 (`data/shwd_clean/data.yaml`): train 4,970 / valid 1,360 / test 695 images |
| Image size | 640 |
| Epochs | 40 (early-stopping patience 10, never triggered) |
| Batch / workers | 8 / 4 (batch 16 did not fit comfortably on the 6 GB GPU) |
| Augmentation | Ultralytics defaults (mosaic, HSV colour jitter, scale/translate, horizontal flip); mosaic switched off for the last 10 epochs |
| Reproducibility | `seed=0`, `deterministic=True` |
| Hardware | NVIDIA RTX 4050 Laptop GPU (6 GB), PyTorch 2.13 + CUDA 13 |
| Training time | 2,016 s (about 34 min) |

### Two evaluation sets

| Set | Config | What it contains | Why |
|---|---|---|---|
| **full** | `data.yaml` | every image in the split | the standard number |
| **site** | `data_site.yaml` | construction-site images only (valid 633, test 316) | classroom/crowd images hold 98.6% of no_helmet boxes and look nothing like a factory gate; this is the honest estimate for the product |

Every helmet in the dataset is in a site image. So site no_helmet results rest on only **279 bare heads (valid)** and **93 (test)**.
These numbers are noisy: on test, one head is about 1% of recall.

---

## 2. Training behaviour

![Training curves](../../runs/baseline_y11n_640/results.png)

- Train and validation losses (box, class, DFL) **fall steadily together** for all 40 epochs, so there is no sign of overfitting.
- Validation mAP@0.5 rose from 0.761 (epoch 1) to 0.885 (epoch 40) and was **still rising at the end**.
  The model is slightly under-trained, and more epochs would likely add a little. That was not done, because the brief asks for short training.

---

## 3. Accuracy: mAP overall and per class

mAP is computed at `conf=0.001`, IoU-NMS 0.7. mAP integrates over all confidence thresholds, so this is the ranking metric, not the operating point.

| Set | Class | Valid mAP@0.5 | Valid mAP@0.5:0.95 | Test mAP@0.5 | Test mAP@0.5:0.95 |
|---|---|---|---|---|---|
| full | **all** | **0.885** | **0.548** | **0.904** | **0.548** |
| full | helmet | 0.865 | 0.657 | 0.906 | 0.654 |
| full | no_helmet | 0.905 | 0.440 | 0.903 | 0.442 |
| site | **all** | **0.770** | **0.541** | **0.800** | **0.543** |
| site | helmet | 0.866 | 0.658 | 0.907 | 0.654 |
| site | **no_helmet** | **0.673** | 0.425 | **0.694** | 0.432 |

### What the table says

1. **The classroom shortcut is real and large.** no_helmet mAP@0.5 is 0.905 on the full set and **0.673 on site images** (test: 0.903 → 0.694).
   The model finds bare heads in classrooms easily, but much less well in a work setting, which is the setting that matters.
2. **Sanity check passes.** Helmet scores are the same on full and site (0.865 vs 0.866), as expected, since all helmets are in site images.
3. **No overfitting to validation.** Test scores are within 0.02–0.04 of validation.
4. **Boxes are loose, especially for no_helmet** (mAP@0.5:0.95 = 0.44). Most no_helmet heads are tiny (76% under 32 px at 640 input),
   where a few pixels of error break the strict IoU levels, and the labelled box style itself is inconsistent (Part 1, problem #9).
   An alarm only needs "is there a bare head", so the mAP@0.5 and the operating-point numbers below matter more for the product.

---

## 4. The threshold we would ship

### How it was chosen

The safety head's first demand is **"don't miss people"**, so the threshold is chosen for no_helmet **recall** first, not for mAP or F1.

- **Data:** construction-site **validation** images only (633 images, 279 bare heads). The test set is not used for choosing.
- **Matching** (written by hand in `pick_threshold.py` so every number can be traced):
  run the model once at conf 0.01. In each image, sort no_helmet predictions by confidence. Each prediction claims the unmatched
  true bare head it overlaps most, if IoU ≥ 0.5 (true positive), otherwise it is a false positive. A bare head predicted as *helmet* counts as missed.
- **Rule:** take the **highest** threshold whose no_helmet recall is **≥ 0.90** (the strictest threshold that still meets the recall target,
  so it has the fewest false alarms). **Fallback:** if no threshold reaches 0.90, take the threshold with the best **F2 score**,
  which weights recall twice as heavily as precision.

### Sweep (site validation, no_helmet)

| conf | precision | recall | F2 | TP | FP |
|---|---|---|---|---|---|
| 0.05 | 0.358 | **0.703** | 0.589 | 196 | 352 |
| 0.10 | 0.481 | 0.677 | 0.626 | 189 | 204 |
| 0.15 | 0.565 | 0.670 | 0.646 | 187 | 144 |
| **0.18** | **0.605** | **0.663** | **0.650** | **185** | **121** |
| 0.25 | 0.665 | 0.634 | 0.640 | 177 | 89 |
| 0.30 | 0.745 | 0.616 | 0.638 | 172 | 59 |
| 0.40 | 0.821 | 0.577 | 0.614 | 161 | 35 |
| 0.50 | 0.866 | 0.534 | 0.578 | 149 | 23 |
| 0.70 | 0.960 | 0.344 | 0.395 | 96 | 4 |

![Threshold sweep](../../runs/baseline_y11n_640/threshold_sweep_site_valid.png)

### Result

| | Site **validation** (chosen here) | Site **test** (confirmation, run once) |
|---|---|---|
| Threshold | 0.18 | 0.18 |
| Bare heads | 279 | 93 |
| no_helmet precision | **0.605** | **0.522** |
| no_helmet recall | **0.663** | **0.774** |
| Caught / missed / false alarms | 185 / 94 / 121 | 72 / 21 / 66 |

**Test confirms the operating point is reasonable, but the numbers move.**
- On test, recall is higher (0.774 vs 0.663) and precision is lower (0.522 vs 0.605).
- The site test set has only 93 bare heads, so one head is 1.1 points of recall. Swings of this size are expected from a set this small. The standard error of recall at about 0.75 is √(0.75 × 0.25 / 93) ≈ 0.045.
- Takeaway: treat any single-split number as ±5 points. The threshold must be re-checked on real gate footage before shipping.

**Recall never reaches 0.90.** Even at conf 0.05 the best is 0.703, so about 30% of bare heads on site images are never predicted as no_helmet at any
threshold. The fallback F2 rule therefore set the threshold at **0.18**. Below it, recall barely improves (0.663 → 0.703) while false alarms nearly triple (121 → 352).
Above it, recall drops quickly.

**In plain words:** in a single frame, the model catches about 2 of every 3 people without a helmet, and about 4 in 10 of its no_helmet alarms are wrong.

### Why this is still a sensible operating point for the product

- A person walking through the door appears in **many frames**. Per-person recall over a track is higher than per-frame recall,
  because the model gets several chances.
- Requiring the no_helmet decision to hold for several frames (Part 5) removes most one-off false alarms. Precision can be recovered
  downstream, but a bare head that is never detected cannot be recovered. That is why the threshold is set low.
- The threshold should be **re-tuned on footage from the real ceiling camera** (Part 1, section 4). It was set on web photos from a very different viewpoint.

---

## 5. Where the errors come from (first look)

![Confusion matrix, site validation](../../runs/baseline_y11n_640/val_val_site/confusion_matrix.png)

On site validation, true bare heads (279) split into 166 predicted no_helmet, **96 predicted helmet** and 17 missed entirely.

*Caveat:* this matrix is produced at `conf=0.001` (the mAP setting), where thousands of weak boxes inflate every off-diagonal cell, so the exact counts
should not be quoted. At this setting bare heads look mostly *confused with helmets*.

**Correction from Part 3:** at the real shipping threshold (0.18) this does not hold. Of 94 missed bare heads, 70 are not detected at all and only 24 are called
helmet. Error analysis has to be done at the threshold that ships.

---

## 6. Limitations

- **Small site sample:** 279 / 93 bare heads, so site no_helmet numbers have wide error bars.
- **Domain gap:** every number here is on web photos. Performance on a top-down gate camera is unknown and probably lower (Part 1, section 4).
- **Under-trained:** mAP was still improving at epoch 40.
- **Single-frame metrics:** per-person alert accuracy is measured in Part 5.
- **Speed** printed during validation (about 2.6 ms/image on the GPU, batched) is only indicative. Proper batch-1 latency is measured in Part 4.

---

## Reproducing

```bash
python3 scripts/train.py                     # -> runs/baseline_y11n_640/
python3 scripts/evaluate.py --weights runs/baseline_y11n_640/weights/best.pt              # validation mAP
python3 scripts/pick_threshold.py --weights runs/baseline_y11n_640/weights/best.pt        # choose threshold
python3 scripts/evaluate.py --weights runs/baseline_y11n_640/weights/best.pt --split test # test mAP
python3 scripts/pick_threshold.py --weights runs/baseline_y11n_640/weights/best.pt --split test --conf 0.18  # test P/R
```

Outputs: `runs/baseline_y11n_640/` (weights, `results.png`, `eval_val.json`, `eval_test.json`, `threshold_sweep_site_valid.csv/.png`,
and one folder of PR curves and confusion matrices per evaluation set).
