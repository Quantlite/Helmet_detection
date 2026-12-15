# Part 1 — Data Audit

**Dataset:** Safety Helmet Wearing Dataset (SHWD), Roboflow Universe re-export v2
(`uyen-gjbfv/safety-helmet-wearing-dataset-ad1a8`, YOLOv8 format, Public Domain).
It is based on the original SHWD on GitHub (`njvisionpower/Safety-Helmet-Wearing-Dataset`).

**Split used:** the Roboflow split (train 5,280 / valid 1,505 / test 757 = 7,542 images) was audited as delivered.
Because of the leakage found below, it was replaced by a new group-wise split (train 4,970 / valid 1,360 / test 695 = 7,025 images).

**Classes:** `0 = hat`, `1 = person`. Despite its name, `person` labels a **head without a helmet**, not a whole person.
Both were renamed to `helmet` / `no_helmet` (IDs unchanged).

All numbers in this report come from the scripts in `scripts/` (see *Reproducing* at the end).

---

## 1. Class balance and box sizes

### 1.1 Class balance (original Roboflow split)

| Split | Images | helmet boxes | no_helmet boxes | Images with helmet only / no_helmet only / both |
|---|---|---|---|---|
| train | 5,280 | 6,250 | 77,293 | 1,947 / 3,031 / 302 |
| valid | 1,505 | 1,838 | 22,671 | 547 / 866 / 92 |
| test | 757 | 910 | 11,317 | 266 / 453 / 38 |
| **total** | **7,542** | **8,998 (7.5%)** | **111,281 (92.5%)** | 2,760 / 4,350 / 432 |

- Boxes per image: mean 16, median 6, max 162.
- Only **432 images (5.7%) contain both classes**, so the model rarely sees helmeted and unhelmeted heads side by side.
- No empty images, no malformed label lines, no class IDs other than 0 and 1.

### 1.2 The imbalance comes from where the images came from

The filename prefix shows which original collection each image came from:

| Source (prefix) | What it is | Images | helmet | no_helmet |
|---|---|---|---|---|
| `PartA_` | SCUT-HEAD part A: classroom CCTV | 1,999 | **0** | 67,318 |
| `PartB_` | SCUT-HEAD part B: web photos of crowds and classrooms | 2,329 | **0** | 42,458 |
| numeric IDs | SHWD web photos of construction sites | 1,607 | 5,255 | 1,198 |
| `part2_` | SHWD web photos of construction sites | 1,607 | 3,743 | 307 |

**98.6% of all no_helmet boxes (109,776 / 111,281) come from classroom and crowd images that contain no helmets at all.**
Only 1,505 no_helmet heads appear in a work setting. This is the most important finding of the audit:
the label is almost perfectly predicted by the *background*, so a detector can learn
"classroom → no helmet, construction site → helmet" instead of looking at the head (a shortcut).

### 1.3 Box sizes — how many heads are tiny?

Size = √(width × height) of the box, in pixels of the original image:

| Box size | helmet (n = 8,998) | no_helmet (n = 111,281) |
|---|---|---|
| < 8 px | 127 (1.4%) | 328 (0.3%) |
| 8–16 px | 825 (9.2%) | 19,689 (17.7%) |
| 16–32 px | 1,519 (16.9%) | 61,295 (55.1%) |
| 32–64 px | 1,992 (22.1%) | 19,003 (17.1%) |
| 64–96 px | 1,101 (12.2%) | 4,447 (4.0%) |
| > 96 px | 3,434 (38.2%) | 6,519 (5.9%) |
| **median** | **64.9 px** | **22.5 px** |

What the detector sees after the image is resized to a 640 px input:

| | helmet | no_helmet |
|---|---|---|
| smaller than 32 px (COCO "small") | 22.8% | **75.7%** |
| smaller than 16 px | 7.6% | **34.0%** |

- **Three quarters of the no_helmet heads are "small" and a third are under 16 px at 640 input**, while helmet heads are mostly medium and large.
  So class and size are also tied together: small head ≈ no_helmet, big head ≈ helmet.
- Image resolutions vary widely (4,400 distinct sizes, from about 500 × 333 to 1280 × 720 and larger), so the same head can end up very different sizes after resizing.
- At the other extreme, 256 boxes cover more than 25% of their image. These are studio and stock close-ups (e.g. `000000`, where one helmet covers 66% of the image).

---

## 2. Label problems found (with image IDs)

Candidates were found automatically (IoU between boxes, box size and shape, perceptual-hash duplicates).
**Every example below was then checked by drawing its boxes and looking at the image.**
Image IDs are the original SHWD IDs (the filename before `_jpg.rf.…`).

| # | Type | Image ID(s) | What is wrong |
|---|---|---|---|
| 1 | **Wrong class** | `000580` vs `000741` | The same photo appears twice. The woman without a helmet is labelled **hat** in `000580` and **person** in `000741`. |
| 2 | **Missing boxes** | `000250` (train) vs `000421` (valid) | The same photo of a group of workers: 13 helmet boxes in one copy, only 10 in the other, so 3 heads are unlabelled. |
| 3 | **Duplicate box** | `000965` | The man in the yellow helmet has two overlapping helmet boxes (IoU 0.91). |
| 4 | **Duplicate boxes** | `001375` | Two pairs of overlapping helmet boxes on the same heads (IoU 0.91 and 0.83). |
| 5 | **Object, not a worn helmet** | `000965` | A helmet lying on a table (nobody wearing it) is labelled `hat`. A gate camera should not count this as a protected head. |
| 6 | **Junk box** | `PartA_01115` | A 43 × 2 px "person" box on the empty floor. |
| 7 | **Junk box** | `part2_002045` | A 1 × 1 px box at the right edge of the image. |
| 8 | **Sloppy boxes** | `000126`, `000143` | Boxes that are not heads: a long thin box down a body at the image edge (`000126`), and wide boxes on blurred foreground heads (`000143`, w/h = 2.8). |
| 9 | **Inconsistent box style** | `000361` | Some helmet boxes cover only the helmet, others the helmet plus the whole face. The same object is drawn with different extents across the dataset. |
| 10 | **Duplicate images across splits (leakage)** | e.g. `000048`↔`000853`, `000209`↔`000969`, `000803`↔`000802`, `PartA_00013`↔`PartA_01382`↔`PartA_01388` | The same picture, or frames from the same classroom camera, appear in train and in valid/test. |

### Size of each problem across the whole dataset

| Check | Count |
|---|---|
| Duplicate pictures (identical dHash) | 247 groups, 764 images |
| …of which span more than one split | **141 groups** |
| …of which have **different labels** on the copies | **147 groups** (wrong class or missing boxes, as in #1 and #2) |
| Exact MD5 duplicates | 0. Roboflow re-encoded every file, so byte-level checks miss all of the above |
| Same-class boxes overlapping with IoU > 0.7 | 5 pairs in 4 images |
| Boxes with a side < 3 px | 3 |
| Boxes with an unlikely head shape (w/h > 2.5 or < 0.4) | 117 boxes in 114 images |
| Boxes outside the image | 0 |
| helmet and no_helmet box on the same head (IoU > 0.5) | 0 |

*Caveat:* two of the IoU > 0.7 pairs (`000019`, `000136`) were not inspected visually.
Missing boxes in general were only found where two copies of a picture disagree; there was no full manual review for unlabelled heads.

---

## 3. What I fixed, what I left alone, and why

Cleaning is done by `scripts/preprocess.py`. It writes a new dataset to `data/shwd_clean`,
never edits the original, and logs every change to `report/data_cleaning/changes.csv`.

### Fixed

| Fix | How | Why | Effect |
|---|---|---|---|
| Rename classes | `hat/person` → `helmet/no_helmet` | `person` was misleading; it means an unprotected head | names only |
| Remove junk boxes | drop boxes with a side < 3 px | no head is 1–2 px wide; these are stray clicks (#6, #7) | 3 boxes |
| Remove duplicate boxes | drop a box with same class and IoU > 0.7 to one already kept | one head labelled twice teaches the model to predict two boxes | 5 boxes (#3, #4) |
| Remove the unworn helmet | manual fix list, with the reason in the script | a helmet on a table is not a protected head (#5) | 1 box |
| Remove the wrong-class copy | manual fix: drop `000580`, keep `000741` | `000741` is labelled correctly (#1) | 1 image |
| Remove duplicate pictures | identical dHash → keep one copy, **the one with the most boxes** | the usual annotation error is a forgotten box, so the fuller copy is more likely right (#2) | 516 images |
| **Re-split without leakage** | near-duplicates (dHash Hamming ≤ 4) joined into groups with union-find. Whole groups assigned to one split, 70/20/10, stratified by source, fixed seed | the old split put the same scenes in train and test, which inflates mAP (#10) | 0 near-duplicate pairs across splits |
| Separate site-only evaluation | `data_site.yaml` evaluates on construction-site images only (633 valid / 316 test) | classroom images flatter no_helmet results and do not resemble a factory gate | extra metric |

**Choosing the near-duplicate threshold:** a first attempt with Hamming ≤ 10 merged a 215-image group of construction photos.
Looking at sample pairs showed that distances 7–10 were *different* stock photos that only shared a white background,
while ≤ 4 caught real crops and re-encodes (e.g. `part2_001119` vs `part2_001290`). The largest remaining group is
936 frames from the same classroom cameras. It is kept whole and placed in train, so it cannot dominate an evaluation split.

**Result:** 7,542 → 7,025 images.

| New split | Images | helmet | no_helmet | site / classroom A / web B images |
|---|---|---|---|---|
| train | 4,970 | 6,045 | 69,751 | 2,215 / 1,136 / 1,619 |
| valid | 1,360 | 1,725 | 25,208 | 633 / 265 / 462 |
| test | 695 | 1,093 | 10,319 | 316 / 148 / 231 |

### Left alone

| Issue | Why it was not fixed |
|---|---|
| Classroom/crowd shortcut (98.6% of no_helmet from SCUT-HEAD) | Removing those images would leave only ~1,500 no_helmet heads. It is **measured** instead (site-only evaluation) and is a candidate fix to test in Part 3 (down-weight or subsample classroom images). |
| Inconsistent box style (#9) | Fixing it means relabelling ~114k boxes. It mainly hurts the stricter mAP@0.5:0.95 and matters less for a yes/no alarm. |
| 117 oddly shaped boxes (#8) | Some are real heads cut off by the image edge. A person has to decide each one, so they are listed in `report/data_cleaning/flagged_aspect.csv` for review. |
| Missing boxes in general | Only detectable where duplicate copies disagree. A full search needs manual or model-assisted review (e.g. look at confident predictions with no matching label). |
| Very large studio boxes (e.g. `000000`) | They are valid labels, just unlike the target camera (see section 4). |
| 147 conflicting duplicate groups | Resolved automatically by the "most boxes" rule. Only `000580`/`000741` was resolved by hand. The rest are listed in `report/data_cleaning/conflicting_duplicates.csv`. |

---

## 4. How this data differs from a ceiling camera at a factory gate

| | SHWD (this dataset) | Ceiling camera above a shop-floor entrance |
|---|---|---|
| **Viewpoint** | mostly eye-level web, press and stock photos, often posed, many studio shots on white backgrounds | steep top-down angle: tops of heads and helmets, faces often hidden |
| **Scene** | crowded construction sites, classrooms, lecture halls | a doorway, 1–3 people at a time, the same background every frame |
| **Head size** | no_helmet mostly tiny (median 22 px), helmet mostly large | medium, fairly consistent size at a fixed distance |
| **Where no_helmet examples come from** | 98.6% classroom/crowd scenes | the same factory scene as the helmet examples |
| **Hard negatives** | no class for non-helmet headwear (caps, hoods, scarves, turbans, a hand on the head) | exactly the cases the safety head worries about ("someone scratches their head") |
| **Image quality** | mostly sharp, well-lit photos, JPEG-compressed | video with motion blur, compression, backlight from the doorway, possibly IR at night |
| **People** | largely Chinese construction sites and classrooms (many Chinese-language watermarks) | a manufacturing workforce near Hosur: different helmet colours, uniforms and headwear |

### What that might do in the field

1. **Missed people without helmets (the safety head's first demand).** The model learned no_helmet mainly from classroom crowds,
   where the background and the tiny head size give the answer away. At the gate, an unprotected head appears in a factory
   setting, at medium size, seen from above, which looks nothing like its training examples. No_helmet recall is likely to drop well below
   the validation number, so the site-only metric is the honest estimate.
2. **False alarms (the second demand).** Caps, hoods, hair and hands on heads seen from above were never shown as "not a helmet"
   in a factory context. They can be scored either way, causing alarms on caps or, worse, caps accepted as helmets.
   Helmet-like hats are not covered at all.
3. **Thresholds don't transfer.** Confidence scores tuned on this data will be mis-calibrated on top-down video, so the shipping
   threshold should be set on footage from the actual camera.
4. **Single-frame errors.** Motion blur and an arm crossing the head will cause flickering detections. Part 5's tracking and
   multi-frame voting handles this, not the detector.

**What would close the gap:** record and label even a few hundred frames from the real (or a similar) top-down camera.
Add hard negatives (caps, hoods, hands on heads) as no_helmet examples from the same viewpoint. Use augmentation for blur, low light and scale.
Choose the confidence threshold on that footage.

---

## Reproducing

```bash
# audit numbers in sections 1–2
python3 scripts/audit/audit.py data/raw recs.json
python3 scripts/audit/analyze.py recs.json
python3 scripts/audit/src.py recs.json
# cleaning and the new split in section 3
python3 scripts/preprocess.py --src data/raw --dst data/shwd_clean --overwrite
```

Visual evidence (green = helmet, red = no_helmet). These commands save into `report_figures/` next to this report:

```bash
S=data/raw; F=report/details/report_figures; mkdir -p $F
python3 scripts/audit/draw.py $S $F/label_problems.jpg 000580_jpg 000741_jpg 000965_jpg 001375_jpg PartA_01115_jpg part2_002045_jpg 000126_jpg 000143_jpg 000361_jpg
python3 scripts/audit/draw.py $S $F/duplicates_leakage.jpg 000250_jpg 000421_jpg PartA_00013_jpg PartA_01382_jpg
```

![Label problems](report_figures/label_problems.jpg)
![Duplicates and leakage](report_figures/duplicates_leakage.jpg)
