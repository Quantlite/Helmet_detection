# Part 3: Where the model fails

**Summary.**
- **Where it fails:** at the shipping threshold, the baseline (YOLO11n, 640 px) misses 94 of 279 bare heads on construction-site validation images. 70 of those 94 are never detected at all, and the rest are mistaken for helmets. It also raises 121 false alarms.
- **Why, from the 30 worst errors:** I sorted them into 9 failure types. 11 are about head size or visibility, 8 are appearance confusions (caps and unusual helmets), 8 are mistakes in the labels rather than the model, and 3 are background objects.
- **The fix:** training at 960 px instead of 640 px **helped**. Site bare-head AP50 rose from 0.673 to 0.711. The highest reachable recall rose from 0.703 to 0.735. At the same threshold, false alarms fell by 29–34% on validation and 29–33% on the untouched test set. Never-detected heads fell by 11% on validation. Test bare-head AP50 rose from 0.694 to 0.759.
- **What it did not fix:** the very smallest heads, caps mistaken for helmets, and label errors.
- **The cost:** 2.25× more computation per image, which Part 4 has to weigh.

---

## 1. Method

| Decision | Choice | Reason |
|---|---|---|
| Images | 633 construction-site validation images (`valid_site.txt`) | closest to a factory gate; classroom images are easy and hide the failures that matter (Part 2: no_helmet AP 0.905 on all images vs 0.673 on site images) |
| Split | validation, not test | we change the model based on what we find, so test stays untouched |
| Threshold | 0.18, the Part 2 shipping threshold | an error below the threshold never reaches the guard, so it is not a real error |
| What is an error | **miss**: a bare-head label with no `no_helmet` prediction on it (IoU ≥ 0.5)<br>**false alarm**: a `no_helmet` prediction that matches no bare-head label | these are the safety head's two complaints. Mistakes on helmet heads never fire or block an alarm, so they are ignored |
| Matching | greedy, highest confidence first; each label matched once | same rule as mAP and as `pick_threshold.py`, so these counts equal Part 2's FN and FP |
| "Worst" | false alarm: its confidence<br>miss: max(helmet confidence on the head, 1 − best no_helmet confidence on the head) | confidently wrong errors cannot be removed by moving the threshold |
| Sample | 15 worst misses + 15 worst false alarms | both complaints are equally important. A plain top 30 would be mostly misses |
| Failure types | assigned by looking at each zoomed tile, then grouping by cause | a script can measure size and blur, but only a person can see a cap or a missing label |

Scripts: `find_worst_errors.py` (find, rank, draw), `summarise_errors.py` (table and example images), `check_fix.py` (re-check the same 30 errors on a new model).

## 2. All errors at the shipping threshold (baseline, conf 0.18)

| Misses (94) | Count | | False alarms (121) | Count |
|---|---|---|---|---|
| never detected | **70** | | on a helmet head (helmet called bare) | 53 |
| called "helmet" | 24 | | no labelled head under it | 42 |
| | | | loose or duplicate box on a bare head | 15 |
| | | | partly on a helmet head | 11 |

**This corrects Part 2.** The Part 2 confusion matrix was drawn at conf 0.001. It suggested bare heads were mostly being called "helmet". At the real threshold, **74% of misses are heads the model never finds**. The model's main problem is detecting small heads, not telling helmets from bare heads.

## 3. The 30 worst errors by failure type

| Failure type | Count | Misses | False alarms | Example 1 | Example 2 | What we saw | Fix idea |
|---|---|---|---|---|---|---|---|
| Tiny or dark head | 4 | 4 | 0 | #1 `000014` | #2 `000249` | heads of 9–27 px at 640, dark or backlit | higher input resolution or tiled inference |
| Head cut off or hidden | 4 | 4 | 0 | #5 `000262` | #6 `000262` | head at the image edge or behind a pole or another person | occlusion augmentation; at the gate, tracking sees the person in later frames |
| Cap or headwear called helmet | 4 | 4 | 0 | #7 `000262` | #9 `000311` | red and white cloth caps read as helmets (#13 at conf 0.76) | add caps and hats as labelled no_helmet hard negatives |
| Missing label (model was right) | 4 | 0 | 4 | #16 `000565` | #25 `part2_000258` | a clear bare head that nobody labelled | relabel; review confident predictions with no matching label |
| Unusual helmet look | 4 | 0 | 4 | #17 `000055` | #18 `001315` | side or back view, brimmed helmets, dark brown helmet | more varied helmet images, colour augmentation |
| Questionable bare-head label | 3 | 3 | 0 | #8 `000262` | #12 `000335` | label on a sign, on what may be a blue helmet, on an empty spot | relabel |
| Small, hidden or hazy helmet | 3 | 0 | 3 | #19 `part2_000008` | #21 `000529` | helmet too small or hazy to show its shape | higher resolution; haze and blur augmentation |
| Background object or clutter | 3 | 0 | 3 | #20 `000296` | #24 `001059` | a pipe opening, bodies in a crowd | background-only images as negatives; minimum head size in the alert logic |
| Loose label box | 1 | 0 | 1 | #30 `000220` | | the label covers only part of the head, so a good box looks wrong | consistent box-drawing rules; relabel |

Example images (the two examples side by side) are in `runs/baseline_y11n_640/part3/types/`:

![Tiny or dark head](../../runs/baseline_y11n_640/part3/types/tiny_or_dark_head.jpg)
![Head cut off or hidden](../../runs/baseline_y11n_640/part3/types/head_cut_off_or_hidden.jpg)
![Cap or headwear called helmet](../../runs/baseline_y11n_640/part3/types/cap_or_headwear_called_helmet.jpg)
![Missing label](../../runs/baseline_y11n_640/part3/types/missing_label_model_was_right.jpg)
![Unusual helmet look](../../runs/baseline_y11n_640/part3/types/unusual_helmet_look.jpg)
![Questionable bare-head label](../../runs/baseline_y11n_640/part3/types/questionable_bare_head_label.jpg)
![Small or hazy helmet](../../runs/baseline_y11n_640/part3/types/small_or_hidden_or_hazy_helmet.jpg)
![Background object](../../runs/baseline_y11n_640/part3/types/background_object_or_clutter.jpg)
![Loose label box](../../runs/baseline_y11n_640/part3/types/loose_label_box.jpg)

Tile legend: labels are green (helmet) and red (bare head); predictions at or above the threshold are cyan (helmet) and magenta (bare head); the error is outlined in yellow. All 30 tiles are in `part3/errors/`, and all 30 on one page are in `part3/worst30_sheet.jpg`.

**What the types say:**
- **Size and visibility (11 of 30)**, made up of tiny/dark heads, cut-off/hidden heads and small/hazy helmets. This is the largest group the model itself can improve, and it matches the finding that 70 of 94 misses are never detected.
- **Label errors (8 of 30, 27%)**, made up of missing, questionable and loose labels. The validation set marks the model wrong when it is right, so the true error rate is lower than the metrics show. This repeats the Part 1 finding that the labels are noisy.
- **Appearance confusion (8 of 30)**: caps and unusual helmets. Fixing these needs images we do not have.
- **Background (3 of 30)**: at the gate, tracking and a minimum head size will remove most of these without retraining (Part 5).
- Motion blur, which the brief names as an example, did not appear among these 30. It may still matter for a real gate camera.

## 4. The fix: train at 960 px

**Why this fix.** It targets the largest model-side problem (small heads never detected), needs no new data, and is a single change that can be tested fairly.
- At 640 px, a 40 px head in a 1920 px photo shrinks to about 13 px, which is under two cells on YOLO's finest grid (stride 8). At 960 px it is about 20 px.
- Rejected candidates:
  - Cap hard negatives and more varied helmets need new images.
  - Relabelling improves the score, not the model.
  - Tracking belongs in Part 5.
  - Reducing classroom data targets the smaller "called helmet" group; it is kept as the next experiment.

**A fair test: one change only.**

| Setting | Baseline | Fix |
|---|---|---|
| Data, split, model (YOLO11n), epochs (40), patience, seed (0) | same | same |
| imgsz | 640 | **960** |
| batch | 8 | 4 (to fit 6 GB of GPU memory) |
| Training time | 2,016 s | 4,551 s |

Batch 4 does not spoil the comparison. Ultralytics accumulates gradients up to a nominal batch of 64 images in both runs, so the weight updates match. The only remaining difference is BatchNorm statistics, which are computed per small batch; this is a minor confound.

Each model is judged at its **own** threshold, chosen by the same rule on site validation. Recall of 0.90 is not reachable for either model, so both use the best-F2 fallback: 0.18 for the baseline and 0.10 for the fix.

## 5. Results

### Overall metrics (validation)

| Measure | Baseline 640 | Fix 960 | Change |
|---|---|---|---|
| mAP50, all images, both classes | 0.885 | 0.917 | +0.032 |
| mAP50-95, all images | 0.548 | 0.578 | +0.030 |
| **Site no_helmet AP50** | **0.673** | **0.711** | **+0.038** |
| Site no_helmet AP50-95 | 0.425 | 0.449 | +0.024 |
| Site helmet AP50 | 0.866 | 0.894 | +0.028 |
| Highest reachable site recall (conf 0.05) | 0.703 (196 of 279) | 0.735 (205 of 279) | +9 heads |

### Bare heads on site validation: same-threshold comparison

Comparing each model only at its own threshold mixes two effects: the better model and the lower threshold. The fair comparison holds the threshold fixed:

| Threshold | Model | Found (TP) | False alarms (FP) | Missed (FN) | Precision | Recall |
|---|---|---|---|---|---|---|
| 0.18 | baseline | 185 | 121 | 94 | 0.605 | 0.663 |
| 0.18 | fix 960 | 184 | **86** | 95 | 0.681 | 0.659 |
| 0.10 | baseline | 189 | 204 | 90 | 0.481 | 0.677 |
| 0.10 | fix 960 | **198** | **134** | **81** | 0.596 | 0.710 |

- **At 0.18:** the fix finds the same number of bare heads with **35 fewer false alarms (−29%)**.
- **At 0.10:** the fix finds **9 more bare heads** and gives **70 fewer false alarms (−34%)**.
- **At the chosen thresholds** (0.18 for the baseline, 0.10 for the fix): recall rises from 0.663 to 0.710 (13 more heads) at about the same precision (0.605 vs 0.596).

So the main gain of 960 is **cleaner detections**: far fewer false alarms at any threshold. It also gives a smaller gain in recall at low thresholds.

### Error breakdown at the same threshold (0.10, both models)

| Error | Baseline @ 0.10 | Fix 960 @ 0.10 | Change |
|---|---|---|---|
| Misses: never detected | 64 | 57 | −7 (−11%) |
| Misses: called "helmet" | 26 | 24 | −2 |
| **Misses, total** | **90** | **81** | **−9** |
| False alarms: on a helmet head (helmet called bare) | 68 | 42 | −26 (−38%) |
| False alarms: no labelled head (background or unlabelled person) | 83 | 54 | −29 (−35%) |
| False alarms: loose or duplicate box on a bare head | 34 | 26 | −8 |
| False alarms: partly on a helmet head | 19 | 12 | −7 |
| **False alarms, total** | **204** | **134** | **−70 (−34%)** |

At the same threshold:
- **False alarms drop in every subtype.** The largest drops are helmet heads called bare (−38%) and boxes on background (−35%). More pixels let the model see a helmet's shape and tell a head from clutter.
- **"Never detected" misses fall by 7 (−11%).** That is a real gain for small heads, but a modest one. Comparing 70 at 0.18 with 57 at 0.10 would have made it look twice as large; most of that difference came from the lower threshold.
- **"Called helmet" misses barely move (26 → 24).** Resolution does not fix appearance confusion such as caps.

For reference, the baseline at its own shipping threshold (0.18) had 70 never-detected and 24 called-helmet misses, plus 53 / 42 / 15 / 11 false alarms in the same order as the table.

### Re-check of the same 30 worst errors (fix at conf 0.10)

| Failure type | Fixed | Note |
|---|---|---|
| Tiny or dark head | 1 / 4 | #1 (27 px) fixed; #2–#4 in `000249` (9–22 px, dark) still missed |
| Head cut off or hidden | 2 / 4 | the two small hidden heads in `000323` (15–18 px) are now found |
| Cap or headwear called helmet | **0 / 4** | as expected: resolution does not change what a cap looks like |
| Unusual helmet look | 2 / 4 | |
| Small, hidden or hazy helmet | 1 / 3 | |
| Background object or clutter | 2 / 3 | |
| **Model-side types, total** | **8 / 22** | |
| Missing label | 0 / 4 | "still wrong" here means the model still, correctly, flags an unlabelled bare head |
| Questionable bare-head label | 2 / 3 | "fixed" here means the model now agrees with a doubtful label, which is not a real gain |
| Loose label box | 0 / 1 | |
| **All** | **10 / 30** (5 of 15 misses, 5 of 15 false alarms) | |

How to read this:
- **The lower threshold works for misses and against false alarms.** Moving from 0.18 to 0.10 makes misses easier to fix and false alarms harder. Even so, 5 of 15 false alarms disappeared, which matches the large drop in false alarms in the same-threshold table.
- **The caps result is the clearest confirmation of the diagnosis.** A resolution fix should not help an appearance confusion, and it did not: 0 of 4 fixed, and "called helmet" misses went only from 26 to 24 at the same threshold.
- **The tiny-head result only partly confirms it.** The two 15–18 px hidden heads were found, but the three smallest and darkest heads (9–22 px in one dark image) were not. 1.5× more pixels is not enough for the extreme cases; tiled inference or a larger model is the next step for those.
- **These 30 were picked because the baseline failed on them,** so any new model will "fix" some by chance (regression to the mean). The per-type pattern carries more weight than the total of 10.

### Test set (final check, used once)

The test set was not used for any decision. The site test set has 316 images and 93 bare heads.

| Site test | Baseline 640 | Fix 960 | Change |
|---|---|---|---|
| mAP50, all test images, both classes | 0.904 | 0.937 | +0.033 |
| **Site no_helmet AP50** | **0.694** | **0.759** | **+0.065** |
| Site no_helmet AP50-95 | 0.432 | 0.499 | +0.067 |
| Site helmet AP50 | 0.907 | 0.938 | +0.031 |

| Bare heads, site test | Threshold | Baseline: found / missed / false alarms (P, R) | Fix 960: found / missed / false alarms (P, R) | Change |
|---|---|---|---|---|
| Same threshold | 0.18 | 72 / 21 / 66 (0.522, 0.774) | 70 / 23 / 47 (0.598, 0.753) | **false alarms −19 (−29%)**, 2 fewer found |
| Same threshold | 0.10 | 73 / 20 / 119 (0.380, 0.785) | 75 / 18 / 80 (0.484, 0.806) | **false alarms −39 (−33%)**, 2 more found |
| Own shipping threshold | 0.18 vs 0.10 | 72 / 21 / 66 (0.522, 0.774) | 75 / 18 / 80 (0.484, 0.806) | 3 more found, 14 more false alarms |

**Test confirms validation.**
- At the same threshold, false alarms fall by 29% and 33% on test, against 29% and 34% on validation. On images never used for any decision, the false-alarm gain reproduces almost exactly.
- Recall is unchanged within ±2 heads. One head is 1.1 points of recall on this set, and the standard error of recall is about ±0.045.
- Bare-head AP rises by +0.065 on test, more than the +0.038 on validation.
- Comparing at each model's own threshold hides the gain: the fix appears to trade 3 more heads for 14 more false alarms. The fair comparison holds the threshold fixed, as above.

## 6. Verdict

**The fix helped, but not in the way I expected.**
- I expected 960 to find many more small heads. It found some: 7 fewer never-detected heads at the same threshold, 9 more at the recall ceiling, and two small hidden heads among the worst 30.
- The bigger effect, on validation, was on **false alarms**: 29–34% fewer at the same threshold, with helmet heads called bare down 38% (68 to 42). For the safety head's "don't raise false alarms", that is a direct improvement.
- **The test set confirms it.** At the same threshold, false alarms fall 29–33% on test, and bare-head AP rises from 0.694 to 0.759. Recall stays the same within ±2 heads.
- **What the threshold is now for:** because the fix gives cleaner detections, its threshold can go lower for the same false-alarm budget. At 0.10 it catches 81% of bare heads on test, against 77% for the baseline at 0.18. That costs 14 more false alarms, which tracking in Part 5 is designed to absorb.
- **It did not fix** caps mistaken for helmets (0 of 4), the very smallest dark heads, or label errors. Those need new data, tiling, and relabelling.
- **The price:** 960 px means (960/640)² = 2.25× more pixels per image, and training took 2.3× longer. Part 4 must check that the 960 model still runs fast enough on the edge box. A gate camera only needs a few frames per second, because people walk through slowly.
- **Recommendation:** carry the 960 model into Part 4 as the main candidate, with the 640 model as the fallback if speed is not met. Even at 960, recall of 0.90 per frame is not reachable. The gap must be closed per person by tracking across frames (Part 5), not by the detector alone.

## 7. Limitations

- **One training run per setting, seed 0 only.** A ±0.01 change in AP could be noise. The +0.038 AP and the 29–34% drop in false alarms are large enough to be convincing; smaller differences would need 2–3 seeds to confirm.
- **One person assigned the failure types.** They are judgment calls, written up with images so others can check them. A second labeller, with agreement measured between the two, would make them stronger.
- **30 errors are enough to find causes, not to measure exact rates.** The rates come from the full error counts.
- **`check_fix.py` checks by position.** A false alarm counts as fixed if no box covers that spot at IoU ≥ 0.5, so a slightly moved wrong box would also count as fixed. The overall false-alarm counts are the safety net.
- **Validation labels are noisy (8 of 30 worst errors are label problems),** so all metrics here are pessimistic.
- **No images come from the real gate camera.** Construction-site images are the closest substitute.

## 8. Next experiments, in order of expected value

1. **Collect and label 200–500 frames from the actual gate camera** to use as the real validation set.
2. **Add caps, hats and hoods as labelled no_helmet hard negatives.** This targets the "called helmet" misses (24 of them), which 960 left unchanged.
3. **Relabel the validation errors found here,** then search for more: confident predictions with no label, and labels with no confident prediction.
4. **Less classroom data**: tests whether the model learned "classroom scene = bare head".
5. **Tiled inference or YOLO11s** for the smallest heads, if Part 4 shows there is speed to spare.

## 9. Reproduce

```bash
# baseline errors, ranking, tiles
python3 scripts/find_worst_errors.py --weights runs/baseline_y11n_640/weights/best.pt --conf 0.18
# (fill the 'type' column of runs/baseline_y11n_640/part3/errors.csv by looking at the tiles)
python3 scripts/summarise_errors.py --errors runs/baseline_y11n_640/part3/errors.csv
# the fix
python3 scripts/train.py --imgsz 960 --batch 4 --name fix_960
python3 scripts/evaluate.py --weights runs/fix_960/weights/best.pt --imgsz 960
python3 scripts/pick_threshold.py --weights runs/fix_960/weights/best.pt --split valid --imgsz 960
python3 scripts/check_fix.py --errors runs/baseline_y11n_640/part3/errors.csv --weights runs/fix_960/weights/best.pt --conf 0.10 --imgsz 960
python3 scripts/find_worst_errors.py --weights runs/fix_960/weights/best.pt --conf 0.10 --imgsz 960
# baseline at the same threshold (separate folder, keeps the labelled part3/errors.csv)
python3 scripts/find_worst_errors.py --weights runs/baseline_y11n_640/weights/best.pt --conf 0.10 --out-name part3_conf010
# test set, once, both models at both thresholds
python3 scripts/evaluate.py --weights runs/fix_960/weights/best.pt --split test --imgsz 960
python3 scripts/pick_threshold.py --weights runs/baseline_y11n_640/weights/best.pt --split test --conf 0.18
python3 scripts/pick_threshold.py --weights runs/baseline_y11n_640/weights/best.pt --split test --conf 0.10
python3 scripts/pick_threshold.py --weights runs/fix_960/weights/best.pt --split test --conf 0.18 --imgsz 960
python3 scripts/pick_threshold.py --weights runs/fix_960/weights/best.pt --split test --conf 0.10 --imgsz 960
```
