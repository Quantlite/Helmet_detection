# Helmet check at the gate: short report

The task: warn when someone walks through a factory gate without a helmet. The safety head asks for two things: *don't miss people* and *don't raise false alarms*. It must run on a small computer at the gate.

| | Result |
|---|---|
| My model | YOLO11n at 960 px, detects `helmet` and `no_helmet` heads |
| Accuracy, all test images | mAP50 0.937, mAP50-95 0.579 |
| Accuracy, construction-site test images, bare heads | AP50 0.759; finds 81% of bare heads in a single image, 48% of its detections are right (threshold 0.10) |
| Speed | 125 FPS on my laptop GPU (TensorRT FP16), 13 FPS on 4 CPU threads (ONNX FP32). My target: 10 FPS |
| Alerts on the 59 s test video | First run: 10 raised, 9 correct, 1 false (the same person twice), 0 people missed. After I fixed that cause: 9 raised, 9 correct. The video is easy for false alarms (section 5) |
| Biggest risk | I had no footage from a real gate camera. Caps, bald heads and dark hair are sometimes read as helmets |

Details, method and images: [Part 1](report/details/Part_1_report.md) · [Part 2](report/details/Part_2_report.md) · [Part 3](report/details/Part_3_report.md) · [Part 4](report/details/Part_4_report.md) · [Part 5](report/details/Part_5_report.md)

---

## 1. What is wrong with the data

I used the SHWD dataset (Roboflow v2), which has 7,542 images. Boxes are on heads: 8,998 with a helmet, 111,281 without.

| Finding | Number | What I did |
|---|---|---|
| Bare heads come from the wrong places. Almost all are in classroom and crowd photos, while all helmets are on construction sites. The model can learn "classroom = no helmet" | 98.6% of bare heads | kept the images, but report accuracy on construction-site images separately |
| The same pictures are in train and test, which makes scores look better than they are | 141 duplicate groups across splits | removed 516 duplicates and made a new 70/20/10 split that keeps similar pictures together |
| Bare heads are tiny | 76% are under 32 px at 640 px input | tested a larger input (section 3) |
| Label mistakes: wrong class, missing heads, double boxes, boxes on nothing | 147 duplicate groups disagree with their own copies | fixed the clear ones, listed the rest |

After cleaning I have 7,025 images (4,970 train / 1,360 validation / 695 test). They differ from a gate camera: most are eye-level web photos. A ceiling camera sees the tops of heads, the same background all day, and caps or scarves that this dataset has no label for.

![Label problems](report/details/report_figures/label_problems.jpg)

## 2. Metrics

My baseline is YOLO11n at 640 px, trained for 40 epochs. My final model is the same, but at 960 px. The first six rows show mAP50 / mAP50-95.

| | Baseline 640, validation | Final 960, validation | Baseline 640, test | Final 960, test |
|---|---|---|---|---|
| All images, overall | 0.885 / 0.548 | 0.917 / 0.578 | 0.904 / 0.548 | 0.937 / 0.579 |
| All images, `helmet` | 0.865 / 0.657 | 0.893 / 0.682 | 0.906 / 0.654 | 0.936 / 0.686 |
| All images, `no_helmet` | 0.905 / 0.440 | 0.941 / 0.473 | 0.903 / 0.442 | 0.939 / 0.472 |
| Site images only, overall | 0.770 / 0.541 | 0.802 / 0.566 | 0.800 / 0.543 | 0.849 / 0.593 |
| Site images only, `helmet` | 0.866 / 0.658 | 0.894 / 0.683 | 0.907 / 0.654 | 0.938 / 0.687 |
| Site images only, `no_helmet` | 0.673 / 0.425 | 0.711 / 0.449 | 0.694 / 0.432 | 0.759 / 0.499 |
| Threshold I chose | 0.18 | 0.10 | 0.18 | 0.10 |
| Precision / recall for bare heads, site, at that threshold | 0.605 / 0.663 | 0.596 / 0.710 | 0.522 / 0.774 | 0.484 / 0.806 |

Why I chose these thresholds. A missed person is worse than a false alarm, so my rule was: the highest threshold with recall of at least 0.90 on site validation. No threshold reaches 0.90, so I used the one with the best F2 score, which counts recall as more important than precision. I kept the threshold low on purpose, because the tracking step can remove one-off false detections but cannot bring back a head that was never detected.

The site test set has only 93 bare heads, so its recall is uncertain by about ±0.045 (one standard error).

## 3. Where the model fails

I took the 30 worst errors of my baseline on site validation images (15 misses, 15 false alarms). I used an AI assistant (Claude Code) to sort them by cause from the zoomed images.

| Cause | Count | | Cause | Count |
|---|---|---|---|---|
| Tiny or dark head | 4 | | Small, hidden or hazy helmet | 3 |
| Head cut off or hidden | 4 | | Doubtful label | 3 |
| Cap read as a helmet | 4 | | Background object | 3 |
| Missing label (the model was right) | 4 | | Loose label box | 1 |
| Unusual helmet | 4 | | | |

![The 30 worst errors](runs/baseline_y11n_640/part3/worst30_sheet.jpg)

The fix I tried: train at 960 px instead of 640 px, because 70 of the 94 missed bare heads were never detected at all. I changed nothing else, apart from the smaller batch needed to fit in my GPU memory.

It helped, mostly by cutting false detections. At the same threshold there are 29–34% fewer on validation and 29–33% fewer on test. Never-detected heads fell only from 64 to 57. It did not help with caps (0 of 4 fixed); that needs new pictures, not more pixels.

## 4. Speed

| Variant | Device | Size (MB) | Latency p50 / p90 (ms) | End-to-end (ms) | Throughput (FPS) | mAP50, both classes | Bare-head AP50 | dAP | P / R |
|---|---|---|---|---|---|---|---|---|---|
| PyTorch FP32 | GPU | 5.5 | 4.3 / 4.3 | 8.9 | 93.4 | 0.801 | 0.709 | 0 | 0.596 / 0.710 |
| PyTorch FP16 | GPU | 5.5 | 3.4 / 3.5 | 6.0 | 103.9 | 0.801 | 0.709 | 0 | 0.595 / 0.710 |
| TensorRT FP32 | GPU | 14.3 | 3.2 / 3.2 | 6.1 | 107.6 | 0.802 | 0.709 | 0 | 0.598 / 0.710 |
| TensorRT FP16 | GPU | 8.4 | 1.6 / 1.7 | 4.4 | 124.5 | 0.801 | 0.709 | 0 | 0.598 / 0.710 |
| TensorRT INT8 | GPU | 5.6 | 1.5 / 1.5 | 4.3 | 125.8 | 0.786 | 0.686 | −0.022 | 0.528 / 0.677 |
| PyTorch FP32 | CPU | 5.5 | 97.3 / 98.8 | 100.6 | 9.8 | 0.801 | 0.709 | 0 | 0.596 / 0.710 |
| ONNX FP32 | CPU | 10.8 | 67.8 / 72.3 | 71.7 | 13.2 | 0.801 | 0.709 | 0 | 0.596 / 0.710 |
| ONNX INT8, standard | CPU | 3.3 | 100.8 / 116.7 | 104.4 | 8.9 | 0.779 | 0.674 | −0.035 | 0.479 / 0.699 |
| ONNX INT8, tuned | CPU | 4.7 | 42.6 / 50.0 | 45.9 | 19.5 | 0.784 | 0.684 | −0.025 | 0.542 / 0.692 |

All rows are my 960 px model. I measured on my laptop (i5-12450HX limited to 4 threads, RTX 4050); batch 1, after warm-up; accuracy on 633 site validation images. *dAP* = change in bare-head AP50 against FP32. *P / R* = precision and recall for bare heads at my threshold (0.10). The 640 px model is about twice as fast on the CPU but less accurate (bare-head AP50 0.673); its numbers are in [Part 4](report/details/Part_4_report.md).

My recommendation. I would ship the 960 px model as TensorRT FP16 if the edge box has an NVIDIA GPU: it keeps the full FP32 accuracy (bare-head AP50 0.709) and runs at about 125 FPS on my laptop GPU, while INT8 is hardly faster (126 FPS) and loses 0.022 AP50. If the box has only a CPU, I would ship the same model as ONNX FP32 (13 FPS on 4 threads, no accuracy lost), and use the tuned INT8 file (19.5 FPS, AP50 −0.025, 29 more false alarms) only if that box cannot reach 10 FPS.

INT8. I calibrated on 400 training images: 280 site, 60 classroom, 60 crowd. I wanted mostly gate-like scenes to set the number ranges. On the GPU (TensorRT), INT8 lost 0.022 AP50 and, on the test video, read a flat cap as a helmet. On the CPU, the standard export lost 0.035 AP50 and was slower than FP32, because it converts between integer and float 523 times. My tuned version keeps the data in INT8 through the backbone and leaves the detection head in float: 1.6× faster than FP32, 0.025 AP50 lost.

## 5. Alerts

My pipeline is detector → ByteTrack → voting rules. A person alerts once, and only if at least 70% of the (confidence-weighted) votes in the last second say "bare head". A hidden head gives no vote, so an arm over a helmet does not count as a bare head.

My test video is three real clips joined with hard cuts, because I found no single open video with both helmeted and bare-headed people. 11 people: 2 with a helmet, 9 without.

| | Alerts |
|---|---|
| My system, first run | 10: 9 correct, 1 false, 0 people missed |
| My system, after the fix | 9: 9 correct, 0 false, 0 people missed |
| One alert per tracker number | 13 |
| One alert per frame with a bare head | 217 |

- Cause of the false alert: one person alerted twice. The detector lost a dark head in front of a dark window for 0.8 s while the person kept walking, and my rule looked for them where they were last seen. It now looks where they should be, from their walking speed. I made this fix after seeing the video, so the first run is the fairer number.
- What I could not test here: the video has only clean yellow helmets, so it does not test the most likely cause of false alarms found in Part 3: unusual or small helmets read as bare heads.
- Near misses: a bald person and a person with light hair were shown as "helmet" for about 3 s before alerting. Someone walking faster could get through.
- Straw hat and flat cap: both alerted correctly.
- Arm over a helmet: nobody in the video does this, so I could only test it with made-up detections (`tests/test_alert_logic.py`).

## 6. Assumptions

The brief leaves these open, so I chose:
- What is a helmet? Only a hard hat. Caps, straw hats and other headwear count as *no helmet*.
- What is "entering"? Being visible to the camera for at least about half a second. There is no line on the floor.
- What is fast enough? 10 frames per second for one camera, which gives 20–30 looks at each person.
- Which images are closest to the gate? The construction-site images. I chose the thresholds on them, not on the classroom images.
- What is worse, a miss or a false alarm? A miss, so I set the threshold to lean towards finding people.
- What is the edge box? Not specified, so I give one recommendation for a box with an NVIDIA GPU and one for a box with only a CPU.

## 7. What I did not finish, and what I would do next

What I did not finish
- I did not test on a real edge box. All speeds are from my laptop.
- I had no real gate footage, and no single continuous video with both kinds of people. So I do not really know the false-alarm rate yet.
- I did not add a gate line: "enters" currently means "is visible for half a second".
- I did one training run per setting, so small differences could be luck. Training was still improving at epoch 40.
- I listed the label mistakes in validation and test, but did not correct most of them.
- I did not attempt the bonus tasks (second check with a vision-language model, vest rule, DeepStream/Triton).

What I would do next, in this order
1. Record and label 200–500 frames from the real gate camera. Choose the threshold and calibrate INT8 on them.
2. Add caps, scarves, turbans, bald heads and dark hair from above as `no_helmet` examples. This targets the most dangerous error: a bare head accepted as a helmet.
3. Start every person as "not proven to wear a helmet", and alert at the gate line if no clear helmet was seen. This would close the late-alert gap.
4. Measure on the real box: build the TensorRT engine on the Jetson, or try OpenVINO on an Intel CPU.
5. Test with less classroom data.
