# Part 5: Tracking and alerts

**Result on the 59-second test video** (9 people without a helmet, 2 with one), using the recommended TensorRT FP16 model:

| | Alerts | Correct | False | People missed |
|---|---|---|---|---|
| **First run** | 10 | 9 | **1** (the same person twice) | 0 |
| **After fixing the cause** | 9 | 9 | 0 | 0 |

The fix was made **after** seeing this video, so the first line is the fairer estimate. The main weakness left: two of the nine people were shown as "helmet" for about 3 seconds before the alert came.

Watch `part5/output/annotated.mp4`. The log is `part5/output/alerts.csv`; the pictures are in `part5/output/snapshots/`.

---

## 1. The test video

I found no single open video with helmeted and bare-headed people walking past one camera. So `part5/gate_demo.mp4` **joins three real clips with hard cuts** (12 FPS, 1280 × 720, nothing else edited):

| Time | Clip | What it shows |
|---|---|---|
| 0–13 s | `worker-zone-detection` | 2 workers **with** yellow helmets, camera high on a wall |
| 13–33 s | `people-detection` | 4 people **without** helmets from above. Two of them wear an ordinary hat or cap |
| 33–59 s | `face-demographics-walking` | 5 people **without** helmets walking towards the camera in a dim corridor |

Source: Intel's [sample-videos](https://github.com/intel-iot-devkit/sample-videos), licence CC BY 4.0.

## 2. How an alert is decided

```
frame -> head detector -> ByteTrack (gives every head a number) -> alert rules -> alert
```

The detector answers "is this head bare in this frame?". The guard needs "did this person walk in without a helmet?". Five rules connect the two (`scripts/part5/alert_logic.py`):

| Rule | Setting | Problem it solves |
|---|---|---|
| **Vote over time.** A person counts as bare only if at least 70% of the votes in the last second say so. Each vote is weighted by confidence | 1.0 s window, at least 0.5 s of sightings, 70% | one wrong frame cannot raise an alert |
| **Not seen = no vote** | | an arm over the helmet hides the head; that is not evidence of a bare head |
| **Helmet memory.** Changing from "helmet" to "bare" needs a longer window | 2.0 s | short misreadings of a known helmet; taking it off still alerts |
| **Cut-off and tiny heads do not vote** | 3 px from the edge, under 16 px | half a head at the image edge was a common error in Part 3 |
| **One alert per person.** If the tracker loses someone and gives them a new number, the new track takes over the old history | within 2 s, and within 1.5 head sizes of where the person should be by now | the same person alerting twice |

Both classes are tracked as "a head", so a flicker between helmet and bare does not break the track. The numbers in the table were chosen from the reasoning above before the video was run, and were **not tuned on it**. One rule was changed afterwards (section 4).

The detector runs at its shipping threshold, 0.10, but the tracker only starts a *new* person at confidence 0.30 or more. Weaker boxes can only continue a known person. This removes much of the background noise that a threshold of 0.10 lets in.

## 3. Alerts, checked by eye

Every alert of the final run was compared with the video.

| # | Time | Person | Correct? | Time from first sighting to alert |
|---|---|---|---|---|
| 1 | 00:14.7 | person in a striped shirt | yes | 0.4 s |
| 2 | 00:15.0 | person in dark clothes, dark hair | yes | 0.4 s |
| 3 | 00:15.3 | person in a **straw hat** | yes | 0.5 s |
| 4 | 00:30.3 | person in a **flat cap** | yes | 0.6 s |
| 5 | 00:35.5 | person in a white dress | yes | 0.4 s |
| 6 | 00:36.2 | person in a patterned shirt | yes | 0.4 s |
| 7 | 00:53.3 | person in a dark dress | yes | 0.4 s |
| 8 | 00:56.0 | person in a dark top, light hair, glasses | yes, **late** | **2.6 s** |
| 9 | 00:56.5 | bald person in a blue shirt | yes, **late** | **3.6 s** |

| | Count |
|---|---|
| Alerts raised | 9 |
| Correct | 9 |
| False | 0 |
| People without a helmet who got no alert | 0 of 9 |
| People with a helmet who got an alert | 0 of 2 |

**Compared with simpler rules on the same detections:**

| Rule | Alerts for 9 people |
|---|---|
| Alert on every frame that contains a bare head | 217 |
| Alert once per tracker number | 13 (the person in the cap 3 times, two others twice) |
| **The rules above** | **9** |

## 4. What caused the false alerts, and the near misses

**The one false alert** (first run, 00:19.7) was a **second alert for the same person**, the one in dark clothes who had already alerted at 00:15.0.
- **What happened:** the detector lost the dark head in front of a dark window for 0.8 s. The person kept walking, and the tracker gave them a new number.
- **The mistake in my rule:** it looked for the lost person where they were *last seen*. By then they had moved more than two head sizes.
- **The fix:** look where they *should be now*, from their walking speed. The distance limit stays the same. Log of the first run: `part5/first_run_before_fix/`.
- **A hidden second error:** the old rule could also confuse a person following behind with the one who was lost, and then stay silent. That is worse than a double alert. Both cases are now unit tests; the old rule fails them and the new one passes.
- **It was luck that other variants looked perfect.** PyTorch and ONNX gave 9 correct alerts even with the old rule, because the tracker held on to that person for a few frames longer. The detections were almost identical.

**Near misses in the final run**

1. **Smooth or light heads are read as helmets.** Persons 10 (bald) and 11 (light hair) were called "helmet" in 42 of 73 and 19 of 60 frames, mostly while far away in dim light. This is the same confusion as the caps in Part 3. The alert came only when they were closer. **Helmet memory made it slower**: once wrongly confirmed as "helmet", a person needs 2 seconds of evidence to be corrected. A person who passes quickly could get through.
2. **The label changed back.** The bald person was shown as "helmet" again for the last 0.7 s, close to the camera. They had already alerted, so nothing was lost.
3. **The tracker changed numbers** for three people: three numbers for the person in the cap, two each for two others. Re-linking prevented repeat alerts.
4. **Where false alerts would come from at a real gate:** in Part 3, the largest group was helmets read as bare heads (42 of 134 false detections at threshold 0.10), mainly unusual, small or hazy helmets. This video has only clean yellow helmets, so it does not test that.

## 5. Tests of the rules

`python3 tests/test_alert_logic.py`: 11 tests of the rules without a model, including single wrong frames, arm hiding, a helmet taken off (must alert), a changed tracker number, a person lost while walking, a person following behind, two people at once, and heads at the image edge. All pass.

Nobody in the video covers their helmet, so the "arm over the helmet" case is tested **only** here, with made-up detections.

## 6. Limits

- **The video is easy for false alarms.** Only 2 people wear helmets, both clean and yellow. "0 false alerts" here does not mean the false-alarm rate is zero.
- **The same video was used to find and to confirm the fix.** A new video is needed for a fair number.
- **No factory gate, no Indian shop floor, no night, no crowd.** Two clips are offices and one is an empty hall.
- **"Enters" means "is seen".** There is no gate line: anyone visible long enough is checked. A real system should count only people who cross a line in the inward direction.
- **Someone who leaves and returns after more than 2 seconds counts as a new person** and can alert again. For a gate this is arguably right.
- **The alerts were checked once**, by the AI assistant used in this project, from frames of the annotated video and the snapshots. A second check by a person is still needed.

## 7. Reproduce

```bash
bash scripts/part5/make_demo_video.sh          # downloads the clips and builds part5/gate_demo.mp4
python3 scripts/part5/run_alerts.py --weights part4/models/fix960_trt_fp16.engine --video part5/gate_demo.mp4 --imgsz 960 --conf 0.10 --out part5/output
# without TensorRT: use --weights runs/fix_960/weights/best.pt
python3 tests/test_alert_logic.py
# without a GPU:
python3 scripts/part5/run_alerts.py --weights part4/models/fix960_onnx_fp32.onnx --video part5/gate_demo.mp4 --device cpu --out part5/output_cpu
```
