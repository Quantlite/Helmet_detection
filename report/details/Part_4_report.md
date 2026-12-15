# Part 4: Making it fast enough for the gate

**Recommendation (two sentences).** Ship the 960 px model as **TensorRT FP16** if the edge box has an NVIDIA GPU: it keeps the full FP32 accuracy (bare-head AP50 0.709) and runs at about 125 FPS on the laptop GPU used here, while INT8 is hardly faster (126 FPS) and loses 0.022 AP50. If the box has only a CPU, ship the same model as **ONNX FP32** (13 FPS on 4 threads, no accuracy lost), and use the tuned INT8 file (19.5 FPS, AP50 −0.025, 29 more false alarms) only if that box cannot reach 10 FPS.

---

## 1. How fast is fast enough?

A person walking through a gate is in view for about 2–3 seconds. The alert logic (Part 5) needs about half a second of clear sightings. **At 10 frames per second there are 20–30 looks at each person, so 10 FPS for the whole pipeline is the target.** This is my own target; the brief does not give one. Above it, extra speed has no value for one camera, but lost accuracy does cost something. That is why the fastest variant is not automatically the best one.

## 2. Speed table

<!-- TABLE -->
| Model | Variant | Device | Size (MB) | Latency p50 / p90 (ms) | End-to-end (ms) | Throughput (FPS) | mAP50, both classes | Bare-head AP50 | dAP | P / R |
|---|---|---|---|---|---|---|---|---|---|---|
| **960 px** | PyTorch FP32 | GPU | 5.5 | 4.3 / 4.3 | 8.9 | 93.4 | 0.801 | 0.709 | 0 | 0.596 / 0.710 |
| **960 px** | PyTorch **FP16** | GPU | 5.5 | 3.4 / 3.5 | 6.0 | 103.9 | 0.801 | 0.709 | 0 | 0.595 / 0.710 |
| **960 px** | TensorRT FP32 | GPU | 14.3 | 3.2 / 3.2 | 6.1 | 107.6 | 0.802 | 0.709 | 0 | 0.598 / 0.710 |
| **960 px** | TensorRT **FP16** | GPU | 8.4 | 1.6 / 1.7 | 4.4 | 124.5 | 0.801 | 0.709 | 0 | 0.598 / 0.710 |
| **960 px** | TensorRT INT8 | GPU | 5.6 | 1.5 / 1.5 | 4.3 | 125.8 | 0.786 | 0.686 | −0.022 | 0.528 / 0.677 |
| **960 px** | PyTorch FP32 | CPU | 5.5 | 97.3 / 98.8 | 100.6 | 9.8 | 0.801 | 0.709 | 0 | 0.596 / 0.710 |
| **960 px** | **ONNX FP32** | CPU | 10.8 | 67.8 / 72.3 | 71.7 | 13.2 | 0.801 | 0.709 | 0 | 0.596 / 0.710 |
| **960 px** | ONNX INT8, standard | CPU | 3.3 | 100.8 / 116.7 | 104.4 | 8.9 | 0.779 | 0.674 | −0.035 | 0.479 / 0.699 |
| **960 px** | ONNX INT8, tuned | CPU | 4.7 | 42.6 / 50.0 | 45.9 | 19.5 | 0.784 | 0.684 | −0.025 | 0.542 / 0.692 |
| 640 px | PyTorch FP32 | GPU | 5.5 | 3.1 / 3.3 | 4.7 | 121.6 | 0.769 | 0.673 | 0 | 0.605 / 0.663 |
| 640 px | PyTorch **FP16** | GPU | 5.5 | 3.3 / 3.4 | 4.9 | 119.8 | 0.769 | 0.673 | 0 | 0.607 / 0.663 |
| 640 px | TensorRT FP32 | GPU | 12.8 | 1.7 / 2.1 | 3.3 | 149.6 | 0.769 | 0.673 | 0 | 0.605 / 0.663 |
| 640 px | TensorRT **FP16** | GPU | 7.6 | 1.0 / 1.1 | 2.6 | 167.4 | 0.769 | 0.673 | 0 | 0.608 / 0.667 |
| 640 px | TensorRT INT8 | GPU | 4.5 | 0.9 / 0.9 | 2.4 | 170.2 | 0.762 | 0.661 | −0.012 | 0.617 / 0.659 |
| 640 px | PyTorch FP32 | CPU | 5.5 | 42.7 / 44.1 | 44.2 | 21.5 | 0.769 | 0.673 | 0 | 0.605 / 0.663 |
| 640 px | **ONNX FP32** | CPU | 10.6 | 30.2 / 34.9 | 32.3 | 23.6 | 0.769 | 0.673 | 0 | 0.605 / 0.663 |
| 640 px | ONNX INT8, standard | CPU | 3.1 | 44.1 / 48.2 | 46.0 | 16.8 | 0.751 | 0.644 | −0.029 | 0.623 / 0.609 |
| 640 px | ONNX INT8, tuned | CPU | 4.5 | 23.3 / 28.2 | 25.2 | 35.0 | 0.760 | 0.656 | −0.017 | 0.579 / 0.659 |
<!-- /TABLE -->

Files: `part4/results/speed_table.csv` and one JSON per row.

**How to read the columns**
- **Latency p50 / p90:** model only, batch 1, 20 warm-up runs, then 200 timed runs on one image. p50 is the median; 9 of 10 runs are faster than p90.
- **End-to-end:** pre-processing + model + NMS for one image.
- **Throughput:** 633 site validation images one after another (read the JPEG, resize, model, NMS).
- **Speed-up / dAP:** compared with the same model in PyTorch FP32 on the same device type / with FP32 accuracy.
- **P / R:** bare-head precision and recall at the model's own shipping threshold.

**What was kept equal**
- Every variant gets the same square input. This is why the 960 model shows AP50 0.709 here and 0.711 in Part 3, where images were padded less.
- CPU rows are capped at 4 threads, to imitate a small box instead of a 12-thread laptop.
- All GPU rows were measured in one session, and all CPU rows with the same settings, in the laptop's performance power mode. A first round ran in power-saver mode, gave CPU times more than 3× slower (108 ms instead of 30 ms for one variant), and was thrown away.

**What the table says**
1. **FP16 is free.** Accuracy is the same to three decimals. In TensorRT it halves the model time at 960 px (3.2 → 1.6 ms). In PyTorch it helps less (4.3 → 3.4 ms), and at 640 px not at all.
2. **ONNX Runtime is a free gain on the CPU:** 1.4× faster than PyTorch with identical results.
3. **The standard INT8 export is worse in every way except size:** slower than FP32 ONNX *and* less accurate (section 4).
4. **The 960 px model costs about 2.2× the CPU time of the 640 px one** and still reaches the target, so the accuracy gained in Part 3 can be kept. On the GPU, both are far above the target.
5. **With TensorRT the model is no longer the slow part.** It takes 1.6 ms of about 8 ms per image; reading and resizing the picture take most of the rest.
6. The `.pt` file is 5.5 MB because Ultralytics stores weights in 16 bits. The FP32 ONNX file holds the same weights in 32 bits.

## 3. How the calibration images were chosen

INT8 stores numbers as whole numbers from 0 to 255. To convert, the tool must know the usual range of values inside each layer. It learns that by running some example images; this is calibration.

- **400 images, all from the training set.** Validation and test images must not be used, because they would leak into the accuracy numbers.
- **280 construction-site + 60 classroom + 60 web-crowd images**, picked at random with a fixed seed. The site share (70%) is larger than in the training set (45%), because site images are closest to the gate.
- Same letterbox resize as in real use.
- All INT8 variants (ONNX standard, ONNX tuned, TensorRT) use the same 400 images. Script: `scripts/part4/make_calib_set.py`; the list is in `part4/calib/calib_images.txt`.

**At the real gate:** calibrate on a few hundred frames from that camera, covering day, night and backlight.

## 4. INT8 on the CPU: what was lost, and why the first version was slow

| 960 px model, CPU | Latency p50 | Bare-head AP50 | Found | False alarms | Missed |
|---|---|---|---|---|---|
| ONNX FP32 | 67.8 ms | 0.709 | 198 | 134 | 81 |
| INT8, standard export | 100.8 ms | 0.674 (**−0.035**) | 195 | 212 (+78) | 84 |
| INT8, tuned | **42.6 ms** | 0.684 (**−0.025**) | 193 | 163 (+29) | 86 |

For the 640 px model the loss is −0.029 (standard) and −0.017 (tuned). TensorRT INT8 on the GPU loses −0.022 (960 px) and −0.012 (640 px).

**Why the standard INT8 file was slower than FP32.** INT8 is supposed to be faster, so I opened the graph. Only the convolution layers were converted. The activation function after nearly every convolution stayed in floating point, so the data is converted to INT8 and back around every layer: **523 conversion steps** in one network. They cost more than the integer maths saves.

**What the tuned version changes** (`scripts/part4/quantize_tuned.py`)
- The whole backbone and neck run in INT8, activations included, so the data stays in INT8 from layer to layer.
- The detection head stays in float. It mixes box coordinates and class scores, which have very different ranges and lose the most from rounding.
- One scale per convolution channel instead of one per layer.
- Unsigned 8-bit activations with signed 8-bit weights, the combination that x86 CPUs have fast instructions for.

It is **2.4× faster than the standard INT8 file and 1.6× faster than FP32**, and loses less accuracy. I made this recipe from the diagnosis and ran it once; I did not search through many settings on the validation set.

**Why it is still not the first choice.** The FP32 file already meets 10 FPS, and INT8 adds 29 false alarms per 633 images and misses 5 more heads. On the Part 5 demo video the CPU variants all raise the same 9 correct alerts, but that video is too easy to prove they are equal.

## 5. Full pipeline on the demo video

Detector + tracker + alert logic, 1280 × 720 input, while the output video is being encoded on the same machine:

| Model file | Device | ms per frame (median) | Frames per second |
|---|---|---|---|
| **`fix960_trt_fp16.engine`** | GPU | **7.4** | **133** |
| `fix_960/weights/best.pt` (FP32) | GPU | 10.9 | 88.7 |
| `fix960_onnx_fp32.onnx` | CPU, 4 threads | 75.6 | 12.8 |
| `fix960_onnx_int8_tuned.onnx` | CPU, 4 threads | 57.6 | 16.2 |

All of these raise the 9 correct alerts. The TensorRT INT8 file raises only 8.

## 6. TensorRT

TensorRT is NVIDIA's engine: it rewrites the network for one exact GPU. Version 10.16 was used, because version 11 removed the built-in INT8 calibration.

| 960 px model, RTX 4050 | Latency p50 | Bare-head AP50 | Found | False alarms | Missed | Alerts on the demo video (9 is right) |
|---|---|---|---|---|---|---|
| PyTorch FP32 | 4.3 ms | 0.709 | 198 | 134 | 81 | 9 |
| PyTorch FP16 | 3.4 ms | 0.709 | 198 | 135 | 81 | not run |
| TensorRT FP32 | 3.2 ms | 0.709 | 198 | 133 | 81 | 9 |
| **TensorRT FP16** | **1.6 ms** | **0.709** | **198** | **133** | **81** | **9** |
| TensorRT INT8 | 1.5 ms | 0.686 (−0.022) | 189 | 169 | 90 | **8** |

- **FP16 halves the time of FP32 for free.**
- **INT8 saves only another 0.1 ms** and pays for it: 9 more missed heads, 36 more false detections. On the demo video it read the **flat cap as a helmet** and missed that person completely.
- **An engine file only works on the same kind of GPU and TensorRT version.** On a Jetson, build it there with the same export command. `part4/models/fix960_trt_fp16.engine` is included for an RTX 4050 with TensorRT 10.16; the other engines are not in the repository.

## 7. Limits of these numbers

- **They come from a laptop** (i5-12450HX, RTX 4050), not from an edge box. Capping threads imitates fewer cores, not slower ones. A small fanless PC will be slower; FP32 at 960 px has only about 30% of headroom over the 10 FPS target, so it must be measured again on the real box.
- **INT8 results depend on the CPU.** The tuned recipe relies on x86 VNNI instructions. An ARM board may rank the variants differently.
- **Accuracy is on the site validation set**, not the test set. The INT8 files were not checked on test.
- **One camera stream, batch 1.** Several cameras on one box were not measured.

## 8. Reproduce

```bash
python3 scripts/part4/make_calib_set.py
python3 scripts/part4/export_variants.py --weights runs/fix_960/weights/best.pt --imgsz 960 --name fix960    # needs TensorRT; without it those variants are skipped
python3 scripts/part4/quantize_tuned.py --name fix960 --imgsz 960
python3 scripts/part4/benchmark.py --name fix960 --pt runs/fix_960/weights/best.pt --imgsz 960 --conf 0.10
# the same three for the 640 px model: runs/baseline_y11n_640, --imgsz 640, --name base640, --conf 0.18
python3 scripts/part4/speed_table.py
```
On a laptop, put `powerprofilesctl launch -p performance` in front of the benchmark command.
