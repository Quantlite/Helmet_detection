# Helmet check at a factory gate

Detects people who walk in **without a safety helmet** and raises **one alert per person**.

- **Short report:** [REPORT.md](REPORT.md) (data audit, metrics, failure analysis, speed table, alerts, what is not finished)
- **Detailed reports:** [report/details/](report/details/)
- **Annotated video:** [part5/output/annotated.mp4](part5/output/annotated.mp4) · **alert log:** [part5/output/alerts.csv](part5/output/alerts.csv) · **snapshots:** [part5/output/snapshots/](part5/output/snapshots/)

| Recommended weights | File |
|---|---|
| Trained weights (PyTorch) | `runs/fix_960/weights/best.pt` |
| Box with an NVIDIA GPU: **TensorRT FP16** | `part4/models/fix960_trt_fp16.engine` (only for an RTX 4050 with TensorRT 10.16; build your own with step 4) |
| Box with only a CPU | `part4/models/fix960_onnx_fp32.onnx` |

All use 960 px input and threshold **0.10**. Classes: `0 = helmet`, `1 = no_helmet` (a bare head).

## Setup

Python 3.10, plus `ffmpeg` for the videos.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# optional, about 4 GB, for the TensorRT files
pip install tensorrt-cu13==10.16.1.11 --extra-index-url https://pypi.nvidia.com
```

## Quick try (no dataset needed)

Run everything from the repository root.

```bash
python3 tests/test_alert_logic.py              # the alert rules, no model needed

# NVIDIA GPU
python3 scripts/part5/run_alerts.py --weights runs/fix_960/weights/best.pt --video part5/gate_demo.mp4 --out part5/output_try
# CPU only
python3 scripts/part5/run_alerts.py --weights part4/models/fix960_onnx_fp32.onnx --video part5/gate_demo.mp4 --device cpu --out part5/output_try
```

## Reproduce everything

**1. Data.** Download [Safety Helmet Wearing Dataset v2](https://universe.roboflow.com/uyen-gjbfv/safety-helmet-wearing-dataset-ad1a8) in YOLOv8 format and unpack it to `data/raw` (with `train/`, `valid/` and `test/` inside).

```bash
python3 scripts/audit/audit.py data/raw recs.json && python3 scripts/audit/analyze.py recs.json
python3 scripts/preprocess.py --src data/raw --dst data/shwd_clean --overwrite
```
To keep the cleaned data somewhere else, change `--dst` and set `export HELMET_DATA=/that/folder`.

**2. Train and evaluate** (about 35 min for 640 px and 75 min for 960 px on an RTX 4050 with 6 GB)

```bash
python3 scripts/train.py                                        # baseline, 640 px
python3 scripts/train.py --imgsz 960 --batch 4 --name fix_960   # final model
python3 scripts/evaluate.py       --weights runs/fix_960/weights/best.pt --imgsz 960
python3 scripts/pick_threshold.py --weights runs/fix_960/weights/best.pt --imgsz 960
```

**3. Find the worst errors**

```bash
python3 scripts/find_worst_errors.py --weights runs/baseline_y11n_640/weights/best.pt --conf 0.18 --out-name part3_new
```
(`--out-name` keeps the hand-labelled file in `part3/` from being overwritten.)

**4. Export and measure speed**

```bash
python3 scripts/part4/make_calib_set.py
python3 scripts/part4/export_variants.py --weights runs/fix_960/weights/best.pt --imgsz 960 --name fix960   # TensorRT variants are skipped if it is not installed
python3 scripts/part4/quantize_tuned.py --name fix960 --imgsz 960
python3 scripts/part4/benchmark.py --name fix960 --pt runs/fix_960/weights/best.pt --imgsz 960 --conf 0.10
python3 scripts/part4/speed_table.py
```

**5. Alerts**

```bash
bash scripts/part5/make_demo_video.sh
python3 scripts/part5/run_alerts.py --weights part4/models/fix960_trt_fp16.engine --video part5/gate_demo.mp4 --out part5/output
```

## Folders

| Folder | What is in it |
|---|---|
| `scripts/` | data cleaning, training, evaluation, error analysis |
| `scripts/part4/` | export, INT8, benchmark |
| `scripts/part5/` | demo video, tracking, alert rules |
| `tests/` | tests of the alert rules |
| `runs/` | trained weights, curves, metrics, the 30 worst errors |
| `part4/` | exported models, speed results |
| `part5/` | demo video, annotated video, alert log, snapshots |
| `report/` | detailed reports and the log of every label change |

## Credits and licences

- **Dataset:** Safety Helmet Wearing Dataset, Roboflow Universe `uyen-gjbfv` v2 (listed there as Public Domain), based on [SHWD](https://github.com/njvisionpower/Safety-Helmet-Wearing-Dataset) and SCUT-HEAD. Not included here, except for example images in the reports.
- **Video clips:** [intel-iot-devkit/sample-videos](https://github.com/intel-iot-devkit/sample-videos), **CC BY 4.0**. Cut, resized, joined, and annotated with boxes.
- **Ultralytics YOLO11** is **AGPL-3.0**. Using it in a closed commercial product needs a paid Ultralytics licence or a different detector.
- **AI assistance:** built with the help of an AI coding assistant (Claude Code).
# Helmet_detection
