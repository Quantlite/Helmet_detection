"""
Part 2 - train the baseline helmet / no_helmet detector.

Usage (run from the repository root):
    python3 scripts/train.py                       # defaults below
    python3 scripts/train.py --model yolo11s.pt --name baseline_y11s_640

What it does:
  - starts from COCO-pretrained YOLO weights (downloaded automatically the first time)
  - trains on the cleaned, leak-free split in data/shwd_clean/data.yaml
  - validates on the full valid split after every epoch, keeps the best epoch
  - writes everything to runs/<name>/
      weights/best.pt  weights/last.pt  results.csv  results.png  args.yaml ...

Why these defaults:
  - yolo11n: smallest model; Part 4 has to run on an edge box, so start small
  - imgsz 640: standard; a 960 run is a candidate "fix" for tiny heads in Part 3
  - epochs 40 + patience 10: the brief says keep training short; stops early if
    validation mAP has not improved for 10 epochs
  - batch 16: fits a 6 GB laptop GPU at 640 with yolo11n (lower it if you get
    "CUDA out of memory")
  - seed 0 + deterministic: re-running gives (nearly) the same numbers
"""
import os
import argparse
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("HELMET_DATA", f"{ROOT}/data/shwd_clean")  # cleaned dataset from preprocess.py

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="yolo11n.pt", help="pretrained weights to start from")
ap.add_argument("--data", default=f"{DATA}/data.yaml")
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--patience", type=int, default=10)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--name", default="baseline_y11n_640")
a = ap.parse_args()

model = YOLO(a.model)          # COCO-pretrained backbone + head
model.train(
    data=a.data,
    epochs=a.epochs,
    patience=a.patience,
    imgsz=a.imgsz,
    batch=a.batch,
    workers=a.workers,
    device=0,                  # the RTX 4050
    seed=0,
    deterministic=True,
    project=f"{ROOT}/runs",
    name=a.name,
    exist_ok=False,            # never overwrite an earlier run by accident
    plots=True,
)
print(f"\nDone. Best weights: {ROOT}/runs/{a.name}/weights/best.pt")
