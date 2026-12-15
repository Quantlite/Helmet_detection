"""
Part 3, step 4 - did the fix help on the SAME 30 errors?

For every error in the baseline's errors.csv, run the new model on that image
and check whether the error is gone, each model at its OWN shipping threshold
(chosen on validation with pick_threshold.py):
  miss        fixed if a no_helmet prediction >= conf now covers the bare head (IoU >= 0.5)
  false alarm fixed if no no_helmet prediction >= conf covers that spot any more (IoU >= 0.5)

Usage (run from the repository root):
    python3 scripts/check_fix.py --errors runs/baseline_y11n_640/part3/errors.csv \
                                 --weights runs/<fix_run>/weights/best.pt --conf <fix threshold>

This complements the overall metrics (evaluate.py / pick_threshold.py on the fix
model): the metrics say whether the model got better on average, this says
whether it fixed the errors we diagnosed.
"""
import os
import argparse, collections, csv
import numpy as np
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("HELMET_DATA", f"{ROOT}/data/shwd_clean")  # cleaned dataset from preprocess.py

NO_HELMET = 1

ap = argparse.ArgumentParser()
ap.add_argument("--errors", required=True)
ap.add_argument("--weights", required=True)
ap.add_argument("--conf", type=float, required=True)
ap.add_argument("--imgsz", type=int, default=640)
a = ap.parse_args()


def iou(b, G):
    if len(G) == 0:
        return np.zeros(0)
    iw = np.clip(np.minimum(b[2], G[:, 2]) - np.maximum(b[0], G[:, 0]), 0, None)
    ih = np.clip(np.minimum(b[3], G[:, 3]) - np.maximum(b[1], G[:, 1]), 0, None)
    inter = iw * ih
    area = lambda x: (x[..., 2] - x[..., 0]) * (x[..., 3] - x[..., 1])
    return inter / (area(b) + area(G) - inter + 1e-9)


rows = list(csv.DictReader(open(a.errors)))
model = YOLO(a.weights)
split = "valid"
fixed_by = collections.defaultdict(lambda: [0, 0])     # key -> [fixed, total]
print(f"{'rank':>4} {'kind':<12} {'image':<16} {'type':<28} result")
for r in sorted(rows, key=lambda r: int(r["rank"])):
    path = f"{DATA}/{split}/images/{r['file']}"
    res = model.predict(source=path, conf=a.conf, iou=0.7, imgsz=a.imgsz, device=0, verbose=False)[0]
    keep = res.boxes.cls.cpu().numpy() == NO_HELMET
    P = res.boxes.xyxy.cpu().numpy()[keep]
    b = np.array([float(r[k]) for k in ("x1", "y1", "x2", "y2")])
    covered = bool((iou(b, P) >= 0.5).any())
    fixed = covered if r["kind"] == "miss" else not covered
    t = r["type"].strip() or "(no type)"
    for key in ("ALL", r["kind"], t):
        fixed_by[key][0] += fixed
        fixed_by[key][1] += 1
    print(f"{r['rank']:>4} {r['kind']:<12} {r['image_id']:<16} {t[:28]:<28} {'FIXED' if fixed else 'still wrong'}")

print("\nFixed / total")
for key, (f, n) in fixed_by.items():
    print(f"  {key:<30} {f}/{n}")
