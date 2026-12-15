"""
Part 2 - mAP@0.5 and mAP@0.5:0.95, overall and per class, on two eval sets:
  full  = data/shwd_clean/data.yaml       (all valid/test images)
  site  = data/shwd_clean/data_site.yaml  (construction-site images only,
                                            the honest estimate for a factory gate)

Usage (run from the repository root):
    python3 scripts/evaluate.py --weights runs/baseline_y11n_640/weights/best.pt
    python3 scripts/evaluate.py --weights ... --split test     # final check, once

Output: a table on screen + runs/<run>/eval_<split>.json

Notes:
  - conf=0.001 is the standard for mAP: mAP integrates over ALL thresholds, so
    low-confidence boxes must be kept. It is NOT the threshold we ship; that is
    chosen in pick_threshold.py.
  - The P and R Ultralytics prints per class are at the confidence that maximises
    F1, not at our shipping threshold. They are saved for reference only.
"""
import argparse, json, os
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("HELMET_DATA", f"{ROOT}/data/shwd_clean")  # cleaned dataset from preprocess.py

ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True)
ap.add_argument("--split", default="val", choices=["val", "test"])
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--batch", type=int, default=16)
a = ap.parse_args()

run_dir = os.path.dirname(os.path.dirname(os.path.abspath(a.weights)))   # runs/<name>
model = YOLO(a.weights)
out = {}
for tag, data in [("full", f"{DATA}/data.yaml"),
                  ("site", f"{DATA}/data_site.yaml")]:
    m = model.val(data=data, split=a.split, imgsz=a.imgsz, batch=a.batch,
                  conf=0.001, iou=0.7, device=0, plots=True,
                  project=run_dir, name=f"val_{a.split}_{tag}", exist_ok=True, verbose=False)
    names = m.names                                    # {0: 'helmet', 1: 'no_helmet'}
    res = {"mAP50": float(m.box.map50), "mAP50_95": float(m.box.map), "per_class": {}}
    for i, c in enumerate(m.box.ap_class_index):       # classes present in this set
        res["per_class"][names[int(c)]] = {
            "mAP50": float(m.box.ap50[i]),
            "mAP50_95": float(m.box.ap[i]),
            "P_at_maxF1": float(m.box.p[i]),
            "R_at_maxF1": float(m.box.r[i]),
        }
    out[tag] = res

print(f"\n=== {a.split} split, weights {a.weights} ===")
print(f"{'set':<6}{'class':<12}{'mAP@0.5':>10}{'mAP@.5:.95':>12}")
for tag, res in out.items():
    print(f"{tag:<6}{'ALL':<12}{res['mAP50']:>10.3f}{res['mAP50_95']:>12.3f}")
    for cls, r in res["per_class"].items():
        print(f"{'':<6}{cls:<12}{r['mAP50']:>10.3f}{r['mAP50_95']:>12.3f}")
path = os.path.join(run_dir, f"eval_{a.split}.json")
json.dump(out, open(path, "w"), indent=2)
print(f"\nsaved {path}")
