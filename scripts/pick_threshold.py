"""
Part 2 - choose the confidence threshold we would actually ship, for the
no_helmet class, and report its precision and recall.

Product rule (from the safety head: "don't miss people" comes first):
    pick the HIGHEST confidence threshold that still keeps no_helmet recall
    >= TARGET_RECALL on the construction-site validation images.
    Higher threshold = fewer false alarms, so among thresholds that meet the
    recall target we take the strictest one. Remaining false alarms are cut
    later by tracking + multi-frame voting (Part 5).
If no threshold reaches the target, we fall back to the threshold with the best
F2 score (F-beta with beta=2 counts recall twice as much as precision).

Usage (run from the repository root):
    # 1. choose on validation (site images only)
    python3 scripts/pick_threshold.py --weights runs/baseline_y11n_640/weights/best.pt
    # 2. confirm ONCE on test with the threshold chosen above (never tune on test)
    python3 scripts/pick_threshold.py --weights ... --split test --conf 0.30

How P and R are computed (this is the standard detection matching, done by hand
so every number can be explained):
  - run the model once at a very low confidence (0.01) to get every candidate box
  - per image, sort no_helmet predictions by confidence, highest first
  - each prediction claims the unmatched no_helmet ground-truth box it overlaps
    most, if IoU >= 0.5 -> true positive (TP); otherwise false positive (FP)
  - for any threshold t: keep predictions with conf >= t
        precision = TP / (TP + FP)      "of the alarms, how many were right"
        recall    = TP / #ground truth  "of the bare heads, how many we caught"
  - a bare head predicted as 'helmet' counts as missed (FN), which is the
    dangerous error for this product
"""
import argparse, csv, os
import numpy as np
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("HELMET_DATA", f"{ROOT}/data/shwd_clean")  # cleaned dataset from preprocess.py

NO_HELMET = 1
IOU_MATCH = 0.5
TARGET_RECALL = 0.90

ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True)
ap.add_argument("--split", default="valid", choices=["valid", "test"])
ap.add_argument("--conf", type=float, default=None, help="evaluate this fixed threshold instead of choosing one")
ap.add_argument("--target-recall", type=float, default=TARGET_RECALL)
ap.add_argument("--imgsz", type=int, default=640)
a = ap.parse_args()

images = [l.strip() for l in open(f"{DATA}/{a.split}_site.txt") if l.strip()]


def load_gt(img_path, W, H):
    """no_helmet ground-truth boxes of one image, in pixel corners (x1,y1,x2,y2)."""
    lp = os.path.splitext(img_path.replace("/images/", "/labels/"))[0] + ".txt"
    boxes = []
    for line in open(lp):
        c, x, y, w, h = map(float, line.split())
        if int(c) == NO_HELMET:
            boxes.append([(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H])
    return np.array(boxes).reshape(-1, 4)


def iou_one_to_many(b, G):
    """IoU of one box b against every row of G (same formula as preprocess.iou)."""
    iw = np.clip(np.minimum(b[2], G[:, 2]) - np.maximum(b[0], G[:, 0]), 0, None)
    ih = np.clip(np.minimum(b[3], G[:, 3]) - np.maximum(b[1], G[:, 1]), 0, None)
    inter = iw * ih
    area = lambda x: (x[..., 2] - x[..., 0]) * (x[..., 3] - x[..., 1])
    return inter / (area(b) + area(G) - inter + 1e-9)


# ---- 1. predict once at low confidence, match predictions to ground truth
model = YOLO(a.weights)
confs, is_tp, n_gt = [], [], 0
CHUNK = 16   # a list source is run as ONE batch by Ultralytics; 633 images at once = GPU out of memory


def predictions():
    for s in range(0, len(images), CHUNK):
        yield from model.predict(source=images[s:s + CHUNK], conf=0.01, iou=0.7,
                                 imgsz=a.imgsz, device=0, verbose=False)


for r in predictions():
    H, W = r.orig_shape
    G = load_gt(r.path, W, H)
    n_gt += len(G)
    keep = r.boxes.cls.cpu().numpy() == NO_HELMET
    P = r.boxes.xyxy.cpu().numpy()[keep]
    C = r.boxes.conf.cpu().numpy()[keep]
    taken = np.zeros(len(G), bool)
    for k in np.argsort(-C):                   # highest confidence first
        hit = False
        if len(G):
            ious = iou_one_to_many(P[k], G)
            ious[taken] = 0                    # each GT box can be matched once
            j = int(ious.argmax())
            if ious[j] >= IOU_MATCH:
                taken[j] = True
                hit = True
        confs.append(C[k])
        is_tp.append(hit)

confs, is_tp = np.array(confs), np.array(is_tp)
print(f"{len(images)} site images ({a.split}), {n_gt} no_helmet heads, {len(confs)} candidate predictions")


def pr_at(t):
    sel = confs >= t
    tp = int(is_tp[sel].sum())
    fp = int(sel.sum()) - tp
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / n_gt if n_gt else 0.0
    return p, r, tp, fp


# ---- 2a. fixed threshold (test-set confirmation)
if a.conf is not None:
    p, r, tp, fp = pr_at(a.conf)
    print(f"\nno_helmet @ conf {a.conf:.2f}: precision {p:.3f}  recall {r:.3f}  "
          f"(TP {tp}, FP {fp}, missed {n_gt - tp})")
    raise SystemExit

# ---- 2b. sweep thresholds and choose
rows = []
for t in np.round(np.arange(0.05, 0.96, 0.01), 2):
    p, r, tp, fp = pr_at(t)
    f2 = 5 * p * r / (4 * p + r) if (p + r) else 0.0
    rows.append((t, p, r, f2, tp, fp))

ok = [row for row in rows if row[2] >= a.target_recall]
if ok:
    chosen = max(ok, key=lambda row: row[0])            # strictest threshold meeting recall
    why = f"highest threshold with recall >= {a.target_recall}"
else:
    chosen = max(rows, key=lambda row: row[3])          # fallback: best F2
    why = f"no threshold reaches recall {a.target_recall}; best F2 instead"

print(f"\n{'conf':>6}{'precision':>11}{'recall':>9}{'F2':>7}{'TP':>7}{'FP':>7}")
for row in rows[::5] + ([chosen] if chosen not in rows[::5] else []):
    mark = "  <-- chosen" if row is chosen else ""
    print(f"{row[0]:>6.2f}{row[1]:>11.3f}{row[2]:>9.3f}{row[3]:>7.3f}{row[4]:>7}{row[5]:>7}{mark}")
print(f"\nCHOSEN conf = {chosen[0]:.2f} ({why}): no_helmet precision {chosen[1]:.3f}, recall {chosen[2]:.3f}")

# ---- 3. save the sweep and a precision/recall-vs-threshold plot
run_dir = os.path.dirname(os.path.dirname(os.path.abspath(a.weights)))
with open(os.path.join(run_dir, f"threshold_sweep_site_{a.split}.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["conf", "precision", "recall", "F2", "TP", "FP"])
    w.writerows(rows)
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    T = [r[0] for r in rows]
    plt.figure(figsize=(6, 4))
    plt.plot(T, [r[1] for r in rows], label="precision")
    plt.plot(T, [r[2] for r in rows], label="recall")
    plt.axhline(a.target_recall, ls=":", c="gray", label=f"recall target {a.target_recall}")
    plt.axvline(chosen[0], ls="--", c="k", label=f"chosen conf {chosen[0]:.2f}")
    plt.xlabel("confidence threshold"); plt.ylabel("no_helmet"); plt.ylim(0, 1.02)
    plt.title(f"no_helmet precision / recall vs threshold (site {a.split})")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(run_dir, f"threshold_sweep_site_{a.split}.png"), dpi=120)
except ImportError:
    pass
print(f"saved sweep CSV and plot in {run_dir}")
