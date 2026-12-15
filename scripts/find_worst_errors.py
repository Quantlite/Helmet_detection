"""
Part 3, step 1 - find the 30 worst errors on the validation set.

Usage (run from the repository root):
    python3 scripts/find_worst_errors.py --weights runs/baseline_y11n_640/weights/best.pt --conf 0.18

Which images: construction-site validation images (valid_site.txt). Classroom
images are not what the gate camera sees, and Part 2 showed site images are
where the model is weak.

What counts as an error (at the shipping threshold --conf, same matching as
pick_threshold.py, IoU >= 0.5):
  MISS        a true bare head with no no_helmet prediction on it
              -> the person walks in unnoticed (the dangerous error)
  FALSE ALARM a no_helmet prediction that matches no true bare head
              -> an alarm for nothing ("crying wolf")
Helmet heads the model misses are ignored: they never raise or block an alarm.

How "worst" is ranked (how far the model was from being right):
  miss:        severity = max(confidence it gave 'helmet' on that head,
                              1 - best no_helmet confidence it gave there)
               -> a head confidently called 'helmet', or never even
                  considered bare, ranks highest
  false alarm: severity = its confidence -> confident nonsense ranks highest
We keep the 15 worst of each, so both of the safety head's complaints
(missed people, crying wolf) are covered equally.

Outputs in runs/<run>/part3/:
  errors.csv            one row per error, with an empty 'type' column to fill in
  worst30_sheet.jpg     all 30 errors on one page, numbered
  errors/NN_*.jpg       each error as its own zoomed image (for the report)
"""
import argparse, csv, os
import numpy as np
import cv2
from PIL import Image, ImageDraw
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("HELMET_DATA", f"{ROOT}/data/shwd_clean")  # cleaned dataset from preprocess.py

HELMET, NO_HELMET = 0, 1
IOU_MATCH = 0.5

ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True)
ap.add_argument("--conf", type=float, default=0.18, help="shipping threshold from pick_threshold.py")
ap.add_argument("--split", default="valid", choices=["valid", "test"])
ap.add_argument("--n-miss", type=int, default=15)
ap.add_argument("--n-fa", type=int, default=15)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--out-name", default="part3", help="output folder inside the run; change it so an extra run does not overwrite part3/errors.csv")
a = ap.parse_args()

run_dir = os.path.dirname(os.path.dirname(os.path.abspath(a.weights)))
out_dir = os.path.join(run_dir, a.out_name)
os.makedirs(os.path.join(out_dir, "errors"), exist_ok=True)
images = [l.strip() for l in open(f"{DATA}/{a.split}_site.txt") if l.strip()]


# ------------------------------------------------------------------ helpers
def load_gt(img_path, W, H):
    """All ground-truth boxes of one image: rows of (class, x1, y1, x2, y2) in pixels."""
    lp = os.path.splitext(img_path.replace("/images/", "/labels/"))[0] + ".txt"
    rows = []
    for line in open(lp):
        c, x, y, w, h = map(float, line.split())
        rows.append([c, (x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H])
    return np.array(rows).reshape(-1, 5)


def ious(b, G):
    """IoU of box b against every row of G (empty G -> empty result)."""
    if len(G) == 0:
        return np.zeros(0)
    iw = np.clip(np.minimum(b[2], G[:, 2]) - np.maximum(b[0], G[:, 0]), 0, None)
    ih = np.clip(np.minimum(b[3], G[:, 3]) - np.maximum(b[1], G[:, 1]), 0, None)
    inter = iw * ih
    area = lambda x: (x[..., 2] - x[..., 0]) * (x[..., 3] - x[..., 1])
    return inter / (area(b) + area(G) - inter + 1e-9)


def best_conf_on(b, P, C, mask, min_iou=IOU_MATCH):
    """Highest confidence among predictions in `mask` that overlap box b with IoU >= min_iou."""
    sel = np.where(mask)[0]
    if len(sel) == 0:
        return 0.0
    v = ious(b, P[sel])
    ok = v >= min_iou
    return float(C[sel][ok].max()) if ok.any() else 0.0


def attributes(b, W, H, img_bgr):
    """Facts used as hints for the failure type."""
    x1, y1, x2, y2 = b
    size640 = np.sqrt((x2 - x1) * (y2 - y1)) * a.imgsz / max(W, H)   # head size the model saw
    at_border = x1 <= 2 or y1 <= 2 or x2 >= W - 2 or y2 >= H - 2
    crop = img_bgr[max(0, int(y1)):int(y2) + 1, max(0, int(x1)):int(x2) + 1]
    blur = float(cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()) if crop.size > 16 else 0.0
    return size640, at_border, blur


def hint(kind, detail, size640, at_border, blur, n_heads):
    h = []
    if size640 < 16:
        h.append("tiny head")
    elif size640 < 32:
        h.append("small head")
    if at_border:
        h.append("cut off at image edge")
    if blur < 30:
        h.append("blurry / low detail")
    if n_heads >= 10:
        h.append("crowd")
    if "called helmet" in detail:
        h.append("bare head called helmet")
    if detail == "on a helmet head":
        h.append("helmet called bare")
    if detail == "no labelled head here":
        h.append("background or missing label")
    return "; ".join(h)


# ------------------------------------------------------------------ 1. predict + find errors
model = YOLO(a.weights)
CHUNK = 16
store = {}            # path -> (P, C, K) predictions, used again for drawing
errors = []
totals = {"miss": {}, "false_alarm": {}}

for s in range(0, len(images), CHUNK):
    for r in model.predict(source=images[s:s + CHUNK], conf=0.01, iou=0.7,
                           imgsz=a.imgsz, device=0, verbose=False):
        H, W = r.orig_shape
        G = load_gt(r.path, W, H)
        P = r.boxes.xyxy.cpu().numpy()
        C = r.boxes.conf.cpu().numpy()
        K = r.boxes.cls.cpu().numpy().astype(int)
        store[r.path] = (P, C, K)
        g_nh, g_h = G[G[:, 0] == NO_HELMET, 1:], G[G[:, 0] == HELMET, 1:]
        live = C >= a.conf

        # match no_helmet predictions to bare heads, highest confidence first
        taken = np.zeros(len(g_nh), bool)
        fa_idx = []
        for k in sorted(np.where(live & (K == NO_HELMET))[0], key=lambda k: -C[k]):
            v = ious(P[k], g_nh)
            if len(v):
                v[taken] = 0
                j = int(v.argmax())
                if v[j] >= IOU_MATCH:
                    taken[j] = True
                    continue
            fa_idx.append(k)

        img_id = os.path.basename(r.path).split("_jpg")[0]
        # misses
        for j in np.where(~taken)[0]:
            b = g_nh[j]
            helmet_c = best_conf_on(b, P, C, live & (K == HELMET))
            near_c = best_conf_on(b, P, C, K == NO_HELMET)        # any confidence, even below threshold
            if helmet_c > 0:
                detail = f"called helmet ({helmet_c:.2f})"
            else:
                detail = "not detected" + (f" (best no_helmet {near_c:.2f}, below threshold)" if near_c > 0 else "")
            sev = max(helmet_c, 1 - near_c)
            cat = "called helmet" if helmet_c > 0 else "not detected"
            totals["miss"][cat] = totals["miss"].get(cat, 0) + 1
            errors.append(dict(kind="miss", path=r.path, id=img_id, box=b, conf=helmet_c or near_c,
                               detail=detail, sev=sev, n_heads=len(G)))
        # false alarms
        for k in fa_idx:
            b = P[k]
            if (ious(b, g_h) >= IOU_MATCH).any():
                detail = "on a helmet head"
            elif (ious(b, g_nh) >= 0.1).any():
                detail = "loose or duplicate box on a bare head"
            elif (ious(b, g_h) >= 0.1).any():
                detail = "partly on a helmet head"
            else:
                detail = "no labelled head here"
            totals["false_alarm"][detail] = totals["false_alarm"].get(detail, 0) + 1
            errors.append(dict(kind="false_alarm", path=r.path, id=img_id, box=b, conf=float(C[k]),
                               detail=detail, sev=float(C[k]), n_heads=len(G)))

n_miss = sum(totals["miss"].values())
n_fa = sum(totals["false_alarm"].values())
print(f"\nAll errors at conf {a.conf} on {len(images)} site {a.split} images:")
print(f"  misses: {n_miss}  {totals['miss']}")
print(f"  false alarms: {n_fa}  {totals['false_alarm']}")

# ------------------------------------------------------------------ 2. pick the worst 30
worst = (sorted([e for e in errors if e["kind"] == "miss"], key=lambda e: -e["sev"])[:a.n_miss] +
         sorted([e for e in errors if e["kind"] == "false_alarm"], key=lambda e: -e["sev"])[:a.n_fa])

# ------------------------------------------------------------------ 3. draw + save
TILE = 400
legend = "GT: green=helmet red=no_helmet | pred>=conf: cyan=helmet magenta=no_helmet | yellow=the error"


def tile_for(e, rank):
    img = Image.open(e["path"]).convert("RGB")
    W, H = img.size
    lw = max(2, int(max(W, H) / 400))
    d = ImageDraw.Draw(img)
    for c, *b in load_gt(e["path"], W, H):
        d.rectangle(b, outline=(0, 200, 0) if c == HELMET else (230, 0, 0), width=lw)
    P, C, K = store[e["path"]]
    for b, c, k in zip(P, C, K):
        if c >= a.conf:
            d.rectangle(b.tolist(), outline=(0, 220, 220) if k == HELMET else (230, 0, 230), width=max(1, lw // 2))
    x1, y1, x2, y2 = e["box"]
    d.rectangle([x1 - lw, y1 - lw, x2 + lw, y2 + lw], outline=(255, 230, 0), width=lw)
    side = max(3 * max(x2 - x1, y2 - y1), 96)                       # zoom with context around the error
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    crop = img.crop((max(0, cx - side / 2), max(0, cy - side / 2), min(W, cx + side / 2), min(H, cy + side / 2)))
    crop.thumbnail((TILE, TILE)) if max(crop.size) > TILE else None
    if max(crop.size) < TILE:
        s = TILE / max(crop.size)
        crop = crop.resize((int(crop.width * s), int(crop.height * s)), Image.NEAREST)
    t = Image.new("RGB", (TILE, TILE + 40), (30, 30, 30))
    t.paste(crop, ((TILE - crop.width) // 2, 40 + (TILE - crop.height) // 2))
    d = ImageDraw.Draw(t)
    label = "MISS" if e["kind"] == "miss" else "FALSE ALARM"
    d.text((6, 4), f"#{rank} {label}: {e['detail']}"[:62], fill=(255, 255, 0))
    d.text((6, 22), f"{e['id']} | head {e['size640']:.0f}px @640 | conf {e['conf']:.2f}", fill=(220, 220, 220))
    return t


rows = []
tiles = []
for rank, e in enumerate(worst, 1):
    img_bgr = cv2.imread(e["path"])
    H, W = img_bgr.shape[:2]
    e["size640"], e["at_border"], e["blur"] = attributes(e["box"], W, H, img_bgr)
    t = tile_for(e, rank)
    t.save(os.path.join(out_dir, "errors", f"{rank:02d}_{e['kind']}_{e['id']}.jpg"))
    tiles.append(t)
    rows.append([rank, e["kind"], e["id"], os.path.basename(e["path"]),
                 *[round(float(v), 1) for v in e["box"]], round(e["size640"], 1), round(e["conf"], 3),
                 e["detail"], e["n_heads"], e["at_border"], round(e["blur"], 1),
                 hint(e["kind"], e["detail"], e["size640"], e["at_border"], e["blur"], e["n_heads"]), ""])

with open(os.path.join(out_dir, "errors.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["rank", "kind", "image_id", "file", "x1", "y1", "x2", "y2", "head_px_at_640", "conf",
                "detail", "heads_in_image", "at_border", "blur_var", "auto_hint", "type"])
    w.writerows(rows)

cols = 5
sheet = Image.new("RGB", (cols * TILE, 30 + ((len(tiles) + cols - 1) // cols) * (TILE + 40)), (15, 15, 15))
ImageDraw.Draw(sheet).text((8, 8), legend, fill=(255, 255, 255))
for i, t in enumerate(tiles):
    sheet.paste(t, ((i % cols) * TILE, 30 + (i // cols) * (TILE + 40)))
sheet.save(os.path.join(out_dir, "worst30_sheet.jpg"), quality=90)

print(f"\nSaved {len(worst)} worst errors to {out_dir}/")
print("  errors.csv, worst30_sheet.jpg, errors/NN_*.jpg")
