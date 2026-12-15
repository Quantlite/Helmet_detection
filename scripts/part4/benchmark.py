"""
Part 4, step 3 - measure every variant of one model in exactly the same way.

What is measured, per variant
  size_mb     file size on disk
  latency     model only, batch 1, after warm-up: 20 untimed runs, then 200
              timed runs on the same image. Median (p50) and 90th percentile
              (p90) in ms. Read from Ultralytics' own timer
              (results.speed['inference']), which is the same code for every
              backend and waits for the GPU to finish.
  e2e         pre-processing + model + NMS for one image (median ms)
  fps         throughput of the whole pipeline: read the JPEG, resize, model,
              NMS, over all 633 site validation images one at a time (batch 1),
              like a single camera stream. fps = images / wall-clock seconds.
  accuracy    site mAP50, mAP50-95 and no_helmet AP50 (conf 0.001, as in
              Part 2), and no_helmet precision / recall at the model's
              shipping threshold (--conf), with the same IoU >= 0.5 greedy
              matching as pick_threshold.py.

Fairness rules
  - rect=False everywhere: every variant gets the same square input
    (imgsz x imgsz). PyTorch would otherwise pad less and look faster.
  - CPU variants are capped at --threads (default 4) to imitate a small
    edge box instead of this 12-core laptop. Applies to ONNX Runtime,
    PyTorch and OpenCV.
  - Median and p90, not the mean, so one hiccup does not move the result.
  - Run with the laptop plugged in and nothing else heavy running.

Variants measured
  pt_gpu, pt_cpu      the trained .pt file (reference rows, FP32)
  pt_gpu_fp16         the same .pt file run in 16-bit floats on the GPU
  every file part4/models/<name>_*.onnx|.engine from export_variants.py
  (.onnx runs on CPU with ONNX Runtime, .engine on the GPU with TensorRT)

Usage (run from the repository root):
    python3 scripts/part4/benchmark.py --name fix960  --pt runs/fix_960/weights/best.pt          --imgsz 960 --conf 0.10
    python3 scripts/part4/benchmark.py --name base640 --pt runs/baseline_y11n_640/weights/best.pt --imgsz 640 --conf 0.18
    add  --only pt_cpu,onnx_int8  to measure just some variants

Writes part4/results/<name>_<variant>.json (one per variant).
"""
import argparse, glob, json, os, platform, time
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True, help="model name used by export_variants.py, e.g. fix960")
ap.add_argument("--pt", required=True, help="the trained .pt weights (reference rows)")
ap.add_argument("--imgsz", type=int, required=True)
ap.add_argument("--conf", type=float, required=True, help="this model's shipping threshold (Part 3: 0.10 fix960, 0.18 base640)")
ap.add_argument("--threads", type=int, default=4, help="CPU threads, to imitate a small edge box")
ap.add_argument("--warmup", type=int, default=20)
ap.add_argument("--runs", type=int, default=200)
ap.add_argument("--only", default="", help="comma-separated variant names to measure (default: all)")
a = ap.parse_args()

# ---------------------------------------------------------------- cap CPU threads (before any model is loaded)
import cv2
import torch
import onnxruntime as ort

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.environ.get("HELMET_DATA", f"{ROOT}/data/shwd_clean")  # cleaned dataset from preprocess.py

torch.set_num_threads(a.threads)
cv2.setNumThreads(a.threads)
_Session = ort.InferenceSession


class CappedSession(_Session):
    """ONNX Runtime session limited to --threads. Ultralytics creates sessions
    without options, so we swap in this class before it loads any .onnx file."""

    def __init__(self, path, sess_options=None, *args, **kw):
        so = sess_options or ort.SessionOptions()
        so.intra_op_num_threads = a.threads   # threads inside one layer (the big one)
        so.inter_op_num_threads = 1           # layers run one after another
        super().__init__(path, so, *args, **kw)


ort.InferenceSession = CappedSession
from ultralytics import YOLO  # noqa: E402  (import after the patch)

SITE_YAML = f"{DATA}/data_site.yaml"
IMAGES = [l.strip() for l in open(f"{DATA}/valid_site.txt") if l.strip()]
OUT = f"{ROOT}/part4/results"
os.makedirs(OUT, exist_ok=True)
NO_HELMET = 1


# ---------------------------------------------------------------- helpers (same rules as pick_threshold.py)
def load_bare_heads(img_path, W, H):
    lp = os.path.splitext(img_path.replace("/images/", "/labels/"))[0] + ".txt"
    rows = [list(map(float, l.split())) for l in open(lp) if l.strip()]
    g = [[(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H] for c, x, y, w, h in rows if int(c) == NO_HELMET]
    return np.array(g).reshape(-1, 4)


def ious(b, G):
    if len(G) == 0:
        return np.zeros(0)
    iw = np.clip(np.minimum(b[2], G[:, 2]) - np.maximum(b[0], G[:, 0]), 0, None)
    ih = np.clip(np.minimum(b[3], G[:, 3]) - np.maximum(b[1], G[:, 1]), 0, None)
    inter = iw * ih
    area = lambda x: (x[..., 2] - x[..., 0]) * (x[..., 3] - x[..., 1])
    return inter / (area(b) + area(G) - inter + 1e-9)


def match(P, C, G):
    """Greedy, highest confidence first, IoU >= 0.5, each label once. Returns tp, fp, fn."""
    taken = np.zeros(len(G), bool)
    tp = fp = 0
    for k in np.argsort(-C):
        v = ious(P[k], G)
        if len(v):
            v[taken] = 0
            j = int(v.argmax())
            if v[j] >= 0.5:
                taken[j] = True
                tp += 1
                continue
        fp += 1
    return tp, fp, int((~taken).sum())


def cpu_name():
    for line in open("/proc/cpuinfo"):
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor()


# ---------------------------------------------------------------- which variants
variants = [("pt_gpu", a.pt, 0), ("pt_gpu_fp16", a.pt, 0), ("pt_cpu", a.pt, "cpu")]
for f in sorted(glob.glob(f"{ROOT}/part4/models/{a.name}_*")):
    v = os.path.splitext(os.path.basename(f))[0][len(a.name) + 1:]
    variants.append((v, f, "cpu" if f.endswith(".onnx") else 0))
if a.only:
    keep = {v.strip() for v in a.only.split(",")}
    variants = [x for x in variants if x[0] in keep]
print(f"measuring {len(variants)} variants of {a.name}: {[v for v, _, _ in variants]}")
print(f"CPU: {cpu_name()} capped at {a.threads} threads | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}\n")

# ---------------------------------------------------------------- measure
for v, path, device in variants:
    print(f"=== {a.name} / {v}  ({'CPU' if device == 'cpu' else 'GPU'}) ===")
    model = YOLO(path, task="detect")
    kw = dict(imgsz=a.imgsz, conf=a.conf, iou=0.7, device=device, rect=False, verbose=False)
    if v == "pt_gpu_fp16":
        kw["quantize"] = 16   # run the same weights in 16-bit floats

    # 1. latency on one fixed image, already in memory
    img = cv2.imread(IMAGES[0])
    for _ in range(a.warmup):
        model.predict(img, **kw)
    inf, e2e = [], []
    for _ in range(a.runs):
        s = model.predict(img, **kw)[0].speed
        inf.append(s["inference"])
        e2e.append(s["preprocess"] + s["inference"] + s["postprocess"])

    # 2. throughput over all site images, plus the boxes for precision / recall
    preds = []
    t0 = time.perf_counter()
    for p in IMAGES:
        r = model.predict(cv2.imread(p), **kw)[0]
        keep = r.boxes.cls.cpu().numpy() == NO_HELMET
        preds.append((p, r.orig_shape, r.boxes.xyxy.cpu().numpy()[keep], r.boxes.conf.cpu().numpy()[keep]))
    wall = time.perf_counter() - t0
    tp = fp = fn = 0
    for p, (H, W), P, C in preds:
        t, f_, n = match(P, C, load_bare_heads(p, W, H))
        tp, fp, fn = tp + t, fp + f_, fn + n

    # 3. mAP on the site validation set, same settings as Part 2 (conf 0.001)
    m = model.val(data=SITE_YAML, imgsz=a.imgsz, batch=1, conf=0.001, iou=0.7, device=device, rect=False,
                  quantize=kw.get("quantize"),
                  plots=False, verbose=False, project=f"{ROOT}/part4/val", name=f"{a.name}_{v}", exist_ok=True)
    i = list(m.box.ap_class_index).index(NO_HELMET)

    res = dict(
        model=a.name, variant=v, file=os.path.relpath(path, ROOT), runs_on="CPU" if device == "cpu" else "GPU",
        hardware=f"{cpu_name()}, {a.threads} threads" if device == "cpu" else torch.cuda.get_device_name(0),
        imgsz=a.imgsz, conf=a.conf, size_mb=os.path.getsize(path) / 1e6,
        lat_p50_ms=float(np.median(inf)), lat_p90_ms=float(np.percentile(inf, 90)),
        e2e_p50_ms=float(np.median(e2e)), fps=len(IMAGES) / wall,
        map50=float(m.box.map50), map50_95=float(m.box.map),
        nh_ap50=float(m.box.ap50[i]), nh_ap50_95=float(m.box.ap[i]),
        nh_precision=tp / max(tp + fp, 1), nh_recall=tp / max(tp + fn, 1), tp=tp, fp=fp, fn=fn,
    )
    json.dump(res, open(f"{OUT}/{a.name}_{v}.json", "w"), indent=2)
    print(f"  size {res['size_mb']:.1f} MB | latency p50 {res['lat_p50_ms']:.1f} ms (p90 {res['lat_p90_ms']:.1f}) | "
          f"end-to-end {res['e2e_p50_ms']:.1f} ms | {res['fps']:.1f} FPS")
    print(f"  site mAP50 {res['map50']:.3f} | no_helmet AP50 {res['nh_ap50']:.3f} | "
          f"no_helmet P {res['nh_precision']:.3f} R {res['nh_recall']:.3f} @ conf {a.conf} (TP {tp} FP {fp} FN {fn})\n")
    del model
    torch.cuda.empty_cache()

print(f"saved results in {OUT}/  -> next: python3 scripts/part4/speed_table.py")
