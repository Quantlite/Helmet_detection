"""
Part 4, step 2 - export one trained model into several deployable variants.

Variants
  onnx_fp32  ONNX file, 32-bit floats. Runs anywhere ONNX Runtime runs (CPU here).
  onnx_int8  ONNX file, static post-training INT8 quantization with the
             calibration images from make_calib_set.py. Ultralytics quantizes
             only Conv/MatMul layers; the detection head's box decoding stays
             in float, because box coordinates (0-960 px) and class scores (0-1)
             cannot share one 8-bit scale.
  trt_fp32   TensorRT engine, 32-bit floats (NVIDIA GPU only).
  trt_fp16   TensorRT engine, 16-bit floats.
  trt_int8   TensorRT engine, 8-bit integers, same calibration images.

Notes
  - Every variant is exported at a fixed size (--imgsz) and batch 1: the gate
    camera sends one frame at a time.
  - A TensorRT engine is built for the exact GPU and TensorRT version it is
    built on. On a Jetson you would copy the ONNX file and build the engine
    there; the engines made here only run on this laptop's RTX 4050.
  - Ultralytics writes every export next to the weights with the same name
    (best.onnx, best.engine), so each result is moved straight away to
    part4/models/<name>_<variant>.<ext>.

Usage (run from the repository root):
    python3 scripts/part4/export_variants.py --weights runs/fix_960/weights/best.pt --imgsz 960 --name fix960
    python3 scripts/part4/export_variants.py --weights runs/baseline_y11n_640/weights/best.pt --imgsz 640 --name base640
    add  --only onnx_fp32,onnx_int8  to export just some variants (e.g. if TensorRT is not installed)
"""
import argparse, os, shutil, time
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CALIB = f"{ROOT}/part4/calib/calib.yaml"
OUT = f"{ROOT}/part4/models"
VARIANTS = {
    "onnx_fp32": dict(format="onnx", device="cpu"),
    "onnx_int8": dict(format="onnx", device="cpu", quantize=8, data=CALIB),
    "trt_fp32": dict(format="engine", device=0),
    "trt_fp16": dict(format="engine", device=0, quantize=16),
    "trt_int8": dict(format="engine", device=0, quantize=8, data=CALIB),
}

ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True)
ap.add_argument("--imgsz", type=int, required=True)
ap.add_argument("--name", required=True, help="short model name used in file names, e.g. fix960")
ap.add_argument("--only", default=",".join(VARIANTS), help="comma-separated subset of: " + ", ".join(VARIANTS))
a = ap.parse_args()

os.makedirs(OUT, exist_ok=True)
wanted = [v.strip() for v in a.only.split(",") if v.strip()]
if any("int8" in v for v in wanted) and not os.path.exists(CALIB):
    raise SystemExit("run scripts/part4/make_calib_set.py first (INT8 needs calibration images)")

try:
    import tensorrt  # noqa: F401
    have_trt = True
except ImportError:
    have_trt = False

done = []
for v in wanted:
    if v.startswith("trt") and not have_trt:
        print(f"[skip] {v}: TensorRT is not installed (see requirements.txt)")
        continue
    t0 = time.time()
    model = YOLO(a.weights)  # fresh copy each time: export changes the model in place (fusing, half precision)
    out = model.export(imgsz=a.imgsz, batch=1, simplify=True, **VARIANTS[v])
    dst = os.path.join(OUT, f"{a.name}_{v}{os.path.splitext(str(out))[1]}")
    shutil.move(str(out), dst)
    mb = os.path.getsize(dst) / 1e6
    done.append((v, dst, mb, time.time() - t0))
    print(f"[done] {v}: {dst}  {mb:.1f} MB  ({time.time() - t0:.0f} s)")

print("\nExported:")
for v, dst, mb, s in done:
    print(f"  {v:<10} {mb:6.1f} MB  {s:5.0f} s  {dst}")
