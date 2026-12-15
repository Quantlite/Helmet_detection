"""
Part 4, step 2b - a second INT8 recipe, made after the default one turned out SLOWER than FP32 on the CPU.

What was wrong with the default export (onnx_int8)
    Only the Conv layers are quantized. YOLO11n has an activation (SiLU =
    Sigmoid + Mul) after nearly every Conv, and those stay in float. So the
    data goes float -> INT8 -> float around every single Conv: 523 conversion
    nodes in the graph. They cost more than the integer maths saves. It also
    uses one scale per layer (less accurate) and signed activations (slower
    on x86 CPUs).

What this recipe changes
    1. The whole backbone and neck run in INT8, activations included, so data
       stays INT8 from layer to layer.
    2. The detection head (/model.23) stays in float: box coordinates and
       class scores have very different ranges and lose most from rounding.
    3. Unsigned 8-bit activations, signed 8-bit weights: the pair x86 CPUs
       have fast instructions for (VNNI).
    4. One scale per convolution channel instead of one per layer.

Same 400 calibration images as every other INT8 variant (make_calib_set.py).

Usage (from the repository root):
    python3 scripts/part4/quantize_tuned.py --name fix960 --imgsz 960
Reads part4/models/<name>_onnx_fp32.onnx, writes part4/models/<name>_onnx_int8_tuned.onnx
"""
import argparse, os, tempfile
import cv2
import numpy as np
import onnx
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process
from ultralytics.data.augment import LetterBox

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--imgsz", type=int, required=True)
ap.add_argument("--root", default=f"{ROOT}/part4")
ap.add_argument("--head", default="/model.23/", help="layers under this name stay in float")
a = ap.parse_args()


class Images(CalibrationDataReader):
    """Feeds calibration images, prepared exactly like at inference: letterbox, RGB, 0-1, NCHW."""

    def __init__(self):
        self.paths = iter([l.strip() for l in open(f"{a.root}/calib/calib.txt") if l.strip()])
        self.box = LetterBox((a.imgsz, a.imgsz), auto=False)

    def get_next(self):
        p = next(self.paths, None)
        if p is None:
            return None
        x = self.box(image=cv2.imread(p))[..., ::-1].transpose(2, 0, 1)[None]
        return {"images": np.ascontiguousarray(x, dtype=np.float32) / 255.0}


src = f"{a.root}/models/{a.name}_onnx_fp32.onnx"
dst = f"{a.root}/models/{a.name}_onnx_int8_tuned.onnx"
with tempfile.TemporaryDirectory(dir=a.root) as tmp:
    prep = os.path.join(tmp, "prep.onnx")
    quant_pre_process(src, prep, skip_symbolic_shape=True)
    head = [n.name for n in onnx.load(prep).graph.node if n.name.startswith(a.head)]
    print(f"{len(head)} head nodes stay in float; calibrating...")
    quantize_static(prep, dst, Images(), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.MinMax, nodes_to_exclude=head)
# copy the model information (class names, stride, image size) that Ultralytics reads
m, ref = onnx.load(dst), onnx.load(src)
del m.metadata_props[:]
m.metadata_props.extend(ref.metadata_props)
onnx.save(m, dst)
print(f"wrote {dst}  {os.path.getsize(dst) / 1e6:.1f} MB")
