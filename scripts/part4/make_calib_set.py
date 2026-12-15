"""
Part 4, step 1 - choose the INT8 calibration images.

Why calibration is needed
    INT8 stores each number as one of 256 levels: int = round(x / scale).
    To choose `scale` for every layer, the quantizer runs the FP32 model on
    sample images and records the range of values each layer produces.
    Those sample images are the "calibration set". If they do not look like
    what the camera will see, the ranges are wrong and accuracy drops.

How we choose them
    1. From TRAIN only. Validation and test are where we measure accuracy;
       calibrating on them would tune the quantizer to the exam.
    2. Mostly like the deployment: 70% construction-site images, because the
       gate camera sees workers. The other 30% are classroom (PartA) and
       web/crowd (PartB) images, so dark rooms and crowds still set the
       ranges (a range that is too narrow clips values; clipping is worse
       than a little lost precision).
    3. Enough of them: Ultralytics recommends at least 300; we use 400.
    4. Random with a fixed seed, so anyone gets the same 400 images.

Usage (run from the repository root):
    python3 scripts/part4/make_calib_set.py

Outputs in part4/calib/:
    calib.txt    the 400 image paths
    calib.yaml   dataset file that points Ultralytics' INT8 export at calib.txt
"""
import argparse, os, random

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.environ.get("HELMET_DATA", f"{ROOT}/data/shwd_clean")  # cleaned dataset from preprocess.py

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=400, help="number of calibration images")
ap.add_argument("--site-frac", type=float, default=0.7, help="share of construction-site images")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

src = f"{DATA}/train/images"
files = sorted(os.listdir(src))
site = [f for f in files if not f.startswith(("PartA_", "PartB_"))]
part_a = [f for f in files if f.startswith("PartA_")]
part_b = [f for f in files if f.startswith("PartB_")]

n_site = round(a.n * a.site_frac)
n_a = (a.n - n_site) // 2
n_b = a.n - n_site - n_a
rng = random.Random(a.seed)
picked = rng.sample(site, n_site) + rng.sample(part_a, n_a) + rng.sample(part_b, n_b)

out = f"{ROOT}/part4/calib"
os.makedirs(out, exist_ok=True)
with open(f"{out}/calib.txt", "w") as f:
    f.write("\n".join(f"{src}/{x}" for x in sorted(picked)) + "\n")
# Ultralytics reads calibration images from the 'val' entry of the data file.
# Here 'val' means "calibration", NOT our validation set.
with open(f"{out}/calib.yaml", "w") as f:
    f.write(f"path: {DATA}\ntrain: {out}/calib.txt\nval: {out}/calib.txt\n"
            "names:\n  0: helmet\n  1: no_helmet\n")

print(f"calibration images: {len(picked)}  (site {n_site}, classroom PartA {n_a}, web/crowd PartB {n_b}), all from train")
print(f"wrote {out}/calib.txt and calib.yaml")
