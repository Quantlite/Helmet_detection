"""
Part 3, step 2 - after the 'type' column of errors.csv is filled in, build the
failure-type table: count, two example images, and a picture of those examples.

Usage (run from the repository root):
    python3 scripts/summarise_errors.py --errors runs/baseline_y11n_640/part3/errors.csv

Outputs in the same part3/ folder:
    failure_types.md        markdown table (count, examples) to paste into the report
    types/<type>.jpg        the two example tiles of each type side by side
"""
import argparse, collections, csv, os, re
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--errors", required=True)
a = ap.parse_args()

part3 = os.path.dirname(os.path.abspath(a.errors))
rows = list(csv.DictReader(open(a.errors)))
missing = [r["rank"] for r in rows if not r["type"].strip()]
if missing:
    raise SystemExit(f"fill in the 'type' column first; empty for ranks {missing}")

by_type = collections.OrderedDict()
for r in sorted(rows, key=lambda r: int(r["rank"])):
    by_type.setdefault(r["type"].strip(), []).append(r)
by_type = collections.OrderedDict(sorted(by_type.items(), key=lambda kv: -len(kv[1])))

os.makedirs(os.path.join(part3, "types"), exist_ok=True)
lines = ["| Failure type | Count | Misses | False alarms | Example 1 | Example 2 |",
         "|---|---|---|---|---|---|"]
for t, rs in by_type.items():
    slug = re.sub(r"[^a-z0-9]+", "_", t.lower()).strip("_")
    ex = rs[:2]
    tiles = []
    for r in ex:
        f = os.path.join(part3, "errors", f"{int(r['rank']):02d}_{r['kind']}_{r['image_id']}.jpg")
        tiles.append(Image.open(f))
    pic = Image.new("RGB", (sum(t_.width for t_ in tiles), max(t_.height for t_ in tiles)), (15, 15, 15))
    x = 0
    for t_ in tiles:
        pic.paste(t_, (x, 0))
        x += t_.width
    pic.save(os.path.join(part3, "types", f"{slug}.jpg"))
    n_miss = sum(r["kind"] == "miss" for r in rs)
    e = [f"#{r['rank']} `{r['image_id']}`" for r in ex] + ["", ""]
    lines.append(f"| {t} | {len(rs)} | {n_miss} | {len(rs) - n_miss} | {e[0]} | {e[1]} |")

table = "\n".join(lines)
open(os.path.join(part3, "failure_types.md"), "w").write(table + "\n")
print(table)
print(f"\nsaved {part3}/failure_types.md and {part3}/types/*.jpg")
