"""
Part 4, step 4 - put every measured variant into one table.

Reads part4/results/*.json (from benchmark.py) and writes
    part4/results/speed_table.md    the table for the report
    part4/results/speed_table.csv   the same numbers for a spreadsheet

Extra columns it computes
    speed-up       latency of the FP32 PyTorch model on the same device / this latency
    dAP vs FP32    no_helmet AP50 of this variant minus the PyTorch FP32 model's
                   (the accuracy cost of exporting and quantizing)
    >= 10 FPS      whether the whole pipeline keeps up with the 10 FPS the gate
                   needs (a person is in view for about 2-3 s; tracking wants
                   20+ frames per person)

Usage (run from the repository root):
    python3 scripts/part4/speed_table.py
"""
import csv, glob, json, os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

OUT = f"{ROOT}/part4/results"
ORDER = ["pt_gpu", "pt_gpu_fp16", "trt_fp32", "trt_fp16", "trt_int8", "pt_cpu", "onnx_fp32", "onnx_int8", "onnx_int8_tuned"]
TARGET_FPS = 10

rows = [json.load(open(f)) for f in glob.glob(f"{OUT}/*.json")]
if not rows:
    raise SystemExit("no results yet - run scripts/part4/benchmark.py first")
rows.sort(key=lambda r: (r["model"], ORDER.index(r["variant"]) if r["variant"] in ORDER else 99))
ref = {(r["model"], r["runs_on"]): r for r in rows if r["variant"] in ("pt_gpu", "pt_cpu")}
ref_acc = {r["model"]: r for r in rows if r["variant"] == "pt_gpu"}

head = ["Model", "Variant", "Runs on", "Size (MB)", "Latency p50 (ms)", "Latency p90 (ms)", "Speed-up",
        "End-to-end (ms)", "Throughput (FPS)", f">= {TARGET_FPS} FPS", "Site mAP50", "Site mAP50-95",
        "no_helmet AP50", "dAP vs FP32", "no_helmet P / R @ thr"]
table = []
for r in rows:
    base = ref.get((r["model"], r["runs_on"]))
    acc = ref_acc.get(r["model"])
    table.append([
        r["model"], r["variant"], r["runs_on"], f"{r['size_mb']:.1f}",
        f"{r['lat_p50_ms']:.1f}", f"{r['lat_p90_ms']:.1f}",
        f"{base['lat_p50_ms'] / r['lat_p50_ms']:.2f}x" if base else "",
        f"{r['e2e_p50_ms']:.1f}", f"{r['fps']:.1f}", "yes" if r["fps"] >= TARGET_FPS else "no",
        f"{r['map50']:.3f}", f"{r['map50_95']:.3f}", f"{r['nh_ap50']:.3f}",
        f"{r['nh_ap50'] - acc['nh_ap50']:+.3f}" if acc else "",
        f"{r['nh_precision']:.3f} / {r['nh_recall']:.3f} @ {r['conf']}",
    ])

md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(t) + " |" for t in table]
hw = sorted({f"{r['runs_on']}: {r['hardware']}" for r in rows})
md += ["", "Hardware: " + "; ".join(hw), "Latency = model only, batch 1, after 20 warm-up runs, 200 timed runs. "
       "Throughput = read + resize + model + NMS over 633 site validation images, batch 1."]
open(f"{OUT}/speed_table.md", "w").write("\n".join(md) + "\n")
with open(f"{OUT}/speed_table.csv", "w", newline="") as f:
    csv.writer(f).writerows([head] + table)
print("\n".join(md))
print(f"\nsaved {OUT}/speed_table.md and speed_table.csv")
