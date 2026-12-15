"""
Clean and re-split the SHWD (Roboflow v2, YOLOv8 format) helmet dataset.

Usage:
    python scripts/preprocess.py --src data/raw \
                                 --dst data/shwd_clean --overwrite

What it does (each step is a function below, run in this order):
  1. load_all()        read every image header + label file from train/valid/test (pooled)
  2. clean_boxes()     fix/remove bad boxes (clip, tiny, duplicates, manual fixes)
  3. dedupe_images()   remove exact visual duplicates (same dHash), keep one per group
  4. group_similar()   group near-duplicates (dHash Hamming <= T) so they share a split
  5. make_splits()     new 70/20/10 split by group, stratified by image source
  6. write_dataset()   hard-link images, write cleaned labels, data.yaml, reports

The original dataset folder is never modified.
"""
import argparse, collections, csv, json, os, random, shutil
import numpy as np
from PIL import Image

# ------------------------------------------------------------------ settings
CLASS_NAMES = ["helmet", "no_helmet"]   # original names were ['hat', 'person']
MIN_SIDE_PX = 3          # boxes thinner than this (in original pixels) are junk
DUP_IOU = 0.7            # same-class boxes overlapping more than this = duplicate label
NEAR_DUP_HAMMING = 4     # dHash bits that may differ and still count as "same scene"
                         # (checked by eye: <=4 catches crops/re-encodes; 5-10 starts
                         #  matching unrelated white-background stock photos)
BIG_GROUP_FRAC = 0.10    # a group bigger than this share of its source always goes to train
SPLIT_FRACS = (0.70, 0.20, 0.10)   # train / valid / test
SEED = 0

# Fixes decided by looking at the images (see audit). Keys are the original
# image id = filename before "_jpg.rf.<hash>.jpg".
MANUAL_DROP_IMAGES = {
    "000580": "duplicate of 000741; no-helmet woman wrongly labelled 'hat' here",
}
MANUAL_DROP_BOXES = {
    # line index in the original label file -> reason
    "000965": {6: "helmet lying on a table, nobody is wearing it"},
}


# ------------------------------------------------------------------ helpers
def original_id(fn):
    """'000965_jpg.rf.ce75....jpg' -> '000965'"""
    return fn.split("_jpg")[0]


def source_of(fn):
    """Which original collection the image came from (from the filename prefix)."""
    if fn.startswith("PartA_"):
        return "scut_classroom_A"   # SCUT-HEAD part A: classroom CCTV
    if fn.startswith("PartB_"):
        return "scut_web_B"         # SCUT-HEAD part B: web photos, no helmets
    return "site"                   # numeric ids and part2_: construction-site photos


def dhash_bits(img):
    """Difference hash: 9x8 grayscale, compare each pixel with its right
    neighbour -> 64 booleans. Survives re-encoding/resizing, unlike MD5."""
    g = np.asarray(img.convert("L").resize((9, 8)), dtype=np.int16)
    return (g[:, 1:] > g[:, :-1]).flatten()


def to_xyxy(b):
    _, x, y, w, h = b
    return x - w / 2, y - h / 2, x + w / 2, y + h / 2


def iou(a, b):
    ax1, ay1, ax2, ay2 = to_xyxy(a)
    bx1, by1, bx2, by2 = to_xyxy(b)
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = a[3] * a[4] + b[3] * b[4] - inter
    return inter / union if union > 0 else 0.0


# ------------------------------------------------------------------ 1. load
def load_all(src):
    recs = []
    for split in ["train", "valid", "test"]:
        img_dir = os.path.join(src, split, "images")
        for fn in sorted(os.listdir(img_dir)):
            ip = os.path.join(img_dir, fn)
            lp = os.path.join(src, split, "labels", os.path.splitext(fn)[0] + ".txt")
            with Image.open(ip) as im:
                W, H = im.size
                bits = dhash_bits(im)
            boxes = []
            if os.path.exists(lp):
                for line in open(lp):
                    p = line.split()
                    if len(p) == 5:
                        boxes.append((int(p[0]), *map(float, p[1:])))
            recs.append(dict(fn=fn, id=original_id(fn), old_split=split, path=ip,
                             W=W, H=H, bits=bits, boxes=boxes, src=source_of(fn)))
    return recs


# ------------------------------------------------------------------ 2. boxes
def clean_boxes(recs, log, flags):
    for r in recs:
        W, H, fn = r["W"], r["H"], r["fn"]
        manual = MANUAL_DROP_BOXES.get(r["id"], {})
        kept = []
        for i, b in enumerate(r["boxes"]):
            if i in manual:
                log.append((fn, "drop_box_manual", f"line {i}: {manual[i]}"))
                continue
            # clip to the image, then recompute centre/size.
            # Only boxes that really stick out (1e-6 ignores float rounding noise).
            raw = to_xyxy(b)
            if min(raw) < -1e-6 or max(raw) > 1 + 1e-6:
                x1, y1, x2, y2 = (min(max(v, 0.0), 1.0) for v in raw)
                nb = (b[0], (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)
                log.append((fn, "clip_box", f"line {i}"))
            else:
                nb = b
            wpx, hpx = nb[3] * W, nb[4] * H
            if wpx < MIN_SIDE_PX or hpx < MIN_SIDE_PX:
                log.append((fn, "drop_box_tiny", f"line {i}: {wpx:.0f}x{hpx:.0f}px"))
                continue
            # flag (not fix) shapes that are unlikely for a head
            ar = wpx / hpx
            if ar > 2.5 or ar < 0.4:
                flags.append((fn, CLASS_NAMES[nb[0]], f"{wpx:.0f}x{hpx:.0f}px", f"{ar:.2f}"))
            kept.append(nb)
        # remove same-class duplicates: keep the first, drop later overlaps
        final = []
        for b in kept:
            dup = next((f for f in final if f[0] == b[0] and iou(f, b) > DUP_IOU), None)
            if dup is not None:
                log.append((fn, "drop_box_duplicate", f"IoU {iou(dup, b):.2f}"))
                continue
            final.append(b)
        r["boxes"] = final


# ------------------------------------------------------------------ 3/4. images
def hamming_matrix(recs):
    """All-pairs Hamming distance between dHashes, using two matrix products:
    differing bits = a·(1-b) + (1-a)·b."""
    A = np.stack([r["bits"] for r in recs]).astype(np.float32)
    return (A @ (1 - A).T + (1 - A) @ A.T).astype(np.int32)


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, i):
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, i, j):
        self.p[self.find(i)] = self.find(j)


def groups_at(D, threshold):
    uf = UnionFind(len(D))
    ii, jj = np.where(np.triu(D <= threshold, k=1))
    for i, j in zip(ii, jj):
        uf.union(i, j)
    g = collections.defaultdict(list)
    for i in range(len(D)):
        g[uf.find(i)].append(i)
    return list(g.values())


def dedupe_images(recs, log, conflicts):
    # manual drops first
    out = []
    for r in recs:
        if r["id"] in MANUAL_DROP_IMAGES:
            log.append((r["fn"], "drop_image_manual", MANUAL_DROP_IMAGES[r["id"]]))
        else:
            out.append(r)
    recs = out
    D = hamming_matrix(recs)
    keep = []
    for g in groups_at(D, 0):          # distance 0 = same picture
        if len(g) == 1:
            keep.append(recs[g[0]])
            continue
        members = [recs[i] for i in g]
        # keep the copy with the most boxes: the usual error is a MISSING box
        members.sort(key=lambda r: (-len(r["boxes"]), r["fn"]))
        best = members[0]
        keep.append(best)
        counts = [collections.Counter(b[0] for b in m["boxes"]) for m in members]
        if any(c != counts[0] for c in counts):
            conflicts.append((best["fn"], " | ".join(
                f"{m['old_split']}/{m['id']}:{dict(c)}" for m, c in zip(members, counts))))
        for m in members[1:]:
            log.append((m["fn"], "drop_image_duplicate", f"same as {best['fn']}"))
    return keep


def group_similar(recs):
    D = hamming_matrix(recs)
    gid = [0] * len(recs)
    groups = groups_at(D, NEAR_DUP_HAMMING)
    for k, g in enumerate(groups):
        for i in g:
            gid[i] = k
    for r, k in zip(recs, gid):
        r["group"] = k
    return groups


# ------------------------------------------------------------------ 5. split
def make_splits(recs):
    """Whole groups go to one split. Done separately per source so every split
    has the same mix of classroom / web / site images.
    Very large groups (e.g. ~900 frames from one classroom camera) go to train
    first, otherwise one random draw could fill a whole eval split with them."""
    rng = random.Random(SEED)
    by_src = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in recs:
        by_src[r["src"]][r["group"]].append(r)
    for src in sorted(by_src):
        groups = by_src[src]
        total = sum(len(g) for g in groups.values())
        keys = sorted(groups)
        rng.shuffle(keys)
        big = [k for k in keys if len(groups[k]) > BIG_GROUP_FRAC * total]
        keys = big + [k for k in keys if k not in big]
        done = 0
        for k in keys:
            frac = done / total
            split = ("train" if frac < SPLIT_FRACS[0]
                     else "valid" if frac < SPLIT_FRACS[0] + SPLIT_FRACS[1]
                     else "test")
            for r in groups[k]:
                r["split"] = split
            done += len(groups[k])


# ------------------------------------------------------------------ 6. write
def write_dataset(recs, dst, log, flags, conflicts, groups):
    for split in ["train", "valid", "test"]:
        os.makedirs(os.path.join(dst, split, "images"), exist_ok=True)
        os.makedirs(os.path.join(dst, split, "labels"), exist_ok=True)
    site_lists = collections.defaultdict(list)
    for r in recs:
        out_img = os.path.join(dst, r["split"], "images", r["fn"])
        try:
            os.link(r["path"], out_img)        # hard link: no extra disk space
        except OSError:
            shutil.copy2(r["path"], out_img)
        stem = os.path.splitext(r["fn"])[0]
        with open(os.path.join(dst, r["split"], "labels", stem + ".txt"), "w") as f:
            for c, x, y, w, h in r["boxes"]:
                f.write(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")
        if r["src"] == "site":
            site_lists[r["split"]].append(os.path.abspath(out_img))

    # extra eval lists: construction-site images only (the domain we care about)
    for split in ["valid", "test"]:
        with open(os.path.join(dst, f"{split}_site.txt"), "w") as f:
            f.write("\n".join(sorted(site_lists[split])) + "\n")

    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASS_NAMES))
    for name, val, test in [("data.yaml", "valid/images", "test/images"),
                            ("data_site.yaml", "valid_site.txt", "test_site.txt")]:
        with open(os.path.join(dst, name), "w") as f:
            f.write(f"path: {os.path.abspath(dst)}\ntrain: train/images\n"
                    f"val: {val}\ntest: {test}\nnames:\n{names}\n")

    rep = os.path.join(dst, "reports")
    os.makedirs(rep, exist_ok=True)
    for name, header, rows in [("changes.csv", ["image", "action", "detail"], log),
                               ("flagged_aspect.csv", ["image", "class", "size", "w/h"], flags),
                               ("conflicting_duplicates.csv", ["kept", "copies"], conflicts)]:
        with open(os.path.join(rep, name), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)

    summary = {"actions": dict(collections.Counter(a for _, a, _ in log)),
               "near_dup_groups": len(groups),
               "largest_group": max(len(g) for g in groups),
               "splits": {}}
    for split in ["train", "valid", "test"]:
        S = [r for r in recs if r["split"] == split]
        summary["splits"][split] = {
            "images": len(S),
            "boxes": {CLASS_NAMES[c]: n for c, n in sorted(
                collections.Counter(b[0] for r in S for b in r["boxes"]).items())},
            "by_source": dict(collections.Counter(r["src"] for r in S)),
        }
    with open(os.path.join(rep, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    if os.path.exists(a.dst):
        if not a.overwrite:
            raise SystemExit(f"{a.dst} exists; pass --overwrite to rebuild it")
        shutil.rmtree(a.dst)

    log, flags, conflicts = [], [], []
    recs = load_all(a.src)
    print(f"loaded {len(recs)} images")
    clean_boxes(recs, log, flags)
    recs = dedupe_images(recs, log, conflicts)
    print(f"{len(recs)} images after removing duplicates")
    groups = group_similar(recs)
    make_splits(recs)
    summary = write_dataset(recs, a.dst, log, flags, conflicts, groups)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
