"""
Part 5 - video in, alerts out.

    frame -> head detector -> ByteTrack -> alert_logic.py -> video + log + snapshots

Usage (from the repository root):
    python3 scripts/part5/run_alerts.py --weights <model.pt|.onnx|.engine> --video part5/gate_demo.mp4 \
            --imgsz 960 --conf 0.10 --out part5/output

Writes in --out:
    annotated.mp4     green = helmet, red = no helmet (alerted), orange = still deciding
    alerts.csv        one row per alert: time, person, confidence, snapshot file
    snapshots/*.jpg   the person at the moment of the alert
    people.csv        every person seen: when, final state, how noisy the raw detections were
    summary.json      counts, speed, and what simpler alert rules would have done
"""
import argparse, csv, json, os, shutil, subprocess, time
import cv2
import torch
import onnxruntime as ort
from alert_logic import AlertLogic, Config

ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True)
ap.add_argument("--video", required=True)
ap.add_argument("--out", default="part5/output")
ap.add_argument("--imgsz", type=int, default=960)
ap.add_argument("--conf", type=float, default=0.10, help="detector threshold (shipping threshold from Part 3)")
ap.add_argument("--device", default="0", help="0 for the GPU, cpu for ONNX Runtime")
ap.add_argument("--threads", type=int, default=4, help="CPU threads when --device cpu, same cap as benchmark.py")
a = ap.parse_args()

if a.device == "cpu":   # same thread cap as the Part 4 benchmark (must happen before the model loads)
    torch.set_num_threads(a.threads)
    cv2.setNumThreads(a.threads)

    class CappedSession(ort.InferenceSession):
        def __init__(self, path, sess_options=None, *args, **kw):
            so = sess_options or ort.SessionOptions()
            so.intra_op_num_threads, so.inter_op_num_threads = a.threads, 1
            super().__init__(path, so, *args, **kw)

    ort.InferenceSession = CappedSession
from ultralytics import YOLO  # noqa: E402  (import after the patch)

NO_HELMET = 1
COLOR = {"HELMET": (80, 200, 0), "BARE": (40, 40, 230), "UNKNOWN": (0, 165, 255)}
TEXT = {"HELMET": "helmet", "BARE": "NO HELMET", "UNKNOWN": "checking"}

shutil.rmtree(os.path.join(a.out, "snapshots"), ignore_errors=True)
os.makedirs(os.path.join(a.out, "snapshots"))
cap = cv2.VideoCapture(a.video)
fps = cap.get(cv2.CAP_PROP_FPS)
W, H = int(cap.get(3)), int(cap.get(4))
logic = AlertLogic(Config(fps=fps), W, H)
model = YOLO(a.weights, task="detect")
tracker = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bytetrack_gate.yaml")
# H.264 through ffmpeg, so the result plays in a browser
writer = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(fps),
                           "-i", "-", "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p",
                           os.path.join(a.out, "annotated.mp4")], stdin=subprocess.PIPE)


def clock(frame):
    s = frame / fps
    return f"{int(s // 60):02d}:{s % 60:06.3f}"


alerts, people, bare_frames, bare_tracks, spent = [], {}, 0, set(), []
frame = -1
while True:
    ok, img = cap.read()
    if not ok:
        break
    frame += 1
    t0 = time.perf_counter()
    # agnostic_nms: one box per head, even if both classes fire on it
    r = model.track(img, persist=True, tracker=tracker, imgsz=a.imgsz, conf=a.conf, iou=0.5, agnostic_nms=True,
                    device=a.device, rect=False, verbose=False)[0]
    heads = []
    if r.boxes.id is not None:
        for tid, box, c, k in zip(r.boxes.id.int().tolist(), r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.int().tolist()):
            heads.append((tid, tuple(box), k == NO_HELMET, c))
    seen, new = logic.update(frame, heads)
    spent.append(time.perf_counter() - t0)

    # what simpler rules would do, for comparison
    bare_frames += any(b for _, _, b, _ in heads)
    bare_tracks |= {t for t, _, b, _ in heads if b}

    for p, tid, box, is_bare, c in seen:
        q = people.setdefault(p.pid, dict(person=p.pid, first=frame, frames=0, bare=0, track_ids=set(), alerted=False))
        q.update(last=frame, frames=q["frames"] + 1, bare=q["bare"] + is_bare, final_state=p.state)
        q["track_ids"].add(tid)

    for p, tid, box, c in new:
        s = max(box[2] - box[0], box[3] - box[1])
        x1, y1 = int(max(0, box[0] - 1.5 * s)), int(max(0, box[1] - 0.7 * s))
        x2, y2 = int(min(W, box[2] + 1.5 * s)), int(min(H, box[3] + 3.5 * s))
        crop = img[y1:y2, x1:x2].copy()
        cv2.rectangle(crop, (int(box[0]) - x1, int(box[1]) - y1), (int(box[2]) - x1, int(box[3]) - y1), COLOR["BARE"], 2)
        name = f"alert_{len(alerts) + 1:02d}_person{p.pid}_{clock(frame).replace(':', 'm').replace('.', 's')}.jpg"
        cv2.imwrite(os.path.join(a.out, "snapshots", name), crop)
        people[p.pid]["alerted"] = True
        alerts.append(dict(alert=len(alerts) + 1, video_time=clock(frame), frame=frame, person=p.pid, track_id=tid,
                           confidence=round(c, 3), x1=round(box[0]), y1=round(box[1]), x2=round(box[2]), y2=round(box[3]),
                           snapshot=f"snapshots/{name}"))

    for p, tid, box, is_bare, c in seen:
        col = COLOR[p.state]
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
        label = f"P{p.pid} {TEXT[p.state]}"
        tw = cv2.getTextSize(label, 0, 0.55, 2)[0][0]
        cv2.rectangle(img, (x1, max(0, y1 - 20)), (x1 + tw + 6, max(20, y1)), col, -1)
        cv2.putText(img, label, (x1 + 3, max(15, y1 - 5)), 0, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (270, 30), (30, 30, 30), -1)
    cv2.putText(img, f"{clock(frame)[:-2]}   alerts: {len(alerts)}", (8, 21), 0, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    if alerts and frame - alerts[-1]["frame"] < 1.5 * fps:
        cv2.rectangle(img, (0, 0), (W - 1, H - 1), COLOR["BARE"], 8)
        cv2.putText(img, f"ALERT: person {alerts[-1]['person']} without helmet", (300, 24), 0, 0.75, COLOR["BARE"], 2, cv2.LINE_AA)
    writer.stdin.write(img.tobytes())

writer.stdin.close()
writer.wait()
FIELDS = ["alert", "video_time", "frame", "person", "track_id", "confidence", "x1", "y1", "x2", "y2", "snapshot"]
with open(os.path.join(a.out, "alerts.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, FIELDS)
    w.writeheader()
    w.writerows(alerts)
with open(os.path.join(a.out, "people.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["person", "first_seen", "last_seen", "frames_seen", "frames_called_bare", "final_state", "alerted", "track_ids"])
    for q in people.values():
        w.writerow([q["person"], clock(q["first"]), clock(q["last"]), q["frames"], q["bare"], q["final_state"], q["alerted"],
                    " ".join(map(str, sorted(q["track_ids"])))])
warm = sorted(spent[20:] or spent)
summary = dict(video=a.video, weights=a.weights, imgsz=a.imgsz, conf=a.conf, frames=frame + 1, video_fps=fps,
               seconds=round((frame + 1) / fps, 1), alerts=len(alerts), people_tracked=len(people),
               naive_alert_per_frame=bare_frames, naive_alert_per_track=len(bare_tracks),
               ms_per_frame_median=round(1000 * warm[len(warm) // 2], 1), fps_possible=round(len(warm) / sum(warm), 1))
json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=2)
print(json.dumps(summary, indent=2))
for x in alerts:
    print(f"  alert {x['alert']}: {x['video_time']}  person {x['person']}  conf {x['confidence']}")
