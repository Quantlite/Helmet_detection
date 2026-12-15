"""
Part 5 - decide WHEN to raise an alert. Plain Python, no model needed (see tests/test_alert_logic.py).

Input, per frame: tracked heads as (track_id, box, is_bare, conf).
Output: a list of new alerts, at most one per person.

Rules
  1. Vote over time. Each frame a head is seen adds one vote, weighted by the
     detector's confidence. A person is called BARE only when the last
     `window_s` seconds hold at least `min_seen_s` worth of sightings and
     >= `share` of the vote weight says bare. One bad frame cannot do it.
  2. Not seen = no vote. A head hidden by an arm or a pole adds nothing, so
     losing sight of a helmet is never evidence that there is no helmet.
  3. Helmet memory. Once a person is confirmed HELMET, changing to BARE needs
     a longer window (`flip_window_s`). Real removal still alerts, just later.
  4. Cut-off heads do not vote. A box touching the image edge shows half a
     head; Part 3 found these to be a common error type. Tiny heads neither.
  5. One alert per person. A person who has alerted never alerts again. If the
     tracker loses someone and gives them a new id, the new track takes over
     the old person's history when it starts close in time, place and size.
     "Place" means where the lost person should be NOW, judging by their
     walking speed, not where they were last seen. (Added after the first run
     on the demo video alerted twice for a person lost for 0.8 s mid-walk.)
"""
from collections import deque
from dataclasses import dataclass, field


@dataclass
class Config:
    fps: float
    window_s: float = 1.0        # voting window
    min_seen_s: float = 0.5      # sightings needed inside the window
    share: float = 0.7           # share of vote weight needed to decide
    flip_window_s: float = 2.0   # longer window to change HELMET -> BARE
    relink_s: float = 2.0        # a new track may continue a person lost this recently
    relink_dist: float = 1.5     # ... and starting within this many head sizes of where they should be now
    speed_s: float = 0.5         # walking speed is measured over this long before the person was lost
    min_head_px: float = 16.0    # smaller heads do not vote
    border_px: float = 3.0       # heads this close to the image edge do not vote


@dataclass
class Person:
    pid: int
    votes: deque = field(default_factory=deque)   # (frame, is_bare, weight)
    state: str = "UNKNOWN"                        # UNKNOWN | HELMET | BARE
    alerted: bool = False
    last_frame: int = -1
    last_box: tuple = (0, 0, 0, 0)
    path: deque = field(default_factory=deque)    # recent (frame, box), to estimate walking speed


def _size(b):
    return max(((b[2] - b[0]) * (b[3] - b[1])) ** 0.5, 1e-6)


def _dist(a, b):
    return (((a[0] + a[2] - b[0] - b[2]) / 2) ** 2 + ((a[1] + a[3] - b[1] - b[3]) / 2) ** 2) ** 0.5


def _where_now(p, frame):
    """The last box of a lost person, moved on at the speed they were walking."""
    (f0, b0), (f1, b1) = p.path[0], p.path[-1]
    if f1 == f0:
        return b1
    k = (frame - f1) / (f1 - f0)
    dx = (b1[0] + b1[2] - b0[0] - b0[2]) / 2 * k
    dy = (b1[1] + b1[3] - b0[1] - b0[3]) / 2 * k
    return (b1[0] + dx, b1[1] + dy, b1[2] + dx, b1[3] + dy)


class AlertLogic:
    def __init__(self, cfg: Config, frame_w: int, frame_h: int):
        self.cfg, self.w, self.h = cfg, frame_w, frame_h
        self.people = {}       # pid -> Person
        self.track_to_pid = {}

    def _person_for(self, tid, box, frame, busy):
        if tid in self.track_to_pid:
            return self.people[self.track_to_pid[tid]]
        # new track id: is it somebody the tracker just lost?
        c, best = self.cfg, None
        for p in self.people.values():
            if p.pid in busy or frame - p.last_frame > c.relink_s * c.fps:
                continue
            ratio = _size(box) / _size(p.last_box)
            d = _dist(box, _where_now(p, frame)) / max(_size(box), _size(p.last_box))
            if 0.5 <= ratio <= 2.0 and d <= c.relink_dist and (best is None or d < best[0]):
                best = (d, p)
        p = best[1] if best else Person(pid=len(self.people) + 1)
        self.people[p.pid] = p
        self.track_to_pid[tid] = p.pid
        return p

    def _decide(self, p, frame, window_s):
        """'BARE', 'HELMET' or None from the votes of the last window_s seconds."""
        c = self.cfg
        recent = [v for v in p.votes if frame - v[0] < window_s * c.fps]
        # the sighting requirement grows with the window: half of it must be observed
        if len(recent) < max(3, c.min_seen_s / c.window_s * window_s * c.fps):
            return None
        bare = sum(w for _, b, w in recent if b)
        total = sum(w for _, _, w in recent)
        if bare >= c.share * total:
            return "BARE"
        if total - bare >= c.share * total:
            return "HELMET"
        return None

    def update(self, frame, heads):
        """heads: [(track_id, (x1, y1, x2, y2), is_bare, conf)]. Returns (people seen now, new alerts)."""
        c = self.cfg
        busy = {self.track_to_pid[t] for t, *_ in heads if t in self.track_to_pid}
        seen, alerts = [], []
        for tid, box, is_bare, conf in heads:
            p = self._person_for(tid, box, frame, busy)
            busy.add(p.pid)
            p.last_frame, p.last_box = frame, box
            p.path.append((frame, box))
            while frame - p.path[0][0] > c.speed_s * c.fps:
                p.path.popleft()
            at_edge = (box[0] <= c.border_px or box[1] <= c.border_px or
                       box[2] >= self.w - c.border_px or box[3] >= self.h - c.border_px)
            if not at_edge and _size(box) >= c.min_head_px:
                p.votes.append((frame, bool(is_bare), float(conf)))
            while p.votes and frame - p.votes[0][0] >= c.flip_window_s * c.fps:
                p.votes.popleft()
            verdict = self._decide(p, frame, c.flip_window_s if p.state == "HELMET" else c.window_s)
            if verdict:
                p.state = verdict
            if p.state == "BARE" and not p.alerted:
                p.alerted = True
                alerts.append((p, tid, box, conf))
            seen.append((p, tid, box, is_bare, conf))
        return seen, alerts
