"""Tests for the alert rules, with made-up detections. Run: python3 tests/test_alert_logic.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "part5"))
from alert_logic import AlertLogic, Config

FPS = 12


def run(frames, w=1280, h=720):
    """frames: one list of (track_id, box, is_bare, conf) per video frame. Returns alert frames."""
    logic, out = AlertLogic(Config(fps=FPS), w, h), []
    for i, heads in enumerate(frames):
        out += [i] * len(logic.update(i, heads)[1])
    return out


def head(tid=1, bare=True, conf=0.6, x=300, y=200, s=50):
    return (tid, (x, y, x + s, y + s), bare, conf)


def test_bare_head_alerts_once():
    assert len(run([[head()] for _ in range(10 * FPS)])) == 1


def test_helmet_never_alerts():
    assert run([[head(bare=False)] for _ in range(10 * FPS)]) == []


def test_single_wrong_frames_do_not_alert():
    assert run([[head(bare=(i % 6 == 0))] for i in range(10 * FPS)]) == []


def test_helmet_hidden_by_arm_not_detected():
    f = [[head(bare=False)] for _ in range(2 * FPS)] + [[] for _ in range(FPS)] + [[head(bare=False)] for _ in range(2 * FPS)]
    assert run(f) == []


def test_helmet_hidden_by_arm_misread_as_bare():
    """Arm over the helmet for 0.7 s and the detector says 'bare' for all of it."""
    f = [[head(bare=False)] for _ in range(2 * FPS)] + [[head()] for _ in range(8)] + [[head(bare=False)] for _ in range(2 * FPS)]
    assert run(f) == []


def test_helmet_taken_off_does_alert():
    f = [[head(bare=False)] for _ in range(2 * FPS)] + [[head()] for _ in range(4 * FPS)]
    assert len(run(f)) == 1


def test_new_track_id_same_person_no_second_alert():
    f = [[head(1)] for _ in range(2 * FPS)] + [[] for _ in range(6)] + [[head(2, x=310)] for _ in range(2 * FPS)]
    assert len(run(f)) == 1


def test_person_lost_while_walking_no_second_alert():
    """Walks 10 px per frame, is lost for 0.8 s, comes back further along with a new id (seen in the demo video)."""
    f = [[head(1, x=200 + 10 * i)] for i in range(2 * FPS)] + [[] for _ in range(10)] + [[head(2, x=200 + 10 * i)] for i in range(34, 60)]
    assert len(run(f)) == 1


def test_person_following_behind_still_alerts():
    """The first person is lost while walking; somebody else then appears at the spot where they were lost."""
    f = [[head(1, x=200 + 10 * i)] for i in range(2 * FPS)] + [[] for _ in range(10)] + [[head(2, x=430 + 10 * i)] for i in range(2 * FPS)]
    assert len(run(f)) == 2


def test_two_people_two_alerts():
    assert len(run([[head(1, x=200), head(2, x=600)] for _ in range(2 * FPS)])) == 2


def test_head_cut_off_at_edge_does_not_vote():
    assert run([[head(x=0)] for _ in range(3 * FPS)]) == []


if __name__ == "__main__":
    tests = [(n, t) for n, t in sorted(globals().items()) if n.startswith("test_")]
    for name, t in tests:
        t()
        print("ok  ", name)
    print(f"{len(tests)} tests passed")
