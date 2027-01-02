"""The back leg that swings through is not taken for the ball (ball.py: `FOOT`).

Why: the answers left by `on_body` (ball_body_eval.py) and the body parts taken at 60 fps (ball_60_eval.py) go belly -> shin -> shoe. All points but the last lie on the skeleton; the last one, the toe, is 0.15-0.16 body heights from it, because the skeleton ends at the ankle.
Rule: later than 0.06 s after the wrist-speed peak the last point of a path is also at least 0.25 body heights from both ankles.
Development (seen before the rules): 104 clips of all 11 TU Delft pitchers at 240 / 120 / 80 / 60 fps, every starting picture; whole, ball's spots taken out, edge of the picture cut with the ball inside in 1-3 pictures (4761 scenes): answers off the ball 43 -> 0 (41 of pp02, 2 of pp01),
  right 2509 -> 2521, none lost. Radius 0.20, 0.25 and 0.30 give the same; a shank made longer by 0.10-0.15 leaves 4. In all 43 the last point comes 92 ms or more after the peak.
  OBP 8-camera throw (released near the ground), 360 / 120 fps, whole and cut (292 scenes): no answer changes. Without the 0.06 s seven good answers of cut pictures were lost, because the ball passes the foot right after the release (six looked at: within 28 ms). iPhone throw unchanged.
  So the TU Delft clips are used up for this rule; the test needs other people.

RULES (committed before the test; run once):
  Test: ASPset-510 (CC0), other people, other places, three cameras, 50 fps. The ball finder has never been run on them. ball.py does not look for a ball below 100 fps in use; here `search` is called directly, because these are the only other people there are. Looked at before the rules: pictures only.
    HELD: 10 throws of 10 people, 30 views, in which no ball leaves the hand (held or none). Every answer is wrong.
    THROWN: 5 throws of 5 people, 13 views, a real tennis ball (cricket bowling). Ball marked by Claude in two pictures before the test; an answer is on the ball if its last point is within 0.12 body heights of the line through both marks, else wrong.
    Each view whole and with the side of the picture to which the throw goes cut 0.3 and 0.6 body heights beyond the wrist at its fastest (a short way makes wrong answers more likely).
  Old = ball.py at commit 8970efd.
  PASS if all hold: 1. no answer on the ball is lost in the 13 whole THROWN views; 2. on the cut ones at most one is lost; 3. wrong answers in all scenes together not more than before; 4. wrong answers in the HELD scenes in at most 5 %.
  A change for the better is not asked for, because nobody knows whether the old rule takes the leg here at all; if it does not, the test shows only that nothing is harmed, and the report has to say so.
  Passed: stays in use. Failed: ball.py goes back to 8970efd.

RESULT (run once, 2027-01-02): FAILED mark 4 (11 of 90 HELD scenes, 12.2 %). Old and new rule answer the same there (11 and 11). In use all the same since the same day (owner's decision; the result stays failed).
  Looked at afterwards: b3c1-0046r was put into HELD by mistake, a white ball IS thrown there; 7 of the 11 are that ball, found rightly. The other 4 are wrong: a shadow on the grass (5ff4) and three from an out-of-focus camera (d26c mid). Two of the "wrong" answers in
  whole THROWN views are the ball as well (followed for 0.2 s, beyond the line through the marks). Not counted again: the result stays failed.

usage: python video_pose/ball_foot_eval.py --material ../video-pose-eval/materials/aspset-510 --work W     # W gets the cut videos (people: never commit)
Output: data/output/video_pose/ball_foot_eval.json
"""
import argparse
import json
import subprocess
import tempfile
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import ball
import video_pose as vp
from ball_two_eval import window
from ball_way_eval import old_ball

OLD, ON_BALL, FPS, CUTS = "8970efd", 0.12, 50, (None, 0.3, 0.6)
OUT = Path("data/output/video_pose/ball_foot_eval.json")
HELD = "14ce-0058r 4448-0040l 4d9e-0083r 5ff4-0066r 7b5d-0062r b3c1-0046r b8e1-0053r bae6-0073r c9f8-0065r d26c-0054r".split()
# view: (row, x, y) of the ball in two pictures, in the cut video
THROWN = {"7b5d-0070r-left": ((101, 1252, 212), (103, 1350, 229)), "7b5d-0070r-mid": ((100, 1202, 210), (103, 1407, 229)), "7b5d-0070r-right": ((102, 1387, 263), (105, 1635, 288)),
          "8a59-0053l-left": ((82, 612, 281), (85, 423, 304)), "b3c1-0066r-left": ((96, 678, 263), (99, 478, 240)), "b3c1-0066r-mid": ((97, 575, 256), (99, 419, 253)),
          "b3c1-0066r-right": ((100, 526, 295), (103, 321, 298)), "b8e1-0040r-left": ((98, 904, 184), (100, 1010, 155)), "b8e1-0040r-mid": ((99, 944, 160), (102, 1112, 106)),
          "b8e1-0040r-right": ((102, 1218, 127), (105, 1401, 69)), "bae6-0053r-left": ((103, 494, 225), (106, 389, 213)), "bae6-0053r-mid": ((101, 480, 237), (104, 314, 224)),
          "bae6-0053r-right": ((101, 507, 230), (104, 325, 218))}


def one(a):
    """Rows {view, cut, old, new}: each answer as [last point on the ball, rows after the wrist-speed peak] or null."""
    import cv2

    import hidden_wrist_eval as hw
    from glove_side_eval import cut
    material, work, name, old_path = a
    cv2.setNumThreads(1)
    warnings.simplefilter("ignore", RuntimeWarning)
    clip, cam = name.rsplit("-", 1)
    A = SimpleNamespace(data=str(Path(material, "source")), work=work)
    f = Path(work, "cut", f"{clip[:-1]}-{cam}.mp4")
    if not f.with_suffix(".json").exists():
        k = hw.joints(A.data, clip)[2]
        cut(A, clip[:-1], cam, max(0, k - 100), k + 30)
    z = np.load(next(Path(material, "results").glob(f"*/{name}/raw_keypoints.npz")))
    Kf, _, info = vp.analyse(z["keypoints"].astype(float), z["scores"].astype(float), FPS, "pitch", None)
    peak, H, arm = info["events"].get("wrist_peak", info["events"]["release_or_contact"]), ball.body_height_px(Kf), 9 if info["active_arm"] == "left" else 10
    lo, hi = window(peak, len(Kf), FPS)
    full = list(vp.read_frames(cv2.VideoCapture(str(f)), lo, hi))
    w, old, out = Kf[:, arm], old_ball(old_path), []
    way = np.sign(np.nanmean(np.diff(w[max(0, peak - 2):peak + 3, 0])))
    line = None if name not in THROWN else np.polyfit([p[0] / FPS for p in THROWN[name]], [p[1:] for p in THROWN[name]], 1)
    for c in CUTS:
        a0, a1 = 0, full[0].shape[1]
        if c is not None:
            x = int(w[peak, 0] + way * c * H) if np.isfinite(w[peak, 0]) else -1
            if not 0 < x < a1:
                continue
            a0, a1 = (0, x) if way > 0 else (x, a1)
        G, row = [g[:, a0:a1].copy() for g in full], {"view": name, "cut": c}
        for key, m in (("old", old), ("new", ball)):
            t = m.search(G, lo, w - [a0, 0], peak, H, FPS, Kf - [a0, 0])
            row[key] = None if t is None else [bool(line is not None and np.linalg.norm(t["points"][-1] + [a0, 0] - ball.at(line, t["rows"][-1] / FPS)) < ON_BALL * H), (t["rows"] - peak).tolist()]
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--material", required=True)
    ap.add_argument("--work", required=True)
    a = ap.parse_args()
    views = [f"{t}-{c}" for t in HELD for c in ("left", "mid", "right")] + list(THROWN)
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp, "ball_old.py")
        p.write_text(subprocess.run(["git", "show", f"{OLD}:video_pose/ball.py"], check=True, capture_output=True, text=True).stdout)
        with ProcessPoolExecutor(4) as ex:
            rows = [r for g in ex.map(one, [(a.material, a.work, v, p) for v in views]) for r in g]
    on, wrong = (lambda e: e is not None and e[0]), (lambda e: e is not None and not e[0])
    s = {}
    for kind, R in {"held": [r for r in rows if r["view"] not in THROWN], "thrown_whole": [r for r in rows if r["view"] in THROWN and r["cut"] is None],
                    "thrown_cut": [r for r in rows if r["view"] in THROWN and r["cut"] is not None]}.items():
        s[kind] = {"scenes": len(R), **{k: {"on_the_ball": sum(on(r[k]) for r in R), "wrong": sum(wrong(r[k]) for r in R)} for k in ("old", "new")}, "lost": sum(on(r["old"]) and not on(r["new"]) for r in R)}
    total = {k: sum(v[k]["wrong"] for v in s.values()) for k in ("old", "new")}
    m = {"1_lost_whole": s["thrown_whole"]["lost"] == 0, "2_lost_cut": s["thrown_cut"]["lost"] <= 1, "3_wrong": total["new"] <= total["old"], "4_held": s["held"]["new"]["wrong"] <= .05 * s["held"]["scenes"]}
    res = {"what": __doc__.split("\n")[0], "answers": "[last point on the ball, rows of the path after the wrist-speed peak]; null = no ball found", "source": "ASPset-510, CC0, 50 fps; edges cut by us", **s, "wrong_all": total, "marks": m,
           "result": "pass" if all(m.values()) else "fail"}
    OUT.write_text(json.dumps({**res, "rows": rows}, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
