"""A ball that is seen in two pictures only before it leaves the picture, at 120 fps (ball.py: `two_pictures`).

Why: before the white panels (pitcher pp08) the ball is out of the picture after two pictures at 120 fps; ball.py asked for three and gave no answer.
Two points always lie on a line, so the blobs themselves must look like a fast ball: as thick as one, the streak along the path and not longer than the way, ahead of the hand from the first picture on,
going the hand's way, outside in the next picture. Tried only when no path of three or more pictures goes the hand's way.

No unused clips are left, so the scenes are MADE: the picture is cut off on the side the ball flies to, so that the ball's centre is inside in exactly N pictures after the labelled release. The body keypoints are those of the
whole picture (they end at the hand, which stays inside). A real edge can differ (wide-angle blur, a hand at the edge).
Development (seen before the rules): 49 clips of pp01, pp03, pp05, pp08, pp11, both starting pictures, several cuts. N = 2: right 36 -> 87 of 97, wrong 14 -> 1 (cut early), 37 -> 86 of 96, wrong 14 -> 2 (cut in the middle);
  N = 1: right 35 -> 37, wrong 12 -> 12 of 98; N = 3: 81 -> 85 of 86; whole pictures: 91 -> 97 of 98, wrong 1 -> 0 (pp08, the clips the rule is for).
  OBP 8-camera throw at 180 / 120 fps, all starting pictures, cut 0.1-0.7 body heights beyond the hand (361 pictures): 24 new answers, 20 within 20 ms, 4 late by 28-38 ms (cameras 15 and 20, diagonally behind), one changed (-2.6 -> 1.5 ms), no answer lost;
  camera 16, where the body hides the ball: none. A first version without "ahead of the hand" gave five wrong answers there, 170-190 ms early.

RULES (committed before the test; run once):
  Test: the other six pitchers (pp02, pp04, pp06, pp07, pp09, pp10), every judged clip of release_eval.py and ball_wall_eval.py for which the ball is found at 240 fps (it gives the place of the cut), both starting pictures at 120 fps.
    Three scenes each: N = 2, N = 1 and the whole picture. Place of the cut between two ball positions: random share 0.2-0.8 (seed 20270102). These pitchers were not used for this rule, but they were for earlier ones in ball.py.
  Truth: the labels in the two result files. Old = ball.py at commit 6cddbde. "Right" = found and within 20 ms, "wrong" = found and further off.
  PASS if all hold: 1. N = 2: right in at least 80 %; 2. N = 2: wrong in at most 5 % and not more than before; 3. N = 1: at most one wrong answer more than before; 4. whole picture: at most one right before and not now, no more wrong than before.
  Passed: stays in use. Failed: ball.py goes back to 6cddbde.

RESULT (run once, 2027-01-02): PASS. 55 clips (pp04_video_fb_08 left out, no ball at 240 fps). N = 2: right 58 -> 99 of 110 (pp10, left-handed, only 14 of 22, the others 85 of 88), wrong 16 -> 5 = 4.5 % (mark 5 %, so narrowly; all five were wrong before, paths of three
  or more blobs); N = 1: right 46 -> 51, wrong 19 -> 18; whole pictures: 110 of 110 before and after. None lost. The iPhone throw is unchanged.
  Counted by the time only: some "right" ones, most of them before the change or with one picture, were a part of the body at the right moment by luck (found afterwards, ball_body_eval.py; counted strictly, 95 of 110 with N = 2 and other cuts). "New" = commit 89cdac7.
  Open: when the ball is seen in ONE picture a part of the body is still taken for it in 18 of 110 scenes.

usage: python video_pose/ball_two_eval.py --work W [W2 ...]     # folders of release_eval.py and ball_wall_eval.py (v/, out/); pictures of people: never commit
Output: data/output/video_pose/ball_two_eval.json
"""
import argparse
import json
import subprocess
import tempfile
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import ball
import release_eval as re
import video_pose as vp
from ball_way_eval import old_ball

OLD, FPS, PITCHERS, SCENES = "6cddbde", 120, ("pp02", "pp04", "pp06", "pp07", "pp09", "pp10"), ("2", "1", "whole")
DATA = Path("data/output/video_pose")


def window(peak, n, fps):
    k = max(1, int(round(ball.LAG_S * fps)))
    return max(0, int(peak + ball.WINDOW_S[0] * fps) - k), min(n - 1, int(np.ceil(peak + ball.WINDOW_S[1] * fps)) + k)


def one(a):
    """Rows {clip, start, scene, old_ms, new_ms}; an empty list if the ball is not found at 240 fps."""
    import cv2
    work, clip, truth, old_path, shares = a
    cv2.setNumThreads(1)
    warnings.simplefilter("ignore", RuntimeWarning)
    K, S, first = re.load(work, clip)
    video, old, out = str(Path(work, "v", clip + ".mp4")), old_ball(old_path), []

    def pose(o, st):
        Kf, _, info = vp.analyse(K[o::st], S[o::st], 240 / st, "pitch", "side-arm")
        return info["events"]["wrist_peak"], ball.body_height_px(Kf), Kf[:, 9 if info["active_arm"] == "left" else 10]
    peak, H, wrist = pose(0, 1)
    lo, hi = window(peak, len(wrist), 240)
    full = list(vp.read_frames(cv2.VideoCapture(video), first + lo, first + hi))
    ref = old.search(full, lo, wrist, peak, H, 240)
    if ref is None:
        return []
    line = np.polyfit(ref["rows"][:12] / 240, ref["points"][:12], 1)
    for o in (0, 1):
        peak, H, wrist = pose(o, 2)
        lo, hi = window(peak, len(wrist), FPS)
        pics = list(vp.read_frames(cv2.VideoCapture(video), first + o + 2 * lo, first + o + 2 * hi))[::2]
        r0, width = int(np.ceil((truth - first - o) / 2)), pics[0].shape[1]
        x = [float(ball.at(line, (o + 2 * (r0 + i)) / 240)[0]) for i in range(3)]
        for scene in SCENES:
            G, w = pics, wrist
            if scene != "whole":
                n = int(scene)
                cut = int(round(x[n - 1] + shares[o] * (x[n] - x[n - 1])))
                if 0 < cut < width:  # else the real edge is nearer
                    a0, a1 = (0, cut) if x[1] > x[0] else (cut, width)
                    G, w = [g[:, a0:a1].copy() for g in pics], wrist - [a0, 0]
            C, e = {d: ball.candidates(G, lo, H, FPS, d) for d in ball.DIFF_MIN}, []
            for m in (old, ball):  # both on the same spots (the old version reads the first two columns only)
                m.candidates = lambda frames, f, h, fps, diff: C[diff]
                t = m.search(G, lo, w, peak, H, FPS)
                e.append(None if t is None else round(float(first + o + 2 * ball.release_time(t, w, peak, H, FPS) - truth) * 1000 / 240, 1))
            ball.candidates = CANDIDATES
            out.append({"clip": clip, "start": o, "scene": scene, "old_ms": e[0], "new_ms": e[1]})
    return out


CANDIDATES = ball.candidates


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--work", nargs="+", required=True)
    works = ap.parse_args().work
    L = {r["clip"]: float(np.mean(r["labels"])) for f in ("release_eval", "ball_wall_eval") for r in json.loads((DATA / f"{f}.json").read_text())["rows"]}
    clips = sorted(c for c in L if c[:4] in PITCHERS)
    shares = np.random.default_rng(20270102).uniform(0.2, 0.8, (len(clips), 2))
    where = {c: next(w for w in works if Path(w, "out", c, "raw_keypoints.npz").exists() and Path(w, "v", c + ".mp4").exists()) for c in clips}
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp, "ball_old.py")
        p.write_text(subprocess.run(["git", "show", f"{OLD}:video_pose/ball.py"], check=True, capture_output=True, text=True).stdout)
        with ProcessPoolExecutor(4) as ex:
            got = list(ex.map(one, [(where[c], c, L[c], p, s) for c, s in zip(clips, shares)]))
    rows = [r for g in got for r in g]
    right, wrong = (lambda v: v is not None and abs(v) <= 20), (lambda v: v is not None and abs(v) > 20)
    s = {}
    for sc in SCENES:
        R = [r for r in rows if r["scene"] == sc]
        s[sc] = {"scenes": len(R), **{n: {"right": sum(right(r[f"{n}_ms"]) for r in R), "wrong": sum(wrong(r[f"{n}_ms"]) for r in R), "none": sum(r[f"{n}_ms"] is None for r in R),
                                          "max_abs_ms": max((abs(r[f"{n}_ms"]) for r in R if r[f"{n}_ms"] is not None), default=None)} for n in ("old", "new")},
                 "lost": sum(right(r["old_ms"]) and not right(r["new_ms"]) for r in R)}
    two, onepic, whole = (s[k] for k in SCENES)
    m = {"1_right": two["new"]["right"] >= .8 * two["scenes"], "2_wrong": two["new"]["wrong"] <= min(.05 * two["scenes"], two["old"]["wrong"]),
         "3_one_picture": onepic["new"]["wrong"] <= onepic["old"]["wrong"] + 1, "4_whole": whole["lost"] <= 1 and whole["new"]["wrong"] <= whole["old"]["wrong"]}
    by = {q: [sum(right(r["new_ms"]) for r in rows if r["scene"] == "2" and r["clip"][:4] == q), sum(r["scene"] == "2" and r["clip"][:4] == q for r in rows)] for q in PITCHERS}
    res = {"what": __doc__.split("\n")[0], "error": "release from the ball - first frame with a gap between ball and fingers, ms; null = no ball found", "source": "TU Delft fastball videos, CC BY-NC 4.0; edges cut by us",
           "clips": sum(bool(g) for g in got), "left_out": [c for c, g in zip(clips, got) if not g], "scenes": s, "right_of_two_pictures_by_pitcher": by, "marks": m, "result": "pass" if all(m.values()) else "fail"}
    (DATA / "ball_two_eval.json").write_text(json.dumps({**res, "rows": rows}, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
