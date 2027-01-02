"""A part of the thrower's body is not taken for the ball (ball.py: `on_body`).

Why: in ball_two_eval.py 18 of 110 scenes with the ball in one picture only still gave a wrong answer. All such paths end on the lines of the skeleton (an arm or a leg swinging past the hand); a real ball ends well away from them.
Found while looking: "right" had been counted by the TIME only. Many of those answers were paths on the body that pass the hand at about the right moment by luck. Here an answer is right only if it is also ON THE BALL.
  The counts of "right" in ball_two_eval.py before the change and for one picture are therefore too kind.
Rule: the last point of the path is at least 0.15 body heights from every line of the skeleton in that picture. No difference between 0.10 and 0.17.
Development (seen before the rules), 49 clips of pp01, pp03, pp05, pp08, pp11 at 120 fps, edge of the picture cut: right 428 -> 430 of 566 scenes, answers that are not the ball 63 -> 1.
  All 105 judged clips, at 240 and 120 fps: 104 and 104 right before and after; with the ball's spots taken out of the list an answer is given in 76 -> 2 of 210 (this includes the test pitchers, so it is not part of the test).
  OBP 8-camera throw at 360 / 120 fps, whole and with the picture cut 0.1-0.7 body heights beyond the hand (292 scenes): whole pictures unchanged; cut ones: 8 answers 28-101 ms off gone, 9 changed, 21 answers within 20 ms gone too (some by luck, some the real
  ball close to the hand; not told apart). The one 48 ms late from camera 20 stays. iPhone throw unchanged.

RULES (committed before the test; run once):
  Test: pp02, pp04, pp06, pp07, pp09, pp10, all judged clips with a ball at 240 fps. Scenes made by cutting the side of the picture so that the ball's centre is inside in N pictures after the labelled release: N = 1 and 2 at 120 fps (both starting
    pictures) and at 240 fps, new places of the cut (share 0.2-0.8, seed 20270103). The same throws were used for ball_two_eval.py with other cuts; this rule has not been run on them in cut pictures.
  Truth: the labels; the ball's path found at 240 fps in the whole picture. Old = ball.py at commit f0a360b. "Right" = within 20 ms and the last point within 0.12 body heights of the ball's path; "false" = every other answer.
  PASS if all hold: 1. false answers at most a quarter of those before; 2. false in at most 3 % of the scenes; 3. at most 2 % of the scenes right before and not now. Fewer than 20 false before = "not done".
  Passed: stays in use. Failed: ball.py goes back to f0a360b.

RESULT (run once, 2027-01-02): PASS. 330 scenes of 55 clips (pp04_video_fb_08 left out, no ball at 240 fps): false 80 -> 5 (1.5 %; 50 of the 80 were within 20 ms by luck), right 163 -> 166, lost 0, no answer 87 -> 159 (there the ball is mostly seen in one picture).
  120 fps: ball in one picture 56 -> 4 false of 110, in two 9 -> 1 false and 95 -> 96 right of 110. All five left are of pitcher pp02.

usage: python video_pose/ball_body_eval.py --work W [W2 ...]     # folders of release_eval.py and ball_wall_eval.py (v/, out/); pictures of people: never commit
Output: data/output/video_pose/ball_body_eval.json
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
from ball_two_eval import PITCHERS, window
from ball_way_eval import old_ball

OLD, ON_BALL = "f0a360b", 0.12
DATA, CANDIDATES = Path("data/output/video_pose"), ball.candidates
SCENES = [(st, o, n) for st, o in ((2, 0), (2, 1), (1, 0)) for n in (1, 2)]  # every st-th picture from o on, ball inside in n


def one(a):
    """Rows {clip, fps, start, pictures, old, new}: each answer as [error in ms, on the ball] or null; an empty list if there is no ball at 240 fps."""
    import cv2
    work, clip, truth, old_path, shares = a
    cv2.setNumThreads(1)
    warnings.simplefilter("ignore", RuntimeWarning)
    K, S, first = re.load(work, clip)
    old, out, line, full = old_ball(old_path), [], None, None
    for (st, o, n), share in sorted(zip(SCENES, shares), key=lambda x: x[0]):  # 240 fps first: it gives the ball's path
        fps = 240 / st
        Kf, _, info = vp.analyse(K[o::st], S[o::st], fps, "pitch", "side-arm")
        peak, H, arm = info["events"]["wrist_peak"], ball.body_height_px(Kf), 9 if info["active_arm"] == "left" else 10
        lo, hi = window(peak, len(Kf), fps)
        if full is None:
            f0, f1 = lo - 12, hi + 12
            full = list(vp.read_frames(cv2.VideoCapture(str(Path(work, "v", clip + ".mp4"))), first + f0, first + f1))
            ref = old.search(full[lo - f0:hi - f0 + 1], lo, Kf[:, arm], peak, H, 240)
            if ref is None:
                return []
            line = np.polyfit(ref["rows"][:12] / 240, ref["points"][:12], 1)
        hi = min(hi, (f0 + len(full) - 1 - o) // st)
        lo = max(lo, -((o - f0) // st))
        pics = full[o + st * lo - f0:o + st * hi - f0 + 1:st]
        r0, width = int(np.ceil((truth - first - o) / st)), pics[0].shape[1]
        x = [float(ball.at(line, (o + st * (r0 + i)) / 240)[0]) for i in range(n + 1)]
        cut = int(round(x[n - 1] + share * (x[n] - x[n - 1])))
        if not 0 < cut < width:
            continue
        a0, a1 = (0, cut) if x[1] > x[0] else (cut, width)
        G, body = [g[:, a0:a1].copy() for g in pics], Kf - [a0, 0]
        C = {d: CANDIDATES(G, lo, H, fps, d) for d in ball.DIFF_MIN}
        row = {"clip": clip, "fps": int(fps), "start": o, "pictures": n}
        for name, m, more in (("old", old, ()), ("new", ball, (body,))):
            m.candidates = lambda frames, f, h, r, diff: C[diff]
            t = m.search(G, lo, body[:, arm], peak, H, fps, *more)
            row[name] = None if t is None else [round(float(first + o + st * ball.release_time(t, body[:, arm], peak, H, fps) - truth) * 1000 / 240, 1),
                                                bool(np.linalg.norm(t["points"][-1] + [a0, 0] - ball.at(line, (o + st * t["rows"][-1]) / 240)) < ON_BALL * H)]
        ball.candidates = CANDIDATES
        out.append(row)
    return out


def count(R):
    good = lambda e: e is not None and abs(e[0]) <= 20 and e[1]
    return {"scenes": len(R), **{n: {"right": sum(good(r[n]) for r in R), "false": sum(r[n] is not None and not good(r[n]) for r in R), "false_but_within_20ms": sum(r[n] is not None and not r[n][1] and abs(r[n][0]) <= 20 for r in R),
                                     "none": sum(r[n] is None for r in R)} for n in ("old", "new")}, "lost": sum(good(r["old"]) and not good(r["new"]) for r in R)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--work", nargs="+", required=True)
    works = ap.parse_args().work
    L = {r["clip"]: float(np.mean(r["labels"])) for f in ("release_eval", "ball_wall_eval") for r in json.loads((DATA / f"{f}.json").read_text())["rows"]}
    clips = sorted(c for c in L if c[:4] in PITCHERS)
    shares = np.random.default_rng(20270103).uniform(0.2, 0.8, (len(clips), len(SCENES)))
    where = {c: next(w for w in works if Path(w, "out", c, "raw_keypoints.npz").exists() and Path(w, "v", c + ".mp4").exists()) for c in clips}
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp, "ball_old.py")
        p.write_text(subprocess.run(["git", "show", f"{OLD}:video_pose/ball.py"], check=True, capture_output=True, text=True).stdout)
        with ProcessPoolExecutor(4) as ex:
            got = list(ex.map(one, [(where[c], c, L[c], p, s) for c, s in zip(clips, shares)]))
    rows = [r for g in got for r in g]
    s = count(rows)
    m = {"1_quarter": s["new"]["false"] <= s["old"]["false"] / 4, "2_false": s["new"]["false"] <= .03 * s["scenes"], "3_lost": s["lost"] <= .02 * s["scenes"]}
    res = {"what": __doc__.split("\n")[0], "answers": "[release from the ball - first frame with a gap between ball and fingers in ms, last point on the ball]; null = no ball found", "source": "TU Delft fastball videos, CC BY-NC 4.0; edges cut by us",
           "clips": sum(bool(g) for g in got), "left_out": [c for c, g in zip(clips, got) if not g], "all": s,
           "by_scene": {f"{f} fps, ball in {n}": count([r for r in rows if r["fps"] == f and r["pictures"] == n]) for f in (120, 240) for n in (1, 2)}, "marks": m,
           "result": "not done" if s["old"]["false"] < 20 else "pass" if all(m.values()) else "fail"}
    (DATA / "ball_body_eval.json").write_text(json.dumps({**res, "rows": rows}, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
