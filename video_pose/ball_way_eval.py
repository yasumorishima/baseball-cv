"""Choosing the ball's path at 120 fps: paths that go the way the hand goes come first (ball.py: `same_way`).

Why: at 120 fps the ball was often among the spots, but a part of the trunk or the legs that swings back and down after the release was taken, because it travelled further in the picture.
Development, all seen before the rules: the 105 judged TU Delft clips of release_eval.py and ball_wall_eval.py at 240 fps and at 120 fps from the FIRST picture on: 240 fps largest error 16 -> 9 ms (right 104 of 105 both);
  120 fps right (within 20 ms) 99 -> 101 of 105, the two wrong answers gone, 94 -> 100 within 10 ms; four clips without an answer stay so (the ball is seen in two pictures only). The same for every limit
  of the cosine between 0 and 0.7. OBP 8-camera throw at 360 / 180 / 120 fps, all starting pictures (48 runs): no answer changed.
  First idea, forbidding the other paths, lost the ball in two of those cameras where it was right, so they only come second.

RULES (committed before the test; run once):
  Test: the same clips at 120 fps from the SECOND picture on. None of these pictures was used at 120 fps, except for the 8 clips looked at from both starts when the cause was searched, which are left out: 97.
    The SAME throws as the development, so this is weaker than a test on new people: it shows whether the choice also holds on other pictures, not on other pitchers.
  Truth: the labels in the two result files. Old = ball.py at commit 7344d03. "Right" = found and within 20 ms, "wrong" = found and further off.
  PASS if all hold: 1. right in at least 95 % with the new version; 2. at most one clip right before and not now; 3. wrong answers at most half as many as before. Fewer than 2 wrong before = mark 3 not testable, then "not done".
  Passed: stays in use. Failed: ball.py goes back to 7344d03.

RESULT (run once, 2027-01-02): PASS. Right 93 -> 95 of 97, wrong 2 -> 0 (pp11_video_fb_01 77 ms late, pp05_video_fb_05 21 ms late before), largest error 77 -> 10 ms, two without an answer before and after (pp08_video_fb_03 and _15, white wall),
  none lost. Seven answers changed: five nearer, two further off (7 -> 9 and 1 -> 10 ms). The gain is one or two clips in a hundred; not shown on new pitchers.
  The OBP decisions and the iPhone throw are identical to those of 7344d03.
  "New" = ball.py at commit e809c9f; since then ball_two_eval.py added balls seen in two pictures only.

usage: python video_pose/ball_way_eval.py --work W [W2 ...]     # folders of release_eval.py and ball_wall_eval.py (v/, out/); pictures of people: never commit
Output: data/output/video_pose/ball_way_eval.json
"""
import argparse
import importlib.util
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

OLD, FPS = "7344d03", 120
SEEN = ["pp03_video_fb_04_fc", "pp03_video_fb_13_fc", "pp04_video_fb_08_fc", "pp05_video_fb_04_fc", "pp08_video_fb_01_fc", "pp08_video_fb_05_fc", "pp08_video_fb_11_fc", "pp11_video_fb_13_fc"]
DATA = Path("data/output/video_pose")


def old_ball(path):
    spec = importlib.util.spec_from_file_location("ball_old", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def one(a):
    """Error in ms of the old and the new version, None = no ball."""
    import cv2
    work, clip, truth, old_path = a
    cv2.setNumThreads(1)
    warnings.simplefilter("ignore", RuntimeWarning)
    K, S, first = re.load(work, clip)
    Kf, _, info = vp.analyse(K[1::2], S[1::2], FPS, "pitch", "side-arm")
    peak, H, wrist = info["events"]["wrist_peak"], ball.body_height_px(Kf), Kf[:, 9 if info["active_arm"] == "left" else 10]
    k = max(1, int(round(ball.LAG_S * FPS)))
    lo, hi = max(0, int(peak + ball.WINDOW_S[0] * FPS) - k), min(len(Kf) - 1, int(np.ceil(peak + ball.WINDOW_S[1] * FPS)) + k)
    pics = list(vp.read_frames(cv2.VideoCapture(str(Path(work, "v", clip + ".mp4"))), first + 1 + 2 * lo, first + 1 + 2 * hi))[::2]
    t = [m.search(pics, lo, wrist, peak, H, FPS) for m in (old_ball(old_path), ball)]
    return [None if x is None else round(float(first + 1 + 2 * ball.release_time(x, wrist, peak, H, FPS) - truth) * 1000 / 240, 1) for x in t]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--work", nargs="+", required=True)
    works = ap.parse_args().work
    L = {r["clip"]: float(np.mean(r["labels"])) for f in ("release_eval", "ball_wall_eval") for r in json.loads((DATA / f"{f}.json").read_text())["rows"]}
    clips = sorted(set(L) - set(SEEN))
    where = {c: next(w for w in works if Path(w, "out", c, "raw_keypoints.npz").exists() and Path(w, "v", c + ".mp4").exists()) for c in clips}
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp, "ball_old.py")
        p.write_text(subprocess.run(["git", "show", f"{OLD}:video_pose/ball.py"], check=True, capture_output=True, text=True).stdout)
        with ProcessPoolExecutor(4) as ex:
            rows = [{"clip": c, "old_ms": e[0], "new_ms": e[1]} for c, e in zip(clips, ex.map(one, [(where[c], c, L[c], p) for c in clips]))]
    right, wrong = (lambda v: v is not None and abs(v) <= 20), (lambda v: v is not None and abs(v) > 20)
    s = {n: {"found": sum(r[f"{n}_ms"] is not None for r in rows), "right": sum(right(r[f"{n}_ms"]) for r in rows), "wrong": sum(wrong(r[f"{n}_ms"]) for r in rows),
             **re.stat([r[f"{n}_ms"] for r in rows if r[f"{n}_ms"] is not None])} for n in ("old", "new")}
    lost = [r["clip"] for r in rows if right(r["old_ms"]) and not right(r["new_ms"])]
    m = {"1_right": s["new"]["right"] >= .95 * len(rows), "2_none_lost": len(lost) <= 1, "3_fewer_wrong": s["new"]["wrong"] <= s["old"]["wrong"] / 2}
    res = {"what": __doc__.split("\n")[0], "error": "release from the ball - first frame with a gap between ball and fingers, ms; null = no ball found", "source": "TU Delft fastball videos, CC BY-NC 4.0",
           "clips": len(rows), **s, "lost": lost, "marks": m, "result": "not done" if s["old"]["wrong"] < 2 else "pass" if all(m.values()) else "fail"}
    (DATA / "ball_way_eval.json").write_text(json.dumps({**res, "rows": rows}, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    print([r for r in rows if r["old_ms"] != r["new_ms"] or not right(r["new_ms"])])


if __name__ == "__main__":
    main()
