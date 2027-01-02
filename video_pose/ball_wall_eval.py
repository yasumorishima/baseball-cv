"""The ball before a white wall and a ball that leaves the picture at once (ball.py: `leaves_picture`, second difference, `FEW_EARLY_S`): test on TU Delft clips never used for the ball.

Why: on the 55 clips of release_eval.py the ball was missed at 240 fps in 4, all pp08, who throws before white panels and near the edge of the picture: the ball is seen for 3-5 frames and then is outside, too short for
  `is_ball`, and it is faint. Changes: a short path counts if the next frame would be outside the picture and it starts at the hand; a lower difference (12 instead of 18 grey levels) only if nothing was found, and only for such a path out of the picture;
  a path of 3 frames that would leave the hand more than 10 ms before the wrist-speed peak does not count (two such wrong answers at 120 fps, 48 and 60 ms early).
Development, all seen before the rules: those 55 clips, 240 fps found 51 -> 55, largest error 5 -> 9 ms (one clip 1 -> 9); 120 fps right 51 -> 52, none wrong any more (was 2), still three of pp08 missed there.
  OBP 8-camera throw at 360 / 180 / 120 fps (all starting frames): nearer to the truth or equal in all but one of the changed runs (camera 19, 180 fps, same size), e.g. camera 17 at 120 fps 47 -> 17 ms; camera 20 at 360 fps still 48 ms off.
  With the spots on the ball's path taken away an answer was still given in 13 of the 55 clips at 240 fps and in 29 at 120, before and after the change (mostly rests of the ball and the hand): so an answer is no proof that a ball was seen.
  First committed (aaaf65c) with the lower difference for every path: that gave four wrong answers, 40-143 ms off, on OBP cameras 16 and 20, where the body hides the ball. Changed before any test clip was searched.

RULES (committed before the ball was looked for in any test clip; run once):
  Test clips: every TU Delft fastball file (DOI 10.4121/17021966, CC BY-NC 4.0, 240 fps) in which no script of this repository had looked for the ball: 39 files of pp02-11 and the 13 of pp01 used in
    release_offset_eval.py (fb_02-14), 52 in all. Left out: pp04_video_fb_01 and _06, whose release had been looked at, pp06_video_fb_05 and pp09_video_fb_01, which hold no throw. Most had been used for the landing (plant_eval.py), none for the ball. Ten of the eleven people are the development's; pp01 is new.
  Cut: 170 frames before to 130 after the landing (plant_eval.py's label, else by eye from thumbnails). video_pose.py --mode pitch --view side-arm --fps 240.
  Truth: as in release_eval.py: first frame with a visible gap between ball and fingers, two Claude subagents working alone without any estimate; left out if they differ by more than 3 frames or one cannot
    judge. pp01: the labels made for release_offset_eval.py.
  Old = ball.py at commit dff6eb0. "Right" = found and within 20 ms of the truth. 240 fps, and 120 fps (every 2nd picture, from the first one). PASS if all hold:
    1. at 240 fps the new version is right in at least 95 % of the judged clips, at 120 fps in at least 85 %;
    2. at neither rate fewer clips right than with the old version, and at most one clip right with the old one and not with the new one;
    3. none more than 50 ms off at 240 fps, at most one at 120 fps;
    4. the white wall: all judged clips of pp08 (3 files) right at 240 fps.
  Fewer than 40 judged = not done. Passed: in use; failed: ball.py goes back to dff6eb0.
Limits fixed beforehand: one laboratory, arm side only; only three clips before the white wall; labels by Claude; at 120 fps the pictures are thinned, not filmed.

RESULT (run once, 2027-01-02): PASS. 50 judged by both (45 the same frame, the rest one apart), pp04_video_fb_04 and _09 left out: the picture ends before the release.
  240 fps: right 47 -> 49 of 50, largest error 51.5 -> 16.3 ms, one not found. 120 fps: right 45 -> 47, two not within 20 ms (32.5 and -21.7), one not found; none right before and wrong now.
  Only three clips got better: pp08_video_fb_03 (51 ms early -> 1.5), pp11_video_fb_01 (not found -> 2.5 ms) and, at 120 fps, pp04_video_fb_08 (41 ms early -> not found). One moved from 0.8 to 5.4 ms, the others did not change,
  so the test shows that nothing was broken, and the gain itself on these few. All TU Delft clips are used up for the ball now.
  "New" in the numbers = ball.py at commit 2cbdbc0; since then ball_way_eval.py changed the choice of the path (`score` would now use that one).

usage: python video_pose/ball_wall_eval.py detect|sheets|score --work W     # W/v/<clip>.mp4, W/landing.json {clip: frame}; W holds pictures of people: never commit
Output: data/output/video_pose/ball_wall_eval.json
"""
import argparse
import csv
import importlib.util
import json
import subprocess
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import ball
import release_eval as re
import video_pose as vp

OLD, FPS, RATES = "dff6eb0", 240, {240: .95, 120: .85}
OUT = Path("data/output/video_pose/ball_wall_eval.json")


def detect(work):
    """video_pose.py on every clip in landing.json, one at a time; waits for files and landings still to come (39 in all). Does not look for the ball."""
    while True:
        land = json.loads(Path(work, "landing.json").read_text())
        left = [c for c in sorted(land) if not Path(work, "out", c, "summary.json").exists()]
        ready = [c for c in left if Path(work, "v", c + ".mp4").exists()]
        if not left and len(land) >= 39:
            return
        if not ready:
            time.sleep(5)
            continue
        c, t = ready[0], time.time()
        subprocess.run([sys.executable, "video_pose/video_pose.py", "--input", f"{work}/v/{c}.mp4", "--mode", "pitch", "--view", "side-arm", "--fps", str(FPS), "--start",
                        str(max(0, land[c] + re.CUT[0]) / re.FILE_FPS), "--end", str((land[c] + re.CUT[1]) / re.FILE_FPS), "--out", f"{work}/out/{c}"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(len(land) - len(left) + 1, c, f"{time.time() - t:.0f} s", flush=True)


def old_ball(work):
    p = Path(work, "ball_old.py")
    spec = importlib.util.spec_from_file_location("ball_old", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def estimates(a):
    """{rate: (old, new)}: release from the ball in file frames, None = no ball."""
    import cv2
    work, clip = a
    cv2.setNumThreads(1)
    warnings.simplefilter("ignore", RuntimeWarning)
    (K, S, first), old, res = re.load(work, clip), old_ball(work), {}
    for step in (1, 2):
        fps = FPS / step
        Kf, _, info = vp.analyse(K[::step], S[::step], fps, "pitch", "side-arm")
        peak, H, wrist = info["events"]["wrist_peak"], ball.body_height_px(Kf), Kf[:, 9 if info["active_arm"] == "left" else 10]
        k = max(1, int(round(ball.LAG_S * fps)))
        lo, hi = max(0, int(peak + ball.WINDOW_S[0] * fps) - k), min(len(Kf) - 1, int(np.ceil(peak + ball.WINDOW_S[1] * fps)) + k)
        pics = list(vp.read_frames(cv2.VideoCapture(str(Path(work, "v", clip + ".mp4"))), first + step * lo, first + step * hi))[::step]
        t = old.track(old.candidates(pics, lo, H, fps), wrist, peak, H, fps), ball.search(pics, lo, wrist, peak, H, fps)
        res[FPS // step] = [None if x is None else first + step * ball.release_time(x, wrist, peak, H, fps) for x in t]
    return res


def score(work):
    Path(work, "ball_old.py").write_text(subprocess.run(["git", "show", f"{OLD}:video_pose/ball.py"], check=True, capture_output=True, text=True).stdout)
    key = json.loads(Path(work, "key.json").read_text())
    L = [{r["case"]: r for r in csv.DictReader(open(Path(work, f"labels_{q}.csv")))} for q in "AB"]
    truth, out = {r["clip"]: r["labels"] for r in json.loads(Path("data/output/video_pose/release_offset_eval.json").read_text())["rows"]}, []
    for case, (clip, shift) in key.items():
        lab = [float(q[case]["release_frame"]) + shift for q in L if q.get(case, {}).get("release_frame")]
        if len(lab) < 2 or abs(lab[0] - lab[1]) > 3:
            out.append({"clip": clip, "labels": lab, "notes": [q.get(case, {}).get("note") for q in L]})
        else:
            truth[clip] = lab
    clips, rows = sorted(truth), []
    with ProcessPoolExecutor(3) as ex:
        for c, e in zip(clips, ex.map(estimates, [(work, c) for c in clips])):
            rows.append({"clip": c, "labels": truth[c], **{f"{f}fps": {n: None if v is None else round(float(v - np.mean(truth[c])) * 1000 / FPS, 1) for n, v in zip(("old", "new"), e[f])} for f in RATES}})
            print(rows[-1], flush=True)
    res = {"what": __doc__.split("\n")[0], "error": "release from the ball - first frame with a gap between ball and fingers, ms; null = no ball found", "source": "TU Delft fastball videos, CC BY-NC 4.0",
           "judged": len(rows), "left_out": out}
    ok, right = [], lambda v: v is not None and abs(v) <= 20
    for f, need in RATES.items():
        R = [r[f"{f}fps"] for r in rows]
        s = {n: {"found": sum(r[n] is not None for r in R), "right": sum(right(r[n]) for r in R), **re.stat([r[n] for r in R if r[n] is not None])} for n in ("old", "new")}
        lost = [r["clip"] for r in rows if right(r[f"{f}fps"]["old"]) and not right(r[f"{f}fps"]["new"])]
        m = {"1_right": s["new"]["right"] >= need * len(rows), "2_none_lost": s["new"]["right"] >= s["old"]["right"] and len(lost) <= 1, "3_far_off": s["new"].get("over_50ms", 0) <= (f < 240)}
        if f == 240:
            m["4_white_wall"] = all(right(r["240fps"]["new"]) for r in rows if r["clip"].startswith("pp08"))
        res[f"{f}fps"] = {**s, "lost": lost, "marks": m}
        ok += m.values()
    res["result"] = "not done" if len(rows) < 40 else "pass" if all(ok) else "fail"
    OUT.write_text(json.dumps({**res, "rows": rows}, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("part", choices=["detect", "sheets", "score"])
    ap.add_argument("--work", required=True)
    a = ap.parse_args()
    warnings.simplefilter("ignore", RuntimeWarning)
    if a.part == "sheets":
        re.sheets(a.work, sorted(json.loads(Path(a.work, "landing.json").read_text())), 20270102)
    else:
        {"detect": detect, "score": score}[a.part](a.work)
