"""Is the release taken from the ball (ball.py, --ball) within the 0.02 s the replay page states, on clips it has never seen?

Clips: TU Delft fastball videos (DOI 10.4121/17021966, CC BY-NC 4.0; 240 fps saved as 25): the 62 judged clips of foot_plant_eval.py, 10 pitchers. They were used there for the landing
  and for the choice of the throwing arm; the ball and the release were never looked for or labelled in them. None is among the 19 development or the 20 test clips of ball_eval.py.
  pp04_video_fb_06 (left out there) serves to look at the labelling pictures and is not scored.

RULES (committed before the ball was looked for in, or a release labelled on, any of the 62 clips; run once):
  Code: video_pose.py --mode pitch --fps 240 --ball with the view, as committed with this file, on the file frames 170 before to 130 after the landing labelled on 2026-12-26 (a user's cut).
  Truth = first frame with a visible gap between ball and fingers, from two Claude subagents who label on their own, without any estimate, from numbered crops around the throwing hand (every frame,
    48 frames, random start and frame numbers). Used: the mean of the two; a clip where they differ by more than 3 frames (12.5 ms) or one cannot judge is left out and counted. If the crops follow
    the wrong hand the clip counts as not found.
  Test 1, 240 fps. PASS if all hold:
    1. ball found in at least 80 % of the judged clips;
    2. at least 90 % of the found releases within 20 ms of the truth (`BALL_ERR` in replay_facts.py);
    3. at most one found release more than 50 ms off;
    4. median absolute error smaller than that of the wrist-speed peak on the same clips.
  Test 2, 120 fps (every 2nd frame of the pictures and of the keypoints), its own verdict, same four marks with 70 % in mark 1. ball.py allows 100+ fps but was never tested below 240.
  Fewer than 40 judged clips = not done. Also reported, not marks: per view and per pitcher, and how far the two labels are apart.
Limits fixed beforehand: the same 10 pitchers as in earlier checks, so nothing about other people; arm side only, no clip from the glove side; labels by Claude, not by a person; 2D wrists (no --body3d);
  a phone at 120 fps may have a longer exposure than these pictures.

RESULT (run once, 2027-01-02): test 1 (240 fps) PASS, test 2 (120 fps) PASS. 55 clips judged by both (45 the same frame, 10 one frame apart), 7 left out.
  240 fps: found 51 of 55, median absolute error 1.0 ms, largest 5.0 (wrist peak 20.8 and 25.0). 120 fps: found 53, median 0.8, 51 within 20 ms, two 48 and 60 ms early.
  By the rule on crops, pp07_video_fb_13 (wrist peak after the throw, hand hidden, ball not found) counts as not found; `score` leaves it out instead. With it 51 and 53 of 56: same verdicts.
  The misses and both early ones belong to one pitcher (pp08, white panels behind the hand: 3 of 7 found at 240 fps). Six clips of pp11 (bright ceiling) were judged by one labeller only.
CORRECTION (2027-01-02): the clips of pp05-11 were run and first scored with the view home45-arm. Measured afterwards (InstantHMR, stride against the camera, at the landing) all 62 clips are filmed
  from 75-103 deg, i.e. side-arm. `view` now says so and `score` was run again: everything about the ball, the wrist peak and the marks is identical (none uses the view); only the release shown
  without a ball changed, from a median 40 ms early to 12.5 ms early. The sentence "33-50 ms early from diagonally in front" published for an hour was this mistake, not a fault of the offset.

The numbers are those of ball.py at commit dff6eb0. The newer rules (ball_wall_eval.py) were made on these 55 clips: 55 found at 240 fps, 52 right and none wrong at 120.

usage: python video_pose/release_eval.py detect|sheets|score --work W     # W holds pictures of people: never commit
  W/v/<clip>.mp4; labels W/labels_A.csv, _B.csv (case,release_frame,confidence,note)
Output: data/output/video_pose/release_eval.json (numbers only).
"""
import argparse
import csv
import json
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np

import ball
import video_pose as vp

FPS, FILE_FPS, LOOK = 240, 25, "pp04_video_fb_06_fc"
SOLE = Path("data/output/video_pose/foot_plant_eval.json")
OUT = Path("data/output/video_pose/release_eval.json")
CUT, BEFORE, N = (-170, 130), 20, 48


def view(clip):
    return "side-arm"  # all 62: the camera stands 75-103 deg from the throw (until 2027-01-02 pp05-11 were called home45-arm by mistake, see CORRECTION)


def soles():
    return {r["clip"]: int(round(np.mean(r["sole_labels"]))) for r in json.loads(SOLE.read_text())["rows"]}


def detect(work):
    """video_pose.py on every clip, one at a time; waits for files still being downloaded. Prints no result."""
    todo = soles()
    while True:
        left = [c for c in todo if not Path(work, "out", c, "summary.json").exists()]
        ready = [c for c in left if Path(work, "v", c + ".mp4").exists()]
        if not left:
            return
        if not ready:
            time.sleep(10)
            continue
        c, a = ready[0], max(0, todo[ready[0]] + CUT[0])
        t = time.time()
        subprocess.run([sys.executable, "video_pose/video_pose.py", "--input", f"{work}/v/{c}.mp4", "--mode", "pitch", "--view", view(c), "--fps", str(FPS), "--ball",
                        "--start", str(a / FILE_FPS), "--end", str((todo[c] + CUT[1]) / FILE_FPS), "--out", f"{work}/out/{c}"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(len(todo) - len(left) + 1, c, f"{time.time() - t:.0f} s", flush=True)


def load(work, clip):
    z = np.load(Path(work, "out", clip, "raw_keypoints.npz"))
    return z["keypoints"].astype(float), z["scores"].astype(float), int(z["first"])


def estimate(work, clip, step):
    """(release from the ball or None, wrist-speed peak, release as shown without the ball) in file frames."""
    K, S, first = load(work, clip)
    Kf, _, info = vp.analyse(K[::step], S[::step], FPS / step, "pitch", view(clip))
    peak, fps, f = info["events"]["wrist_peak"], FPS / step, lambda r: None if r is None else first + step * r
    k, H, wrist = max(1, int(round(ball.LAG_S * fps))), ball.body_height_px(Kf), Kf[:, 9 if info["active_arm"] == "left" else 10]
    a, b = max(0, int(peak + ball.WINDOW_S[0] * fps) - k), min(len(Kf) - 1, int(np.ceil(peak + ball.WINDOW_S[1] * fps)) + k)
    import cv2
    pics = list(vp.read_frames(cv2.VideoCapture(str(Path(work, "v", clip + ".mp4"))), first + step * a, first + step * b))[::step]
    tr = ball.track(ball.candidates(pics, a, H, fps), wrist, peak, H, fps)  # = ball.find, on thinned pictures
    return f(None if tr is None else ball.release_time(tr, wrist, peak, H, fps)), f(peak), f(info["events"]["release_or_contact"])


def sheets(work, names, seed):
    """Numbered crops that follow the throwing hand, 48 per clip on three sheets; case numbers in random order."""
    import cv2
    pics = Path(work, "pics")
    pics.mkdir(exist_ok=True)
    key = {}
    for k, i in enumerate(np.random.default_rng(seed).permutation(len(names))):
        clip, r = names[i], np.random.default_rng([seed, k])
        K, S, first = load(work, clip)
        Kf, _, info = vp.analyse(K, S, FPS, "pitch", view(clip))
        w = Kf[:, 9 if info["active_arm"] == "left" else 10]
        h = int(ball.body_height_px(Kf) * .26)
        row, offset, tiles = int(info["events"]["wrist_peak"]) - BEFORE - int(r.integers(0, 12)), int(r.integers(100, 900)), []
        for j, img in enumerate(vp.read_frames(cv2.VideoCapture(str(Path(work, "v", clip + ".mp4"))), first + row, first + row + N - 1)):
            x, y = (w[min(row + j, len(w) - 1)]).astype(int) + h
            t = cv2.resize(cv2.copyMakeBorder(img, h, h, h, h, cv2.BORDER_CONSTANT)[y - h:y + h, x - h:x + h], (380, 380), interpolation=cv2.INTER_CUBIC)
            for colour, width in (((0, 0, 0), 4), ((0, 255, 255), 2)):
                cv2.putText(t, str(offset + j), (5, 24), 0, .75, colour, width)
            tiles.append(t)
        tiles += [np.zeros((380, 380, 3), np.uint8)] * (N - len(tiles))
        for p in range(3):
            cv2.imwrite(str(pics / f"case{k:02d}_{'abc'[p]}.jpg"), np.vstack([np.hstack(tiles[p * 16 + 4 * q:p * 16 + 4 * q + 4]) for q in range(4)]), [1, 92])
        key[f"case{k:02d}"] = [clip, first + row - offset]
    Path(work, "key.json").write_text(json.dumps(key, indent=1))
    print(len(key), "clips")


def stat(e):
    e = np.array(e, float)
    return {"n": 0} if not len(e) else {
        "n": len(e), "median_ms": round(float(np.median(e)), 1), "median_abs_ms": round(float(np.median(abs(e))), 1), "p90_abs_ms": round(float(np.percentile(abs(e), 90)), 1),
        "max_abs_ms": round(float(max(abs(e))), 1), "within_20ms": round(float(np.mean(abs(e) <= 20)), 3), "over_50ms": int((abs(e) > 50).sum())}


def score(work):
    key = json.loads(Path(work, "key.json").read_text())
    L = [{r["case"]: r for r in csv.DictReader(open(Path(work, f"labels_{q}.csv")))} for q in "AB"]
    rows, out = [], []
    for case, (clip, shift) in sorted(key.items(), key=lambda x: x[1][0]):
        lab = [float(q[case]["release_frame"]) + shift for q in L if q.get(case, {}).get("release_frame")]
        if len(lab) < 2 or abs(lab[0] - lab[1]) > 3:
            out.append({"clip": clip, "why": "not judged by both" if len(lab) < 2 else f"labels differ by {abs(lab[0] - lab[1]):.0f} frames",
                        "notes": [q.get(case, {}).get("note") for q in L]})
            continue
        r = {"clip": clip, "view": view(clip), "labels": lab}
        for step in (1, 2):
            for name, v in zip(("ball", "wrist_peak", "shown_without_ball"), estimate(work, clip, step)):
                r[f"{name}_{FPS // step}fps_ms"] = None if v is None else round((v - np.mean(lab)) * 1000 / FPS, 1)
        rows.append(r)
    res = {"what": __doc__.split("\n")[0], "error": "estimate - first frame with a gap between ball and fingers, ms", "source": "TU Delft fastball videos, CC BY-NC 4.0",
           "judged": len(rows), "left_out": out, "labels_apart_frames": {str(d): sum(abs(r["labels"][0] - r["labels"][1]) == d for r in rows) for d in range(4)}}
    for name, fps, need in (("test_1_240fps", 240, .8), ("test_2_120fps", 120, .7)):
        def part(rr):
            got = [r for r in rr if r[f"ball_{fps}fps_ms"] is not None]
            return {"clips": len(rr), "found": len(got), "ball": stat([r[f"ball_{fps}fps_ms"] for r in got]),
                    **{k: stat([r[f"{k}_{fps}fps_ms"] for r in got]) for k in ("wrist_peak", "shown_without_ball")}}
        t = part(rows)
        b = t["ball"]
        t["marks"] = marks = {"1_found": t["found"] >= need * len(rows), "2_within_20ms": b.get("within_20ms", 0) >= .9, "3_far_off": b.get("over_50ms", 99) <= 1,
                              "4_better_than_wrist": bool(b["n"]) and b["median_abs_ms"] < t["wrist_peak"]["median_abs_ms"]}
        t["result"] = "not done" if len(rows) < 40 else "pass" if all(marks.values()) else "fail"
        t["views"] = {v: part([r for r in rows if r["view"] == v]) for v in sorted({r["view"] for r in rows})}
        t["pitchers"] = {p: part([r for r in rows if r["clip"][:4] == p]) for p in sorted({r["clip"][:4] for r in rows})}
        res[name] = t
    res["rows"] = rows
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: ({a: b for a, b in v.items() if a != "pitchers"} if isinstance(v, dict) else v) for k, v in res.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("part", choices=["detect", "sheets", "look", "score"])
    ap.add_argument("--work", required=True)
    a = ap.parse_args()
    warnings.simplefilter("ignore", RuntimeWarning)
    if a.part == "sheets":
        sheets(a.work, sorted(soles()), 20270101)
    elif a.part == "look":
        sheets(a.work, [LOOK], 1)
    else:
        {"detect": detect, "score": score}[a.part](a.work)
