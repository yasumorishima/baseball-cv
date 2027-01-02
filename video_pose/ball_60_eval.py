"""The ball at 60 fps (an ordinary phone video): ball.py with MIN_FPS 55 instead of 100, otherwise unchanged.

Why: below 100 fps the ball was not looked for, because body parts were taken for it. `same_way`, `two_pictures` and `on_body` (2027-01-02) took most of those answers away.
Changed for it: `too_late`, below 100 fps no release later than 0.05 s after the wrist-speed peak. Nothing changes at 100 fps and more.
Development (seen before the rules), 49 clips of pp01, pp03, pp05, pp08, pp11: 4 starting pictures each. Sharp: right 164 of 196, false 0, nothing else (32 none, mostly the ball in one picture), 90 % of the
  right ones within 5 ms; blur: right 47, on the ball but 20-26 ms off 4, none 145; removed: 0 answers of 392. Before `too_late` one blurred answer was 88 ms late.
OBP 8-camera throw at 60 fps, 6 starting pictures, whole and with the picture cut 0.1-0.7 body heights beyond the hand: whole pictures 35 answers of 47, 27 within 20 ms, the rest 20-36 ms (six of eight from
  camera 20, diagonally behind); cut: 130 of 386, none more than 36 ms off. Before `too_late` camera 19 gave one answer 156 ms late.
  iPhone throw, every 3rd picture (67 fps), 3 starts: within 1 ms of the answer at 200 fps.

RULES (committed before the test; run once):
  Test: pp02, pp04, pp06, pp07, pp09, pp10, all judged clips with a ball at 240 fps, every 4th picture, from each of the 4 starting pictures. These throws were used for earlier rules at 240 / 120 fps, never looked at with 60.
    sharp = single pictures (short shutter, as outdoors in the sun). blur = mean of 4 pictures in a row (shutter open all the time; the mean leaves gaps in the streak, so it is only a rough stand-in for a long shutter).
    removed = the spots within 0.12 body heights of the ball's path taken out of the list: nothing should be answered.
  Truth: the labels; the ball's path found at 240 fps. "Right" = within 20 ms and the last point within 0.12 body heights of the path; "false" = every other answer. For comparison: the release from the wrist speed on the same pictures (used when no ball is found).
  PASS if all hold: 1. sharp: right in at least 75 %; 2. sharp: false in at most 3 %; 3. blur: not on the ball or more than 35 ms off in at most 3 % (fixed after the development, where 4 blurred answers were on the ball and 20-26 ms off; how often it is found has no mark); 4. removed (sharp and blur together): an answer in at most 2 %.
  Passed: MIN_FPS = 55 is used. Failed: back to 100.

RESULT (run once, 2027-01-02): FAILED mark 3 (8 of 220 = 3.6 %). ball.py is back to 100 fps and has no `too_late` any more: to run this again take commit f242aac.
  Looked at afterwards: 4 of the 8 are body parts (belly, shin, shoe of the back leg), 4 are the ball itself: one of its four images in the mean, 0.12-0.15 body heights from the
  mean moment but 0.01-0.04 from that image. The count stays as it was fixed.

usage: python video_pose/ball_60_eval.py --work W [W2 ...]     # folders of release_eval.py and ball_wall_eval.py (v/, out/); pictures of people: never commit
Output: data/output/video_pose/ball_60_eval.json
"""
import argparse
import json
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import ball
import release_eval as re
import video_pose as vp
from ball_body_eval import CANDIDATES, ON_BALL
from ball_two_eval import PITCHERS, window

DATA, FPS = Path("data/output/video_pose"), 60


def one(a):
    """Rows {clip, start, mode, wrist_ms, ball, removed}: answers as [error in ms, on the ball] or null; an empty list if there is no ball at 240 fps."""
    import cv2
    work, clip, truth = a
    cv2.setNumThreads(1)
    warnings.simplefilter("ignore", RuntimeWarning)
    K, S, first = re.load(work, clip)
    video, out = str(Path(work, "v", clip + ".mp4")), []

    def pose(o, st):
        Kf, _, info = vp.analyse(K[o::st], S[o::st], 240 / st, "pitch", "side-arm")
        return Kf, info["events"]["wrist_peak"], info["events"]["release_or_contact"], ball.body_height_px(Kf), 9 if info["active_arm"] == "left" else 10
    Kf, peak, _, H, arm = pose(0, 1)
    lo, hi = window(peak, len(Kf), 240)
    ref = ball.search(list(vp.read_frames(cv2.VideoCapture(video), first + lo, first + hi)), lo, Kf[:, arm], peak, H, 240, Kf)
    if ref is None:
        return []
    line = np.polyfit(ref["rows"][:12] / 240, ref["points"][:12], 1)
    for o in range(4):
        Kf, peak, wrist_release, H, arm = pose(o, 4)
        w = Kf[:, arm]
        lo, hi = window(peak, len(Kf), FPS)
        raw = list(vp.read_frames(cv2.VideoCapture(video), first + o + 4 * lo, first + o + 4 * hi + 3))
        for mode, shift in (("sharp", 0), ("blur", 1.5)):  # a mean of 4 pictures shows their middle
            pics = raw[::4] if mode == "sharp" else [np.mean(raw[i:i + 4], 0).round().astype(np.uint8) for i in range(0, len(raw) - 3, 4)]
            where = lambda r: ball.at(line, (o + 4 * np.asarray(r) + shift) / 240)
            C = {d: CANDIDATES(pics, lo, H, FPS, d) for d in ball.DIFF_MIN}
            gone = {d: {r: x[np.linalg.norm(x[:, :2] - where(r), axis=1) > ON_BALL * H] for r, x in c.items()} for d, c in C.items()}
            row = {"clip": clip, "start": o, "mode": mode, "wrist_ms": round(float(first + o + 4 * wrist_release - truth) * 1000 / 240, 1)}
            for name, c in (("ball", C), ("removed", gone)):
                ball.candidates = lambda frames, f, h, fps, diff: c[diff]
                t = ball.search(pics, lo, w, peak, H, FPS, Kf)
                row[name] = None if t is None else [round(float(first + o + 4 * ball.release_time(t, w, peak, H, FPS) + shift - truth) * 1000 / 240, 1),
                                                    bool(np.linalg.norm(t["points"][-1] - where(t["rows"][-1])) < ON_BALL * H)]
            ball.candidates = CANDIDATES
            out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--work", nargs="+", required=True)
    works = ap.parse_args().work
    L = {r["clip"]: float(np.mean(r["labels"])) for f in ("release_eval", "ball_wall_eval") for r in json.loads((DATA / f"{f}.json").read_text())["rows"]}
    clips = sorted(c for c in L if c[:4] in PITCHERS)
    where = {c: next(w for w in works if Path(w, "out", c, "raw_keypoints.npz").exists() and Path(w, "v", c + ".mp4").exists()) for c in clips}
    with ProcessPoolExecutor(4) as ex:
        got = list(ex.map(one, [(where[c], c, L[c]) for c in clips]))
    rows = [r for g in got for r in g]
    good = lambda e: e is not None and abs(e[0]) <= 20 and e[1]
    s = {}
    for mode in ("sharp", "blur"):
        R = [r for r in rows if r["mode"] == mode]
        ok = [abs(r["ball"][0]) for r in R if good(r["ball"])]
        s[mode] = {"scenes": len(R), "right": sum(good(r["ball"]) for r in R), "false": sum(r["ball"] is not None and not good(r["ball"]) for r in R), "bad": sum(r["ball"] is not None and (not r["ball"][1] or abs(r["ball"][0]) > 35) for r in R), "none": sum(r["ball"] is None for r in R),
                   "removed_answers": sum(r["removed"] is not None for r in R), "p90_abs_ms_of_right": round(float(np.percentile(ok, 90)), 1) if ok else None,
                   "wrist_within_20ms": sum(abs(r["wrist_ms"]) <= 20 for r in R), "wrist_p90_abs_ms": round(float(np.percentile([abs(r["wrist_ms"]) for r in R], 90)), 1)}
    a, b = s["sharp"], s["blur"]
    m = {"1_right": a["right"] >= .75 * a["scenes"], "2_false": a["false"] <= .03 * a["scenes"], "3_blur_false": b["bad"] <= .03 * b["scenes"],
         "4_removed": a["removed_answers"] + b["removed_answers"] <= .02 * (a["scenes"] + b["scenes"])}
    by = {q: [sum(good(r["ball"]) for r in rows if r["mode"] == "sharp" and r["clip"][:4] == q), sum(r["mode"] == "sharp" and r["clip"][:4] == q for r in rows)] for q in PITCHERS}
    res = {"what": __doc__.split("\n")[0], "answers": "[release - first frame with a gap between ball and fingers in ms, last point on the ball]; null = no ball found", "source": "TU Delft fastball videos, CC BY-NC 4.0; every 4th picture",
           "clips": sum(bool(g) for g in got), "left_out": [c for c, g in zip(clips, got) if not g], **s, "right_sharp_by_pitcher": by, "marks": m, "result": "pass" if all(m.values()) else "fail"}
    (DATA / "ball_60_eval.json").write_text(json.dumps({**res, "rows": rows}, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
