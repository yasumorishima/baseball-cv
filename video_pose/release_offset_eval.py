"""Release from the wrist speed, seen from the throwing-arm side at 100+ fps: -20.8 ms instead of the motion-capture offset -8.4 ms (RELEASE_OFFSET_MS, "side-arm")?

Why: the release shown without a ball = wrist peak - offset. On real video the first visible gap between ball and fingers came a median 20.8 ms after the peak on the 55 clips of
  release_eval.py (each of the 10 pitchers 17-25 ms), and motion capture (BR_time, 60 fps, 50 pitchers) says 8.4 ms, so the release shown was a median 12.5 ms early.
Development, all seen before the rules: those 55 clips, 240 fps median absolute error 12.5 -> 2.1 ms, largest 20.9 -> 8.4; the 20 clips of ball_eval.py 12.5 -> 4.1 (same pitchers); OBP 8-camera throw, camera 21,
  median of the starting frames at 360 / 180 / 120 fps: old -11 / -10 / -3, new +1 / +3 / +10 ms, so at 120 fps it is worse there; iPhone throw (200 fps) -15 before, about -3 after.

RULES (committed before any of the test clips was opened; run once):
  Test clips: all TU Delft fastball files pp01_video_fb_*_fc but fb_01 (DOI 10.4121/17021966, CC BY-NC 4.0; 240 fps). pp01 was left out of every earlier test because the picture is out of focus; of this pitcher
    only fb_01 has been looked at (throwing-arm side). A new person, but one person and one camera place.
  Cut: the landing is taken by eye from thumbnails of the whole clip (about +-20 frames), 170 frames before to 130 after it. video_pose.py --mode pitch --view side-arm --fps 240.
  Truth: as in release_eval.py: first frame with a visible gap between ball and fingers, two Claude subagents working alone without any estimate; left out if they differ by more than 3 frames or one cannot judge.
  PASS if all hold, at 240 fps and again at 120 fps (every 2nd frame of the keypoints, both starting frames):
    1. median absolute error smaller with -20.8 than with -8.4;
    2. at least 90 % of the clips within 20 ms with -20.8;
    3. none more than 40 ms off (WRIST_ERR in replay_facts.py).
  Fewer than 8 judged clips = not done. Passed: in use for side-arm at 100+ fps, nothing else changes (other views and lower rates have no such real video).
Limits fixed beforehand: one throwing direction (arm side); labels by Claude; people of two labs; at 120 fps the pictures are thinned, not filmed.

RESULT (run once, 2027-01-02): FAIL, so the offset stays -8.4 ms. 13 clips, both labellers judged all (12 the same frame, one a frame apart).
  240 fps: median absolute error 8.3 -> 4.2 ms, all marks hold. 120 fps: 4.2 and 4.2 ms, mark 1 (smaller) not met. Largest error with either, at either rate: 12.5 ms.
  This pitcher lets go 12.5-16.7 ms after the wrist peak at 240 fps, the other ten a median 17-25: -20.8 is too much for him and -8.4 too little. pp01 is used up now.

usage: python video_pose/release_offset_eval.py detect|sheets|score --work W       # W/v/<clip>.mp4, W/landing.json {clip: frame}; W holds pictures of people: never commit
Output: data/output/video_pose/release_offset_eval.json
"""
import argparse
import csv
import json
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np

import release_eval as re
import video_pose as vp

OLD, NEW, FPS = -8.4, -20.8, 240
OUT = Path("data/output/video_pose/release_offset_eval.json")


def detect(work):
    for c, f in sorted(json.loads(Path(work, "landing.json").read_text()).items()):
        if not Path(work, "out", c, "summary.json").exists():
            subprocess.run([sys.executable, "video_pose/video_pose.py", "--input", f"{work}/v/{c}.mp4", "--mode", "pitch", "--view", "side-arm", "--fps", str(FPS), "--start",
                            str(max(0, f + re.CUT[0]) / re.FILE_FPS), "--end", str((f + re.CUT[1]) / re.FILE_FPS), "--out", f"{work}/out/{c}"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(c, flush=True)


def shown(peak, fps, offset):
    return peak - int(round(offset / 1000 * fps))  # = video_pose.pitch_release


def score(work):
    key = json.loads(Path(work, "key.json").read_text())
    L = [{r["case"]: r for r in csv.DictReader(open(Path(work, f"labels_{q}.csv")))} for q in "AB"]
    rows, out = [], []
    for case, (clip, shift) in sorted(key.items(), key=lambda x: x[1][0]):
        lab = [float(q[case]["release_frame"]) + shift for q in L if q.get(case, {}).get("release_frame")]
        if len(lab) < 2 or abs(lab[0] - lab[1]) > 3:
            out.append({"clip": clip, "labels": lab, "notes": [q.get(case, {}).get("note") for q in L]})
            continue
        K, S, first = re.load(work, clip)
        r = {"clip": clip, "labels": lab}
        for step in (1, 2):
            fps, e = FPS / step, {"old": [], "new": []}
            for o in range(step):
                peak = int(vp.analyse(K[o::step], S[o::step], fps, "pitch", "side-arm")[2]["events"]["wrist_peak"])
                for n, off in (("old", OLD), ("new", NEW)):
                    e[n].append(round((first + o + step * shown(peak, fps, off) - np.mean(lab)) * 1000 / FPS, 1))
            r[f"{fps:.0f}fps"] = e
        rows.append(r)
    res = {"what": __doc__.split("\n")[0], "error": "release shown without a ball - first frame with a gap between ball and fingers, ms", "source": "TU Delft fastball videos, CC BY-NC 4.0",
           "judged": len(rows), "left_out": out}
    ok = []
    for fps in ("240fps", "120fps"):
        s = {n: re.stat([x for r in rows for x in r[fps][n]]) for n in ("old", "new")}
        m = {"1_better": s["new"]["median_abs_ms"] < s["old"]["median_abs_ms"], "2_within_20ms": s["new"]["within_20ms"] >= .9, "3_far_off": s["new"]["max_abs_ms"] <= 40} if rows else {}
        res[fps] = {**s, "marks": m}
        ok.append(bool(m) and all(m.values()))
    res["result"] = "not done" if len(rows) < 8 else "pass" if all(ok) else "fail"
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
