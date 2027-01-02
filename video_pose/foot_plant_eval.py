"""Is the foot plant from the toe and the heel (foot_plant.py) right on real clips, and better than the ankle rule in use?

Clips: TU Delft fastball videos (DOI 10.4121/17021966, CC BY-NC 4.0; 240 fps saved as 25), the 79 not used before for anything here (pp01 is out of focus).
  pp02-04 side-on, pp05-11 from the front three-quarter side; every camera on the throwing-arm side. 14 of the front clips, two per pitcher, drawn at random before any was
  looked at, went to development (`DEV`); the other 65 (13 side-on, 52 front) are the test.

RULES (committed before a test clip was looked at or scored; run once):
  Code: foot_plant.py as committed with this file, on the output of video_pose.py. Where it gives nothing, the ankle rule's answer counts, as it would in use.
  Cut: from 310 frames before to 62 after the throw; the throw is read by a subagent from whole-picture thumbnails (in development the largest movement in the picture was twice
    another person walking past). A clip without a throw in it, or with somebody in front of the foot, is left out and counted.
  Truth = first frame with the WHOLE SOLE on the ground, from two Claude subagents who label on their own, from numbered crops of the foot (every 2nd frame, frame numbers with a random
    offset), without any estimate. Used: the mean of the two; a clip where they differ by more than 6 frames (25 ms) or one cannot judge is left out and counted.
    This is not the truth of plant_eval.py (sole down AND foot stopped): on these indoor mats 9 of 12 development clips slide on for 40-110 ms with the sole already down.
    The error against "sole down and stopped" is reported too, not a mark.
  PASS if all four hold, at 240 fps unless stated:
    1. median absolute error at most 25 ms, and at least 80 % of the judged clips within 50 ms;
    2. at least 75 % within 50 ms in each of the two views;
    3. at least 80 % within 50 ms with only every 4th frame (60 fps);
    4. more clips within 50 ms than the ankle rule on the same clips and the same truth.
  A test with fewer than 40 judged clips counts as not done.
  Also reported, not marks: 120 and 30 fps, errors per pitcher.
Development (not a test): 12 of the 14 clips labelled this way, 12 within 50 ms (ankle rule 6); the 32 clips of 2026-12-25, labelled "down and stopped", without 2 that slide:
  30 of 30 (ankle rule 24). ASPset-510 glove side: 7 of 8. OBP throw, 360 fps: cameras 18, 19, 22 within 14 ms, camera 21 (looks down from above) 72 ms early; from behind (15, 16, 17, 20)
  wrong by 74-319 ms, so those views keep the ankle rule.
RESULT (2026-12-26, run once with the code of commit 7a48bf2): FAILED mark 3. 63 clips with a throw (2 end before it), 62 judged. 240 fps: median error 11 ms, 56 of 62 = 90.3 % within 50 ms
  (ankle rule 35 = 56.5 %); side-on 12 of 12, front 44 of 50; 60 fps: 48 of 62 = 77.4 %, mark 80 %. So foot_plant.py is not used by video_pose.py.
  Against "sole down and stopped", the ankle rule's own target, it is the other way round: ankle rule 53 of 59 = 89.8 %, new rule 37 = 62.7 %. The two rules answer different questions.
AFTER THE RUN (not a rule; `after_the_run` in the JSON): at 60 fps video_pose.py picked the wrong throwing arm in 5 of 62 clips (120 fps 2, 240 and 30 fps none) and so the wrong foot. With the right arm
  given the new rule has 85.5 % at 60 fps. The misses at 240 fps are 3 of pp07 (soft landing, 71-90 ms early) and 2 of pp10, 1 of pp11 (feet that slide on, 71-83 ms late).
Limits fixed beforehand: the same 10 pitchers as in development, so a pass says nothing about other people; one laboratory; arm side only; labels by Claude.

Seen on 2027-01-02: pp05-11 are not filmed from the front three-quarter side but from the side too (76-103 deg, release_eval.py, CORRECTION). "home45-arm" here and in the JSON means "the second lab"; the verdicts
  use no angle, but nothing is known about a real front three-quarter view.
usage: python video_pose/foot_plant_eval.py sheets|score --work W      # W holds pictures of people: never commit
  W/v/<clip>.mp4, W/out/<clip>/raw_keypoints.npz, W/feet/<clip>.npz; labels W/test_labels_A.csv, _B.csv (case,touch_frame,sole_frame,plant_frame,note)
Output: data/output/video_pose/foot_plant_eval.json (numbers only).
"""
import argparse
import csv
import json
import warnings
from pathlib import Path

import numpy as np

import foot_plant
import video_pose as vp

DEV = ("pp05_video_fb_04", "pp05_video_fb_05", "pp06_video_fb_08", "pp06_video_fb_13", "pp07_video_fb_02", "pp07_video_fb_12", "pp08_video_fb_06",
       "pp08_video_fb_12", "pp09_video_fb_05", "pp09_video_fb_09", "pp10_video_fb_02", "pp10_video_fb_07", "pp11_video_fb_01", "pp11_video_fb_03")
OUT = Path("data/output/video_pose/foot_plant_eval.json")
FPS = 240
SPAN = (-92, 16)  # frames around the wrist peak shown to the labellers, less a random 0-11 at the start


def view(clip):
    return "side-arm" if clip[:4] in ("pp02", "pp03", "pp04") else "home45-arm"


def clips(work):
    return sorted(p.parent.name for p in Path(work, "out").glob("pp*/raw_keypoints.npz") if p.parent.name[:16] not in DEV)


def estimate(work, clip, step=1):
    """(new rule, ankle rule) in frames of the file, the row of the wrist peak and whether the new rule itself answered."""
    z = np.load(Path(work, "out", clip, "raw_keypoints.npz"))
    K, S, first = z["keypoints"].astype(float)[::step], z["scores"].astype(float)[::step], int(z["first"])
    feet = np.load(Path(work, "feet", clip + ".npz"))["A"][::step]
    Kf, _, info = vp.analyse(K, S, FPS / step, "pitch", view(clip))
    old, peak = info["events"]["foot_plant"], info["events"]["wrist_peak"]
    new = foot_plant.plant(feet, Kf, FPS / step, info["lead_leg"], peak)
    f = lambda r: None if r is None else first + step * r
    return f(old if new is None else round(new)), f(old), f(peak), new is not None


def sheets(work):
    """Numbered crops of the landing foot, 54 per clip on three sheets; case numbers in random order."""
    import cv2
    from concurrent.futures import ThreadPoolExecutor
    cv2.setNumThreads(1)
    pics = Path(work, "pics_test")
    pics.mkdir(exist_ok=True)
    names = clips(work)
    names = [names[i] for i in np.random.default_rng(20261226).permutation(len(names))]

    def one(k):
        clip = names[k]
        z = np.load(Path(work, "out", clip, "raw_keypoints.npz"))
        K, first = z["keypoints"].astype(float), int(z["first"])
        Kf, _, info = vp.analyse(K, z["scores"].astype(float), FPS, "pitch", view(clip))
        rc, a = info["events"]["wrist_peak"], 15 if info["lead_leg"] == "left" else 16
        x, y = np.nanmedian(Kf[rc - 6:rc + 1, a], axis=0)
        leg = np.nanpercentile(np.linalg.norm(Kf[:, a - 4] - Kf[:, a - 2], axis=1) + np.linalg.norm(Kf[:, a - 2] - Kf[:, a], axis=1), 90)
        w = int(leg * .95)
        h = int(w * .66)
        x0, y0 = int(np.clip(x - w * .45, 0, 1920 - w)), int(np.clip(y - h * .55, 0, 1080 - h))
        r = np.random.default_rng([11, k])
        start, offset = first + rc + SPAN[0] - int(r.integers(0, 12)), int(r.integers(100, 900))
        tiles = []
        for i, img in enumerate(vp.read_frames(cv2.VideoCapture(str(Path(work, "v", clip + ".mp4"))), start, start + SPAN[1] - SPAN[0] - 1)):
            if i % 2 == 0:
                t = cv2.resize(img[y0:y0 + h, x0:x0 + w], (400, int(400 * h / w)), interpolation=cv2.INTER_CUBIC)
                for colour, width in (((0, 0, 0), 4), ((0, 255, 255), 2)):
                    cv2.putText(t, str(i + offset), (5, 22), 0, .7, colour, width)
                tiles.append(t)
        tiles += [np.zeros_like(tiles[0])] * (54 - len(tiles))
        for p in range(3):
            cv2.imwrite(str(pics / f"case{k:02d}_{'abc'[p]}.jpg"), np.vstack([np.hstack(tiles[p * 18 + 3 * q:p * 18 + 3 * q + 3]) for q in range(6)]), [1, 90])
        return f"case{k:02d}", [clip, start - offset]

    with ThreadPoolExecutor(3) as ex:
        key = dict(ex.map(one, range(len(names))))
    Path(work, "key_test.json").write_text(json.dumps(key, indent=1))
    print(len(key), "clips")


def summary(e):
    e = np.array(e, float)
    if not len(e):
        return {"n": 0}
    return {"n": len(e), "median_ms": round(float(np.median(e)), 1), "median_abs_ms": round(float(np.median(abs(e))), 1),
            "p90_abs_ms": round(float(np.percentile(abs(e), 90)), 1), "within_50ms": round(float(np.mean(abs(e) <= 50)), 3)}


def score(work):
    key = json.loads(Path(work, "key_test.json").read_text())
    L = [{r["case"]: r for r in csv.DictReader(open(Path(work, f"test_labels_{q}.csv")))} for q in "AB"]
    rows, out = [], []
    for case, (clip, shift) in sorted(key.items(), key=lambda x: x[1][0]):
        lab = {k: [float(q[case][k]) + shift for q in L if q.get(case, {}).get(k)] for k in ("sole_frame", "plant_frame")}
        s = lab["sole_frame"]
        if len(s) < 2 or abs(s[0] - s[1]) > 6:
            out.append({"clip": clip, "why": "not judged by both" if len(s) < 2 else f"labels differ by {abs(s[0] - s[1]):.0f} frames"})
            continue
        r = {"clip": clip, "view": view(clip), "sole_labels": s, "stopped_labels": lab["plant_frame"]}
        for step in (1, 2, 4, 8):
            new, old, _, own = estimate(work, clip, step)
            for name, v in (("new", new), ("ankle", old)):  # no answer = a miss
                r[f"{name}_{FPS // step}fps_ms"] = 999.0 if v is None else round((v - np.mean(s)) * 1000 / FPS, 1)
            if step == 1:
                r["answered_by_toe_and_heel"] = own
        if len(lab["plant_frame"]) == 2:
            r["stopped_after_sole_ms"] = round((np.mean(lab["plant_frame"]) - np.mean(s)) * 1000 / FPS, 1)
        rows.append(r)
    col = lambda k, rr=rows: summary([r[k] for r in rr])
    res = {"what": __doc__.split("\n")[0], "error": "estimate - first frame with the whole sole down, ms", "source": "TU Delft fastball videos, CC BY-NC 4.0",
           "judged": len(rows), "left_out": out, "new": {f"{f}fps": col(f"new_{f}fps_ms") for f in (240, 120, 60, 30)},
           "ankle_rule": {f"{f}fps": col(f"ankle_{f}fps_ms") for f in (240, 120, 60, 30)},
           "views": {v: {n: col(f"{n}_240fps_ms", [r for r in rows if r["view"] == v]) for n in ("new", "ankle")} for v in ("side-arm", "home45-arm")},
           "pitchers": {p: {n: col(f"{n}_240fps_ms", [r for r in rows if r["clip"][:4] == p]) for n in ("new", "ankle")} for p in sorted({r["clip"][:4] for r in rows})}}
    st = [r for r in rows if "stopped_after_sole_ms" in r]
    res["against_sole_down_and_stopped"] = {n: summary([r[f"{n}_240fps_ms"] - r["stopped_after_sole_ms"] for r in st]) for n in ("new", "ankle")}
    n, v = res["new"], res["views"]
    marks = {"1_error": n["240fps"]["median_abs_ms"] <= 25 and n["240fps"]["within_50ms"] >= .8,
             "2_each_view": all(x["new"].get("within_50ms", 0) >= .75 for x in v.values()), "3_60fps": n["60fps"]["within_50ms"] >= .8,
             "4_better_than_ankle": n["240fps"]["within_50ms"] > res["ankle_rule"]["240fps"]["within_50ms"]} if rows else {}
    res["marks"] = marks
    res["result"] = "not done" if len(rows) < 40 else "pass" if all(marks.values()) else "fail"
    res["rows"] = rows
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: x for k, x in res.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("part", choices=["sheets", "score"])
    ap.add_argument("--work", required=True)
    a = ap.parse_args()
    warnings.simplefilter("ignore", RuntimeWarning)
    {"sheets": sheets, "score": score}[a.part](a.work)
