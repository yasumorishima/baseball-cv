"""Are Claude's landing labels early? The 24 real clips of plant_eval.py have no other truth than labels made by a Claude subagent.
Here the same way of labelling is used on the OBP 8-camera throw, whose landing is known.

RULES (committed before any label was made; labels made once):
  Truth: source frame 861 (360 fps), the foot-flat frame from Theia (pitching-pose-one-camera: right ankle within 20 mm of its resting height; the toe
    gives 859), the truth used for every 8-camera table here.
  Pictures: as for the 24 clips: a fixed crop around the front foot (width 0.95 leg lengths), 48 pictures at 120 per second (every 3rd source frame;
    there every 2nd of 240), in two sheets. The window starts at random 50-110 source frames before the landing and the frame numbers get a random
    offset, so neither tells where the landing is. Two windows per camera = 16 cases.
  Labels: Claude subagents without knowledge of the truth, of the cases being one throw, or of any estimate; same instructions as for the 24 clips
    (touch = first contact, plant = whole sole down and foot stopped). Each case once; a case that cannot be judged is left out and counted.
  The labels count as FREE OF AN EARLY HABIT if the median signed error of the plant labels is no earlier than -10 ms over all cases AND no earlier than
    -10 ms over the side cameras (18, 21, 22; the 24 clips are mostly side views). They count as PRECISE ENOUGH if at least 80 % are within 25 ms.
  Whatever comes out, the 24-clip result is also computed with every label moved by the median error found here (side cameras): shares within 50 ms.
AFTER THE RUN (review, 2026-12-25; the rules above are unchanged, both marks were met): the truth itself depends on the 20 mm. With 15 / 10 mm the landing is frame 865 / 874 and
  the median label error +1.4 / -23.6 ms, so the result says "median within about 25 ms, single labels up to about 40 ms off", not that the sign is known (`posthoc_other_truths`). 14 judged cases = 7 camera views, two overlapping windows each.
Limits fixed beforehand: one throw, one pitcher (submarine), so this can find a habit, not prove its absence elsewhere.

usage: python video_pose/plant_label_check.py sheets --videos V --kp2d K --work W    # pictures (people: never commit) + key.json
       python video_pose/plant_label_check.py score --work W                         # reads W/labels_*.csv (case,plant_frame,touch_frame,note)
Output: data/output/video_pose/plant_label_check.json (OBP-derived, CC BY-NC-SA 4.0).
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

TRUTH, FPS, STEP, N = 861, 360, 3, 48
CAMS, SIDE = (15, 16, 17, 18, 19, 20, 21, 22), (18, 21, 22)
OUT = Path("data/output/video_pose/plant_label_check.json")


def sheets(a):
    import cv2
    rng, key, w = np.random.default_rng(20261225), {}, Path(a.work)
    w.mkdir(parents=True, exist_ok=True)
    names = [f"case{i:02d}" for i in rng.permutation(2 * len(CAMS)) + 1]
    for c in CAMS:
        z = np.load(Path(a.kp2d) / f"cam{c}.npz")
        k, f = z["keypoints"].astype(float), z["frames"]
        leg = np.nanpercentile(np.linalg.norm(k[:, 12] - k[:, 14], axis=1) + np.linalg.norm(k[:, 14] - k[:, 16], axis=1), 90)
        x, y = np.nanmedian(k[(f >= 880) & (f <= 960), 16], axis=0)
        cw = int(leg * .95)
        ch = int(cw * .66)
        for _ in range(2):
            n, st, off = names.pop(), TRUTH - int(rng.integers(50, 111)), int(rng.integers(100, 3000))
            v, tiles = cv2.VideoCapture(str(Path(a.videos) / f"cam{c}.mp4")), []
            iw, ih = int(v.get(3)), int(v.get(4))
            x0, y0 = int(max(0, min(iw - cw, x - cw * .45))), int(max(0, min(ih - ch, y - ch * .55)))
            for i in range(st + STEP * N):
                if not v.grab():
                    break
                if i >= st and (i - st) % STEP == 0:
                    im = cv2.resize(v.retrieve()[1][y0:y0 + ch, x0:x0 + cw], (300, int(300 * ch / cw)), interpolation=cv2.INTER_CUBIC)
                    cv2.putText(im, str(off + (i - st) // STEP), (5, 20), 0, .65, (0, 255, 255), 2)
                    tiles.append(im)
            for p in (0, 1):
                cv2.imwrite(str(w / f"{n}_{'ab'[p]}.jpg"), np.vstack([np.hstack(tiles[p * 24 + 6 * q:p * 24 + 6 * q + 6]) for q in range(4)]), [1, 92])
            key[n] = {"camera": c, "start": st, "offset": off}
    (w.parent / f"{w.name}_key.json").write_text(json.dumps(key))


def score(a):
    w = Path(a.work)
    key, rows, left = json.loads((w.parent / f"{w.name}_key.json").read_text()), [], []
    lab = {r["case"]: r for p in sorted(w.glob("labels_*.csv")) for r in csv.DictReader(open(p))}
    ms = lambda k, v: round((k["start"] + STEP * (float(v) - k["offset"]) - TRUTH) / FPS * 1000, 1)
    for n, k in sorted(key.items(), key=lambda x: (x[1]["camera"], x[1]["start"])):
        r = lab[n]
        if not r["plant_frame"]:
            left.append({"camera": k["camera"], "note": r["note"]})
            continue
        rows.append({"camera": k["camera"], "plant_ms": ms(k, r["plant_frame"]), "touch_ms": ms(k, r["touch_frame"]) if r["touch_frame"] else None, "note": r["note"]})
    e, s = np.array([r["plant_ms"] for r in rows]), np.array([r["plant_ms"] for r in rows if r["camera"] in SIDE])
    med, side = float(np.median(e)), float(np.median(s))
    clips = json.loads(Path("data/output/video_pose/plant_eval.json").read_text())["real"]["rows"]
    share = lambda name, d: round(float(np.mean([abs(c[name] + d) <= 50 for c in clips])), 3)
    other = {}
    for name, f in (("toe_20mm", 859), ("ankle_15mm", 865), ("ankle_10mm", 874)):  # after the run, not a rule
        d = (TRUTH - f) / FPS * 1000
        other[name] = {"frame": f, "median_ms": round(med + d, 1), "median_side_ms": round(side + d, 1), "min_max_ms": [round(float(x + d), 1) for x in (e.min(), e.max())],
                       "24_clips_new_within_50ms_if_moved": share("new_ms", side + d)}
    res = {"what": __doc__.split("\n")[0], "error": "label - truth, ms", "licence": "OBP-derived, CC BY-NC-SA 4.0", "cases": len(key), "left_out": left,
           "median_ms": med, "median_side_ms": side, "within_25ms": round(float(np.mean(abs(e) <= 25)), 3), "within_50ms": round(float(np.mean(abs(e) <= 50)), 3),
           "min_max_ms": [float(e.min()), float(e.max())], "touch_median_ms": float(np.median([r["touch_ms"] for r in rows if r["touch_ms"] is not None])),
           "no_early_habit": bool(med >= -10 and side >= -10), "precise_enough": bool(np.mean(abs(e) <= 25) >= .8),
           "24_clips_within_50ms": {"as_labelled": {n: share(f"{n}_ms", 0) for n in ("old", "new")}, "labels_moved_by_side_median": {n: share(f"{n}_ms", side) for n in ("old", "new")}},
           "posthoc_other_truths": other, "rows": rows}
    OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("test", choices=["sheets", "score"])
    ap.add_argument("--work", required=True)
    ap.add_argument("--videos")
    ap.add_argument("--kp2d")
    a = ap.parse_args()
    {"sheets": sheets, "score": score}[a.test](a)
