"""Second look at step 1 of flight_ball.py (spots) on the REAL ball of the OBP 8-camera throw, against the ball marked by eye.

The planned check (flight_ball_eval.py --study) FAILED and stays failed. Its reference path drifts off the ball, so here the reference is the ball's
centre marked by eye in enlarged pictures, without the spots drawn in. This is a REFERENCE VALUE, not a new pass: the results of the
finder on this throw had been seen before the labels were made, and it is one throw.

Rules (committed before any label was made; the finder is the one of f8376ef, unchanged, same settings as in the failed check):
  Cameras 19 (in front) and 16 (behind): every frame from 976 (first after the release) until the ball leaves the picture. Cameras 18 and 21,
  the other two with poor results: every third frame, for information.
  Labels: `seen` = 1 if at least half of the ball is visible, 0 if hidden or out of the picture; x, y = centre of the ball (of the whole blurred shape) in px.
  Counted: share of the frames with seen = 1 in which a spot lies within 4 px of the label. "Found" means at least 80 % in both cameras 19 and 16.
  Also given: the share when hidden frames count as missed, and the number of spots per frame: this check says that a spot is on the ball,
  not that the right one would be chosen among the others.
Labels: data/output/video_pose/flight_ball_labels.csv (Claude, by eye). Pictures stay out of the repository.
usage: python video_pose/flight_ball_labels.py ../pitching-pose-one-camera [--save]
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

import flight_ball as fb

OUT = Path("data/output/video_pose")


def spots(study, c, frames):
    """Spots of step 1 in the given frames, background as in flight_ball_eval.real."""
    cap, F, B, k = cv2.VideoCapture(str(study / f"work/videos/cam{c}.mp4")), {}, [], 0
    while cap.grab():
        if k in frames or k % 20 == 0:
            g = cv2.cvtColor(cap.retrieve()[1], cv2.COLOR_BGR2GRAY)
            if k in frames:
                F[k] = g
            if k % 20 == 0:
                B.append(g)
        k += 1
    ks = sorted(F)
    return dict(zip(ks, fb.spots_in([F[k] for k in ks], np.median(np.stack(B), 0).astype(np.float32), 8, 40, keep=80)))


def score(rows, S):
    """rows: (frame, seen, x, y); S: {frame: spots}."""
    e = np.array([np.linalg.norm(S[f][:, :2] - [x, y], axis=1).min() if len(S[f]) else 99.0 for f, seen, x, y in rows if seen])
    return {"frames": len(rows), "visible": len(e), "found_of_visible": round(float((e < 4).mean()), 3), "found_of_all": round(float((e < 4).sum() / len(rows)), 3),
            "median_px": round(float(np.median(e)), 1), "largest_px": round(float(e.max()), 1),
            "missed_frames": [f for (f, *_), d in zip([r for r in rows if r[1]], e) if d >= 4],
            "spots_per_frame": round(float(np.mean([len(S[f]) for f, *_ in rows])), 1)}


def main():
    study, L = Path(sys.argv[1]), {}
    for r in csv.DictReader(open(OUT / "flight_ball_labels.csv")):
        L.setdefault(int(r["camera"]), []).append((int(r["frame"]), int(r["seen"]), float(r["x"] or 0), float(r["y"] or 0)))
    out = {}
    for c, rows in L.items():
        S = spots(study, c, {f for f, *_ in rows})
        shifted = [score([(f, seen, x + 40 * np.cos(a), y + 40 * np.sin(a)) for f, seen, x, y in rows], S)["found_of_visible"] for a in np.arange(8) * np.pi / 4]
        out[str(c)] = {**score(rows, S), "found_if_label_40px_off": round(float(np.mean(shifted)), 3)}   # by chance; added after the first run
    res = {"what": "Reference value, not a new pass: see flight_ball_labels.py", "cameras": out,
           "at_least_80pct_in_19_and_16": all(out[c]["found_of_visible"] >= .8 for c in ("19", "16")),
           "licence": "derived from OpenBiomechanics Project data, CC BY-NC-SA 4.0"}
    print(json.dumps(res, indent=1))
    if "--save" in sys.argv:
        (OUT / "flight_ball_labels.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
