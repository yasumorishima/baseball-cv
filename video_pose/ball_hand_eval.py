"""Release when the ball's path starts with pictures of the ball still in the hand: does the lower bound (ball.py: `last_held`) help?

Why: on the OBP 8-camera throw at 360 fps the release from camera 22 (glove side) came 19 ms early: the path starts 39 ms before the release, bends there, and the line through its first 50 ms is wrong. Phones film at 240 fps, so more such pictures can be expected than in clips at 120.
New rule: the release is not before the last picture in which the ball is as near to the wrist as it is at its nearest at the start of the path (within 0.02 body heights, and nearer than 0.13).

Development (not a test): of 726 real paths with a known release (TU Delft, OBP) 5 change, all of the one OBP throw: camera 22 -19.0 -> -2.8 and -16.4 -> -2.8 ms, camera 15 -5.1 -> -2.8 and -8.1 -> -5.6, camera 20 3.1 -> 5.6 (worse). No TU Delft answer changes.
  Made paths of the half `dev`: glove side with the path seen from 30 / 45 ms before the release: mean error 7 -> 2 and 22 -> 2 ms.
  Not used: a second bound from the bend of the path: better on made paths, but it made TU Delft answers up to 8 ms worse.

Test, on MADE ball paths, because no other real clip at 100+ fps has such a path: real arms and wrists, release moments and ball speeds of the other half of OBP's motion-capture pitchers (50 people, up to 2 pitches each; never used here; split by person), a ball put in by calculation:
  0.17 m beyond the wrist along the hand until the release, then with the measured speed toward home plate and falling. Seen by 8 cameras around the pitcher, points and wrist shaken by 0.4 % of body height. 240 and 120 fps; path first seen 45, 30, 15 ms before or 5 ms after the release.
  It tests the calculation of the release from a path, not the finding of the ball in a picture.
PASS if all hold (mean of |error|, both frame rates together): 1. glove side (90 degrees), first seen 30 and 45 ms before: at most half of before; 2. all 8 cameras, first seen 30 and 45 ms before: at most 0.8 of before; 3. first seen 15 ms before or 5 ms after: all cameras together at most 0.5 ms worse, no single camera more than 1.5 ms worse.
  Passed: used. Failed: ball.py goes back, the result is written down either way. Run once.

RESULT (run once, 2027-01-02): PASSED. 100 pitches of 50 pitchers: glove side 14.5 -> 2.0 ms, all cameras 14.7 -> 8.8 ms, paths without the hand 6.8 -> 6.9 ms (worst camera +0.7).
  Left: first seen 45 ms before the release, home plate 22 -> 21, behind 22 -> 20, behind45-arm 22 -> 20, home45-glove 22 -> 16 ms.
  ball.py changed again the same day (ball_behind_eval.py): to run this again take commit d031087.

usage: python video_pose/ball_hand_eval.py --half test --cache DIR [--out FILE]   # DIR holds or gets OBP's pitching_landmarks.zip
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "core"), str(HERE.parent / "body_efficiency")]
import ball  # noqa: E402
import validate_video_pose_pitching as v  # noqa: E402

OUT = HERE.parent / "data/output/video_pose/ball_hand_eval.json"
RATES, FIRST_MS = (240, 120), (-45, -30, -15, 5)
REACH, NOISE, LAST_MS = 0.17, 0.004, 110
JOINTS = ["wrist_jc", "hand_jc", "rear_ankle_jc", "lead_ankle_jc", "rear_hip", "lead_hip"]


def load(cache, half, skip=0):
    import pandas as pd
    from build_speed_features import RAW, release_csv
    d = release_csv("pitching_landmarks", Path(cache), ["session_pitch", "time", "BR_time"] + [f"{k}_{a}" for k in JOINTS for a in "xyz"])
    m = pd.read_csv(RAW.format("pitching", "metadata.csv")).set_index("session_pitch")
    hand = pd.read_csv(RAW.format("pitching", "poi/poi_metrics.csv")).set_index("session_pitch").p_throws
    people = sorted(m.user.unique())
    keep, out, n = set(people[0::2] if half == "dev" else people[1::2]), [], {}
    for s, g in d.groupby("session_pitch", sort=False):
        if s not in m.index or hand.get(s) not in ("R", "L") or m.user[s] not in keep or not np.isfinite(g.BR_time.iloc[0]) or n.get(m.user[s], 0) >= skip + 2:
            continue
        X = {k: g[[f"{k}_{a}" for a in "xyz"]].values for k in JOINTS}
        i = int(np.argmin(abs(g.time.values - g.BR_time.iloc[0])))
        if i < 40 or i > len(g) - 30 or not np.isfinite(X["wrist_jc"][i - 40:i + 30]).all() or not np.isfinite(X["hand_jc"][i - 40:i + 1]).all():
            continue
        n[m.user[s]] = n.get(m.user[s], 0) + 1
        if n[m.user[s]] <= skip:
            continue
        out.append({"user": int(m.user[s]), "hand": hand[s], "t": g.time.values, "BR": float(g.BR_time.iloc[0]), "speed": m.pitch_speed_mph[s] * 0.44704, "height": m.session_height_m[s], **X})
    return out


def scene(p, az, fps, first_ms, rng):
    """(path, wrist, row of the wrist-speed peak, body height px), true release row."""
    t, br = p["t"], p["BR"]
    g = np.arange(br - 0.11 + rng.uniform(0, 1 / fps), min(br + 0.14, t[-1]), 1 / fps)
    at = lambda k, x: np.stack([np.interp(x, t, p[k][:, d]) for d in range(3)], -1)
    held = lambda x: at("wrist_jc", x) + REACH * (lambda u: u / np.linalg.norm(u, axis=1)[:, None])(at("hand_jc", x) - at("wrist_jc", x))
    w, B, b0 = at("wrist_jc", g), held(g), held(np.array([br]))[0]
    d = np.array([17.0, 0, 0.75]) - b0
    f = g > br
    q = (g[f] - br)[:, None]
    B[f] = b0 + d / np.linalg.norm(d) * p["speed"] * q - [0, 0, 4.9] * q ** 2
    X0 = np.zeros((17, 3))
    for i, k in ((11, "rear_hip"), (12, "lead_hip"), (15, "rear_ankle_jc"), (16, "lead_ankle_jc")):
        X0[i] = p[k][0]
    R, C = v.camera(X0, az, p["hand"])
    H = p["height"] * v.F / np.linalg.norm(X0[11] - C)
    K = v.project(np.stack([w, B], 1), R, C)
    K = K + rng.normal(0, NOISE * H, K.shape)
    rel = (br - g[0]) * fps
    near = np.arange(max(0, int(rel - 0.06 * fps)), int(rel + 0.03 * fps))
    peak = int(near[np.argmax(np.linalg.norm(np.gradient(K[:, 0], axis=0), axis=1)[near])])
    b = K[:, 1]
    m = (g - br >= first_ms / 1000) & (g - br <= LAST_MS / 1000) & (b > 0).all(1) & (b[:, 0] < v.W) & (b[:, 1] < v.H)
    return ({"rows": np.arange(len(g))[m], "points": b[m]}, K[:, 0], peak, H, fps), rel


def one(a):
    P, az, first = a
    rng, E = np.random.default_rng([20270102, az % 360, first % 100]), []
    for p in P:
        for fps in RATES:
            x, rel = scene(p, az, fps, first, rng)
            if len(x[0]["rows"]) >= ball.MIN_FRAMES:
                r = [f(*x) for f in (ball.leaves, ball.release)]
                E.append([np.nan if y is None else (y - rel) * 1000 / fps for y in r])
    E = np.array(E)
    E = E[np.isfinite(E).all(1)]
    return az, first, E


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--half", choices=["dev", "test"], required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--out", default=str(OUT))
    a = p.parse_args()
    P = load(a.cache, a.half)
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(one, [(P, az, f) for f in FIRST_MS for az in v.VIEWS]))
    M = {(az, f): np.abs(E).mean(0) for az, f, E in res}
    mean = lambda az, fs: np.mean([M[z, f] for z in az for f in fs], axis=0)
    glove, mixed, clean = mean([-90], (-45, -30)), mean(v.VIEWS, (-45, -30)), mean(v.VIEWS, (-15, 5))
    worst = max((mean([z], (-15, 5)) @ [-1, 1], v.TOOL_VIEW[z]) for z in v.VIEWS)
    marks = {"1_glove_side": bool(glove[1] <= glove[0] / 2), "2_all_cameras": bool(mixed[1] <= 0.8 * mixed[0]), "3_not_worse": bool(clean[1] <= clean[0] + 0.5 and worst[0] <= 1.5)}
    two = lambda x: [round(float(y), 1) for y in x]
    out = {"what": __doc__.split("\n")[0], "source": "OpenBiomechanics Project, CC BY-NC-SA 4.0; the ball is made by calculation", "half": a.half, "pitches": len(P), "pitchers": len({p["user"] for p in P}), "values": "mean |error| of the release in ms, [before, with the bound]",
           "glove_side_in_hand": two(glove), "all_cameras_in_hand": two(mixed), "all_cameras_clean": two(clean), "worst_camera_clean": [worst[1], round(float(worst[0]), 1)], "marks": marks, "result": "pass" if all(marks.values()) else "fail",
           "by_camera": {v.TOOL_VIEW[z]: {f"first seen {f} ms": {"mean_abs": two(M[z, f]), "median": two(np.median(next(E for x, y, E in res if (x, y) == (z, f)), 0)), "n": len(next(E for x, y, E in res if (x, y) == (z, f)))} for f in FIRST_MS} for z in v.VIEWS}}
    if a.half == "test":
        Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: x for k, x in out.items() if k != "by_camera"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
