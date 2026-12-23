"""Is the RIGHT ball chosen among the ~80 spots per frame? Test on the real ball of the OBP 8-camera throw (360 fps).

flight_ball.find cannot run here: it is written for a camera behind home plate that sees at least 0.3 s of the flight, and these cameras stand 3-7 m
beside the pitcher and see the ball for about 0.1 s. So this script takes the same spots, the same tracks (flight_ball.tracks) and the same way
of choosing (a throw from the mound to the plate: speed 70-170 km/h, gravity, drag, spin force, ball size, points for each frame, points off for
frames without the ball), written for a camera in any place. flight_ball.py itself is not changed and NOT tested by this.
Differences: calibrated camera instead of clicks; distance along the line of sight instead of along the pitch; release place +-0.25 m and speed +-1.2 m/s are
fitted between the steps of the grid (seen from the side they matter); STEP_MAX follows from the distance of the camera.

What is given: the calibration, the vertical (Theia's lab frame), the release frame 975, the release point's place on the floor and its height (+-0.35 m), and where home plate would
be: 16.6 m away along the ball's own horizontal direction. In a real video plate and rubber are clicked; here there is no plate, so its place
comes from the ball's path (from all cameras). It is also tried 0.5 m to each side; all three must give the right ball.
Reference: the ball marked by eye (flight_ball_labels.csv; cameras 16, 18, 19, 21), otherwise the path from all cameras.

Rules (committed before the test cameras were run): development on cameras 17 and 20; test on 15, 16, 18, 19, 21, 22, run once.
  right   = at least 80 % of the chosen spots (those with a reference) are within 8 px of the ball, for all three places of the plate
  clear   = the best other candidate has at most 80 % of the score (RIVAL of flight_ball.py; otherwise a number would be refused)
  PASS if at least 5 of the 6 test cameras are right, and none is wrong but clear (a confident mistake).
  For information: the same with a false release frame (700 and 1150, no pitch in the picture): the best score of what is not a ball.
This throw is not a usual pitch: released 0.5 m above the floor and rising by 14 deg (submarine). flight_ball.py expects a release at 1.7 +-0.35 m and
  leaves such a ball out (seen in development); here the height is given, and the ball may rise and pass the plate up to 3.5 m high.
One throw, all cameras see the same ball: a check of the idea, not an accuracy for other pitches. No speed is given.
usage: python video_pose/flight_ball_choice.py ../pitching-pose-one-camera --cameras 17,20 [--save]
"""
import argparse
import csv
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import flight_ball as fb
import pitch_flight as pf

OUT, FPS, RELEASE, SIZE = Path("data/output/video_pose"), 360, 975, (1280, 720)
SPAN = 0.30     # s searched after the release
PRIOR = np.array([[0, 1.0], [0, 1.6], [0, 4.0], [0, .25], [0, 1.2], [1.7, .35], [0, 4.0], [-pf.G + 2, 4.0]])   # x, vx, ax, y, vy, z, vz, az
TOP = 3.5       # m, highest place at the plate


def world(x0, v, sim, side=0.0):
    """4x4: plate axes (origin plate, x right seen from the plate, y to the mound, z up) -> camera-19 frame. sim: lab = s R x + t."""
    s, R, t = sim
    p, d = s * R @ x0 + t, R @ v
    y = -np.array([d[0], d[1], 0]) / np.hypot(d[0], d[1])
    x = np.cross(y, [0, 0, 1])
    B = np.column_stack([x, y, [0, 0, 1]])                       # lab = B w + o
    o = np.array([p[0], p[1], 0]) - y * pf.RELEASE_Y + x * side
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R.T @ B / s, R.T @ (o - t) / s
    return M


def choose(S, P, fps, release, height, step=None):
    """Candidates [(score, {frame: spot})], best first, each a different thing. P: 3x4 plate axes -> picture; release = index in S; height of the release, m."""
    prior = PRIOR.copy()
    prior[5, 0] = height
    V, k = fb.padded(S), pf.DRAG
    P = P / np.linalg.norm(P[2, :3])
    f = np.sqrt(np.linalg.norm(np.cross(P[0, :3], P[2, :3])) * np.linalg.norm(np.cross(P[1, :3], P[2, :3])))
    if step is None:
        step = f * 45 / (P[2] @ [0, pf.RELEASE_Y, height, 1]) / 240   # px in 1/240 s at 160 km/h, seen from the side
    old, fb.STEP_MAX = fb.STEP_MAX, max(fb.STEP_MAX, step)
    try:
        T_all = fb.tracks(S, fps)
    finally:
        fb.STEP_MAX = old

    def base(v, t):
        return pf.RELEASE_Y - np.log1p(k * v * t) / k

    def design(t):
        o, z = np.ones_like(t), np.zeros_like(t)
        return np.stack([np.stack(r, -1) for r in ((o, t, t * t / 2, z, z, z, z, z), (z, z, z, o, t, z, z, z), (z, z, z, z, z, o, t, t * t / 2))], 1)

    def place(q, v, t):
        X = design(t) @ q
        X[:, 1] += base(v, t)
        return X

    def rows(uv, y, t, depth):
        n = P[None, :2] - uv[:, :, None] * P[None, None, 2]       # n . (X, 1) = 0
        w = 1 / depth[:, None] / 1.5
        return ((n[:, :, :3] @ design(t)) * w[..., None]).reshape(-1, 8), (-(n[:, :, 1] * y[:, None] + n[:, :, 3]) * w).ravel()

    out = []
    for T in T_all:
        ft = np.array([a for a, _ in T])
        p0, best = V[ft, [b for _, b in T]], (0.0, {})
        for v in fb.SPEEDS:
            T_end = (np.exp(k * (pf.RELEASE_Y - pf.PLATE_FRONT)) - 1) / (k * v)
            if ft[-1] > release + T_end * fps + 3 or ft[0] < release - 2:
                continue
            for f0 in (release - 1.5, release + 1.5):
                t = (ft - f0) / fps
                y = base(v, t)
                depth = np.column_stack([0 * y, y, 0 * y + height, 0 * y + 1]) @ P[2]
                if (depth < .5).any() or not fb.SIZE_OK[0] < np.median(p0[:, 3] * depth) / (f * pf.BALL_M) < fb.SIZE_OK[1]:
                    continue
                A, b = rows(p0[:, :2], y, t, depth)
                q = fb._solve(A, b, prior)
                if np.sqrt(np.mean((A @ q - b) ** 2)) > 2.5 or (np.abs(q - prior[:, 0]) > 3 * prior[:, 1]).any():
                    continue
                fr = np.arange(max(0, int(np.ceil(f0))), min(len(S) - 1, int(f0 + T_end * fps)) + 1)
                t = (fr - f0) / fps
                y = base(v, t)
                good = np.zeros(0, int)
                for _ in range(3):
                    X, end = place(q, v, t), place(q, v, np.array([T_end]))[0]
                    h = np.column_stack([X, np.ones(len(X))]) @ P.T
                    ok = h[:, 2] > .5
                    px = np.where(ok[:, None], h[:, :2] / np.where(ok, h[:, 2], 1)[:, None], -1e5)
                    if abs(end[0]) > fb.AT_PLATE[0] or not fb.AT_PLATE[1] < end[2] < TOP:
                        good = np.zeros(0, int)
                        break
                    lw = np.log(np.minimum(V[fr, :, 3], 1e3) * np.maximum(h[:, 2], .5)[:, None] / (f * pf.BALL_M))
                    e = np.hypot(V[fr, :, 0] - px[:, None, 0], V[fr, :, 1] - px[:, None, 1])
                    e[(lw < np.log(fb.SIZE_OK[0])) | (lw > np.log(fb.SIZE_OK[1]))] = np.inf
                    j = np.argmin(e, 1)
                    e = e[np.arange(len(fr)), j]
                    good = np.flatnonzero(e < 5)
                    if len(good) < fb.TRACK_MIN or np.linalg.norm(px[good[-1]] - px[good[0]]) < fb.MOVE_MIN:
                        good = np.zeros(0, int)
                        break
                    A, b = rows(V[fr[good], j[good], :2], y[good], t[good], h[good, 2])
                    q = fb._solve(A, b, prior)
                if not len(good):
                    continue
                score = np.sum(1 - (e[good] / 5) ** 2 - (lw[good, j[good]] / 0.6) ** 2) - fb.MISSING * (good[-1] + 1 - len(good)) \
                    - 0.5 * np.sum(((q - prior[:, 0]) / prior[:, 1]) ** 2)
                if score > best[0]:
                    best = (float(score), {int(fr[g]): int(j[g]) for g in good})
        if best[1]:
            out.append(best)
    out.sort(key=lambda o: -o[0])
    diff = []
    for s, g in out:
        if not any(np.mean([h.get(a) == b for a, b in g.items()]) > 0.5 for _, h in diff):
            diff.append((s, g))
    return diff


def one(job):
    import cv2
    study, c, P19, x0, v, sim, ref = job
    want = {r: range(r - 2, r + int(SPAN * FPS)) for r in (RELEASE, 700, 1150)}
    need = set().union(*want.values())
    cap, F, B, k = cv2.VideoCapture(str(study / f"work/videos/cam{c}.mp4")), {}, [], 0
    while cap.grab():
        if k in need or k % 20 == 0:
            g = cv2.cvtColor(cap.retrieve()[1], cv2.COLOR_BGR2GRAY)
            if k in need:
                F[k] = g
            if k % 20 == 0:
                B.append(g)
        k += 1
    back = np.median(np.stack(B), 0).astype(np.float32)
    res = {"camera": c, "right": True, "clear": True, "plate": {}}
    for r in want:
        S = fb.spots_in([F[i] for i in want[r]], back, 8, 40, keep=80)
        for side in ((0.0, -.5, .5) if r == RELEASE else (0.0,)):
            C = choose(S, P19 @ world(x0, v, sim, side), FPS, 2, float((sim[0] * sim[1] @ x0 + sim[2])[2]))
            if r != RELEASE:
                res[f"no_ball_{r}"] = round(C[0][0], 1) if C else None
                continue
            if not C:
                res["plate"][str(side)] = {"found": False}
                res["right"] = res["clear"] = False
                continue
            off = [float(np.linalg.norm(S[i][j, :2] - ref[i + r - 2])) for i, j in C[0][1].items() if i + r - 2 in ref]
            share = float(np.mean(np.array(off) < 8)) if off else 0.0
            rival = C[1][0] / C[0][0] if len(C) > 1 else 0.0
            res["plate"][str(side)] = {"found": True, "frames": len(C[0][1]), "with_reference": len(off), "on_ball": round(share, 3), "median_px": round(float(np.median(off)), 1) if off else None,
                                       "score": round(C[0][0], 1), "second": round(rival, 2), "candidates": len(C)}
            res["right"] &= share >= .8
            res["clear"] &= rival <= fb.RIVAL
    return res


def main():
    import ball_eval as be
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("study", type=Path)
    ap.add_argument("--cameras", required=True)
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    study, cwd = a.study.resolve(), Path.cwd()
    cams = [int(c) for c in a.cameras.split(",")]
    with Pool(4) as p:
        R = {x[0]: x[6] for x in p.imap(be.one_cam, [(c, study) for c in (*be.CAMS, 17, 21)])}
    sys.path[:0] = [str(study / "src")]
    os.chdir(study)
    import rig
    import score as sc
    P = rig.load()
    import theia_ref
    J1, J2 = sc.r1_joints(theia_ref.load("work/theia.c3d"), 1.0), sc.r2_joints("all")
    w = (sc.VF >= 800) & (sc.VF <= 1099)
    sim = sc.fit_r2_to_r1({i: q[w] for i, q in J2.items()}, {i: q[w] for i, q in J1.items()})[0]
    os.chdir(cwd)
    x0, v, truth = be.true_path(R, P, rig)
    marks = {}
    for r in csv.DictReader(open(OUT / "flight_ball_labels.csv")):
        if r["seen"] == "1":
            marks.setdefault(int(r["camera"]), {})[int(r["frame"])] = np.array([float(r["x"]), float(r["y"])])
    fr = np.arange(RELEASE + 1, truth["last_frame"] + 1)
    t = (fr - RELEASE)[:, None] / FPS
    X = x0 + v * t + np.array(truth["square_term"]) * t ** 2
    jobs = [(study, c, P[c], x0, v, sim, marks.get(c) or {int(i): rig.project(P[c], q) for i, q in zip(fr, X)}) for c in cams]
    with Pool(4) as p:
        rows = p.map(one, jobs, 1)
    res = {"what": "Is the right ball chosen? See flight_ball_choice.py. One throw; flight_ball.py itself is not tested by this.", "cameras": rows,
           "right": sum(r["right"] for r in rows), "of": len(rows), "wrong_but_clear": sum(not r["right"] and r["clear"] for r in rows)}
    res["pass"] = bool(res["right"] >= 5 and not res["wrong_but_clear"]) if len(rows) == 6 else None
    res["licence"] = "derived from OpenBiomechanics Project data, CC BY-NC-SA 4.0"
    print(json.dumps(res, indent=1))
    if a.save:
        (OUT / "flight_ball_choice.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
