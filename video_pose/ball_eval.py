"""Does ball.py find the ball, the release and the speed? Development / test split fixed before the test was run.

Pre-registered (2026-12-22, committed before the test step was run):
  Development (all constants of ball.py were chosen on these): the 19 judged clips of tudelft_release_eval.py (240 Hz), the OBP iPhone clip,
    cameras 17 and 21 of the OBP 8-camera throw. Seen there: ball found in 18 of 19, release - label median 0 frames against -4 for the
    wrist-speed peak; speed 30.7 and 31.5 m/s. Not usable at 60 / 30 fps (thinned clips: false paths), so ball.py needs >= 100 fps.
    First 3D idea (ball flies along the stride) dropped: this pitcher really strides 24 deg away from the ball's direction.
  Test 1 (`tud`): the 20 clips of tudelft_tracking_eval.py, same labels (Claude's, first frame with a gap between ball and fingers), same
    cached poses. No image of them and no ball result was looked at. Scored: found or not; round(release) - label in ms; the same for the
    wrist-speed peak on the same clips.
    Decision: with --ball a found ball replaces the wrist-peak release if (a) the median absolute error is smaller than the wrist peak's on
    the same clips, (b) at least 16 of 20 are found and (c) at most 1 found release is more than 50 ms off. Else it is only reported next to it.
  Test 2 (`obp`): cameras 15, 16, 18, 19, 20, 22 of the OBP throw (360 fps, 2D keypoints and InstantHMR joints of the study, true camera
    tilt, height 1.83 m implied by Theia, release from the ball itself). Their moving blobs were used to triangulate the true path,
    but no single-camera result was looked at; they also film the same throw as the development cameras. Truth: release 975, speed 28.0 m/s
    (62.7 mph, OBP), direction from the triangulated path. Scored: found, release, speed and its standard error, angle to the true direction.
    Decision: the replay shows a speed (standard error <= SPEED_SE_MAX) only if every speed shown on these cameras is within 15 % of 28.0
    and at least 3 cameras show one. The ball's path is drawn if the direction is within 15 deg on every camera with a shown speed.
  Everything is reported whatever comes out. Nothing in ball.py is changed on the test results without saying so here.
2027-01-02: ball.py got new rules (ball_wall_eval.py). The `obp` step run again with them is kept next to the first run (`obp_again_2027_01_02`): same decisions, direction 3-8 -> 3-10 deg, release 9-19 -> 5-19 ms on four
  cameras, camera 20 still 48 ms. The 20 clips of `tud` were not run again.
usage: python video_pose/ball_eval.py tud --clips <dir with the 20 mp4> --cands <dir with their .pkl>
       python video_pose/ball_eval.py obp --study ../pitching-pose-one-camera
Output: data/output/video_pose/ball_eval.json (TU Delft CC BY-NC 4.0; OBP-derived CC BY-NC-SA 4.0). No image is stored.
"""
import argparse
import itertools
import json
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import ball
import video_pose as vp
import world3d as w3

OUT = Path("data/output/video_pose/ball_eval.json")
LABELS = Path("data/output/video_pose/tudelft_tracking_eval.json")
CAMS, RELEASE, SPEED, HEIGHT = (15, 16, 18, 19, 20, 22), 975, 28.0, 1.83


def save(key, value):
    d = json.loads(OUT.read_text()) if OUT.exists() else {
        "what": __doc__.split("\n")[0], "licence": "TU Delft part CC BY-NC 4.0 (DOI 10.4121/17021966); OBP part CC BY-NC-SA 4.0"}
    d[key] = value
    OUT.write_text(json.dumps(d, indent=1) + "\n")
    print(json.dumps(value, indent=1))


def one_clip(job):
    c, clips, cands = job
    d = pickle.load(open(cands / (Path(c["file"]).stem + ".pkl"), "rb"))
    K, S, _ = vp.from_selection(d["cands"], vp.select_person(d["cands"], None, "motion"))
    Kf, _, info = vp.analyse(K, S, 240.0, "pitch", None)
    pk, lab = info["events"]["release_or_contact"], c["label"] - d["first"]
    b = ball.find(clips / c["file"], d["first"], Kf, info["active_arm"], pk, 240.0)
    r = {"file": c["file"], "label_confidence": c["label_confidence"], "found": b is not None, "wrist_ms": round((pk - lab) / 0.24, 1)}
    if b:
        r.update(ball_ms=round((round(b["release"]) - lab) / 0.24, 1), frames=len(b["rows"]), first_seen=int(b["rows"][0] + d["first"]))
    return r


def tud(a):
    clips = json.loads(LABELS.read_text())["clips"]
    with ProcessPoolExecutor(4) as ex:
        rows = list(ex.map(one_clip, [(c, a.clips, a.cands) for c in clips]))
    f = [r for r in rows if r["found"]]
    s = lambda k: {"median_ms": float(np.median([r[k] for r in f])), "median_abs_ms": float(np.median([abs(r[k]) for r in f])),
                   "max_abs_ms": float(max(abs(r[k]) for r in f))}
    B, W = s("ball_ms"), s("wrist_ms")
    ok = B["median_abs_ms"] < W["median_abs_ms"] and len(f) >= 16 and sum(abs(r["ball_ms"]) > 50 for r in f) <= 1
    save("tud_test", {"clips": len(rows), "found": len(f), "ball_release": B, "wrist_peak_same_clips": W, "decision_ball_replaces_wrist_peak": ok,
                      "rows": rows})


def one_cam(job):
    c, study = job
    z = np.load(study / f"results/kp2d/cam{c}.npz")
    f0 = int(z["frames"][0])
    Kf, _, info = vp.analyse(z["keypoints"].astype(float), z["scores"].astype(float), 360.0, "pitch", None)
    pk = info["events"]["release_or_contact"]
    import cv2
    cap = cv2.VideoCapture(str(study / f"work/videos/cam{c}.mp4"))
    F = list(vp.read_frames(cap, 955, 1080))
    H = ball.body_height_px(Kf)
    return c, f0, Kf, info["active_arm"], pk, ball.find(study / f"work/videos/cam{c}.mp4", f0, Kf, info["active_arm"], pk, 360.0), \
        ball.candidates(F, 955, H, 360.0)


def true_path(cands, P, rig):
    """Position (3,) at frame 975 and velocity (3,) of the ball in the rig frame, from the blobs of all cameras."""
    X = []
    for f in range(RELEASE + 1, 1075):
        B = [(c, p[:2]) for c in cands for p in cands[c].get(f, [])]
        for a, b in itertools.combinations(B, 2):
            if a[0] == b[0]:
                continue
            x, near = rig.triangulate([P[a[0]], P[b[0]]], np.array([a[1], b[1]]), iters=1), []
            for c in cands:
                q = [p for p in B if p[0] == c]
                e = [np.linalg.norm(rig.project(P[c], x) - p[1]) for p in q]
                if q and min(e) < 8:
                    near.append(q[int(np.argmin(e))])
            if len(near) >= 3:
                X.append((f, *rig.triangulate([P[c] for c, _ in near], np.array([p for _, p in near]))))
    X = np.array(X)
    f, Q, t = X[:, 0], X[:, 1:], (X[:, 0] - RELEASE) / 360
    rng, best = np.random.default_rng(0), (0, None)
    for _ in range(20000):
        i, j = rng.integers(len(f), size=2)
        if not 5 <= f[j] - f[i] <= 40:
            continue
        v = (Q[j] - Q[i]) / (t[j] - t[i])
        if 15 < np.linalg.norm(v) < 50:
            k = np.linalg.norm(Q[i] + v * (t - t[i])[:, None] - Q, axis=1) < 0.15
            if len(set(f[k])) > best[0]:
                best = (len(set(f[k])), k)
    k = best[1]
    for _ in range(5):
        co = np.polyfit(t[k], Q[k], 2)
        r = np.linalg.norm(np.stack([np.polyval(co[:, d], t) for d in range(3)], -1) - Q, axis=1)
        k = r < 0.05
    mean = np.polyfit(t[k], Q[k], 1)[0]
    return co[2], co[1], {"frames": len(set(f[k])), "last_frame": int(f[k].max()), "square_term": co[0].round(3).tolist(), "residual_cm": round(float(np.median(r[k])) * 100, 2),
                          "speed_at_release_m_s": round(float(np.linalg.norm(co[1])), 1), "mean_speed_m_s": round(float(np.linalg.norm(mean)), 1)}


def obp(a):
    study, cwd = a.study.resolve(), Path.cwd()
    with ProcessPoolExecutor(4) as ex:
        R = {r[0]: r[1:] for r in ex.map(one_cam, [(c, study) for c in (*CAMS, 17, 21)])}
    sys.path[:0] = [str(study / "src"), str(study / "tools")]
    os.chdir(study)
    import rig
    import score
    import score_a3i
    import theia_ref
    P = rig.load()
    J1 = score.r1_joints(theia_ref.load("work/theia.c3d"), score.FREEZE["c3d_offsets"][0])
    lo, hi = score.FREEZE["fit_frames"]
    w = (score.VF >= lo) & (score.VF <= hi)
    sim, _, _ = score.fit_r2_to_r1({k: v[w] for k, v in score.r2_joints("all").items()}, {k: v[w] for k, v in J1.items()})
    _, vel, truth = true_path({c: r[5] for c, r in R.items()}, P, rig)
    rows = {}
    for c, (f0, Kf, arm, pk, b, _) in R.items():
        rows[str(c)] = r = {"found": b is not None, "wrist_ms": round((pk + f0 - RELEASE) / 0.36, 1)}
        if b is None:
            continue
        X, up, J = score_a3i.a3i_raw(c), score_a3i.true_up(c, sim, P), np.full((len(score.VF), 17, 3), np.nan)
        for i, (n, s) in enumerate((n, s) for n in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle") for s in "lr"):
            for d in range(3):
                J[:, 5 + i, d] = vp.lowpass(X[f"{n}_{s}"][:, d], 360.0)
        hand = J[int(round(b["release"] + f0 - score.VF[0])), 9 if arm == "left" else 10]
        fl = ball.flight(b, hand, up, b["release"], (1280, 720), 360.0, w3.LEG_OF_HEIGHT * HEIGHT / w3.leg_length(J))
        q, tri = np.linalg.qr(np.linalg.inv(P[c][:, :3]))
        v = (q * np.sign(np.diag(tri))).T @ vel
        cos = v @ fl["velocity"] / np.linalg.norm(v) / fl["speed"]
        r.update(ball_ms=round((b["release"] + f0 - RELEASE) / 0.36, 1), frames=len(b["rows"]), speed_m_s=round(fl["speed"], 1),
                 speed_se=round(fl["speed_se"], 1), shown=bool(fl["speed_se"] <= ball.SPEED_SE_MAX * fl["speed"]),
                 direction_error_deg=round(float(np.degrees(np.arccos(cos))), 1), residual_px=round(fl["residual_px"], 1))
    os.chdir(cwd)
    shown = [rows[str(c)] for c in CAMS if rows[str(c)].get("shown")]
    speed_ok = len(shown) >= 3 and all(abs(r["speed_m_s"] / SPEED - 1) <= 0.15 for r in shown)
    save("obp_test", {"truth": {**truth, "published_speed_m_s": SPEED, "release_frame": RELEASE}, "development_cameras": [17, 21],
                      "decision_show_speed": speed_ok, "decision_draw_path": bool(shown) and all(r["direction_error_deg"] <= 15 for r in shown),
                      "cameras": rows})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["tud", "obp"])
    ap.add_argument("--clips", type=Path)
    ap.add_argument("--cands", type=Path)
    ap.add_argument("--study", type=Path)
    a = ap.parse_args()
    globals()[a.step](a)


if __name__ == "__main__":
    main()
