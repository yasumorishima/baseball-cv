"""Check video_pose.py's batter mode without any video: OBP hitting joint centres (3D, 360 Hz, with measured
events) are seen by a virtual phone camera from several directions, decimated to a phone frame rate, and passed
through the same analysis as a real clip (video_pose.analyse). Compared with the 3D truth:
  sides (lead leg), events (foot plant, contact) and 2D angles at the true events.
This tests everything except the image detector (keypoints here are perfect, or with added noise), so real-video
errors will be larger.

Data: The OpenBiomechanics Project (Driveline Baseball), baseball_hitting full-signal `landmarks.csv`
(release dataset-v1, hitting_landmarks.zip, sha256 9cc2bdc9...; joint centres in m; x toward the mound, z up;
events fp_10_time = front-foot contact (10 % bodyweight), fp_100_time = foot plant (100 %), contact_time).
CC BY-NC-SA 4.0; no use by employees/contractors of professional sports organisations.

usage: python video_pose/validate_video_pose_hitting.py --landmarks <dir>/landmarks.csv --metadata <obp>/baseball_hitting/data/metadata.csv
       [--fps 60] [--noise 0.0] [--out data/output/video_pose/video_pose_hitting_validation.json]
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import video_pose as vp

JC = {5: "lsjc", 6: "rsjc", 7: "lejc", 8: "rejc", 9: "lwjc", 10: "rwjc", 11: "left_hip", 12: "right_hip", 13: "lkjc",
      14: "rkjc", 15: "lajc", 16: "rajc"}
# 11/12 are the hip joint centres: OBP's lhjc / rhjc are the HAND joint centres (2026-12-03: lhjc sat at the wrist,
# 1.6 m up; left_hip at 1.0 m). Until then the "hips" here were the hands (knee and trunk angles, stride, camera aim).
# camera directions as seen from the batter, degrees from +x (toward the mound), positive toward the batter's chest
TOOL_VIEW = {"pitcher (front)": "pitcher", "pitcher-chest 45": "pitcher45-chest", "chest side": "side",
             "catcher-chest 45": "catcher45-chest", "catcher (behind)": "catcher", "catcher-back 45": "catcher45-back",
             "back side": "side", "pitcher-back 45": "pitcher45-back"}
VIEWS = {"pitcher (front)": 0, "pitcher-chest 45": 45, "chest side": 90, "catcher-chest 45": 135,
         "catcher (behind)": 180, "catcher-back 45": -135, "back side": -90, "pitcher-back 45": -45}
DIST, HEIGHT, F, W, H = 7.0, 1.2, 1000.0, 1280, 720


def load(path):
    by = defaultdict(list)
    with open(path) as f:
        for row in csv.DictReader(f):
            by[row["session_swing"]].append(row)
    out = {}
    for s, rows in by.items():
        X = np.full((len(rows), 17, 3), np.nan)
        for j, k in JC.items():
            X[:, j] = [[float(r[f"{k}_{a}"] or "nan") for a in "xyz"] for r in rows]
        t = np.array([float(r["time"]) for r in rows])
        ev = {k: (float(rows[0][k]) if rows[0][k] not in ("", "nan") else None)
              for k in ("fp_10_time", "fp_100_time", "contact_time")}
        out[s] = (t, X, ev)
    check_hips(out)
    return out


def check_hips(data):
    """The hips must lie between the knees and the shoulders (median over swings, first frame)."""
    z = np.array([[np.nanmean(X[0, [13, 14], 2]), np.nanmean(X[0, [11, 12], 2]), np.nanmean(X[0, [5, 6], 2])]
                  for _, X, _ in data.values()])
    knee, hip, sho = np.nanmedian(z, 0)
    if not knee < hip < sho - 0.2:
        raise ValueError(f"hip columns look wrong: median heights knee {knee:.2f}, hip {hip:.2f}, shoulder {sho:.2f} m")


def camera(X0, az_deg, chest_sign):
    """Pinhole camera DIST m from the mid-ankle at the first frame, HEIGHT m up, looking at the mid-hip."""
    target = (X0[11] + X0[12]) / 2
    base = (X0[15] + X0[16]) / 2
    a = np.radians(az_deg)
    d = np.array([np.cos(a), chest_sign * np.sin(a), 0.0])
    C = np.array([base[0], base[1], 0.0]) + DIST * d + [0, 0, HEIGHT]
    z = target - C
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return R, C


def project(X, R, C):
    Y = (X - C) @ R.T
    return F * Y[..., :2] / Y[..., 2:3] + [W / 2, H / 2]


def angles3d(X):
    def flex(a, b, c):
        u, v = X[:, a] - X[:, b], X[:, c] - X[:, b]
        return 180 - np.degrees(np.arccos(np.clip(np.sum(u * v, -1) / np.linalg.norm(u, axis=-1) /
                                                  np.linalg.norm(v, axis=-1), -1, 1)))
    out = {"knee_flexion_left": flex(11, 13, 15), "knee_flexion_right": flex(12, 14, 16),
           "elbow_flexion_left": flex(5, 7, 9), "elbow_flexion_right": flex(6, 8, 10)}
    ax = (X[:, 5] + X[:, 6]) / 2 - (X[:, 11] + X[:, 12]) / 2
    out["trunk_tilt_from_vertical"] = np.degrees(np.arccos(np.clip(ax[:, 2] / np.linalg.norm(ax, axis=1), -1, 1)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--landmarks", required=True)
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--noise", type=float, default=0.0, help="keypoint noise, fraction of the 2D body height (sd)")
    ap.add_argument("--max-swings", type=int, default=None)
    ap.add_argument("--half", choices=["all", "dev", "test"], default="test",
                    help="dev = even-numbered swings (sorted), used to set the contact offsets; test = the others")
    ap.add_argument("--split", choices=["swing", "person"], default="swing",
                    help="split the halves by swing (old) or by hitter (user column of --metadata)")
    ap.add_argument("--out", default="data/output/video_pose/video_pose_hitting_validation.json")
    a = ap.parse_args()
    side = {r["session_swing"]: r["hitter_side"] for r in csv.DictReader(open(a.metadata))}
    data = load(a.landmarks)
    swings = sorted(s for s in data if s in side)
    if a.split == "person":
        person = {r["session_swing"]: r["user"] for r in csv.DictReader(open(a.metadata))}
        people = sorted({person[s] for s in swings})
        keep = set({"all": people, "dev": people[0::2], "test": people[1::2]}[a.half])
        swings = [s for s in swings if person[s] in keep][: a.max_swings]
    else:
        swings = {"all": swings, "dev": swings[0::2], "test": swings[1::2]}[a.half][: a.max_swings]
    step = int(round(360 / a.fps))
    rng = np.random.default_rng(0)
    res = {v: defaultdict(list) for v in VIEWS}
    skipped = 0
    for s in swings:
        t, X, ev = data[s]
        if None in ev.values() or not np.isfinite(X[:, 5:17]).all():
            skipped += 1
            continue
        lead = "left" if side[s] == "R" else "right"
        back = "right" if lead == "left" else "left"
        # facing direction at the first frame: (left shoulder - right shoulder) x up; its y sign = the chest side
        facing = np.cross(X[0, 5] - X[0, 6], [0, 0, 1.0])
        chest = np.sign(facing[1]) or 1.0
        idx = np.arange(0, len(t), step)
        T3 = angles3d(X)
        tfp, tc = (int(round(ev[k] * 360)) for k in ("fp_100_time", "contact_time"))
        for v, az in VIEWS.items():
            R, C = camera(X[0], az, chest)
            K = project(X[idx], R, C)
            if a.noise:
                hgt = np.nanmax(K[:, 5:17, 1]) - np.nanmin(K[:, 5:17, 1])
                K = K + rng.normal(0, a.noise * hgt, K.shape)
            S = np.ones((len(idx), 17))
            S[:, :5] = 0  # no head points in the data
            K[:, :5] = np.nan
            Kf, A, info = vp.analyse(K, S, a.fps, "bat", TOOL_VIEW[v])
            r = res[v]
            r["lead_leg_correct"].append(info["lead_leg"] == lead)
            e = info["events"]
            for name, key, true in (("foot_plant", "foot_plant", ev["fp_100_time"]),
                                    ("foot_contact10", "foot_plant", ev["fp_10_time"]),
                                    ("contact", "release_or_contact", ev["contact_time"])):
                r[f"{name}_error_ms"].append(np.nan if e[key] is None else (t[idx[e[key]]] - true) * 1000)
            for tag, f3 in (("fp", tfp), ("contact", tc)):
                i2 = int(np.argmin(np.abs(idx - f3)))  # nearest phone frame to the true event
                for m, m2 in ((f"knee_flexion_{lead}", "lead_knee"), (f"knee_flexion_{back}", "back_knee"),
                              (f"elbow_flexion_{lead}", "lead_elbow"), (f"elbow_flexion_{back}", "back_elbow"),
                              ("trunk_tilt_from_vertical", "trunk_tilt")):
                    r[f"{m2}_at_{tag}_abs_error_deg"].append(abs(A[m][i2] - T3[m][idx[i2]]))
    summary = {"half": a.half, "split": a.split, "fps": a.fps, "noise_fraction_of_body_height": a.noise, "swings_used": len(swings) - skipped,
               "swings_skipped_missing_events_or_joints": skipped,
               "camera": f"{DIST} m from the batter, {HEIGHT} m high, f={F:.0f} px, {W}x{H}",
               "views": {}}
    for v, r in res.items():
        row = {}
        for k, vals in r.items():
            x = np.array(vals, float)
            if k == "lead_leg_correct":
                row[k] = f"{int(np.sum(x))}/{len(x)}"
            elif k.endswith("_ms"):
                ok = np.isfinite(x)
                row[k] = {"median": round(float(np.median(x[ok])), 1),
                          "p10_p90": [round(float(np.percentile(x[ok], 10)), 1), round(float(np.percentile(x[ok], 90)), 1)],
                          "missing": int((~ok).sum())}
            else:
                ok = np.isfinite(x)
                row[k] = {"median": round(float(np.median(x[ok])), 1), "p90": round(float(np.percentile(x[ok], 90)), 1)}
        summary["views"][v] = row
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
