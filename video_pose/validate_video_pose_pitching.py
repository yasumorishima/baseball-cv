"""Check video_pose.py's pitcher mode without any video, on many pitchers: OBP pitching joint centres (3D, 360 Hz,
with measured events) are seen by a virtual phone camera from 8 directions, decimated to a phone frame rate, and
passed through the same analysis as a real clip (video_pose.analyse). Compared with the 3D truth:
  throwing arm, lead leg, release (ball release, BR_time) and foot plant (fp_100_time; fp_10_time also reported),
  and the 2D image angles (knees, elbows, trunk tilt) at the true foot plant and release vs the 3D angles.
The image detector is not tested (keypoints are perfect, or with added noise), so real-video errors will be larger.
Nothing in video_pose.py is changed or tuned here: its rules are scored as they are.

Data: The OpenBiomechanics Project (Driveline Baseball), baseball_pitching full-signal `landmarks.csv` (release
dataset-v1, pitching_landmarks.zip, sha256 efcc078d... = OBP's scripts/release_checksums.sha256; joint centres in m;
+x from second base toward home plate, +y toward first base, +z up) and `poi/poi_metrics.csv` (p_throws).
CC BY-NC-SA 4.0; no use by employees/contractors of professional sports organisations.

Directions (degrees, seen from the pitcher): 0 = toward home plate, +90 = the throwing-arm side (the side the chest
faces at the set position), 180 = behind (centre field), -90 = the glove side. Camera 7 m away, 1.2 m high.

usage: python video_pose/validate_video_pose_pitching.py --landmarks <dir>/landmarks.csv --poi <obp>/baseball_pitching/data/poi/poi_metrics.csv
       [--fps 30] [--noise 0.0] [--half test|dev|all] [--no-view] [--out ...]
The --view release offsets in video_pose.py were chosen on --half dev --no-view (median release error per view).
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import video_pose as vp
from validate_video_pose_hitting import angles3d

SRC_FPS = 360.0
DIST, HEIGHT, F, W, H = 7.0, 1.2, 1000.0, 1280, 720
VIEWS = [0, 45, 90, 135, 180, -135, -90, -45]
TOOL_VIEW = {0: "home", 45: "home45-arm", 90: "side-arm", 135: "behind45-arm", 180: "behind", -135: "behind45-glove",
             -90: "side-glove", -45: "home45-glove"}
# COCO index -> OBP column prefix, by throwing hand
THROW = {"shoulder": "shoulder_jc", "elbow": "elbow_jc", "wrist": "wrist_jc"}
GLOVE = {"shoulder": "glove_shoulder_jc", "elbow": "glove_elbow_jc", "wrist": "glove_wrist_jc"}
LEAD = {"hip": "lead_hip", "knee": "lead_knee_jc", "ankle": "lead_ankle_jc"}
REAR = {"hip": "rear_hip", "knee": "rear_knee_jc", "ankle": "rear_ankle_jc"}
COCO = {"left": {"shoulder": 5, "elbow": 7, "wrist": 9, "hip": 11, "knee": 13, "ankle": 15},
        "right": {"shoulder": 6, "elbow": 8, "wrist": 10, "hip": 12, "knee": 14, "ankle": 16}}


def columns(hand):
    """COCO index -> OBP column prefix. Right-hander: throwing arm right, lead leg left."""
    arm, glove = ("right", "left") if hand == "R" else ("left", "right")
    m = {}
    for part, col in THROW.items():
        m[COCO[arm][part]] = col
    for part, col in GLOVE.items():
        m[COCO[glove][part]] = col
    for part, col in LEAD.items():
        m[COCO[glove][part]] = col  # lead leg is on the glove side
    for part, col in REAR.items():
        m[COCO[arm][part]] = col
    return m


def load(path, hands):
    by = defaultdict(list)
    with open(path) as f:
        for row in csv.DictReader(f):
            by[row["session_pitch"]].append(row)
    out = {}
    for s, rows in by.items():
        if hands.get(s) not in ("R", "L"):
            continue
        X = np.full((len(rows), 17, 3), np.nan)
        for j, k in columns(hands[s]).items():
            X[:, j] = [[float(r[f"{k}_{a}"] or "nan") for a in "xyz"] for r in rows]
        t = np.array([float(r["time"]) for r in rows])
        ev = {k: (float(rows[0][k]) if rows[0][k] not in ("", "nan") else None)
              for k in ("fp_10_time", "fp_100_time", "BR_time")}
        out[s] = (t, X, ev, hands[s])
    return out


def camera(X0, az_deg, hand):
    """Pinhole camera DIST m from the mid-ankle at the first frame, HEIGHT m up, looking at the mid-hip.
    az 0 = toward home (+x); +90 = throwing-arm side (right-hander: -y, toward third base)."""
    target = (X0[11] + X0[12]) / 2
    base = (X0[15] + X0[16]) / 2
    a = np.radians(az_deg)
    arm_side = np.array([0.0, -1.0, 0.0]) if hand == "R" else np.array([0.0, 1.0, 0.0])
    d = np.cos(a) * np.array([1.0, 0.0, 0.0]) + np.sin(a) * arm_side
    C = np.array([base[0], base[1], 0.0]) + DIST * d + [0, 0, HEIGHT]
    z = target - C
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z]), C


def project(X, R, C):
    Y = (X - C) @ R.T
    return F * Y[..., :2] / Y[..., 2:3] + [W / 2, H / 2]


def split(names, half, person=None):
    """dev = even-numbered, test = odd-numbered items in sorted order. With person (pitch -> person id), the people
    are numbered instead, so no pitcher is in both halves."""
    if person is None:
        s = sorted(names)
        return s if half == "all" else s[0::2] if half == "dev" else s[1::2]
    people = sorted({person[n] for n in names})
    keep = set(people if half == "all" else people[0::2] if half == "dev" else people[1::2])
    return sorted(n for n in names if person[n] in keep)


def summarise(e):
    e = np.array([v for v in e if v is not None], float)
    if not len(e):
        return None
    return {"n": int(len(e)), "median_ms": round(float(np.median(e)), 1),
            "median_abs_ms": round(float(np.median(np.abs(e))), 1),
            "p90_abs_ms": round(float(np.percentile(np.abs(e), 90)), 1),
            "within_50ms": round(float(np.mean(np.abs(e) <= 50)), 3)}


def main():
    global DIST, HEIGHT
    ap = argparse.ArgumentParser()
    ap.add_argument("--landmarks", required=True)
    ap.add_argument("--poi", required=True)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--noise", type=float, default=0.0, help="keypoint jitter, fraction of body height in the image")
    ap.add_argument("--half", choices=["dev", "test", "all"], default="test")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dist", type=float, default=DIST, help="camera distance from the pitcher, m")
    ap.add_argument("--height", type=float, default=HEIGHT, help="camera height, m")
    ap.add_argument("--split", choices=["pitch", "person"], default="pitch",
                    help="split the halves by pitch (old) or by pitcher (needs --metadata)")
    ap.add_argument("--metadata", default=None, help="OBP baseball_pitching/data/metadata.csv (user per pitch)")
    ap.add_argument("--no-view", action="store_true", help="score the raw wrist peak (no --view offset)")
    a = ap.parse_args()
    DIST, HEIGHT = a.dist, a.height
    with open(a.poi) as f:
        hands = {r["session_pitch"]: r["p_throws"] for r in csv.DictReader(f)}
    data = load(a.landmarks, hands)
    person = None
    if a.split == "person":
        with open(a.metadata) as f:
            person = {r["session_pitch"]: r["user"] for r in csv.DictReader(f)}
        data = {k: v for k, v in data.items() if k in person}
    names = [s for s in split(data, a.half, person) if all(v is not None for v in data[s][2].values())]
    step = int(round(SRC_FPS / a.fps))
    fps = SRC_FPS / step
    rng = np.random.default_rng(0)
    res = {}
    for az in VIEWS:
        rec = defaultdict(list)
        for s in names:
            t, X, ev, hand = data[s]
            R, C = camera(X[0], az, hand)
            K = project(X, R, C)
            if a.noise:
                hgt = np.nanmax(K[:, :, 1]) - np.nanmin(K[:, :, 1])
                K = K + rng.normal(0, a.noise * hgt, K.shape)
            ph = int(rng.integers(step))
            k, tt = K[ph::step], t[ph::step]
            S = np.where(np.isfinite(k[..., 0]), 1.0, 0.0)
            S[:, :5] = 0.0
            _, A, info = vp.analyse(np.nan_to_num(k), S, fps, "pitch", None if a.no_view else TOOL_VIEW[az])
            arm = "right" if hand == "R" else "left"
            lead = "left" if hand == "R" else "right"
            rec["arm_ok"].append(info["active_arm"] == arm)
            rec["lead_ok"].append(info["lead_leg"] == lead)
            e = info["events"]
            ms = lambda i, ref: None if i is None else (tt[min(i, len(tt) - 1)] - ref) * 1000
            rec["release"].append(ms(e["release_or_contact"], ev["BR_time"]))
            rec["plant_vs_fp100"].append(ms(e["foot_plant"], ev["fp_100_time"]))
            rec["plant_vs_fp10"].append(ms(e["foot_plant"], ev["fp_10_time"]))
            # 2D image angles at the phone frame nearest the true event vs the 3D angles at that instant
            T3 = angles3d(X)
            idx = np.arange(ph, len(t), step)
            back = "right" if lead == "left" else "left"
            for tag, tev in (("fp", ev["fp_100_time"]), ("br", ev["BR_time"])):
                i2 = int(np.argmin(np.abs(tt - tev)))
                for m, m2 in ((f"knee_flexion_{lead}", "lead_knee"), (f"knee_flexion_{back}", "back_knee"),
                              (f"elbow_flexion_{arm}", "throwing_elbow"), (f"elbow_flexion_{lead}", "glove_elbow"),
                              ("trunk_tilt_from_vertical", "trunk_tilt")):
                    rec[f"{m2}_at_{tag}"].append(abs(A[m][i2] - T3[m][idx[i2]]))
        res[f"{az} {TOOL_VIEW[az]}"] = {"arm_ok": f"{sum(rec['arm_ok'])}/{len(names)}", "lead_ok": f"{sum(rec['lead_ok'])}/{len(names)}",
                        **{k: summarise(rec[k]) for k in ("release", "plant_vs_fp100", "plant_vs_fp10")},
                        "abs_angle_error_deg": {k: {"median": round(float(np.nanmedian(v)), 1),
                                                    "p90": round(float(np.nanpercentile(v, 90)), 1)}
                                                for k, v in rec.items() if k.endswith(("_at_fp", "_at_br"))}}
    nR = sum(data[s][3] == "R" for s in names)
    out = {"what": __doc__.split("\n")[0], "half": a.half, "split": a.split, "pitches": len(names),
           "pitchers": len({person[n] for n in names}) if person else None, "right_handed": nR,
           "fps": round(fps, 2), "camera_dist_m": DIST, "camera_height_m": HEIGHT, "view_offset": not a.no_view, "noise_fraction_of_height": a.noise, "views_deg": "0 home, +90 arm side, 180 behind",
           "error": "estimate - truth (ms); release vs BR_time, plant vs fp_100_time / fp_10_time",
           "licence": "derived from OpenBiomechanics Project data, CC BY-NC-SA 4.0", "views": res}
    path = a.out or f"data/output/video_pose/video_pose_pitching_validation_{a.half}_{fps:.0f}fps" + \
        (f"_noise{a.noise * 100:g}" if a.noise else "") + ("_noview" if a.no_view else "") + ("_byperson" if a.split == "person" else "") + \
        ("" if (DIST, HEIGHT) == (7.0, 1.2) else f"_d{DIST:g}_h{HEIGHT:g}") + ".json"
    Path(path).write_text(json.dumps(out, indent=1) + "\n")
    print(f"{a.half} {len(names)} pitches ({nR} R), {fps:.0f} fps, noise {a.noise}")
    print(f"{'view':>19} {'arm':>8} {'lead':>8}  release med/|med|/p90/<=50   plant(fp100) med/|med|/p90/<=50   plant(fp10) med")
    for az, v in res.items():
        f = lambda x: "none" if x is None else f"{x['median_ms']:+6.0f} {x['median_abs_ms']:5.0f} {x['p90_abs_ms']:5.0f} {x['within_50ms']:.2f}"
        print(f"{az:>19} {v['arm_ok']:>8} {v['lead_ok']:>8}  {f(v['release']):30} {f(v['plant_vs_fp100']):32} "
              f"{'' if v['plant_vs_fp10'] is None else v['plant_vs_fp10']['median_ms']}")
    ang = ["lead_knee_at_fp", "back_knee_at_fp", "trunk_tilt_at_fp", "throwing_elbow_at_br", "glove_elbow_at_br",
           "lead_knee_at_br", "trunk_tilt_at_br"]
    print("|angle error, median deg| " + " ".join(f"{k[:16]:>16}" for k in ang))
    for az, v in res.items():
        print(f"{az:>19} " + " ".join(f"{v['abs_angle_error_deg'][k]['median']:>16}" for k in ang))
    print("written:", path)


if __name__ == "__main__":
    main()
