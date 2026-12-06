"""How far off are video_pose.py's pitching events on a real throw with a ball, by camera direction and frame rate?

Input: the 2D keypoints that pitching-pose-one-camera already detected (rtmlib, the same detector as video_pose.py) on
one OpenBiomechanics Computer Vision throw: 8 synchronized cameras, 360 fps, frames 700-1199
(`results/kp2d/cam*.npz` there). Each camera is decimated to 120 / 60 / 30 fps at every starting phase, then
`video_pose.analyse(..., mode="pitch")` is run unchanged. Nothing here is tuned.

Reference (fixed in that study before this check): release = video frame 975 (ball leaves the fingertips, seen in
cameras 17 and 21), foot plant = 861 (Theia3D right ankle, foot flat). The pitcher throws left-handed, lead leg right.
Decimating 360 fps keypoints gives no extra motion blur, so a real phone clip at the same rate will do worse.

usage: python video_pose/validate_video_pose_obp_pitch.py --kp2d ../pitching-pose-one-camera/results/kp2d
       python video_pose/validate_video_pose_obp_pitch.py --kp2d - --r2 ../pitching-pose-one-camera/results/r2 \\
           --study ../pitching-pose-one-camera --out data/output/video_pose/video_pose_obp_pitch_validation_r2.json
Output: data/output/video_pose/video_pose_obp_pitch_validation.json (numbers only; OBP-derived -> CC BY-NC-SA 4.0).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

import video_pose as vp

SRC_FPS = 360.0
RELEASE, FOOT_PLANT = 975, 861
ARM, LEAD = "left", "right"
# nearest --view for each camera, from the study's camera azimuths (results/score/camera_geometry.json: 0 = toward
# home, + = the pitcher's left = throwing-arm side for this left-hander): 15 -146, 16 -177, 17 +115, 18 -70, 19 +29,
# 20 +133, 21 +68, 22 -107 degrees
CAM_VIEW = {"cam15": "behind45-glove", "cam16": "behind", "cam17": "behind45-arm", "cam18": "side-glove",
            "cam19": "home45-arm", "cam20": "behind45-arm", "cam21": "side-arm", "cam22": "side-glove"}


def run(K, S, frames, step, view=None):
    """All phases of one camera at SRC_FPS/step: per phase (arm, lead, release frame, plant frame) in source frames."""
    fps = SRC_FPS / step
    out = []
    for ph in range(step):
        k, s, f = K[ph::step], S[ph::step], frames[ph::step]
        _, _, info = vp.analyse(k, s, fps, "pitch", view)
        ev = info["events"]
        g = lambda i: None if i is None else int(f[min(i, len(f) - 1)])
        out.append({"phase": ph, "arm": info["active_arm"], "lead": info["lead_leg"],
                    "release": g(ev["release_or_contact"]), "plant": g(ev["foot_plant"])})
    return out


def stats(rows, key, ref):
    e = np.array([(r[key] - ref) / SRC_FPS * 1000 for r in rows if r[key] is not None])
    if not len(e):
        return None
    return {"n": int(len(e)), "median_ms": round(float(np.median(e)), 1), "min_ms": round(float(e.min()), 1),
            "max_ms": round(float(e.max()), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kp2d", required=True)
    ap.add_argument("--out", default="data/output/video_pose/video_pose_obp_pitch_validation.json")
    ap.add_argument("--r2", help="instead of the detector: the study's leave-one-out 7-camera skeletons "
                    "(results/r2/r2_minus<cam>.npz) projected into each camera (no detector error); needs --study")
    ap.add_argument("--study", help="pitching-pose-one-camera checkout (for src/rig.py and work/calibration)")
    a = ap.parse_args()
    res = {}
    if a.r2:
        sys.path.insert(0, str(Path(a.study) / "src"))
        import rig
        Pc = rig.load(str(Path(a.study) / "work" / "calibration"))
    for p in sorted(Path(a.r2 or a.kp2d).glob("r2_minus*.npz" if a.r2 else "cam*.npz")):
        d = np.load(p)
        if a.r2:
            cam = int(p.stem.replace("r2_minus", ""))
            K = rig.project(Pc[cam], d["X"])
            S, fr = np.isfinite(K).all(-1).astype(float), d["frames"]
            K = np.nan_to_num(K)  # undefined joints get score 0, so analyse() ignores them
            p = Path(f"cam{cam}")
        else:
            K, S, fr = d["keypoints"].astype(float), d["scores"].astype(float), d["frames"]
        res[p.stem] = {}
        for step in (1, 3, 6, 12):
            rows = run(K, S, fr, step)
            rows_v = run(K, S, fr, step, CAM_VIEW[p.stem])
            res[p.stem][f"{SRC_FPS / step:.0f}fps"] = {
                "arm_ok": f"{sum(r['arm'] == ARM for r in rows)}/{len(rows)}",
                "lead_ok": f"{sum(r['lead'] == LEAD for r in rows)}/{len(rows)}",
                "release_error": stats(rows, "release", RELEASE),
                f"release_error_view_{CAM_VIEW[p.stem]}": stats(rows_v, "release", RELEASE), "plant_error": stats(rows, "plant", FOOT_PLANT)}
    out = {"what": __doc__.split("\n")[0], "reference": {"release": RELEASE, "foot_plant": FOOT_PLANT,
           "source_fps": SRC_FPS, "throwing_arm": ARM, "lead_leg": LEAD},
           "input": "projected 7-camera skeleton (r2_minus<cam>)" if a.r2 else "detector keypoints (kp2d)",
           "note": "error = estimate - reference in ms; every starting phase of the decimation counted; one throw, "
                   "one pitcher; decimated keypoints have no extra motion blur.",
           "licence": "derived from OpenBiomechanics Project data, CC BY-NC-SA 4.0", "cameras": res}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(f"{'cam':6}{'fps':>7}  arm ok lead ok  release ms (med [min,max])   plant ms (med [min,max])")
    for c, v in res.items():
        for r, x in v.items():
            f = lambda s: "none" if s is None else f"{s['median_ms']:+6.1f} [{s['min_ms']:+.0f},{s['max_ms']:+.0f}] n{s['n']}"
            print(f"{c:6}{r:>7}  {x['arm_ok']:>5} {x['lead_ok']:>5}  {f(x['release_error']):28} {f(x['plant_error'])}   with --view: {f(x[f"release_error_view_{CAM_VIEW[c]}"])}")


if __name__ == "__main__":
    main()
