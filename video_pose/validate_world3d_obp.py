"""Stride and position of world3d.py against Theia3D, on the one OBP throw seen by 8 cameras.

Input: the study's 3D joints per camera (InstantHMR, 360 fps, results/a3i), every 1st / 6th / 12th frame (360 / 60 / 30 fps, no added blur),
smoothed as in video_pose.py. True foot plant (861) and release (975) rows and the calibrated vertical are used, so event errors
and a wrong --tilt come on top. The height is the one implied by Theia's leg length (world3d.LEG_OF_HEIGHT). Nothing is tuned;
the foot lock was chosen after seeing on this same throw that the raw planted foot wanders. Exploratory, one throw.
usage: python video_pose/validate_world3d_obp.py --study ../pitching-pose-one-camera
Output: data/output/video_pose/world3d_obp_validation.json (OBP-derived -> CC BY-NC-SA 4.0).
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

import body3d
import video_pose as vp
import world3d as w3

NAMES = [(n, s) for n in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle") for s in "lr"]


def hip(W):
    return (W[:, 11] + W[:, 12]) / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", type=Path, required=True)
    study, cwd = ap.parse_args().study.resolve(), Path.cwd()
    sys.path[:0] = [str(study / "src"), str(study / "tools")]
    os.chdir(study)
    import rig
    import score
    import score_a3i
    import theia_ref

    def coco(J):
        o = np.full((len(score.VF), 17, 3), np.nan)
        for i, (n, s) in enumerate(NAMES):
            o[:, 5 + i] = J[f"{n}_{s}"]
        return o
    J1 = score.r1_joints(theia_ref.load("work/theia.c3d"), score.FREEZE["c3d_offsets"][0])
    lo, hi = score.FREEZE["fit_frames"]
    w = (score.VF >= lo) & (score.VF <= hi)
    J2 = score.r2_joints("all")
    sim, _, _ = score.fit_r2_to_r1({k: v[w] for k, v in J2.items()}, {k: v[w] for k, v in J1.items()})
    P, T, up1 = rig.load(), coco(J1), np.array([0, 0, 1.0])
    cams = {c: (coco(score_a3i.a3i_raw(c)), score_a3i.true_up(c, sim, P)) for c in (15, 16, 18, 19, 20, 22, 17, 21)}
    os.chdir(cwd)
    height = w3.leg_length(T) / w3.LEG_OF_HEIGHT
    out = {"what": __doc__.split("\n")[0], "licence": "derived from OpenBiomechanics Project data, CC BY-NC-SA 4.0",
           "height_from_theia_leg_m": round(height, 3), "development_cameras": [17, 21], "runs": {}}
    for step in (1, 6, 12):
        f, fps = score.VF[::step], 360 / step
        plant, end = int(np.argmin(abs(f - 861))), int(np.argmin(abs(f - 975)))

        def smooth(X):
            X = X[::step].copy()
            for j in range(5, 17):
                for d in range(3):
                    X[:, j, d] = vp.lowpass(X[:, j, d], fps)
            return X
        t = smooth(T)
        d = body3d.target_direction(t, up1, "left", end)
        ref = np.stack([t @ d, t @ up1, t @ np.cross(d, up1)], -1)  # Theia as it is: no foot lock
        ref -= [ref[plant, 15, 0], 0, ref[plant, 15, 2]]
        use, rows = (f >= 800) & (f <= 1099), {"theia": w3.measures(ref, fps, "right", plant, end)}
        for c, (X, up) in cams.items():
            W, scale = w3.to_world(smooth(X), up, "right", plant, end, height)
            e = np.linalg.norm(hip(W) - hip(ref), axis=1)[use]
            rows[str(c)] = {**w3.measures(W, fps, "right", plant, end), "scale": scale, "hip_position_error_mean_m": float(e.mean()),
                            "hip_position_error_max_m": float(e.max())}
        out["runs"][f"{fps:.0f}fps"] = {k: {a: round(b, 3) for a, b in r.items()} for k, r in rows.items()}
        print(f"{fps:.0f} fps  Theia stride {rows['theia']['stride_m']:.2f}  cameras",
              [round(rows[str(c)]["stride_m"], 2) for c in cams], " hip error m", [round(rows[str(c)]["hip_position_error_mean_m"], 2) for c in cams],
              " hip speed", [round(rows[str(c)]["hip_speed_max_m_s"], 1) for c in cams], "wrist h", [round(rows[str(c)]["wrist_height_m"], 2) for c in cams])
    Path("data/output/video_pose/world3d_obp_validation.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
