"""video_pose.py --body3d on 30 / 60 fps clips of a real throw, against Theia3D (8 cameras).

Clips are made as in validate_video_pose_obp_blur.py (360 fps OBP videos, frames averaged = open shutter) and go through the
tool's own detection, person choice, events, smoothing and 3D step; only the pitcher is picked by hand. One throw, one
left-handed pitcher, lab light. --tilt gets the camera's pitch from the calibration (20-34 deg down), roll is ignored, as a
phone user would do.
Fixed before the first run (2026-12-22):
  settings: 30 fps sharp, 30 fps full blur (1/30 s), 60 fps full blur (1/60 s); starting phases 0 and 6 (60 fps: 0).
  scored cameras 15, 16, 18, 19, 20, 22; 17 and 21 are listed apart (development cameras of the study).
  error = RMSE over source frames 800-1099, and the value at the tool's own release / foot plant minus Theia's at 975 / 861.
  the 3D elbow / trunk is worth offering if its RMSE is below the 2D one on at least 5 of 6 cameras in every setting; the
  knee stays 2D unless 3D wins by the same rule. 2D trunk (unsigned) is compared with the size of Theia's forward tilt.
Second run (same day): the first run took the target direction from the 2D foot plant, which is late from behind; it now comes
from the widest 3D ankle distance (body3d.target_direction, chosen on cameras 17 / 21). So the second run's trunk numbers are not
blind. The first run's summary is kept in the JSON (first_run_direction_from_foot_plant).
Third run (same day): the widest distance can come after the back foot has left the ground (25 deg off on the OBP iPhone clip); the
direction is now taken where the distance first comes within 5 % of its largest. Second summary kept (second_run_direction_from_widest_stride).
Fourth run (2026-12-26): the throwing arm and the release now come from the 3D model's wrists (video_pose.MODEL_WRISTS). Third summary kept (third_run_events_from_2d_wrists).
usage: python video_pose/validate_body3d_obp.py --study ../pitching-pose-one-camera [--cams 15,16] --part /tmp/a.json
       python video_pose/validate_body3d_obp.py --merge /tmp/a.json /tmp/b.json
Output: data/output/video_pose/body3d_obp_validation.json (numbers only; OBP-derived -> CC BY-NC-SA 4.0).
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

import body3d
import video_pose as vp
from validate_video_pose_obp_blur import FIRST, blurred, read, write
from validate_video_pose_obp_pitch import CAM_VIEW, FOOT_PLANT, RELEASE, SRC_FPS

SETTINGS = [(30, 1, (0, 6)), (30, 12, (0, 6)), (60, 6, (0,))]
SCORED = ["15", "16", "18", "19", "20", "22"]
# measure: (2D column, 3D column); the throwing arm is the left, the lead leg the right one
MEASURES = {"elbow": ("elbow_flexion_left", "elbow_flexion_3d_left"),
            "trunk": ("trunk_tilt_from_vertical", "trunk_forward_tilt_3d"),
            "trunk_no_tilt": ("trunk_tilt_from_vertical", "trunk_forward_no_tilt"),
            "knee": ("knee_flexion_right", "knee_3d")}


def truth(study):
    """Theia3D angles per source frame and each camera's tilt, both through the study's frozen code."""
    sys.path[:0] = [str(study / "src"), str(study / "tools")]
    import rig
    import score
    import score_a3i
    import theia_ref
    J1 = score.r1_joints(theia_ref.load(study / "work/theia.c3d"), score.FREEZE["c3d_offsets"][0])
    fc = int(np.flatnonzero(score.VF == FOOT_PLANT)[0])
    T = score.measure_series(score.smooth(J1), "3d", fc, up=np.array([0, 0, 1.0]))
    lo, hi = score.FREEZE["fit_frames"]
    w = (score.VF >= lo) & (score.VF <= hi)
    J2 = score.r2_joints("all")
    sim, _, _ = score.fit_r2_to_r1({k: v[w] for k, v in J2.items()}, {k: v[w] for k, v in J1.items()})
    P = rig.load()
    tilt = {c: float(np.degrees(np.arcsin(-score_a3i.true_up(int(c), sim, P)[2]))) for c in SCORED + ["17", "21"]}
    return score.VF, {"elbow": T["elbow_flexion"], "trunk": T["trunk_tilt"], "trunk_no_tilt": T["trunk_tilt"],
                      "knee": T["knee_flexion"]}, tilt


def one_clip(path, fps, pick, view, tilt, t, VF, T):
    cands, *_ = vp.detect_candidates(path, None, None)
    sel = vp.select_person(cands, pick)
    K, S, _ = vp.from_selection(cands, sel)
    import cv2
    cap = cv2.VideoCapture(str(path))
    raw, _ = vp.run_body3d(path, 0, [None if j is None else c[0][j] for c, j in zip(cands, sel)])
    _, A, info = vp.analyse(K, S, fps, "pitch", view, body3d.project(raw, cap.get(3), cap.get(4)) if vp.MODEL_WRISTS else None)
    ev, arm = info["events"], info["active_arm"]
    J, _ = vp.add_body3d(raw, fps, A, info, "pitch", tilt)
    A["trunk_forward_no_tilt"] = body3d.angles3d(J, body3d.up_vector(0), arm, ev["release_or_contact"])["trunk_forward_tilt_3d"]
    A["knee_3d"] = vp.flexion(J[:, 12], J[:, 14], J[:, 16])
    row = {"arm": arm, "release_frame": None, "plant_frame": None}
    use = (t >= 800) & (t <= 1099)
    for m, cols in MEASURES.items():
        for dim, col in zip(("2d", "3d"), cols):
            ref = np.interp(t, VF, T[m])
            at = {"release": RELEASE, "plant": FOOT_PLANT}
            if m.startswith("trunk") and dim == "2d":
                ref = np.abs(ref)
            e = (A[col] - ref)[use]
            r = {"rmse": round(float(np.sqrt(np.nanmean(e ** 2))), 2) if np.isfinite(e).any() else None,
                 "n": int(np.isfinite(e).sum())}
            for name, key in (("release", "release_or_contact"), ("plant", "foot_plant")):
                i = ev[key]
                if i is None:
                    continue
                i = min(i, len(t) - 1)
                row[f"{name}_frame"] = float(t[i])
                true = float(T[m][np.flatnonzero(VF == at[name])[0]])
                true = abs(true) if m.startswith("trunk") and dim == "2d" else true
                r[f"at_{name}"] = None if np.isnan(A[col][i]) else round(float(A[col][i]) - true, 1)
            row[f"{m}_{dim}"] = r
    return row


def merge(parts):
    cams = {}
    for p in parts:
        cams.update(json.loads(Path(p).read_text()))
    out = {"what": __doc__.split("\n")[0], "licence": "derived from OpenBiomechanics Project data, CC BY-NC-SA 4.0",
           "unit": "degrees; 2 clips per camera at 30 fps (mean of their RMSE), 1 at 60 fps", "summary": {}, "cameras": cams}
    for fps, n, _ in SETTINGS:
        s = f"{fps}fps_exposure{n}"
        out["summary"][s] = {}
        for m in MEASURES:
            v = {d: [float(np.mean([r[f"{m}_{d}"]["rmse"] if r[f"{m}_{d}"]["rmse"] is not None else np.nan
                                    for r in cams[c][s]])) for c in SCORED] for d in ("2d", "3d")}
            rel = {d: [abs(r[f"{m}_{d}"].get("at_release") or np.nan) for c in SCORED for r in cams[c][s]] for d in v}
            out["summary"][s][m] = {
                **{f"rmse_{d}": dict(zip(SCORED, np.round(v[d], 1).tolist())) for d in v},
                **{f"mean_{d}": round(float(np.nanmean(v[d])), 1) for d in v},
                **{f"median_abs_error_at_release_{d}": round(float(np.nanmedian(rel[d])), 1) for d in v},
                "3d_lower_on": int(sum(b < a for a, b in zip(v["2d"], v["3d"])))}
    return out


def _earlier_runs():
    f = Path("data/output/video_pose/body3d_obp_validation.json")
    old = json.loads(f.read_text()) if f.exists() else {}
    third = "third_run_events_from_2d_wrists"
    return {k: old.get(k) for k in ("first_run_direction_from_foot_plant", "second_run_direction_from_widest_stride")} | {third: old.get(third, old.get("summary"))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", type=Path)
    ap.add_argument("--cams", default=",".join(SCORED + ["17", "21"]))
    ap.add_argument("--part")
    ap.add_argument("--merge", nargs="+")
    a = ap.parse_args()
    if a.merge:
        out = {**merge(a.merge), **_earlier_runs()}
        Path("data/output/video_pose/body3d_obp_validation.json").write_text(json.dumps(out, indent=1) + "\n")
        print(json.dumps(out["summary"], indent=1))
        return
    import os
    study, cwd = a.study.resolve(), Path.cwd()
    os.chdir(study)  # the study's loaders use paths relative to its root
    VF, T, tilt = truth(study)
    os.chdir(cwd)
    res = {}
    with tempfile.TemporaryDirectory() as tmp:
        for c in a.cams.split(","):
            frames = read(study / f"work/videos/cam{c}.mp4")
            kb = np.load(study / f"results/kp2d/cam{c}.npz")["box"]
            res[c] = {}
            for fps, n, phases in SETTINGS:
                rows = []
                for ph in phases:
                    imgs, t = blurred(frames, int(SRC_FPS / fps), n, ph)
                    path = Path(tmp) / f"{c}_{fps}_{n}_{ph}.avi"
                    write(imgs, fps, path)
                    b = kb[int(round(t[0])) - FIRST]
                    rows.append({"phase": ph, "tilt": round(tilt[c], 1), **one_clip(
                        path, fps, ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), CAM_VIEW[f"cam{c}"], tilt[c], t, VF, T)})
                    path.unlink()
                res[c][f"{fps}fps_exposure{n}"] = rows
            print("camera", c, "done", flush=True)
            Path(a.part).write_text(json.dumps(res))


if __name__ == "__main__":
    main()
