"""Compare a person's phone clip with professional players measured by motion capture, under the same conditions.

The OBP pitching / hitting joint centres (3D, 360 Hz) of each reference player are seen by a virtual camera from the
same direction as the clip, decimated to the clip's frame rate, and passed through video_pose.analyse() with the
same --view. The clip's own keypoints (video-pose-eval outputs/<clip>/raw_keypoints.npz) go through the same
function. So both sides get the same 2D image angles at the same estimated events (foot plant, release / contact),
including the same estimation errors. Each reference player counts once (median of their pitches / swings).

Declared before running (2026-12-03):
  reference = playing_level milb + independent (pro); college shown for context;
  measures at foot plant: lead knee, back knee, trunk tilt, stride / leg length;
  at release / contact: lead knee, trunk tilt, throwing elbow (pitch; elbow is poor from one view: flagged);
  result per measure = the clip's value and its percentile among the reference players (10th-90th range shown);
  clips that video_pose flags as "foot still moving at the wrist-speed peak" are skipped (events unreliable).
Caveats: perfect keypoints on the reference side (no detector, no blur), camera 7 m / 1.2 m (side views were
insensitive to this in the validation), shadow throws / dry swings vs real pitches / swings with a ball.

Data: The OpenBiomechanics Project (Driveline Baseball), CC BY-NC-SA 4.0; no use by employees/contractors of
professional sports organisations. Clip keypoints stay in the private video-pose-eval repository.

usage: python video_pose/compare_to_pros.py --clips <eval>/outputs/<clip> ... --clips-csv <eval>/clips.csv \
         --pitch-landmarks .../landmarks.csv --poi .../poi_metrics.csv --pitch-metadata .../metadata.csv \
         --hit-landmarks .../landmarks.csv --hit-metadata .../metadata.csv --out-ref data/output/video_pose/... --out-clips ...
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import video_pose as vp
import validate_video_pose_hitting as vh
import validate_video_pose_pitching as vpp

PRO = ("milb", "independent")
# clips.csv view -> (tool view for video_pose, virtual-camera direction)
PITCH_AZ = {v: k for k, v in vpp.TOOL_VIEW.items()}
PITCH_AZ.update({"catcher": 0})            # older rows: facing the camera = from home plate
HIT_AZ = {"side": 90, "pitcher": 0, "pitcher45-chest": 45, "catcher45-chest": 135, "catcher": 180,
          "catcher45-back": -135, "pitcher45-back": -45}
MEASURES = {"pitch": [("foot_plant", "lead_knee"), ("foot_plant", "back_knee"), ("foot_plant", "trunk_tilt"),
                      ("foot_plant", "stride"), ("release_or_contact", "lead_knee"),
                      ("release_or_contact", "trunk_tilt"), ("release_or_contact", "throwing_elbow")],
            "bat": [("foot_plant", "lead_knee"), ("foot_plant", "back_knee"), ("foot_plant", "trunk_tilt"),
                    ("foot_plant", "stride"), ("release_or_contact", "lead_knee"),
                    ("release_or_contact", "trunk_tilt")]}


def values(Kf, A, info):
    """{(event, measure): value} from one analyse() result, using its own lead leg / active arm."""
    lead, arm = info["lead_leg"], info["active_arm"]
    back = "right" if lead == "left" else "left"
    col = {"lead_knee": f"knee_flexion_{lead}", "back_knee": f"knee_flexion_{back}",
           "trunk_tilt": "trunk_tilt_from_vertical", "throwing_elbow": f"elbow_flexion_{arm}",
           "stride": "stride_over_leg_length"}
    out = {}
    for ev, i in info["events"].items():
        if ev in ("foot_plant", "release_or_contact") and i is not None:
            i = min(i, len(Kf) - 1)
            for m, c in col.items():
                v = A[c][i]
                out[(ev, m)] = None if not np.isfinite(v) else float(v)
    return out


def clip_values(d, mode, view):
    z = np.load(Path(d) / "raw_keypoints.npz")
    Kf, A, info = vp.analyse(z["keypoints"].astype(float), z["scores"].astype(float), float(z["fps"]), mode, view)
    return values(Kf, A, info), info, float(z["fps"])


def stride_sign(K, lead):
    """+1 / -1: image x direction of the lead ankle's stride (first frame to foot plant)."""
    j = 15 if lead == "left" else 16
    x = K[:, j, 0]
    x = x[np.isfinite(x)]
    return float(np.sign(x[-1] - x[0])) if len(x) > 1 else 0.0


def reference(mode, az, view, fps, a, rng):
    """{level: {player: [values dict per pitch/swing]}} for one camera direction."""
    step = int(round(360 / fps))
    out = defaultdict(lambda: defaultdict(list))
    signs = []
    if mode == "pitch":
        hands = {r["session_pitch"]: r["p_throws"] for r in csv.DictReader(open(a.poi))}
        meta = {r["session_pitch"]: r for r in csv.DictReader(open(a.pitch_metadata))}
        data = DATA.setdefault("pitch", vpp.load(a.pitch_landmarks, hands))
        for s, (t, X, ev, hand) in data.items():
            if s not in meta:
                continue
            R, C = vpp.camera(X[0], az, hand)
            K = vpp.project(X, R, C)
            ph = int(rng.integers(step))
            k = K[ph::step]
            S = np.where(np.isfinite(k[..., 0]), 1.0, 0.0)
            S[:, :5] = 0.0
            Kf, A, info = vp.analyse(np.nan_to_num(k), S, fps, "pitch", view)
            fp = info["events"]["foot_plant"]
            if fp is not None:
                signs.append((hand, stride_sign(Kf[:fp + 1], info["lead_leg"])))
            out[meta[s]["playing_level"]][meta[s]["user"]].append(values(Kf, A, info))
    else:
        meta = {r["session_swing"]: r for r in csv.DictReader(open(a.hit_metadata))}
        data = DATA.setdefault("bat", vh.load(a.hit_landmarks))
        for s, (t, X, ev) in data.items():
            if s not in meta or not np.isfinite(X[:, 5:17]).all():
                continue
            facing = np.cross(X[0, 5] - X[0, 6], [0, 0, 1.0])
            R, C = vh.camera(X[0], az, np.sign(facing[1]) or 1.0)
            ph = int(rng.integers(step))
            K = vh.project(X[ph::step], R, C)
            K[:, :5] = np.nan
            S = np.ones((len(K), 17))
            S[:, :5] = 0
            Kf, A, info = vp.analyse(K, S, fps, "bat", view)
            out[meta[s]["highest_playing_level"]][meta[s]["user"]].append(values(Kf, A, info))
    return out, signs


DATA = {}


def per_player(players, key):
    """One value per player: the median of their pitches / swings."""
    v = []
    for recs in players.values():
        x = [r[key] for r in recs if r.get(key) is not None]
        if x:
            v.append(float(np.median(x)))
    return np.array(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="+", required=True)
    ap.add_argument("--clips-csv", required=True)
    ap.add_argument("--pitch-landmarks", required=True)
    ap.add_argument("--poi", required=True)
    ap.add_argument("--pitch-metadata", required=True)
    ap.add_argument("--hit-landmarks", required=True)
    ap.add_argument("--hit-metadata", required=True)
    ap.add_argument("--out-ref", required=True, help="pro reference ranges (aggregates only; public)")
    ap.add_argument("--out-clips", required=True, help="the clips vs the reference (private)")
    a = ap.parse_args()
    rows = {r["clip_id"]: r for r in csv.DictReader(open(a.clips_csv))}
    rng = np.random.default_rng(0)
    refs, ref_out, clip_out = {}, {}, {}
    for d in a.clips:
        cid = Path(d).name
        r = rows[cid]
        mode = r["mode"]
        view = "home" if (mode == "pitch" and r["view"] == "catcher") else r["view"]
        fps = round(float(r["fps"]))
        if mode == "pitch" and view == "side":
            # older rows: which side? the stride direction in the image tells (arm side and glove side are mirrored)
            cv, cinfo, _ = clip_values(d, mode, None)
            z = np.load(Path(d) / "raw_keypoints.npz")
            fp = cinfo["events"]["foot_plant"]
            sgn = stride_sign(z["keypoints"][:fp + 1].astype(float), cinfo["lead_leg"])
            pick = None
            for cand in ("side-arm", "side-glove"):
                key = (mode, cand, fps)
                if key not in refs:
                    refs[key] = reference(mode, PITCH_AZ[cand], cand, fps, a, np.random.default_rng(0))
                same = [s for h, s in refs[key][1] if h == r["batter_or_pitcher_side"]]
                if same and np.median(same) == sgn:
                    pick = cand
            view = pick or "side-arm"
        az = PITCH_AZ[view] if mode == "pitch" else HIT_AZ[view]
        key = (mode, view, fps)
        if key not in refs:
            refs[key] = reference(mode, az, view, fps, a, rng)
        ref = refs[key][0]
        cv, cinfo, _ = clip_values(d, mode, view)
        if cinfo["events"].get("plant_at_wrist_peak"):
            # declared rule: video_pose already warns that foot plant and release / contact are unreliable here
            clip_out[cid] = {"mode": mode, "view": view, "skipped": "lead foot still moving at the wrist-speed peak"}
            continue
        res = {}
        for ev, m in MEASURES[mode]:
            pro = np.concatenate([per_player(ref[l], (ev, m)) for l in PRO])
            col = per_player(ref["college"], (ev, m))
            x = cv.get((ev, m))
            res[f"{m} at {ev}"] = {
                "clip": None if x is None else round(x, 1),
                "pro_percentile": None if x is None or not len(pro) else round(100 * float(np.mean(pro < x)), 0),
                "pro_p10_p50_p90": [round(float(np.percentile(pro, q)), 1) for q in (10, 50, 90)],
                "college_p10_p50_p90": [round(float(np.percentile(col, q)), 1) for q in (10, 50, 90)],
                "flag": "throwing elbow: poor from one view (validation)" if m == "throwing_elbow" else None}
        clip_out[cid] = {"mode": mode, "view": view, "fps": fps, "lead_leg": cinfo["lead_leg"],
                         "active_arm": cinfo["active_arm"],
                         "plant_at_wrist_peak": bool(cinfo["events"].get("plant_at_wrist_peak")), "measures": res}
        rk = f"{mode} {view} {fps}fps"
        if rk not in ref_out:
            n = {l: (len(ref[l]), sum(len(v) for v in ref[l].values())) for l in ref}
            ref_out[rk] = {"players_and_trials_by_level": n,
                           "measures": {f"{m} at {ev}": {
                               "pro": [round(float(np.percentile(np.concatenate([per_player(ref[l], (ev, m)) for l in PRO]), q)), 1)
                                       for q in (10, 50, 90)],
                               "college": [round(float(np.percentile(per_player(ref["college"], (ev, m)), q)), 1)
                                           for q in (10, 50, 90)]} for ev, m in MEASURES[mode]}}
    head = {"what": __doc__.split("\n")[0], "reference_levels": list(PRO),
            "values": "2D image angles (deg) / stride over leg length, p10 / p50 / p90 across players (median per player)",
            "events": "estimated by video_pose.analyse on both sides (same rules, same --view)",
            "licence": "derived from OpenBiomechanics Project data, CC BY-NC-SA 4.0"}
    Path(a.out_ref).write_text(json.dumps({**head, "views": ref_out}, indent=1) + "\n")
    Path(a.out_clips).write_text(json.dumps({**head, "clips": clip_out}, indent=1) + "\n")
    for cid, c in clip_out.items():
        if "skipped" in c:
            print(f"\n{cid}: skipped ({c['skipped']})")
            continue
        print(f"\n{cid} ({c['mode']}, {c['view']}, {c['fps']} fps){'  [foot still moving at wrist peak]' if c['plant_at_wrist_peak'] else ''}")
        for k, v in c["measures"].items():
            print(f"  {k:34} clip {v['clip']!s:>6}  pro pct {v['pro_percentile']!s:>5}  pro {v['pro_p10_p50_p90']}  college {v['college_p10_p50_p90']}")


if __name__ == "__main__":
    main()
