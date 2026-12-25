"""Pitcher's foot plant: is the new rule (video_pose.pitch_plant: the lead ankle has come to rest) better than the old one (95 % of the way)?

Why: on three TU Delft clips looked at on 2026-12-25 the old rule fired 0.06-0.15 s before the foot was flat (the foot had stopped going forward
but was still coming down).

Pre-registered (2026-12-25, committed before either test was scored):
  Development: 211 motion-capture pitches of 50 pitchers (people numbered in sorted order, the even ones), 8 virtual cameras, 30-360 fps; 5 rules tried, speed
    threshold 0.7 leg lengths / s chosen there. 8 TU Delft clips used before (pp02-04), looked at with the new rule.
  Test 1 (`mocap`): the other 50 pitchers (192 pitches), truth = force plate reaching 100 N (fp_100_time), 30 / 60 / 120 fps, keypoint noise 0.4 % of body
    height, same 8 cameras. (These pitches were scored with the OLD rule in earlier checks; no rule was chosen on them now.)
    PASS if at every frame rate, over the five side and front cameras together, (a) 90 % of the absolute errors lie within a smaller time than with the old rule,
    (b) the median error is within 20 ms, and (c) no single camera's 90 % value is more than 5 ms worse than with the old rule.
  Test 2 (`real`): 25 TU Delft clips never used before (numpy default_rng(20261225): 6 each of pp02-04, side-on; 1 each of pp05-11, front three-quarter), 240 fps.
    Truth = label of a Claude subagent that saw only numbered picture crops of the front foot, no estimate and not this rule: the first frame in which the whole
    sole is on the ground and the foot has stopped. Clips it cannot judge, or in which the wrong person was followed, are left out and counted.
    PASS if (a) the median absolute error is smaller than the old rule's and at most 25 ms, and (b) at least 80 % are within 50 ms.
  The rule replaces the old one only if both pass. Everything is reported whatever comes out; nothing is changed on the results.
Limits: labels by Claude, not a person; lab video; the same three pitchers (other throws) in development and test for the side-on clips. pp05-11 are new people.

RESULT (2026-12-25, each test run once with the code of commit d3b6c14): FAILED as registered (both had to pass). Test 1 passed. Test 2 failed on (b): 19 of 24 clips (79.2 %) within 50 ms,
  mark 80 %; (a) held (median absolute error 95.8 -> 18.8 ms; the new rule was nearer to the label in all 24). One clip was left out: the window cut for it ended
  before the foot was flat.
  Adopted all the same, by the owner's decision after seeing this result (2026-12-25), because it was nearer than the old rule on every clip and every camera.
  The mark was not moved: do not call this rule "passed".
  Seen afterwards: four of the five misses are 58-104 ms early, three of them with the heel down first and the forefoot lowering slowly while the ankle is
  already still, which an ankle keypoint cannot show.

SHAKY KEYPOINTS (found after the adoption was agreed, 2026-12-25): with keypoint jitter of 2 % of body height the new rule is clearly WORSE than the old one at
  30, 60 and 120 fps (60 fps: 90 % within 160 instead of 68 ms, development half), because a resting ankle then seems to move. At 0.8 % it is worse only in the 90 % value at 60 fps and
  better otherwise, so the guard gives away some accuracy there to stay clear of the bad range. Real clips have 0.1-0.5 % (33 TU Delft,
  6 phone clips, 8 OBP cameras; one OBP camera behind the pitcher 0.7 %: 11 of its 12 runs at 30 fps use the old rule, none at 60 fps or above). So video_pose.analyse goes back to the old rule when the ankle shakes more than
  PLANT_JITTER (1.1 % of the leg length, about 0.7 % of body height; set on the development half). `guard` checks that on the other 50 pitchers.

usage: python video_pose/plant_eval.py mocap --cache data/cache
       python video_pose/plant_eval.py guard --cache data/cache
       python video_pose/plant_eval.py real --out-dirs <folder of video_pose outputs> --labels <csv: file,plant_frame,note>
Output: data/output/video_pose/plant_eval.json (OBP-derived CC BY-NC-SA 4.0; TU Delft CC BY-NC 4.0). No picture is stored.
"""
import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import validate_video_pose_pitching as v
import video_pose as vp

OUT = Path("data/output/video_pose/plant_eval.json")
RATES = {30: 12, 60: 6, 120: 3}
NOISE = 0.004
SIDE_FRONT = (0, 45, 90, -90, -45)


def summary(e):
    e = np.asarray(e, float)
    return {"n": len(e), "median_ms": round(float(np.median(e)), 1), "median_abs_ms": round(float(np.median(np.abs(e))), 1),
            "p90_abs_ms": round(float(np.percentile(np.abs(e), 90)), 1), "within_50ms": round(float(np.mean(np.abs(e) <= 50)), 3)}


def load(cache, half):
    sys.path[:0] = ["core", "body_efficiency"]
    import pandas as pd
    from build_speed_features import RAW, release_csv
    events = ["fp_10_time", "fp_100_time", "BR_time"]
    cols = [f"{c}_{a}" for part in (v.THROW, v.GLOVE, v.LEAD, v.REAR) for c in part.values() for a in "xyz"]
    d = release_csv("pitching_landmarks", cache, ["session_pitch", "time"] + events + cols)
    hand = pd.read_csv(RAW.format("pitching", "poi/poi_metrics.csv")).set_index("session_pitch").p_throws
    user = pd.read_csv(RAW.format("pitching", "metadata.csv")).set_index("session_pitch").user
    out = {}
    for s, g in d.groupby("session_pitch", sort=False):
        if hand.get(s) in ("R", "L") and s in user and g[events].iloc[0].notna().all():
            X = np.full((len(g), 17, 3), np.nan)
            for j, k in v.columns(hand[s]).items():
                X[:, j] = g[[f"{k}_{a}" for a in "xyz"]].values
            out[s] = (g.time.values, X, float(g.fp_100_time.iloc[0]), hand[s], user[s])
    people = sorted({o[4] for o in out.values()})
    keep = set(people[0::2] if half == "dev" else people[1::2])
    return {s: o for s, o in out.items() if o[4] in keep}


def one_pitch(item, noise=NOISE):
    seed, (t, X, truth, hand, _) = item
    rng = np.random.default_rng([20261225, seed])
    rows = []
    for az in v.VIEWS:
        K = v.project(X, *v.camera(X[0], az, hand))
        K = K + rng.normal(0, noise * (np.nanmax(K[:, :, 1]) - np.nanmin(K[:, :, 1])), K.shape)
        for fps, step in RATES.items():
            k, tt = K[::step], t[::step]
            S = np.where(np.isfinite(k[..., 0]), 1.0, 0.0)
            Kf, _, info = vp.analyse(np.nan_to_num(k), S, fps, "pitch", v.TOOL_VIEW[az])
            ev = info["events"]
            old, new = (vp.events(Kf, fps, info["lead_leg"], ev["wrist_peak"], m)["foot_plant"] for m in ("bat", "pitch"))
            rows.append((fps, az, *[np.nan if i is None else (tt[i] - truth) * 1000 for i in (old, new, ev["foot_plant"])], info["plant_rule"] == "ankle at rest"))
    return rows


def mocap(a):
    data = load(a.cache, a.half)
    with ProcessPoolExecutor(4) as ex:
        R = np.array([r for rows in ex.map(one_pitch, enumerate(data.values()), chunksize=8) for r in rows])
    out = {"half": a.half, "pitches": len(data), "pitchers": len({o[4] for o in data.values()}), "no_estimate_old_new": np.isnan(R[:, 2:4]).sum(0).tolist()}
    ok = True
    for fps in RATES:
        r = R[(R[:, 0] == fps) & np.isfinite(R[:, 2:4]).all(1)]
        group = r[np.isin(r[:, 1], SIDE_FRONT)]
        o = {"side_and_front": {"old": summary(group[:, 2]), "new": summary(group[:, 3])},
             "cameras": {v.TOOL_VIEW[az]: {"old": summary(r[r[:, 1] == az, 2]), "new": summary(r[r[:, 1] == az, 3])} for az in v.VIEWS}}
        g = o["side_and_front"]
        o["pass"] = bool(g["new"]["p90_abs_ms"] < g["old"]["p90_abs_ms"] and abs(g["new"]["median_ms"]) <= 20
                         and all(c["new"]["p90_abs_ms"] <= c["old"]["p90_abs_ms"] + 5 for c in o["cameras"].values()))
        ok &= o["pass"]
        out[f"{fps}fps"] = o
    return {**out, "pass": ok}


def guard(a):
    """video_pose.analyse as it is used (new rule, old one for shaky ankles) at several jitters."""
    data = load(a.cache, a.half)
    out = {"half": a.half, "pitches": len(data), "jitter_of_body_height": {}}
    with ProcessPoolExecutor(4) as ex:
        for noise in (0.004, 0.008, 0.02):
            R = np.array([r for rows in ex.map(one_pitch, enumerate(data.values()), [noise] * len(data), chunksize=8) for r in rows])
            R = R[np.isin(R[:, 1], SIDE_FRONT) & np.isfinite(R[:, 2:5]).all(1)]
            out["jitter_of_body_height"][str(noise)] = {
                f"{fps}fps": {"new_rule_used": round(float(r[:, 5].mean()), 3), "old": summary(r[:, 2]), "new_without_guard": summary(r[:, 3]), "as_used": summary(r[:, 4])}
                for fps in RATES for r in [R[R[:, 0] == fps]]}
    return out


def real(a):
    rows, left_out = [], []
    for lab in csv.DictReader(open(a.labels)):
        d = Path(a.out_dirs) / lab["file"].removesuffix(".mp4")
        if not lab["plant_frame"]:
            left_out.append({"file": lab["file"], "why": lab["note"]})
            continue
        info = json.loads((d / "summary.json").read_text())
        raw = np.load(d / "raw_keypoints.npz")
        Kf, _, now = vp.analyse(raw["keypoints"], raw["scores"], info["fps"], "pitch", info["view"])
        first = int(raw["first"])
        ev = now["events"]
        old, new = (vp.events(Kf, info["fps"], now["lead_leg"], ev["wrist_peak"], m)["foot_plant"] for m in ("bat", "pitch"))
        truth = int(lab["plant_frame"])
        rows.append({"file": lab["file"], "label": truth, **{f"{n}_ms": round((first + i - truth) / info["fps"] * 1000, 1) for n, i in (("old", old), ("new", new))}})
    old, new = (summary([r[f"{n}_ms"] for r in rows]) for n in ("old", "new"))
    side = [r for r in rows if r["file"][:4] in ("pp02", "pp03", "pp04")]
    out = {"clips": len(rows), "left_out": left_out, "old": old, "new": new, "side_on_new": summary([r["new_ms"] for r in side]), "rows": rows}
    front = [r["new_ms"] for r in rows if r not in side]
    if front:
        out["front_new"] = summary(front)
    out["pass"] = bool(new["median_abs_ms"] < old["median_abs_ms"] and new["median_abs_ms"] <= 25 and new["within_50ms"] >= 0.8)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("test", choices=["mocap", "real", "guard"])
    ap.add_argument("--cache", type=Path, default=Path("data/cache"))
    ap.add_argument("--half", choices=["dev", "test"], default="test")
    ap.add_argument("--out-dirs")
    ap.add_argument("--labels")
    ap.add_argument("--dry", action="store_true", help="print only (development)")
    a = ap.parse_args()
    r = {"mocap": mocap, "real": real, "guard": guard}[a.test](a)
    print(json.dumps(r, indent=1))
    if not a.dry:
        res = json.loads(OUT.read_text()) if OUT.exists() else {"what": __doc__.split("\n")[0], "error": "estimate - truth, ms",
                                                                "licence": "OBP-derived: CC BY-NC-SA 4.0; TU Delft (DOI 10.4121/17021966): CC BY-NC 4.0"}
        res[a.test] = r
        OUT.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
