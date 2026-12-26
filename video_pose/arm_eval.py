"""Throwing arm of a pitcher: is the right one chosen when a wrist put on the other hand is not believed (video_pose.apart_hands)?

Why: at 60 fps the wrong arm was taken in 5 of 62 TU Delft clips (foot_plant_eval.py), and with it the wrong front foot, release and elbow. Cause: the glove hand,
hidden behind the body, is put on the throwing hand for a few frames and back; the two jumps (17000-23000 px/s) are faster than the throw (7000 px/s).

FIRST TRY (rules 06b8284, run once): wrists smoothed at 4 Hz. FAILED: wrong arms before -> 4 Hz on ASPset-510 7 -> 1 of 72 (50 fps) and 1 -> 1 (25 fps), Penn Action 20 -> 13 of 141, but motion
  capture 20-37 -> 85-117 of 1744 in each setting (1-2 -> 5-7 %; mark: no more than before): smoothing also flattens the short, fast throw against the slower glove arm. Not used. Its numbers: arm_eval_4hz.json.
  The development half of the motion capture had not been looked at beforehand; it would have shown this.

SECOND TRY, RULES (committed before this rule was run on any of the test sets; the totals of the first try on the same sets were known, so they are not fresh)
  Rule: where the wrists are nearer than 0.3 leg lengths, the one with the lower score, if that is below 0.6, is replaced by the straight line between its other frames; then the arm is the faster
    wrist as before. Only the choice changes, not the wrist used for the release, and not with the 3D model's wrists.
  Development (wrong arms, before -> new): 110 TU Delft clips at 240 / 120 / 80 / 60 / 40 / 30 fps from different first frames 20 -> 0 of 1430; 51 views of 5 people of ASPset-510 at 50 and 25 fps
    4 -> 0 of 102; OBP 8-camera throw with blur 0 -> 0 of 128; motion capture, development half, 7 -> 7 of 1552. The same for 0.2 to 0.3 leg lengths and a score limit from 0.6 up.
    Jitter of 0.8 and 2 % of body height: gain kept. Scores drawn at random (worst case for a rule that uses them): TU Delft 12 -> 10 of 385, ASPset-510 4 -> 4, motion capture 9 -> 11 of 1552.
  Tests:
    A. ASPset-510, 9 other people, 26 throws x 3 cameras, at 50 and at 25 fps. The arm is known from the 3D joints. Throws 14ce-0083 and 7b5d-0092 (both hands about equally fast in 3D) are
       counted apart: 72 views.
    B. Penn Action, broadcast-like clips, 30 fps, blurred: truth = Penn's hand-made keypoints, the wrist whose largest movement over 3 frames is at least 1.5 times the other's; the rest is
       left out and counted. Also the release within one frame of the stored labels.
    C. OBP motion capture, test half by pitcher (validate_video_pose_pitching.py), 8 camera directions, 30 / 60 / 120 fps, keypoint jitter 0 and 2 % of body height. Its keypoints have no scores,
       so with score 1 the rule cannot act; the wrists get random scores from 0.3 to 0.9 instead, for both rules: this looks for harm only.
  PASS if all hold:
    A. at 50 and at 25 fps: wrong in at most 2 of the 72 views, and not in more views than before
    B. wrong in no more clips than before; releases within one frame: at most one clip fewer than before
    C. in each of the 6 settings: at most 0.5 % of the runs (8 of 1744) more wrong arms than before
  Run once. If it fails, the rule is not used and the marks are not moved.
RESULT (run once, rules 25f392c): FAILED mark A by one view: wrong at 50 fps 7 -> 3 of 72 (mark: at most 2), at 25 fps 1 -> 0. B holds (20 -> 17 of 141; releases within one frame 47.3 -> 46.7 %, one clip),
  C holds (0 to 8 more of 1744, with random scores). So it was switched off; since 2026-12-26 it is in use by the owner's decision (HANDS_APART = True). It stays failed.
AFTER THE RUN (changes nothing above): of the 72 views 5 were put right and 1 made wrong (14ce-0074, left 1613 and right 1597 px/s); in the other 2 (a779, seen from in front and from behind) both wrists are
  detected with a score near 0.8 and the glove hand is simply faster in the picture: no jump, another cause. Penn: 6 put right, 3 made wrong; 10 of the 17 left are seen from behind.
  Any third try needs people not used here: these three sets have now been looked at twice.
  Limit fixed beforehand: the fault itself was seen at 60 fps in one place (TU Delft, pitchers pp05 and pp06), and those clips are development data. The tests show whether the choice holds on other
  people and does no harm; they are no unseen proof that this very fault is gone.

usage: python video_pose/arm_eval.py --aspset-work W --penn <dir with Penn_Action, kp, labels.json> --landmarks landmarks.csv --poi poi_metrics.csv --metadata metadata.csv --out <json>
"""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import hidden_wrist_eval as hw
import penn_release_eval as pn
import validate_video_pose_pitching as v
import video_pose as vp

RULES = {"before": False, "new": True}
UNCLEAR = ("14ce-0083r", "7b5d-0092r")


def arms(K, S, fps):
    out = {}
    for n, on in RULES.items():
        vp.HANDS_APART = on
        out[n] = vp.analyse(K, S, fps, "pitch", "home")[2]["active_arm"]
    return out


def aspset(work):
    out = {}
    for st in (1, 2):
        for part in ("clear", "both hands equally fast"):
            r = {"views": 0, **{n: 0 for n in RULES}}
            for name in hw.SETS["test"]:
                if (name in UNCLEAR) == (part == "clear"):
                    continue
                for cam in hw.CAMS:
                    z = np.load(Path(work) / "out" / f"{name}-{cam}" / "raw_keypoints.npz")
                    a = arms(z["keypoints"].astype(float)[::st], z["scores"].astype(float)[::st], hw.FPS / st)
                    r["views"] += 1
                    for n in RULES:
                        r[n] += a[n] != ("left" if name[-1] == "l" else "right")
            out[f"{hw.FPS // st}fps, {part}"] = r
    return out


def penn(folder):
    folder = Path(folder)
    lab = json.loads((folder / "labels.json").read_text())
    r, near = {"clips": 0, "arm_unclear_in_hand_made_keypoints": 0, **{n: 0 for n in RULES}}, {}
    for sid, L in pn.clips(folder / "Penn_Action"):
        T = int(L["nframes"][0][0])
        mv = {}
        for p, side in ((6, "left"), (5, "right")):
            w = np.c_[L["x"][:T, p], L["y"][:T, p]].astype(float)
            w[L["visibility"][:T, p] == 0] = np.nan
            d = np.linalg.norm(w[3:] - w[:-3], axis=1)
            mv[side] = float(np.nanmax(d)) if np.isfinite(d).any() else np.nan
        hi, lo = max(mv, key=lambda k: np.nan_to_num(mv[k])), min(mv.values())
        if not np.isfinite(lo) or mv[hi] < 1.5 * lo:
            r["arm_unclear_in_hand_made_keypoints"] += 1
            continue
        z = np.load(folder / "kp" / f"{sid}.npz")
        a = arms(z["keypoints"].astype(float), z["scores"].astype(float), pn.FPS)
        r["clips"] += 1
        for n in RULES:
            r[n] += a[n] != hi
    for n, on in RULES.items():
        vp.HANDS_APART = on
        near[n] = pn.score_labels(lab, folder / "Penn_Action", folder / "kp")["arms"]["A_detector"]["all"]
    return {"wrong_arm": r, "release": near}


def mocap_one(job):
    fps, noise, az, data = job
    rng, step, bad, n = np.random.default_rng(int(fps + az % 360 + noise * 1000)), int(round(v.SRC_FPS / fps)), {k: 0 for k in RULES}, 0
    for t, X, _, hand in data:
        K = v.project(X, *v.camera(X[0], az, hand))
        if noise:
            K = K + rng.normal(0, noise * (np.nanmax(K[:, :, 1]) - np.nanmin(K[:, :, 1])), K.shape)
        k = K[int(rng.integers(step))::step]
        S = np.where(np.isfinite(k[..., 0]), 1.0, 0.0)
        S[:, :5] = 0.0
        S[:, 9:11] *= rng.uniform(.3, .9, (len(S), 2))
        a = arms(np.nan_to_num(k), S, v.SRC_FPS / step)
        n += 1
        for q in RULES:
            bad[q] += a[q] != ("right" if hand == "R" else "left")
    return (fps, noise), n, bad


def mocap(a):
    with open(a.poi) as f:
        hands = {r["session_pitch"]: r["p_throws"] for r in csv.DictReader(f)}
    with open(a.metadata) as f:
        person = {r["session_pitch"]: r["user"] for r in csv.DictReader(f)}
    data = v.load(a.landmarks, hands)
    data = [data[s] for s in v.split([s for s in data if s in person], "test", person)]
    out = {}
    with ProcessPoolExecutor(4) as ex:
        for (fps, noise), n, bad in ex.map(mocap_one, [(f, q, az, data) for f in (30, 60, 120) for q in (0, .02) for az in v.VIEWS]):
            r = out.setdefault(f"{fps}fps, jitter {noise:g}", {"runs": 0, **{k: 0 for k in RULES}})
            r["runs"] += n
            for k in RULES:
                r[k] += bad[k]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for x in ("aspset-work", "penn", "landmarks", "poi", "metadata", "out"):
        ap.add_argument(f"--{x}", required=True)
    a = ap.parse_args()
    A, B, C = aspset(a.aspset_work), penn(a.penn), mocap(a)
    ck = [A["50fps, clear"], A["25fps, clear"]]
    w, near = B["wrong_arm"], {n: round(r["within_1"] * r["n"]) for n, r in B["release"].items()}
    marks = {"A_other_people": all(r["new"] <= 2 and r["new"] <= r["before"] for r in ck),
             "B_broadcast_like": w["new"] <= w["before"] and near["new"] >= near["before"] - 1,
             "C_motion_capture": all(r["new"] <= r["before"] + .005 * r["runs"] for r in C.values())}
    res = {"what": __doc__.split("\n")[0], "numbers": "wrong arms", "source": "ASPset-510 (CC0); Penn Action (aggregates only); OpenBiomechanics Project, CC BY-NC-SA 4.0",
           "aspset": A, "penn": B, "motion_capture": C, "marks": marks, "result": "pass" if all(marks.values()) else "fail"}
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
