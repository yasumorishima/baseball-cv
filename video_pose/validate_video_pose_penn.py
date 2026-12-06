"""The image detector on real baseball footage: Penn Action (Zhang, Zhu & Derpanis, ICCV 2013) baseball_pitch and
baseball_swing sequences (YouTube clips, frames <= 640x480) have human-labelled 2D joints on every frame. The same
detector as video_pose.py (rtmlib Body balanced: YOLOX-m + RTMPose-m) is run on every `--every`-th frame; the person
box nearest the labelled box is kept (as a user's --pick would). Compared with the labels:
  per-joint error / torso length (PCK@0.2 = share within 20 % of the torso), left-right swaps of a whole limb pair,
  and 2D knee / elbow flexion error (only frames where the 3 joints are labelled visible).
No event is scored (Penn Action has none). Penn Action states no licence: only aggregate numbers are kept, nothing from
the dataset is committed. Cite the paper when quoting the numbers.

usage: python video_pose/validate_video_pose_penn.py --root <dir>/Penn_Action [--every 5] [--out data/output/video_pose/video_pose_penn_validation.json]
"""
import argparse
import json
from pathlib import Path

import numpy as np

import video_pose as vp

# Penn 13 joints (0-based columns here): 0 head (skipped), then pairs shoulder, elbow, wrist, hip, knee, ankle. The
# dataset page lists each pair as left, right, but on these 340 sequences the first column of a pair matched the
# detector's RIGHT joint in 96-100 % of frames in every viewpoint (front, back, left, right; first run of this
# script), i.e. a fixed convention, not a viewpoint effect -> first column = right.
PENN2COCO = {1: 6, 2: 5, 3: 8, 4: 7, 5: 10, 6: 9, 7: 12, 8: 11, 9: 14, 10: 13, 11: 16, 12: 15}
PAIRS = [(5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]
ANG = {"knee_left": (11, 13, 15), "knee_right": (12, 14, 16), "elbow_left": (5, 7, 9), "elbow_right": (6, 8, 10)}


def flex(P, a, b, c):
    u, v = P[a] - P[b], P[c] - P[b]
    return 180 - np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1)))


def main():
    from rtmlib import Body
    from scipy.io import loadmat
    import cv2
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--out", default="data/output/video_pose/video_pose_penn_validation.json")
    ap.add_argument("--pose-mode", choices=["balanced", "performance"], default="balanced")
    ap.add_argument("--actions", default="baseball_pitch,baseball_swing")
    a = ap.parse_args()
    body = Body(mode=a.pose_mode, backend="onnxruntime", device="cpu")
    root = Path(a.root)
    res = {}
    for f in sorted((root / "labels").glob("*.mat")):
        L = loadmat(f)
        act0 = str(L["action"][0])
        if act0 not in a.actions.split(","):
            continue
        act = f"{act0} / {str(L['pose'][0])}"  # Penn's coarse viewpoint label
        r = res.setdefault(act, {"sequences": 0, "frames": 0, "no_person": 0, "err": [], "pck": [], "swap": [],
                                  "ang": {k: [] for k in ANG}})
        r["sequences"] += 1
        X, Y, V, BB = L["x"], L["y"], L["visibility"].astype(bool), L["bbox"]
        for i in range(0, X.shape[0], a.every):
            img = cv2.imread(str(root / "frames" / f.stem / f"{i + 1:06d}.jpg"))
            if img is None or i >= len(BB):
                continue
            G = np.full((17, 2), np.nan)
            vis = np.zeros(17, bool)
            for p, c in PENN2COCO.items():
                G[c] = X[i, p], Y[i, p]
                vis[c] = V[i, p]
            torso = np.linalg.norm((G[5] + G[6]) / 2 - (G[11] + G[12]) / 2)
            if not np.isfinite(torso) or torso < 10:
                continue
            r["frames"] += 1
            boxes = np.asarray(body.det_model(img), float).reshape(-1, 4)
            if len(boxes) == 0:
                r["no_person"] += 1
                continue
            gb = BB[i]  # x1 y1 x2 y2
            j = int(np.argmin(np.linalg.norm((boxes[:, :2] + boxes[:, 2:]) / 2 - (gb[:2] + gb[2:]) / 2, axis=1)))
            k, s = body.pose_model(img, bboxes=[boxes[j].tolist()])
            K = np.asarray(k)[0]
            d = np.linalg.norm(K - G, axis=1) / torso
            r["err"] += list(d[vis])
            r["pck"] += list(d[vis] <= 0.2)
            for p, q in PAIRS:  # a whole pair swapped: each detected joint nearer the other side's label
                if vis[p] and vis[q] and np.linalg.norm(G[p] - G[q]) > 0.2 * torso:
                    r["swap"].append(np.linalg.norm(K[p] - G[q]) + np.linalg.norm(K[q] - G[p]) <
                                     np.linalg.norm(K[p] - G[p]) + np.linalg.norm(K[q] - G[q]))
            for n, (p, q, t) in ANG.items():
                if vis[[p, q, t]].all():
                    r["ang"][n].append(abs(flex(K, p, q, t) - flex(G, p, q, t)))
        if r["sequences"] % 20 == 0:
            print(act, f.stem, r["frames"], flush=True)
    out = {"what": __doc__.split("\n")[0], "every_nth_frame": a.every, "pose_mode": a.pose_mode,
           "source": "Penn Action, Zhang, Zhu & Derpanis, ICCV 2013 (licence not stated; aggregates only)", "actions": {}}
    for act0 in ("baseball_pitch", "baseball_swing"):  # pooled over viewpoints
        rs = [r for k, r in res.items() if k.startswith(act0)]
        res[f"{act0} / all"] = {"sequences": sum(r["sequences"] for r in rs), "frames": sum(r["frames"] for r in rs),
                                "no_person": sum(r["no_person"] for r in rs),
                                **{k: sum((r[k] for r in rs), []) for k in ("err", "pck", "swap")},
                                "ang": {n: sum((r["ang"][n] for r in rs), []) for n in ANG}}
    for act, r in sorted(res.items()):
        e = np.array(r["err"])
        out["actions"][act] = {
            "sequences": r["sequences"], "frames": r["frames"], "frames_without_person": r["no_person"],
            "joint_error_over_torso_median": round(float(np.median(e)), 3),
            "pck_0.2": round(float(np.mean(r["pck"])), 3),
            "left_right_pair_swapped": round(float(np.mean(r["swap"])), 3),
            "angle_abs_error_deg": {n: {"n": len(v), "median": round(float(np.nanmedian(v)), 1),
                                        "p90": round(float(np.nanpercentile(v, 90)), 1)} for n, v in r["ang"].items() if v}}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["actions"], indent=1))


if __name__ == "__main__":
    main()
