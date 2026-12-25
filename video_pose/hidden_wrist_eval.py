"""Throwing hand hidden behind the body: does the repaired wrist (video_pose.hidden_hand) find the fastest moment of the arm better?

usage: python video_pose/hidden_wrist_eval.py run --set dev|test --data <ASPset-510 folder> --work W     # keypoints only
       python video_pose/hidden_wrist_eval.py score --set dev|test --data <ASPset-510 folder> --work W
"""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from glove_side_eval import ONE_THREAD, cut, one, to_image

FPS, BEFORE, AFTER = 50, 60, 30
# person-action, throwing arm: throws found in the 3D joints (wrist at or above the neck when fastest, 8 m/s or more, a stride)
SETS = {"dev": "4d9e-0058r 4d9e-0065r 4d9e-0083r 4d9e-0093r 5ff4-0024r 5ff4-0047r 5ff4-0066r 5ff4-0068r b8e1-0020r b8e1-0040r b8e1-0053r c9f8-0053r c9f8-0065r "
               "d26c-0054r d26c-0070r d26c-0080r d26c-0092r".split(),
        "test": "04ac-0053r 11ac-0031r 14ce-0058r 14ce-0074r 14ce-0083r 7b5d-0032r 7b5d-0062r 7b5d-0070r 7b5d-0092r a779-0077l a779-0080l a779-0083l a779-0085l "
                "b3c1-0035r b3c1-0046r b3c1-0066r b3c1-0073r bae6-0053r bae6-0058r bae6-0073r bae6-0088r eb61-0026l eb61-0037r eb61-0052l fb7c-0038r fb7c-0040r".split()}
CAMS = ("left", "mid", "right")


def joints(data, name):
    """3D joints (mm), throwing arm, row of its fastest wrist, direction rear -> front foot there."""
    import ezc3d
    c = ezc3d.c3d(str(one(data, f"{name[:-1]}.c3d")))
    X = c["data"]["points"][:3].transpose(2, 1, 0)
    J = {n: X[:, i] for i, n in enumerate(c["parameters"]["POINT"]["LABELS"]["value"])}
    arm, other = ("left", "right") if name[-1] == "l" else ("right", "left")
    v = np.r_[0, np.linalg.norm(np.diff(J[f"{arm}_wrist"], axis=0), axis=1)]
    k = int(np.argmax(v))
    return J, arm, k, J[f"{other}_ankle"][k] - J[f"{arm}_ankle"][k]


def view_of(data, name, cam):
    """Camera angle from the throwing direction, in the names of video_pose.py: + = arm side."""
    J, arm, k, d = joints(data, name)
    E = np.reshape(json.loads(one(data, f"{name[:4]}-{cam}.json").read_text())["extrinsic_matrix"], (4, 4))
    u = -E[:3, :3].T @ E[:3, 3] - J["pelvis"][k]
    a = float(np.degrees(np.arctan2(d[2] * u[0] - d[0] * u[2], d[0] * u[0] + d[2] * u[2]))) * (1 if arm == "right" else -1)
    names = {0: "home", 45: "home45-arm", 90: "side-arm", 135: "behind45-arm", 180: "behind", -45: "home45-glove", -90: "side-glove", -135: "behind45-glove", -180: "behind"}
    return round(a), names[min(names, key=lambda n: abs(n - a))]


def run(a):
    def go(nc):
        name, cam = nc
        out = Path(a.work) / "out" / f"{name}-{cam}"
        if (out / "raw_keypoints.npz").exists():
            return
        _, _, k, _ = joints(a.data, name)
        f, (x, y) = cut(a, name[:-1], cam, max(0, k - BEFORE), k + AFTER)
        r = subprocess.run([sys.executable, "-c", ONE_THREAD, str(Path(__file__).with_name("video_pose.py")), "--input", str(f), "--mode", "pitch", "--view", view_of(a.data, name, cam)[1],
                            "--pick", f"{x:.0f},{y:.0f}", "--out", str(out)], capture_output=True, text=True)
        print(name, cam, r.returncode, r.stderr[-200:] if r.returncode else "", flush=True)
    with ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(go, [(n, c) for n in SETS[a.set] for c in CAMS]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("part", choices=["run", "score"])
    ap.add_argument("--set", choices=list(SETS), required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    {"run": run}[a.part](a)
