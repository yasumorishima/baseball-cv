"""Throwing hand hidden behind the body: does the repaired wrist (video_pose.hidden_hand) find the fastest moment of the arm better?

Why: from the glove side at 50 fps the release taken from the wrist was 60-200 ms early in 5 of 8 views (glove_side_eval.py), because the detector
puts the hidden throwing hand on the other hand. The repair is used only to find the throwing arm and its fastest moment; the ball, the angles and
the drawn skeleton do not use it.

RULES (committed before any keypoint of the test set was scored or looked at)
  Truth: the fastest moment of the throwing wrist in the 3D joints of ASPset-510 (50 fps), not a seen release: the throws are cricket bowling, rugby passes and
    baseball-like throws without a visible ball. So this tests the wrist peak, not the release.
  Development: 17 throws x 3 cameras of 5 people, and the OBP 8-camera throw. The three numbers in video_pose.py (WRIST_*) were chosen there
    (there, with the final ones: within 50 ms 25 -> 36 of 51 views, more than 100 ms off 12 -> 2).
  Test: 26 throws x 3 cameras of 9 other people, picked by hand from a list made from the 3D joints alone (wrist speed, height, stride). All views count, also from behind.
  Old = the same keypoints without the repair. Error = peak row - truth row, 20 ms a row; no peak or the wrong arm = more than 100 ms off.
  PASS if all four hold:
    1. all views: more than 100 ms off in at most 10 %, and in at most half as many views as before
    2. all views: within 50 ms in at least 60 %
    3. glove side (22-158 deg from the throwing direction): within 50 ms in at least 60 %, and more than before
    4. arm side (22-158 deg): neither the views within 50 ms fewer nor the views more than 100 ms off more than before, by more than one view
  Run once. If it fails, the repair is not used and the marks are not moved.

RESULT (run once, rules f9cf5b6): FAILED on mark 1. 78 views, old -> new: more than 100 ms off 26 -> 10 (12.8 %, mark 10 %), within 50 ms 39 -> 54 (69 %);
  glove side (20 views) within 50 ms 8 -> 14, more than 100 ms off 8 -> 2; arm side (49) 29 -> 36 and 14 -> 6. Marks 2-4 hold. One view got worse by more than 50 ms, 19 better.
AFTER THE RUN (changes nothing above): 8 of the 10 come from three throws whose truth is not clear-cut: in 14ce-0083 and 7b5d-0092 both hands move about equally fast
  (10.7 and 8.7, 8.4 and 8.7 m/s), eb61-0037 has two peaks of 8.2 and 8.0 m/s 120 ms apart. Look at the 3D speeds of both wrists before choosing test throws.
NOT IN USE: `effects` (after the test, clips already used elsewhere) compares with and without it where the arm is blurred, and there it does harm: a fast blurred hand also has a low
  score, so its right positions are thrown away. Penn Action, 167 broadcast-like clips, release within one frame 47 -> 39 % (with --view 60 -> 52 %); OBP throw with a full shutter, more than
  100 ms off in 13 -> 23 of 32 runs. Limited to wrists close to the other wrist the harm almost goes away, but so does the gain (test views within 50 ms 39 -> 44 instead of 54).

usage: python video_pose/hidden_wrist_eval.py run --set dev|test --data <ASPset-510 folder> --work W     # keypoints only
       python video_pose/hidden_wrist_eval.py score --set dev|test --data <ASPset-510 folder> --work W
       python video_pose/hidden_wrist_eval.py effects --work W2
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


def score(a):
    import video_pose as vp
    vp.HIDDEN_HAND = True
    rows = []
    for name in SETS[a.set]:
        _, arm, k, _ = joints(a.data, name)
        for cam in CAMS:
            z = np.load(Path(a.work) / "out" / f"{name}-{cam}" / "raw_keypoints.npz")
            start = json.loads((Path(a.work) / "cut" / f"{name[:-1]}-{cam}.json").read_text())["start"]
            K, S = z["keypoints"].astype(float), z["scores"].astype(float)
            row = {"clip": f"{name[:-1]}-{cam}", "arm": arm, "azimuth_deg": view_of(a.data, name, cam)[0]}
            for key, fix in (("old_ms", lambda K, S: K), ("new_ms", REPAIR)):
                vp.hidden_hand = fix
                info = vp.analyse(K, S, float(FPS), "pitch", "home")[2]
                p = info["events"]["wrist_peak"]
                row[key] = None if p is None or info["active_arm"] != arm else int(round((p + start - k) * 1000 / FPS))
            rows.append(row)

    def of(rows):
        out = {"views": len(rows)}
        for key in ("old_ms", "new_ms"):
            e = np.array([np.inf if r[key] is None else r[key] for r in rows], float)
            out[key[:3]] = {"within_50_ms": int((abs(e) <= 50).sum()), "over_100_ms": int((abs(e) > 100).sum()), "wrong_arm_or_none": int(np.isinf(e).sum()),
                            "median_ms": float(np.median(e)), "median_abs_ms": float(np.median(abs(e)))}
        return out
    side = lambda s: [r for r in rows if 22 <= s * r["azimuth_deg"] <= 158]
    al, gl, ar = of(rows), of(side(-1)), of(side(1))
    marks = {"1 far off, all": al["new"]["over_100_ms"] <= 0.10 * al["views"] and al["new"]["over_100_ms"] <= al["old"]["over_100_ms"] / 2,
             "2 near, all": al["new"]["within_50_ms"] >= 0.60 * al["views"],
             "3 near, glove side": gl["new"]["within_50_ms"] >= 0.60 * gl["views"] and gl["new"]["within_50_ms"] > gl["old"]["within_50_ms"],
             "4 arm side not worse": ar["new"]["within_50_ms"] >= ar["old"]["within_50_ms"] - 1 and ar["new"]["over_100_ms"] <= ar["old"]["over_100_ms"] + 1}
    res = {"what": __doc__.split("\n")[0], "source": "ASPset-510 (CC0), 50 fps", "set": a.set, "people": len({n[:4] for n in SETS[a.set]}),
           "constants": {"WRIST_TRUST": vp.WRIST_TRUST, "WRIST_OFF": vp.WRIST_OFF, "WRIST_SEEN": vp.WRIST_SEEN}, "all": al, "glove_side": gl, "arm_side": ar,
           "marks": marks, "passed": all(marks.values()), "views": rows}
    print(json.dumps({k: v for k, v in res.items() if k != "views"}, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n")


def effects(a):
    """With and without the repair on the stored keypoints of penn_release_eval.py (<work>/penn: kp, labels.json, Penn_Action) and validate_video_pose_obp_blur.py (<work>/blur)."""
    import penn_release_eval as pn
    import validate_video_pose_obp_blur as bl
    import video_pose as vp
    W, out = Path(a.work), {"what": "video_pose with and without hidden_hand on blurred clips", "source": "Penn Action (aggregates only); OBP 8-camera throw, CC BY-NC-SA 4.0"}
    for name, on in (("without", False), ("with", True)):
        vp.HIDDEN_HAND = on
        arms = pn.score_labels(json.loads((W / "penn/labels.json").read_text()), W / "penn/Penn_Action", W / "penn/kp")["arms"]
        r = {"penn_no_view": arms["A_detector"]["all"], "penn_with_view": arms["C_detector_view_offset"]["all"]}
        for n, label in ((12, "1/30 s"), (6, "1/60 s"), (1, "1/360 s")):
            e = []
            for cam, view in bl.CAM_VIEW.items():
                for f in sorted((W / "blur").glob(f"{cam}_*_{n}_*.npz")):
                    z = np.load(f)
                    i = vp.analyse(z["K"], z["S"], int(f.stem.split("_")[1]), "pitch", view)[2]["events"]["release_or_contact"]
                    e.append(abs(z["t"][min(i, len(z["t"]) - 1)] - bl.RELEASE) * 1000 / bl.SRC_FPS)
            r[f"obp_exposure_{label}"] = {"runs": len(e), "over_100_ms": int(np.sum(np.array(e) > 100)), "median_abs_ms": round(float(np.median(e)), 1)}
        out[name] = r
    print(json.dumps(out, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    import video_pose
    REPAIR = video_pose.hidden_hand
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("part", choices=["run", "score", "effects"])
    ap.add_argument("--set", choices=list(SETS), default="test")
    ap.add_argument("--data")
    ap.add_argument("--work", required=True)
    ap.add_argument("--out")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    {"run": run, "score": score, "effects": effects}[a.part](a)
