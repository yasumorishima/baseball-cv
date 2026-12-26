"""Hidden throwing hand, second try: the wrists of the 3D body model (--body3d) instead of the 2D detector's, only to find the throwing arm and its fastest moment.

Why: from the glove side the 2D detector puts the hidden throwing hand on the other hand (hidden_wrist_eval.py; a repair from the scores failed there and harmed blurred clips).
A 3D body model has to place a whole arm. With --body3d it runs anyway; its wrists, projected into the picture (body3d.project), go to video_pose.analyse(wrists=...).
Landing, angles, ball and the drawn skeleton keep the 2D keypoints.

HOW IT WAS CHOSEN (before this file was committed; development clips only)
  Five models on the 51 development views of hidden_wrist_eval.py, truth = fastest moment of the 3D wrist, within 50 ms / more than 100 ms off: RTMPose-m (now) 25 / 12, RTMPose-x 29 / 9, RTMW-x 38 / 3,
  ViTPose+ base 33 / 9, InstantHMR 32 / 4. RTMW-x, the best there, was worse than now on blurred clips; InstantHMR was better there too (`effects`), so it was taken. Not trained on ASPset-510 or Penn Action (arXiv 2611.09195).
  On the 20 side-on 240 fps TU Delft clips of ball_eval.py (1.1 s around the release) the wrist peak stays as it was: median 20.8 ms early with both, largest 29 ms with the model.

  The 3D model, too, swaps the arms for one to three frames now and then, so jumps are dropped first (video_pose.drop_jumps). Its two numbers: 0.06 / 0.10 / 0.14 s x 0.3 / 0.5 / 0.7 leg lengths tried on the
  development views, Penn Action and the blurred OBP throw; 0.06 s and 0.5 was at least as good as no dropping everywhere (development 33 / 2, glove side 21 / 1 of 30), its neighbours nearly the same.

RULES (committed before any of the new models saw a test clip)
  Test set: the 26 throws x 3 cameras of 9 people of hidden_wrist_eval.py. They were scored there with the 2D keypoints and the failed repair, so the old numbers are known; no 3D-model result is.
  Known from that run: most of the misses left came from throws whose truth is not clear-cut. So a throw counts for the marks only if its 3D joints alone say it is clear: the other hand's top speed below 0.75 and any
    second peak (more than 80 ms away) below 0.95 of the throwing wrist's. All 17 development throws are clear (at most 0.71 and 0.90); of the 26, six are not (14ce-0083, 7b5d-0092, eb61-0037, a779-0080, a779-0083, a779-0085). 60 views count.
  The tool is run as a user runs it (video_pose.py --body3d). Old = the same run without the 3D wrists. Error, sides and the FOUR MARKS as in hidden_wrist_eval.py, unchanged:
    1. more than 100 ms off in at most 10 % of the views, and in at most half as many as before   2. within 50 ms in at least 60 %
    3. glove side: within 50 ms in at least 60 %, and more than before   4. arm side: not worse than before by more than one view, in either count
  PASS if all four hold on the 60 clear views. The same four marks on all 78 views are reported next to it, whatever they say.
  Run once. If it fails, the option stays off and the marks are not moved.

RESULT (run once, rules d02d7c2): FAILED on mark 3. 60 clear views, old -> new: more than 100 ms off 17 -> 4 (6.7 %), within 50 ms 33 -> 42 (70 %); arm side (38) 25 -> 30 and 8 -> 2; glove side (16)
  within 50 ms 7 -> 9 = 56 % (mark 60 %, one view short), more than 100 ms off 6 -> 2. All 78 views: 26 -> 10 and 39 -> 51; marks 1 (12.8 %) and 3 (11 of 20) fail there. More than 50 ms better in 15 of the 60 views, worse in 1.
IN USE ALTHOUGH IT FAILED (video_pose.MODEL_WRISTS, only with --body3d): the rules said that the option stays off; the owner decided otherwise on 2026-12-26, knowing the result. The test views are used up.

usage: python video_pose/model_wrist_eval.py run --set dev|test --data <ASPset-510 folder> --work W      # about 1 min per clip and core
       python video_pose/model_wrist_eval.py score --set dev|test --data <ASPset-510 folder> --work W [--out JSON]
       python video_pose/model_wrist_eval.py effects --work W2 [--out JSON]     # Penn Action and the blurred OBP throw, with the stored 3D joints
"""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import hidden_wrist_eval as hw
from glove_side_eval import ONE_THREAD, cut

OTHER_HAND, SECOND_PEAK = 0.75, 0.95


def clear_truth(data, name):
    """(other hand's top speed, second peak) as shares of the throwing wrist's peak in the 3D joints, inside the clip."""
    J, arm, k, _ = hw.joints(data, name)
    v, u = (np.r_[0, np.linalg.norm(np.diff(J[f"{a}_wrist"], axis=0), axis=1)] for a in (arm, "left" if arm == "right" else "right"))
    w = slice(max(0, k - hw.BEFORE), k + hw.AFTER)
    rest = v.copy()
    rest[max(0, k - 4):k + 5] = 0
    return float(u[w].max() / v[k]), float(rest[w].max() / v[k])


def run(a):
    def go(nc):
        name, cam = nc
        out = Path(a.work) / "out3d" / f"{name}-{cam}"
        if (out / "body3d.npz").exists():
            return
        _, _, k, _ = hw.joints(a.data, name)
        f, (x, y) = cut(a, name[:-1], cam, max(0, k - hw.BEFORE), k + hw.AFTER)
        r = subprocess.run([sys.executable, "-c", ONE_THREAD, str(Path(__file__).with_name("video_pose.py")), "--input", str(f), "--mode", "pitch", "--view", hw.view_of(a.data, name, cam)[1],
                            "--pick", f"{x:.0f},{y:.0f}", "--body3d", "--out", str(out)], capture_output=True, text=True)
        print(name, cam, r.returncode, r.stderr[-200:] if r.returncode else "", flush=True)
    with ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(go, [(n, c) for n in hw.SETS[a.set] for c in hw.CAMS]))


def counts(rows):
    out = {"views": len(rows)}
    for key in ("old_ms", "new_ms"):
        e = np.array([np.inf if r[key] is None else r[key] for r in rows], float)
        out[key[:3]] = {"within_50_ms": int((abs(e) <= 50).sum()), "over_100_ms": int((abs(e) > 100).sum()), "wrong_arm_or_none": int(np.isinf(e).sum()),
                        "median_ms": float(np.median(e)), "median_abs_ms": float(np.median(abs(e)))}
    return out


def judge(rows):
    side = lambda s: [r for r in rows if 22 <= s * r["azimuth_deg"] <= 158]
    al, gl, ar = counts(rows), counts(side(-1)), counts(side(1))
    marks = {"1 far off, all": al["new"]["over_100_ms"] <= 0.10 * al["views"] and al["new"]["over_100_ms"] <= al["old"]["over_100_ms"] / 2,
             "2 near, all": al["new"]["within_50_ms"] >= 0.60 * al["views"],
             "3 near, glove side": gl["new"]["within_50_ms"] >= 0.60 * gl["views"] and gl["new"]["within_50_ms"] > gl["old"]["within_50_ms"],
             "4 arm side not worse": ar["new"]["within_50_ms"] >= ar["old"]["within_50_ms"] - 1 and ar["new"]["over_100_ms"] <= ar["old"]["over_100_ms"] + 1}
    return {"all_sides": al, "glove_side": gl, "arm_side": ar, "marks": marks, "all_marks_hold": all(marks.values())}


def score(a):
    import body3d
    import video_pose as vp
    rows = []
    for name in hw.SETS[a.set]:
        _, arm, k, _ = hw.joints(a.data, name)
        other, second = clear_truth(a.data, name)
        for cam in hw.CAMS:
            d, c = Path(a.work) / "out3d" / f"{name}-{cam}", json.loads((Path(a.work) / "cut" / f"{name[:-1]}-{cam}.json").read_text())
            z = np.load(d / "raw_keypoints.npz")
            K, S, W = z["keypoints"].astype(float), z["scores"].astype(float), body3d.project(np.load(d / "body3d.npz")["joints"].astype(float), *c["size"])
            row = {"clip": f"{name[:-1]}-{cam}", "arm": arm, "azimuth_deg": hw.view_of(a.data, name, cam)[0], "clear": other < OTHER_HAND and second < SECOND_PEAK}
            for key, w in (("old_ms", None), ("new_ms", W)):
                info = vp.analyse(K, S, float(hw.FPS), "pitch", "home", w)[2]
                p = info["events"]["wrist_peak"]
                row[key] = None if p is None or info["active_arm"] != arm else int(round((p + c["start"] - k) * 1000 / hw.FPS))
            rows.append(row)
    main = judge([r for r in rows if r["clear"]])
    res = {"what": __doc__.split("\n")[0], "source": "ASPset-510 (CC0), 50 fps", "set": a.set, "people": len({n[:4] for n in hw.SETS[a.set]}),
           "clear_throws": main, "all_throws": judge(rows), "passed": main["all_marks_hold"], "views": rows}
    print(json.dumps({k: v for k, v in res.items() if k != "views"}, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n")


def effects(a):
    """Folders as in hidden_wrist_eval.effects, plus <work>/penn3d and <work>/blur3d with the model's image positions K (T, 17, 2) per clip."""
    from scipy.io import loadmat
    import validate_video_pose_obp_blur as bl
    import video_pose as vp
    W, out = Path(a.work), {"what": "video_pose with the 2D detector's wrists and with the 3D model's on blurred clips", "source": "Penn Action (aggregates only); OBP 8-camera throw, CC BY-NC-SA 4.0"}
    labels = json.loads((W / "penn/labels.json").read_text())
    for name in ("detector", "model"):
        r = {}
        for key in ("penn_no_view", "penn_with_view"):
            e = []
            for f in sorted((W / "penn3d").glob("*.npz")):
                n = f.stem.split("_")[-1]
                z = np.load(W / "penn/kp" / f"{n}.npz")
                pose = str(loadmat(W / "penn/Penn_Action/labels" / f"{n}.mat")["pose"][0])
                view = {"back": "behind", "front": "home"}.get(pose) if key == "penn_with_view" else None
                ks = ("keypoints", "scores") if "keypoints" in z.files else ("K", "S")
                x = vp.analyse(z[ks[0]].astype(float), z[ks[1]].astype(float), 30.0, "pitch", view, np.load(f)["K"].astype(float) if name == "model" else None)[2]["events"]["release_or_contact"]
                e.append(99 if x is None else x - labels[n]["frame"])
            e = np.abs(e)
            r[key] = {"clips": len(e), "within_1_frame": round(float(np.mean(e <= 1)), 3), "within_2_frames": round(float(np.mean(e <= 2)), 3), "over_3_frames": round(float(np.mean(e > 3)), 3)}
        for n, label in ((12, "1/30 s"), (6, "1/60 s"), (1, "1/360 s")):
            e = []
            for cam, view in bl.CAM_VIEW.items():
                for f in sorted((W / "blur").glob(f"{cam}_*_{n}_*.npz")):
                    z, m = np.load(f), np.load(next((W / "blur3d").glob(f"*{f.stem}.npz")))["K"].astype(float)
                    i = vp.analyse(z["K"], z["S"], int(f.stem.split("_")[1]), "pitch", view, m if name == "model" else None)[2]["events"]["release_or_contact"]
                    e.append(abs(z["t"][min(i, len(z["t"]) - 1)] - bl.RELEASE) * 1000 / bl.SRC_FPS)
            r[f"obp_exposure_{label}"] = {"runs": len(e), "over_100_ms": int(np.sum(np.array(e) > 100)), "median_abs_ms": round(float(np.median(e)), 1)}
        out[name] = r
    print(json.dumps(out, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("part", choices=["run", "score", "effects"])
    ap.add_argument("--set", choices=list(hw.SETS), default="test")
    ap.add_argument("--data")
    ap.add_argument("--work", required=True)
    ap.add_argument("--out")
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    {"run": run, "score": score, "effects": effects}[a.part](a)
