"""How far off is the moment the 3D replay calls "front leg highest" (replay3d.leg_lift)? It is an edge of the coloured playback bar.

MEASURED AS FOLLOWS (committed before any result was seen; not a pass / fail test, it only gives the number shown as a rough error)
  Whole tool as used: video_pose.py --mode pitch --view <true view> --body3d, then replay3d.build; its "lift" row.
  Truth = the row where the front knee is highest in the 3D reference, before the throwing wrist is fastest.
  1. ASPset-510 (CC0, 50 fps): the baseball-like throws of 5 people, 3 cameras each (15 views).
  2. the OBP throw, 8 cameras, 60 fps with open shutter (Theia3D knee; the C3D runs up to one source frame, 3 ms, beside the video).
  Error = estimate - truth, ms. A wrong front leg or no row counts as infinitely far off.
  Shown in the page: the 90th percentile of |error| over all views of set 1 (nearest rank), rounded up to 0.05 s; if that is above 0.2 s, no number is given
  and the page says that this edge is rough. Set 2 is one throw from 8 sides and is only reported.

RESULT (run once, rules c91864f): 90 % of set 1 within 0.26 s, so no number was given. The rule in replay3d.leg_lift was then repaired (leg_lift_new_people.py): `score` run today uses the
new rule and would overwrite the result; the old one is at commit b2350d3.

usage: python video_pose/leg_lift_eval.py run --data <ASPset-510 folder> --study ../pitching-pose-one-camera --work W
       python video_pose/leg_lift_eval.py score (same arguments)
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

THROWS = "4d9e-0083r 5ff4-0066r b8e1-0053r c9f8-0065r d26c-0054r".split()
FIRST, LAST, STEP = 480, 1100, 6  # OBP source frames (360 fps); the leg lift is at about 609, foot plant 861, release 975
OUT = Path("data/output/video_pose/leg_lift_eval.json")


def tool(f, view, pick, out):
    if not (out / "body3d.npz").exists():
        r = subprocess.run([sys.executable, "-c", ONE_THREAD, str(Path(__file__).with_name("video_pose.py")), "--input", str(f), "--mode", "pitch", "--view", view,
                            "--pick", pick, "--body3d", "--out", str(out)], capture_output=True, text=True)
        print(out.name, r.returncode, r.stderr[-300:] if r.returncode else "", flush=True)


def aspset(a, name, cam):
    _, _, k, _ = hw.joints(a.data, name)
    f, (x, y) = cut(a, name[:-1], cam, max(0, k - 100), k + 30)
    tool(f, hw.view_of(a.data, name, cam)[1], f"{x:.0f},{y:.0f}", Path(a.work) / "out" / f"{name}-{cam}")


def obp(a, cam):
    import cv2
    import video_pose as vp
    from validate_video_pose_obp_blur import write
    from validate_video_pose_obp_pitch import CAM_VIEW
    f = Path(a.work) / "cut" / f"{cam}.avi"
    f.parent.mkdir(parents=True, exist_ok=True)
    if not f.exists():
        out, part = [], []
        for im in vp.read_frames(cv2.VideoCapture(str(Path(a.study) / "work" / "videos" / f"{cam}.mp4")), FIRST, LAST):
            part.append(im.astype(np.float32))
            if len(part) == STEP:
                out.append(np.mean(part, 0).round().astype(np.uint8))
                part = []
        write(out, 360 / STEP, f)
    tool(f, CAM_VIEW[cam], PICK(a, cam), Path(a.work) / "out" / cam)


def PICK(a, cam):
    """Middle of the pitcher's box in the study's stored detections (its first frame, 700)."""
    x0, y0, x1, y1 = np.load(Path(a.study) / "results" / "kp2d" / f"{cam}.npz")["box"][0]
    return f"{(x0 + x1) / 2:.0f},{(y0 + y1) / 2:.0f}"


def run(a):
    jobs = [(aspset, n, c) for n in THROWS for c in hw.CAMS] + [(obp, f"cam{c}") for c in range(15, 23)]
    with ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(lambda j: j[0](a, *j[1:]), jobs))


def lift(folder, lead):
    import replay3d as rp
    import video_pose as vp
    s = json.loads((folder / "summary.json").read_text())
    if s["lead_leg"] != lead:
        return None, s
    b, k = np.load(folder / "body3d.npz"), np.load(folder / "raw_keypoints.npz")
    try:
        d = rp.build(b["joints"], b["up"], np.where(k["scores"][..., None] >= vp.SCORE_MIN, k["keypoints"], np.nan), s)
    except SystemExit:
        return None, s
    return next((e["row"] for e in d["events"] if e["key"] == "lift"), None), s


def summary(rows):
    e = np.array([np.inf if r["error_ms"] is None else r["error_ms"] for r in rows], float)
    p90 = float(np.sort(abs(e))[int(np.ceil(.9 * len(e))) - 1])
    return {"views": len(rows), "median_ms": float(np.median(e)), "median_abs_ms": float(np.median(abs(e))), "p90_abs_ms": None if np.isinf(p90) else p90,
            "within_50ms": int((abs(e) <= 50).sum()), "none_or_wrong_leg": int(np.isinf(e).sum())}


def score(a):
    asp, one = [], []
    for name in THROWS:
        J, _, k, _ = hw.joints(a.data, name)
        s = max(0, k - 100)
        true = int(np.argmin(J["left_knee"][s:k, 1]))  # y points down
        for cam in hw.CAMS:
            i, info = lift(Path(a.work) / "out" / f"{name}-{cam}", "left")
            asp.append({"clip": f"{name[:-1]}-{cam}", "view": info["view"], "true_row": true, "row": i, "plant": info["events"]["foot_plant"],
                        "error_ms": None if i is None else round((i - true) * 1000 / hw.FPS, 1)})
    sys.path.insert(0, str(Path(a.study) / "src"))
    import theia_ref
    J = theia_ref.load(Path(a.study) / "work" / "theia.c3d")
    true = FIRST + int(np.argmax(J["knee_right"][FIRST:975, 2]))
    for c in range(15, 23):
        i, info = lift(Path(a.work) / "out" / f"cam{c}", "right")
        one.append({"camera": c, "view": info["view"], "true_frame": true, "error_ms": None if i is None else round((FIRST + i * STEP + (STEP - 1) / 2 - true) / .36, 1)})
    d = {"what": __doc__.split("\n")[0], "error": "estimate - truth, ms", "source": "ASPset-510 (CC0); OpenBiomechanics Project, CC BY-NC-SA 4.0",
         "five_people": summary(asp), "obp_throw": summary(one), "views": asp, "cameras": one}
    OUT.write_text(json.dumps(d, indent=1), encoding="utf-8")
    print(json.dumps(d, indent=0))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["run", "score"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--study", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    {"run": run, "score": score}[a.what](a)
