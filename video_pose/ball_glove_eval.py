"""Release from the ball when the camera stands on the glove side: does the closest-point rule (ball.py: `release`) come nearer than the fixed distance (`release_time`)?

Why: on the OBP 8-camera throw (120 and 360 fps) the release from clean ball points came 6-19 ms late on the glove side (cameras 18 and 22). At the true release the ball is 0.17 body heights from the wrist in the TU Delft clips (arm side; RELEASE_GAP comes from there), but 0.08 (median) in the OBP cameras.
New rule: the last moment at which the ball is within NEAR_GAP (0.07) body heights of its closest distance to the wrist, if that is earlier; only if the ball was first seen at most NEAR_S (0.05 s) after the closest point.

Development (not a test): OBP mean error 11.0 -> 7.1 ms (camera 18: 6-12 -> 2-3, camera 22: 12-19 -> 4-11, none worse); TU Delft 1.6 -> 2.0 ms at 240 fps, 1.8 -> 2.1 at 120 fps; the same with a shaking wrist (up to 2 % of body height). ASPset-510, the 14 throws of DEV that could be judged (one judge), 33 views: nearer 10, further 0.

Test: ASPset-510 (CC0, 50 fps), the 37 other movements in which the ball finder gives an answer in whole pictures (65 views). Their answers have been looked at for the choice of the ball (ball_first_point_eval.py), never for the time of the release; no error of any of them was computed before these rules.
  Truth: sheets of 9 successive pictures of all three cameras around the fastest 3D wrist (no estimate shown). Two Claude subagents, each alone, name the last picture with the ball at the fingers and the first one with a gap. The release lies between them, so an estimate there has error 0, one outside has its distance to the nearer of the two.
  Left out: no object leaves a hand in the 9 pictures, or the judges differ by more than one picture. Views in which the old answer is more than 100 ms off are left out of the count (another thing was followed, not a matter of this rule).
  Glove / arm side = on which side of the wrist's way the camera stands (agrees with the line between the hips in 36 of 42 development views; the others are tosses and throws across the body).
  At 50 fps the pictures are 20 ms apart, so this test says whether the rule goes the right way on other people, not how exact it is.

PASS if all hold, over all views counted: 1. nearer in at least 6 views; 2. further in at most a quarter of that number; 3. on the glove side the mean error is smaller than before; 4. not more views more than 20 ms early than before.
  Passed: used. Failed: ball.py goes back, the result is written down either way. Run once.

RESULT (run once, 2027-01-02): PASSED. 28 of 37 movements judged, 51 views: nearer 11, further 1 (b3c1-0080-left, -9 -> -15 ms); glove side (29 views) mean 13.4 -> 12.9 ms, arm side 6.1 -> 4.8 ms; more than 20 ms late 6 -> 5, early 2 -> 2. Small: 39 of 51 views do not change.
  Looked at afterwards, before the merge: OBP at 360 fps, no camera worse (18: 6.0 -> 1.8 ms; 22 stays 19 ms EARLY); iPhone throw 1.5 ms earlier.
  ball.py changed again the same day: to run this again take commit 139e3b9.

usage: python video_pose/ball_glove_eval.py score --data ASPSET --cut C --answers A.json --labels A.csv B.csv [--out FILE]   # A.json = answers.json of ball_first_point_eval.py (video-pose-eval materials/aspset-510/results/ball_shadow/first_point), C = its cut videos' .json and .npz
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ball  # noqa: E402
import video_pose as vp  # noqa: E402

FPS = 50
DEV = "04ac-0053 11ac-0031 14ce-0068 4d9e-0058 5ff4-0026 5ff4-0047 b8e1-0044 b8e1-0056 bae6-0058 bae6-0059 c9f8-0049 c9f8-0053 d26c-0070 fb7c-0038 fb7c-0040".split()
OUT = HERE.parent / "data/output/video_pose/ball_glove_eval.json"


def joints(data, clip, lo):
    """3D joints, the faster wrist and the row of its peak in the rows lo .. lo + 70 (the picture numbered 50 on the sheets)."""
    import ezc3d
    c = ezc3d.c3d(str(next(Path(data).rglob(clip + ".c3d"))))
    X = c["data"]["points"][:3].transpose(2, 1, 0)
    J = {n: X[:, i] for i, n in enumerate(c["parameters"]["POINT"]["LABELS"]["value"])}
    hi = min(lo + 70, len(X))
    v = {a: np.r_[0, np.linalg.norm(np.diff(J[a + "_wrist"] - J["pelvis"], axis=0), axis=1)][lo:hi] for a in ("left", "right")}
    arm = max(v, key=lambda a: v[a].max())
    return J, arm, lo + int(np.argmax(v[arm]))


def side(data, clip, view, J, arm, row):
    """'glove' or 'arm': the side of the throw (way of the wrist, seen from above) on which the camera stands."""
    E = np.reshape(json.loads(next(Path(data).rglob(f"{clip[:4]}-{view}.json")).read_text())["extrinsic_matrix"], (4, 4))
    d = J[arm + "_wrist"][min(row + 1, len(J["pelvis"]) - 1)] - J[arm + "_wrist"][row - 1]
    u = -E[:3, :3].T @ E[:3, 3] - J["pelvis"][row]
    left = -d[2] * u[0] + d[0] * u[2] > 0             # y points down
    return "glove" if left == (arm == "right") else "arm"


def truth(labels):
    """clip -> (last picture with the ball at the fingers, first one with a gap), the wider of two judges who are at most one picture apart; None = not a throw, or judges differ."""
    L = [{r[0]: None if "none" in r[1:] else (int(r[1]), int(r[2])) for r in csv.reader(open(f)) if r} for f in labels]
    out = {}
    for k in L[0]:
        v = [x[k] for x in L]
        out[k] = None if None in v or any(max(x[i] for x in v) - min(x[i] for x in v) > 1 for i in (0, 1)) else (min(x[0] for x in v), max(x[1] for x in v))
    return out


def outside(row, span):
    """ms by which a release lies after (+) or before (-) the two pictures between which it happened; 0 between them."""
    return round(float(max(row - span[1], 0) - max(span[0] - row, 0)) * 1000 / FPS, 1)


def views(a):
    T, res = truth(a.labels), []
    for r in json.loads(Path(a.answers).read_text()):
        clip, view = r["view"].rsplit("-", 1)
        if r["side"] is not None or r["feet_at_the_edge"] or not r["new"] or T.get(clip) is None:
            continue
        start = json.loads((Path(a.cut) / f"{r['view']}.json").read_text())["start"]
        J, arm, row = joints(a.data, clip, start)
        z = np.load(Path(a.cut) / f"{r['view']}.npz")
        K, _, info = vp.analyse(z["keypoints"].astype(float), z["scores"].astype(float), FPS, "pitch", None)
        q = np.array(r["new"], float)
        x = ({"rows": q[:, 0].astype(int), "points": q[:, 1:]}, K[:, 9 if info["active_arm"] == "left" else 10], info["events"].get("wrist_peak", info["events"]["release_or_contact"]), ball.body_height_px(K), FPS)
        e = [None if t is None else outside(t + start - row + 50, T[clip]) for t in (ball.release_time(*x), ball.release(*x))]
        res.append({"view": r["view"], "side": side(a.data, clip, view, J, arm, row), "arm_right": info["active_arm"] == arm, "old": e[0], "new": e[1]})
    return T, res


def table(res):
    ok = [r for r in res if r["old"] is not None and r["new"] is not None and abs(r["old"]) <= 100]
    return {s: {"views": len(m), **{k: {"mean_ms": round(float(np.mean([abs(r[k]) for r in m])), 1), "late_over_20_ms": sum(r[k] > 20 for r in m), "early_over_20_ms": sum(r[k] < -20 for r in m), "between_the_pictures": sum(r[k] == 0 for r in m)} for k in ("old", "new")},
                "nearer": sum(abs(r["new"]) < abs(r["old"]) for r in m), "further": sum(abs(r["new"]) > abs(r["old"]) for r in m)}
            for s in ("glove", "arm", "all") if (m := [r for r in ok if s in (r["side"], "all")])}


def marks(a, T, res, t):
    al, gl = t["all"], t.get("glove")
    m = {"1_nearer": al["nearer"] >= 6, "2_further": al["further"] <= al["nearer"] / 4, "3_glove_side": bool(gl) and gl["new"]["mean_ms"] < gl["old"]["mean_ms"], "4_early": al["new"]["early_over_20_ms"] <= al["old"]["early_over_20_ms"]}
    out = {"what": __doc__.split("\n")[0], "source": "ASPset-510, CC0, 50 fps", "error": "ms outside the two pictures between which the ball left the hand, + = late", "movements": len(T), "movements_judged": sum(v is not None for v in T.values()), "views_with_an_answer": len(res), **t, "marks": m, "result": "pass" if all(m.values()) else "fail", "each_view": res}
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "each_view"}, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("do", choices=["score", "dev"])
    for k in ("data", "cut", "answers"):
        p.add_argument("--" + k, required=True)
    p.add_argument("--labels", nargs="+", required=True)
    p.add_argument("--out", default=str(OUT))
    a = p.parse_args()
    T, res = views(a)
    t = table(res)
    if a.do == "dev":
        print(json.dumps(t, indent=1), *res, sep="\n")
        return
    marks(a, T, res, t)


if __name__ == "__main__":
    main()
