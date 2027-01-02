"""The thrower's shadow on the grass is not taken for the ball (ball.py: `on_ground`).

Why: in ball_foot_eval.py two answers (5ff4, bae6) went from the body down to the shadow at the feet.
Rule: a path is refused if, within 0.15 s of the wrist-speed peak, it ends less than 0.2 body heights above the lower ankle and more than 0.4 below the hand at its fastest, and falls steeper than 45 degrees.
Development (seen before the rules): ASPset-510 scenes of ball_foot_eval.py (129): both shadows gone, nothing else changes. OBP 8-camera throw (292 scenes): no answer changes. TU Delft, 4761 made scenes: no right answer lost (2509), nothing else changes either.
  Without the steepness the ball of the OBP pitcher, who throws from near the ground, was lost or moved on camera 19 (it falls at 16-27 degrees there, the shadows at 59-68).

RULES (committed before the test; run once):
  Test: the other movements of ASPset-510 (CC0, 50 fps) in which a wrist is faster than 7 m/s against the pelvis (3D joints given): 103 clips of 16 people, 287 views. The ball finder has never been run on them. All kinds of movement (throws, serves, kicks, passes, runs), not sorted beforehand:
    the last test failed because I sorted wrongly. Below the 100 fps of ball.py, `search` is called directly. Keypoints: RTMPose-m in the boxes given with the data.
  Each view in 10 versions: side to which the hand goes not cut, or cut 0.15 / 0.3 / 0.45 / 0.6 body heights beyond the wrist at its fastest, each with the whole ground or cut 0.15 body heights below the lower ankle (a phone held close).
  Old = ball.py at commit ba720fb. Only answers that differ can show anything: for every view each different path of old and new that the other one does not give is drawn, mixed with as many paths both give, in random order without saying which is which.
  Two subagents that did not make this judge each picture on their own: is the thing marked last one small thrown ball in flight? "Ball" if at least one says yes (the strict side for a path that was taken away, and the same judgement is used for a path that came instead).
  Counted per view:
    gone_ball: an old path that is a ball is missing in new.   gone_wrong: an old path that is not a ball is missing in new.   came_wrong: new gives a path that is not a ball and that old did not give in that version.
  PASS if all hold: 1. gone_ball in at most 1 view; 2. gone_wrong in at least 5 views; 3. came_wrong in at most a fifth of the views with gone_wrong.
  If 1 and 3 hold but not 2: "not shown" (nothing harmed, too few shadows to tell); that is not a pass.
  Passed: stays in use. Otherwise ball.py goes back to ba720fb.

RESULT (run once, 2027-01-02): FAILED marks 2 and 3. gone_ball 0, gone_wrong 4 views (mark 5), came_wrong 1 (mark 4 / 5). Both judges gave the same answer for all 16 pictures. ball.py is back to ba720fb: to run this again take commit efbd0db.
  The four: a shadow in two views of one football kick, empty grass beside a runner, a racket; for the racket the next answer was the racket again. So nothing right was lost, but shadows were rare: 23 of 2870 versions changed.

usage: python video_pose/ball_shadow_eval.py run --cut C --work W     # C: cut videos + keypoints (glove_side_eval.cut, rows 35 before to 25 after the fastest wrist; people: never commit); W gets answers.json, key.json and the pictures to judge
       python video_pose/ball_shadow_eval.py score --work W --judges A.csv B.csv     # lines "number,yes" or "number,no"
Output: data/output/video_pose/ball_shadow_eval.json
"""
import argparse
import csv
import json
import subprocess
import tempfile
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import ball
import video_pose as vp
from ball_two_eval import window
from ball_way_eval import old_ball

OLD, FPS, SIDES, SEED = "ba720fb", 50, (None, 0.15, 0.3, 0.45, 0.6), 20270104
OUT = Path("data/output/video_pose/ball_shadow_eval.json")


def load(f):
    """Filtered keypoints, peak row, body height, wrist, pictures of the window and its first row."""
    import cv2
    cv2.setNumThreads(1)
    warnings.simplefilter("ignore", RuntimeWarning)
    z = np.load(f.with_suffix(".npz"))
    K, _, info = vp.analyse(z["keypoints"].astype(float), z["scores"].astype(float), FPS, "pitch", None)
    peak = info["events"].get("wrist_peak", info["events"]["release_or_contact"])
    lo, hi = window(peak, len(K), FPS)
    return K, peak, ball.body_height_px(K), K[:, 9 if info["active_arm"] == "left" else 10], list(vp.read_frames(cv2.VideoCapture(str(f)), lo, hi)), lo


def one(a):
    """Answers of old and new in every version: [[row, x, y], ...] in the cut video, or null."""
    f, old_path = a
    K, peak, H, w, full, lo = load(f)
    old, rows = old_ball(old_path), []
    way = np.sign(np.nanmean(np.diff(w[max(0, peak - 2):peak + 3, 0])))
    y = np.nanmax(K[lo:lo + len(full)][:, [15, 16], 1]) + 0.15 * H
    for side in SIDES:
        a0, a1 = 0, full[0].shape[1]
        if side is not None:
            x = int(w[peak, 0] + way * side * H) if np.isfinite(w[peak, 0]) else -1
            if not 0 < x < a1:
                continue
            a0, a1 = (0, x) if way > 0 else (x, a1)
        for tight in (False, True):
            if tight and not y < full[0].shape[0]:
                continue
            G = [g[:int(y) if tight else None, a0:a1].copy() for g in full]
            row = {"view": f.stem, "side": side, "feet_at_the_edge": tight, "old": None, "new": None}
            for key, m in (("old", old), ("new", ball)):
                if key == "new" and row["old"] is None:  # the rule only takes paths away
                    break
                t = m.search(G, lo, w - [a0, 0], peak, H, FPS, K - [a0, 0])
                row[key] = None if t is None else [[int(r), round(float(p[0] + a0), 1), round(float(p[1]), 1)] for r, p in zip(t["rows"], t["points"])]
            rows.append(row)
    return rows


def picture(f, path, number, out):
    """Every picture of the path: the thrower with a ring round the point, below it the place of the point enlarged without a ring."""
    import cv2
    K, peak, H, w, full, lo = load(f)
    cells, m = [], int(0.9 * H)
    c = np.nanmedian(K[peak][[5, 6, 11, 12]], 0)
    for r, x, y in path[:3] + path[3:][-4:]:
        g = cv2.copyMakeBorder(full[r - lo], m, m, m, m, cv2.BORDER_CONSTANT)
        z = max(8, int(0.14 * H))
        small = cv2.resize(g[int(y) + m - z:int(y) + m + z, int(x) + m - z:int(x) + m + z], (360, 360), interpolation=cv2.INTER_CUBIC)
        b = g.copy()
        cv2.circle(b, (int(x) + m, int(y) + m), int(0.07 * H), (0, 0, 255), 2)
        big = cv2.resize(b[max(0, int(c[1])):int(c[1]) + 2 * m, max(0, int(c[0])):int(c[0]) + 2 * m], (360, 360), interpolation=cv2.INTER_AREA)
        cells.append(np.vstack([big, small]))
    img = np.hstack(cells)
    cv2.putText(img, f"No. {number}", (8, 30), 0, 1, (0, 255, 255), 2)
    cv2.imwrite(str(out), img)


def run(a):
    F = sorted(f.with_suffix(".mp4") for f in Path(a.cut).glob("*.npz"))
    W = Path(a.work)
    (W / "judge").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp, "ball_old.py")
        p.write_text(subprocess.run(["git", "show", f"{OLD}:video_pose/ball.py"], check=True, capture_output=True, text=True).stdout)
        with ProcessPoolExecutor(4) as ex:
            rows = [r for g in ex.map(one, [(f, p) for f in F]) for r in g]
    (W / "answers.json").write_text(json.dumps(rows))
    diff, same = {}, {}
    for r in rows:
        for k in ("old", "new"):
            if r[k]:
                (same if r["old"] == r["new"] else diff).setdefault((r["view"], json.dumps(r[k])), None)
    rng = np.random.default_rng(SEED)
    rest = [k for k in same if k not in diff]
    pick = list(diff) + [rest[i] for i in rng.permutation(len(rest))[:max(10, len(diff))]]
    key = {str(i + 1): pick[j] for i, j in enumerate(rng.permutation(len(pick)))}
    (W / "key.json").write_text(json.dumps(key))
    for n, (v, path) in key.items():
        picture(Path(a.cut, v + ".mp4"), json.loads(path), n, W / "judge" / f"{int(n):03d}.png")
    print(len(F), "views", len(rows), "versions; to judge:", len(key))  # not how many differ, so that nobody can tell


def score(a):
    W = Path(a.work)
    rows, key = json.loads((W / "answers.json").read_text()), json.loads((W / "key.json").read_text())
    J = [{r[0].strip(): r[1].strip() == "yes" for r in csv.reader(open(f)) if r and r[0].strip().isdigit()} for f in a.judges]
    assert all(set(j) == set(key) for j in J)
    is_ball = {tuple(key[n]): any(j[n] for j in J) for n in key}
    V = {k: set() for k in ("gone_ball", "gone_wrong", "came_wrong")}
    changed = [r for r in rows if r["old"] != r["new"]]
    for r in changed:
        V["gone_ball" if is_ball[r["view"], json.dumps(r["old"])] else "gone_wrong"].add(r["view"])
        if r["new"] and not is_ball[r["view"], json.dumps(r["new"])]:
            V["came_wrong"].add(r["view"])
    n = {k: len(v) for k, v in V.items()}
    marks = {"1_gone_ball": n["gone_ball"] <= 1, "2_gone_wrong": n["gone_wrong"] >= 5, "3_came_wrong": n["came_wrong"] <= n["gone_wrong"] / 5}
    res = {"what": __doc__.split("\n")[0], "source": "ASPset-510, CC0, 50 fps; sides and ground cut by us", "views": len({r["view"] for r in rows}), "versions": len(rows), "with_an_answer": {k: sum(r[k] is not None for r in rows) for k in ("old", "new")},
           "versions_changed": len(changed), "views_counted": {k: sorted(v) for k, v in V.items()}, **n, "judged": {"paths": len(key), "judges_agree": sum(J[0][n] == J[1][n] for n in key), "ball": sum(is_ball.values())}, "marks": marks,
           "result": "pass" if all(marks.values()) else "not shown" if marks["1_gone_ball"] and marks["3_came_wrong"] else "fail"}
    OUT.write_text(json.dumps({**res, "changed": changed}, indent=1) + "\n")
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--cut", required=True)
    p.add_argument("--work", required=True)
    p = sub.add_parser("score")
    p.add_argument("--work", required=True)
    p.add_argument("--judges", nargs=2, required=True)
    a = ap.parse_args()
    (run if a.cmd == "run" else score)(a)


if __name__ == "__main__":
    main()
