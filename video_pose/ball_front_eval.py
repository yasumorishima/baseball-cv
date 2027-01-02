"""Release from the ball when the camera stands diagonally in front on the throwing-arm side: do a path seen in perspective and the finger tips help (ball.py: way_back, TIP)?

Why: ball_behind_eval.py left the release 10-14 ms late there when the ball is first seen after it. Two causes, both found on made paths: the ball comes towards the camera and gets faster in the picture, so a straight line leads back to a wrong place; and the path back passes the wrist only after the release.
New rules: a ball that clearly comes towards the camera gets a path x = (a + b t) / (1 + c t) (way_back); the release is also looked for at the finger tips, estimated as the wrist + 0.5 x (elbow to wrist) in the picture, TIP_GAP 0.06 body heights beyond the closest point. The earliest of the moments counts, as before.

Development (not a test). Real video: OBP camera 19 (this direction) 8.1 -> 6.7 ms, 17 13.9 -> 13.7, 20 18.6 -> 17.5, 18 3.3 -> 3.4, the others the same; TU Delft 2.02 -> 2.10 ms at 240 fps, 2.10 -> 2.15 at 120, 2.46 -> 2.57 at 60; ASPset-510 (50 fps, 84 judged views): no gain, mean 7.9 before and now, nearer 7, further 5.
  Made paths of the half `dev`, first seen 5 ms after the release: 22.5 degrees 14.9 -> 6.4 ms, 45 degrees 10.6 -> 7.2. Paths that start 45 ms before the release stay about 20 ms early at several angles, up to 1.1 ms worse than before (straight behind, 22.5 degrees).

Test, on MADE ball paths as in ball_hand_eval.py (real arms, release moments and ball speeds from motion capture, ball by calculation): the half `test`, up to 4 pitches of each person. The new rules were never run on that half; the people and pitches themselves are in the two tests before. Angles 11.25, 33.75 and 56.25 are in no earlier run.
  240 and 120 fps. It tests the calculation from a path, not the finding of the ball.
PASS if all hold (mean |error|, both frame rates together, only paths that had an answer before too): 1. 22.5 and 45 degrees, first seen 5 ms after / 15 ms before the release: at most 0.75 of before; 2. the three new angles, same starts: at most 0.80 of before;
  3. all 16 angles, same starts, together smaller than before and no single angle more than 1.5 ms worse; 4. paths that start 45 ms before the release, all 16 angles together: at most 1.0 ms worse; 5. no answer lost.
  Passed: used. Failed: ball.py goes back, the result is written down either way. Run once.

RESULT (run once, 2027-01-02): PASSED. 173 pitches of 50 pitchers: 22.5 and 45 degrees 9.4 -> 6.2 ms, the three new angles 6.9 -> 4.8, all 16 angles 5.6 -> 4.6, no angle worse; paths from 45 ms before the release 12.3 -> 12.5; 35 answers more, none lost.
  ball.py changed again the same day (ball_carry_eval.py): to run this again take commit f12a90e.

usage: python video_pose/ball_front_eval.py --half test --cache DIR [--out FILE]   # DIR holds or gets OBP's pitching_landmarks.zip
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import ball_hand_eval as h
from ball_hand_eval import ball, v

OUT = h.OUT.with_name("ball_front_eval.json")
ANGLES = [x * 22.5 for x in range(-7, 9)]        # 0 = home plate, 90 = throwing-arm side, 180 = behind, -90 = glove side
FRONT, NEW = (22.5, 45.0), (11.25, 33.75, 56.25)
FIRST_MS = (5, -15)


def pitches(cache, half):
    h.JOINTS = [*h.JOINTS, "elbow_jc"] if "elbow_jc" not in h.JOINTS else h.JOINTS
    return h.load(cache, half) + h.load(cache, half, skip=2)


def scene(p, az, fps, first, rng):
    """h.scene and the elbow in the picture."""
    state = rng.bit_generator.state
    start = p["BR"] - 0.11 + rng.uniform(0, 1 / fps)
    rng.bit_generator.state = state
    x, rel = h.scene(p, az, fps, first, rng)
    g = np.arange(start, min(p["BR"] + 0.14, p["t"][-1]), 1 / fps)
    X0 = np.zeros((17, 3))
    for i, k in ((11, "rear_hip"), (12, "lead_hip"), (15, "rear_ankle_jc"), (16, "lead_ankle_jc")):
        X0[i] = p[k][0]
    E = np.stack([np.interp(g, p["t"], p["elbow_jc"][:, d]) for d in range(3)], -1)
    K = v.project(E[:, None], *v.camera(X0, az, p["hand"]))[:, 0]
    return x, rel, K + rng.normal(0, h.NOISE * x[3], K.shape)


def before(x):
    """The rules of commit 58bc8ef: a straight line, no finger tips."""
    keep, ball.BEND_MIN = ball.BEND_MIN, np.inf
    try:
        return ball.release(*x)
    finally:
        ball.BEND_MIN = keep


def one(a):
    P, az, first = a
    rng, E = np.random.default_rng([20270104, int(az * 100), first % 100] if az >= 0 else [20270104, int((az + 360) * 100), first % 100]), []
    for p in P:
        for fps in h.RATES:
            x, rel, elbow = scene(p, az, fps, first, rng)
            if len(x[0]["rows"]) >= ball.MIN_FRAMES:
                E.append([np.nan if y is None else (y - rel) * 1000 / fps for y in (before(x), ball.release(*x, elbow))])
    return az, first, np.array(E, float)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--half", choices=["dev", "test"], required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--out", default=str(OUT))
    a = p.parse_args()
    P = pitches(a.cache, a.half)
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(one, [(P, z, f) for f in (*FIRST_MS, -45) for z in (*ANGLES, *(NEW if f != -45 else ()))]))
    both = {(z, f): E[np.isfinite(E).all(1)] for z, f, E in res}
    M = {k: np.abs(E).mean(0) for k, E in both.items()}
    mean = lambda az, starts=FIRST_MS: np.mean([M[z, f] for z in az for f in starts], axis=0)
    front, new, every, held = mean(FRONT), mean(NEW), mean(ANGLES), mean(ANGLES, (-45,))
    worst = max((float(mean([z]) @ [-1, 1]), z) for z in ANGLES)
    lost = int(sum((np.isfinite(E[:, 0]) & np.isnan(E[:, 1])).sum() for *_, E in res))
    gained = int(sum((np.isnan(E[:, 0]) & np.isfinite(E[:, 1])).sum() for *_, E in res))
    marks = {"1_front": bool(front[1] <= 0.75 * front[0]), "2_new_angles": bool(new[1] <= 0.80 * new[0]), "3_every_angle": bool(every[1] < every[0] and worst[0] <= 1.5), "4_ball_in_hand": bool(held[1] - held[0] <= 1.0), "5_none_lost": lost == 0}
    two = lambda x: [round(float(y), 1) for y in x]
    out = {"what": __doc__.split("\n")[0], "source": "OpenBiomechanics Project, CC BY-NC-SA 4.0; the ball is made by calculation", "half": a.half, "pitches": len(P), "pitchers": len({x["user"] for x in P}), "values": "mean |error| of the release in ms, [before, now]",
           "front_22.5_and_45": two(front), "angles_never_used": two(new), "all_16_angles": two(every), "worst_angle": [worst[1], round(worst[0], 1)], "first_seen_45_ms_before": two(held), "answers_lost": lost, "answers_gained": gained, "marks": marks, "result": "pass" if all(marks.values()) else "fail",
           "by_angle": {f"{z}, first seen {f} ms": {"mean_abs": two(M[z, f]), "median": two(np.median(both[z, f], 0)), "n": len(both[z, f])} for z, f in sorted(M)}}
    if a.half == "test":
        Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: x for k, x in out.items() if k != "by_angle"}, indent=1, ensure_ascii=False))
    for z in sorted({k[0] for k in M}):
        print(z, {f: two(M[z, f]) for f in (*FIRST_MS, -45) if (z, f) in M})


if __name__ == "__main__":
    main()
