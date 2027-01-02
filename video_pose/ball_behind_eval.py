"""Release from the ball when the camera stands behind the pitcher: does a distance that shrinks with the ball's speed in the picture help (ball.py: NEAR_V, NEAR_MIN)?

Why: from behind (180) and diagonally behind on the glove side (-135) the release from a path first seen after the release came 16-18 ms late in ball_hand_eval.py. There the ball is slow in the picture, so NEAR_GAP (0.07 body heights beyond the closest point to the wrist) is reached late.
New rule: NEAR_GAP shrinks in proportion to the ball's speed in the picture below NEAR_V (16 body heights per second, the speed in the TU Delft clips), down to NEAR_MIN (0.02).

Development (not a test). Real video: TU Delft mean error 1.97 -> 2.02 ms at 240 fps, 2.07 -> 2.10 at 120; OBP camera 17 17.3 -> 13.9, 18 4.0 -> 3.3, 20 19.2 -> 18.6, 22 5.7 -> 4.4, the others the same; ASPset-510 (50 fps, 84 judged views of ball_glove_eval.py): nearer 21, further 3, mean 9.9 -> 7.9 ms outside the two pictures.
  Made paths of the half `dev`: 180 and -135 degrees 12.6 -> 8.3 ms, the four angles between 9.1 -> 6.0, no angle more than 0.1 ms worse; about the same with points and wrist shaken by 1 % of body height.

Test, on MADE ball paths as in ball_hand_eval.py (real arms, release moments and ball speeds from motion capture, ball by calculation): the half `test`, pitches 3 and 4 of each person, never used. The people themselves are those of the test of ball_hand_eval.py (pitches 1 and 2), whose table showed the fault; the angles -157.5, -112.5, 112.5 and 157.5 are in no earlier test.
  16 cameras around the pitcher, 240 and 120 fps, path first seen 5 ms after or 15 ms before the release. It tests the calculation from a path, not the finding of the ball from behind, where the body often hides it.
PASS if all hold (mean |error|, both frame rates and both starts together): 1. 180 and -135 degrees: at most 0.75 of before; 2. the four angles never used: at most 0.85 of before; 3. all 16 angles together smaller than before, and no single angle more than 1.5 ms worse.
  Passed: used. Failed: ball.py goes back, the result is written down either way. Run once.

RESULT (run once, 2027-01-02): PASSED. 73 pitches of 43 pitchers: 180 and -135 degrees 12.8 -> 8.3 ms, the four new angles 9.2 -> 6.0, all 16 angles 7.2 -> 5.5, worst angle +0.1.
  The commit of the rules had one failing unit test (its made ball was slow in the picture, so its expected value changed); ball.py itself is unchanged since. Left: first seen 5 ms after the release, -135 and -157.5 degrees 12 ms, 22.5 and 45 degrees 10-14 ms late.
  ball.py changed again the same day (ball_front_eval.py): to run this again take commit a1ff3cd.

usage: python video_pose/ball_behind_eval.py --half test --cache DIR [--out FILE]   # DIR holds or gets OBP's pitching_landmarks.zip
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import ball_hand_eval as h
from ball_hand_eval import ball

OUT = h.OUT.with_name("ball_behind_eval.json")
ANGLES = [x * 22.5 for x in range(-7, 9)]        # 0 = home plate, 90 = throwing-arm side, 180 = behind, -90 = glove side
FIRST_MS = (5, -15)
BEHIND, BETWEEN = (180.0, -135.0), (157.5, 112.5, -112.5, -157.5)


def later_pitches(cache, half):
    """Pitches 3 and 4 of each person (ball_hand_eval.py used 1 and 2)."""
    return h.load(cache, half, skip=2)


def one(a):
    P, az, first = a
    rng, E, v = np.random.default_rng([20270103, int(az * 10) % 3600, first % 100]), [], ball.NEAR_V
    for p in P:
        for fps in h.RATES:
            x, rel = h.scene(p, az, fps, first, rng)
            if len(x[0]["rows"]) < ball.MIN_FRAMES:
                continue
            r = []
            for ball.NEAR_V in (1e-9, v):        # before: always the full distance
                y = ball.release(*x)
                r.append(np.nan if y is None else (y - rel) * 1000 / fps)
            E.append(r)
    ball.NEAR_V = v
    E = np.array(E)
    return az, first, E[np.isfinite(E).all(1)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--half", choices=["dev", "test"], required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--out", default=str(OUT))
    a = p.parse_args()
    P = later_pitches(a.cache, a.half)
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(one, [(P, az, f) for f in FIRST_MS for az in ANGLES]))
    M = {(az, f): np.abs(E).mean(0) for az, f, E in res}
    mean = lambda az: np.mean([M[z, f] for z in az for f in FIRST_MS], axis=0)
    behind, between, every = mean(BEHIND), mean(BETWEEN), mean(ANGLES)
    worst = max((float(mean([z]) @ [-1, 1]), z) for z in ANGLES)
    marks = {"1_behind": bool(behind[1] <= 0.75 * behind[0]), "2_new_angles": bool(between[1] <= 0.85 * between[0]), "3_every_angle": bool(every[1] < every[0] and worst[0] <= 1.5)}
    two = lambda x: [round(float(y), 1) for y in x]
    out = {"what": __doc__.split("\n")[0], "source": "OpenBiomechanics Project, CC BY-NC-SA 4.0; the ball is made by calculation", "half": a.half, "pitches": len(P), "pitchers": len({x["user"] for x in P}), "values": "mean |error| of the release in ms, [before, now]",
           "behind_and_behind45_glove": two(behind), "angles_never_used": two(between), "all_16_angles": two(every), "worst_angle": [worst[1], round(worst[0], 1)], "marks": marks, "result": "pass" if all(marks.values()) else "fail",
           "by_angle": {str(z): {f"first seen {f} ms": {"mean_abs": two(M[z, f]), "median": two(np.median(next(E for x, y, E in res if (x, y) == (z, f)), 0)), "n": len(next(E for x, y, E in res if (x, y) == (z, f)))} for f in FIRST_MS} for z in ANGLES}}
    if a.half == "test":
        Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: x for k, x in out.items() if k != "by_angle"}, indent=1, ensure_ascii=False))
    for z in ANGLES:
        print(z, [x["mean_abs"] for x in out["by_angle"][str(z)].values()])


if __name__ == "__main__":
    main()
