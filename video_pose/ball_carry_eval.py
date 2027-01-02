"""Release from the ball when its path starts with pictures of the ball in the hand: does leaving those out with the help of the finger tips help (ball.py: without_hand)?

Why: a path that starts about 45 ms before the release, with the ball still in the hand, bends there; the line through its first 50 ms gave the release about 20 ms early (ball_hand_eval.py, ball_front_eval.py).
New rule: the ball is carried while it stays near the estimated finger tips (within CARRY_GAP 0.075 body heights of its closest, less for a ball slow in the picture). Such pictures are left out one by one while the release from the pictures after them lies after them; the release is not later than the moment the ball is seen to get away from the finger tips.

Development (not a test). Real video: TU Delft mean error 2.10 -> 1.98 ms at 240 fps, 2.15 -> 2.12 at 120, 2.57 -> 2.58 at 60; OBP cameras 17 13.7 -> 13.5, 18 3.4 -> 2.9, 22 4.4 -> 4.3, 15 6.5 -> 7.0, 20 17.5 -> 20.8 (two of its three paths 4 and 7 ms worse), 19 and 21 the same; ASPset-510 (84 judged views): one nearer, none further.
  Paths that start 30 ms or more before the release are rare there (one of 726), so the real clips show mainly that nothing breaks; the gain is seen on made paths only.
  Made paths of the half `dev` (this script): first seen 35 and 50 ms before the release 10.9 -> 4.3 ms, the others 4.1 -> 4.3. The glove side from behind (-101 and -124 degrees) gets worse, by 3.0 ms on average: an early and a late error cancelled each other there, and the late one is left.

Test, on MADE ball paths as in ball_hand_eval.py (real arms, release moments and ball speeds from motion capture, ball by calculation): the half `test`, up to 4 pitches of each person. The new rule was never run on that half; the people and pitches are those of ball_front_eval.py. 16 angles half a step beside those of the other tests (three of them were in ball_front_eval.py), 240 and 120 fps.
  It tests the calculation from a path, not the finding of the ball.
PASS if all hold (mean |error|, both frame rates together): 1. first seen 35 and 50 ms before the release: at most 0.6 of before; 2. first seen 5 ms after, 10 and 20 ms before: at most 0.5 ms worse; 3. first seen 35 and 50 ms before: no angle above 10 ms; 4. over all five starts no angle more than 4 ms worse (set at 4 after the 3.0 seen on `dev`); 5. no answer lost.
  Passed: used. Failed: ball.py goes back, the result is written down either way. Run once.

RESULT (run once, 2027-01-02): PASSED. 173 pitches of 50 pitchers: first seen 35 and 50 ms before the release 11.2 -> 4.4 ms, the others 4.2 -> 4.4, largest angle 8.6 (-124 degrees), worst change +3.2 (-101 degrees), none lost.

usage: python video_pose/ball_carry_eval.py --half test --cache DIR [--out FILE]   # DIR holds or gets OBP's pitching_landmarks.zip
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import ball_front_eval as front
import ball_hand_eval as h
from ball_front_eval import ball

OUT = h.OUT.with_name("ball_carry_eval.json")
ANGLES = [x * 22.5 + 11.25 for x in range(-8, 8)]        # 0 = home plate, 90 = throwing-arm side, 180 = behind, -90 = glove side
HELD_MS, SHORT_MS = (-35, -50), (5, -10, -20)


def before(x, elbow):
    """The rules of commit 3ddf485: the pictures with the ball in the hand stay in the path."""
    keep, ball.CARRY_NEAR = ball.CARRY_NEAR, -1.0
    try:
        return ball.release(*x, elbow)
    finally:
        ball.CARRY_NEAR = keep


def one(a):
    P, az, first = a
    rng, E = np.random.default_rng([20270105, int((az % 360) * 100), first % 100]), []
    for p in P:
        for fps in h.RATES:
            x, rel, elbow = front.scene(p, az, fps, first, rng)
            if len(x[0]["rows"]) >= ball.MIN_FRAMES:
                E.append([np.nan if y is None else (y - rel) * 1000 / fps for y in (before(x, elbow), ball.release(*x, elbow))])
    return az, first, np.array(E, float)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--half", choices=["dev", "test"], required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--out", default=str(OUT))
    a = p.parse_args()
    P = front.pitches(a.cache, a.half)
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(one, [(P, z, f) for f in (*HELD_MS, *SHORT_MS) for z in ANGLES]))
    both = {(z, f): E[np.isfinite(E).all(1)] for z, f, E in res}
    M = {k: np.abs(E).mean(0) for k, E in both.items()}
    mean = lambda az, starts: np.mean([M[z, f] for z in az for f in starts], axis=0)
    held, short = mean(ANGLES, HELD_MS), mean(ANGLES, SHORT_MS)
    top = max((float(mean([z], HELD_MS)[1]), z) for z in ANGLES)
    worst = max((float(mean([z], (*HELD_MS, *SHORT_MS)) @ [-1, 1]), z) for z in ANGLES)
    lost = int(sum((np.isfinite(E[:, 0]) & np.isnan(E[:, 1])).sum() for *_, E in res))
    marks = {"1_ball_in_hand": bool(held[1] <= 0.6 * held[0]), "2_short_paths": bool(short[1] - short[0] <= 0.5), "3_largest_angle": bool(top[0] <= 10), "4_no_angle_much_worse": bool(worst[0] <= 4), "5_none_lost": lost == 0}
    two = lambda x: [round(float(y), 1) for y in x]
    out = {"what": __doc__.split("\n")[0], "source": "OpenBiomechanics Project, CC BY-NC-SA 4.0; the ball is made by calculation", "half": a.half, "pitches": len(P), "pitchers": len({x["user"] for x in P}), "values": "mean |error| of the release in ms, [before, now]",
           "first_seen_35_and_50_ms_before": two(held), "first_seen_5_after_10_20_before": two(short), "largest_angle_now": [top[1], round(top[0], 1)], "angle_that_gets_worst": [worst[1], round(worst[0], 1)], "answers_lost": lost, "marks": marks, "result": "pass" if all(marks.values()) else "fail",
           "by_angle": {f"{z}, first seen {f} ms": {"mean_abs": two(M[z, f]), "median": two(np.median(both[z, f], 0)), "n": len(both[z, f])} for z, f in sorted(M)}}
    if a.half == "test":
        Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: x for k, x in out.items() if k != "by_angle"}, indent=1, ensure_ascii=False))
    for z in ANGLES:
        print(z, {f: two(M[z, f]) for f in (*HELD_MS, *SHORT_MS)})


if __name__ == "__main__":
    main()
