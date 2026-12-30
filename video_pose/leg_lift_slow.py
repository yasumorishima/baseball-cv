"""Third look at "front leg highest" (replay3d.leg_lift): a rule for legs that are held up and sink slowly.

Why: the rule in use (middle of the time the knee is near its top) was 0.12 s late in all three views of the one throw whose leg sinks slowly (leg_lift_new_people.py).
Candidate, two changes:
  signal: the mean of three heights of the front knee, each in leg lengths and with its own mean taken off: in the 3D body standing on the ground (in use), in the 3D body as the model gives it, and in the
    picture (2D). Putting the body on the ground adds the noise of the standing ankle; near the top the difference to the truth falls from 0.029 to 0.016 leg lengths.
  moment: the centre of the rows within NEAR leg lengths of the top, weighted by (height above that limit) ** POWER.
Chosen among 9 signals and about 30 rules on the 37 views of 11 people used so far, the OBP 8-camera throw and the development half of the OBP pitchers (50 people). In use -> candidate there:
  37 views 90 % 0.05 -> 0.05 s, mean 0.031 -> 0.026, the slowly sinking throw 0.13 -> 0.05; clips that start late, mean 0.041 -> 0.019; 8 cameras, largest 0.02 -> 0.07 (worse).
No real pitcher of that half lets the leg sink slowly (knee within 0.1 leg lengths of its top for 0.11-0.31 s, the same before and after the top).

RULES (committed before the test half of the pitchers was loaded and before any of the videos was opened or run)
  A. `mocap`: the other 50 OBP pitchers (plant_eval.py, half "test"; their knees were never looked at for this). Height of the front knee before the foot plant at 50 fps, plus the error of a real
     estimate: the difference estimate - truth over time of one of the 37 views, drawn at random (the same view for both rules), lined up at the plant; 4 draws per pitch. Also with a leg made to sink by 0.08 leg lengths in 0.15 s
     and 0.30 s after the top (made up: no such pitcher was found). Truth = the highest row of the motion capture.
  B. `videos`: 6 throws of ASPset-510 not used for the leg before, chosen from the 3D joints alone: one clear leg lift of 0.15 m or more, the other foot on the ground. 14ce, 7b5d, b8e1 with 3 cameras,
     1e28 and 8a59 with one: 14 views. None sinks slowly, so this only shows whether the new rule does harm. Three of the people were in the 37 views with other throws.
     Truth and error as in leg_lift_eval.py; a wrong front leg or no row counts as infinitely far off.
  ADOPTED only if all four hold:
    1. A as recorded: the 90 % value is not above that of the rule in use
    2. A sinking in 0.15 s and in 0.30 s: the mean error is at least 25 % smaller than with the rule in use and the 90 % value not larger, in both
    3. B: 90 % (nearest rank, 13th of 14) within 0.2 s
    4. B: the mean error, over the views where both give a row, is at most 10 ms above that of the rule in use
  Otherwise the rule in use stays and the marks are not moved. The number on the page (0.15 s) stays unless the 90 % value of B is above it; then that value rounded up to 0.05 s.
  Run once.

RESULT (run once, rules d8bd2bf): FAILED on mark 3. NOT in use, never call it passed. In use -> candidate:
  A, 192 pitches of 50 pitchers: 90 % within 46 -> 22 ms; sinking in 0.15 s, mean 74 -> 38 ms, 90 % 127 -> 73; in 0.30 s, 147 -> 89 and 281 -> 148. Marks 1 and 2 hold.
  B, 14 views: 2 without a row (both rules alike), so 90 % is not within 0.2 s; in the 12 others mean 68 -> 28 ms, largest 120 -> 60. Mark 4 holds.
AFTER THE RUN (changes nothing above): 14ce-0020 is no throw at all but a person juggling and kicking a football, and 1e28-0048 a swing of a racket; both came into the test because the clips were chosen from the 3D
  joints without looking at a picture. In 14ce-0020 there is no arm throw, so foot plant and "release" fall on one row. The 10 views of real throws: all within 60 ms (in use: 120).
  The 8 clips of leg_lift_new_people.py were then looked at too: all are throws or cricket bowling.

usage: python video_pose/leg_lift_slow.py run   --data <ASPset-510 folder> --work W                       # the 14 views
       python video_pose/leg_lift_slow.py score --data <ASPset-510 folder> --work W --known K1 K2 --cache <folder>  # K1, K2: work folders of the 37 views
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import hidden_wrist_eval as hw
import leg_lift_eval as first
import leg_lift_new_people as second
import replay3d as rp
import video_pose as vp
import world3d

THROWS = "14ce-0020l 14ce-0080r 7b5d-0070r b8e1-0040r 1e28-0048r 8a59-0038l".split()
VIEWS = [(n, c) for n in THROWS for c in hw.CAMS if n[:4] not in ("8a59", "1e28") or c == "right"]
NEAR, POWER = 0.15, 4
DRAWS, SINK, SLOW = 4, 0.08, (0.0, 0.15, 0.30)
OUT = Path("data/output/video_pose/leg_lift_slow.json")


def in_use(y):
    """The rule of replay3d.leg_lift on heights in leg lengths."""
    a = b = top = int(np.nanargmax(y))
    near = y >= y[top] - rp.LIFT_NEAR
    while a > 0 and near[a - 1]:
        a -= 1
    while b < len(y) - 1 and near[b + 1]:
        b += 1
    return (a + b) // 2


def weighted(y):
    a = b = top = int(np.nanargmax(y))
    low = y[top] - NEAR
    while a > 0 and y[a - 1] >= low:
        a -= 1
    while b < len(y) - 1 and y[b + 1] >= low:
        b += 1
    w = (y[a:b + 1] - low) ** POWER
    return int(round(float((np.arange(a, b + 1) * w).sum() / w.sum())))


def estimate(folder, lead):
    """Heights of the front knee up to the plant, leg lengths: (as replay3d uses it, the mean of the three signals); None if the leg or an event is missing."""
    s, b, k = json.loads((folder / "summary.json").read_text()), np.load(folder / "body3d.npz"), np.load(folder / "raw_keypoints.npz")
    plant, end = s["events"]["foot_plant"], s["events"]["release_or_contact"]
    if s["lead_leg"] != lead or plant is None or end is None or plant >= end:
        return None, s
    J, up = rp.smooth(b["joints"], s["fps"]), b["up"].astype(float)
    W, _ = world3d.to_world(J, up, lead, plant, end)
    if W is None:
        return None, s
    K = rp.smooth(np.where(k["scores"][..., None] >= vp.SCORE_MIN, k["keypoints"], np.nan), s["fps"])
    return (W[:plant + 1, 13 if lead == "left" else 14, 1] / world3d.leg_length(W), knee_height(W, J, up, K, lead, plant)), s


def knee_height(W, J, up, K, lead, plant):
    """Mean of the three heights, leg lengths; without the picture's where the knee is not seen in it."""
    j, leg = 13 if lead == "left" else 14, world3d.leg_length(W)
    size = lambda a: np.nanmedian(np.linalg.norm(K[:, a] - K[:, a + 2], axis=1) + np.linalg.norm(K[:, a + 2] - K[:, a + 4], axis=1)) if np.isfinite(K[:, [a, a + 2, a + 4]]).all((1, 2)).any() else 0
    three = [W[:plant + 1, j, 1] / leg, (J @ up)[:plant + 1, j] / leg]
    y, seen = -K[:plant + 1, j, 1], np.isfinite(K[:plant + 1, j, 1])
    if seen.sum() > 1 and (leg2 := max(size(11), size(12))) > 0:  # the longer leg in the picture: the other one may point at the camera
        three.append(np.interp(np.arange(plant + 1), np.flatnonzero(seen), y[seen]) / leg2)
    return np.mean([y - np.nanmean(y) for y in three], 0)


def truth(data, name):
    J, arm, k, _ = hw.joints(data, name)
    lead, s = "left" if arm == "right" else "right", max(0, k - 100)
    leg = np.median(np.linalg.norm(J[f"{lead}_hip"] - J[f"{lead}_knee"], axis=1) + np.linalg.norm(J[f"{lead}_knee"] - J[f"{lead}_ankle"], axis=1))
    return -J[f"{lead}_knee"][s:k, 1] / leg, lead


def errors(a):
    """Estimate - truth over time of the 37 views, backwards from the plant, mean 0: a pair for the two signals."""
    out = []
    for work, views in zip(a.known, ([(n, c) for n in first.THROWS for c in hw.CAMS], second.VIEWS)):
        for name, cam in views:
            T, lead = truth(a.data, name)
            pair, _ = estimate(Path(work) / "out" / f"{name}-{cam}", lead)
            m = min(len(T), len(pair[0]))
            out.append([e - e.mean() for e in ((y[:m] - T[:m])[::-1] for y in pair)])
    return out


def pitch(item, slow):
    """(time, knee height in leg lengths, time of the top) before the plant, 50 fps; slow: seconds in which the leg is made to sink by SINK."""
    t, X, plant, hand, _ = item
    k = 13 if hand == "R" else 14
    leg = np.nanmedian(np.linalg.norm(X[:, k - 2] - X[:, k], axis=1) + np.linalg.norm(X[:, k] - X[:, k + 2], axis=1))
    y = X[:, k, 2] / leg
    m = (t <= plant) & np.isfinite(y)
    t, y = t[m], y[m]
    i = int(np.argmax(y))
    top = t[i]
    if slow:
        n = int(slow / np.diff(t).mean())
        y = np.r_[y[:i], y[i] - SINK * np.linspace(0, 1, n) ** 1.5, np.minimum(y[i:], y[i] - SINK)]
        t = np.r_[t[:i], top + np.arange(n) * slow / n, t[i:] + slow]
    g = np.arange(t[-1], t[0], -1 / hw.FPS)[::-1]
    return g, np.interp(g, t, y), top


def mocap(a):
    import plant_eval
    er, rng, out = errors(a), np.random.default_rng(20261230), {}
    pitches = plant_eval.load(Path(a.cache), a.half)
    for slow in SLOW:
        e = {"in_use": [], "weighted": []}
        for item in pitches.values():
            g, y, top = pitch(item, slow)
            for _ in range(DRAWS):
                x = er[rng.integers(len(er))]
                m = min(len(x[0]), len(y))
                if g[-m] > top - 0.1:  # the error series does not reach back to the leg lift
                    continue
                for key, f, d in (("in_use", in_use, x[0]), ("weighted", weighted, x[1])):
                    e[key].append((g[-m:][f(y[-m:] + d[:m][::-1])] - top) * 1000)
        out[f"sinks_in_{slow:.2f}_s"] = {k: {"n": len(v), "median_ms": round(float(np.median(v)), 1), "mean_abs_ms": round(float(np.mean(np.abs(v))), 1),
                                             "p90_abs_ms": round(float(np.percentile(np.abs(v), 90)), 1)} for k, v in e.items()}
    return {"pitches": len(pitches), "pitchers": len({o[4] for o in pitches.values()}), **out}


def videos(a):
    rows = []
    for name, cam in VIEWS:
        T, lead = truth(a.data, name)
        pair, s = estimate(Path(a.work) / "out" / f"{name}-{cam}", lead)
        r = {"clip": f"{name[:-1]}-{cam}", "view": s["view"], "true_row": int(np.argmax(T)), "plant": s["events"]["foot_plant"]}
        for n, (key, f) in enumerate((("in_use_ms", in_use), ("weighted_ms", weighted))):
            i = None if pair is None else f(pair[n])
            r[key] = None if i is None or i >= len(pair[n]) - 1 else (i - r["true_row"]) * 1000 // hw.FPS
        rows.append(r)
    both = [r for r in rows if r["in_use_ms"] is not None and r["weighted_ms"] is not None]
    return rows, {k: first.summary([{"error_ms": r[f"{k}_ms"]} for r in rows]) | {"mean_abs_ms_where_both": round(float(np.mean([abs(r[f"{k}_ms"]) for r in both])), 1)} for k in ("in_use", "weighted")}


def score(a):
    m = mocap(a)
    print(json.dumps(m, indent=1))
    if a.half == "dev":
        return
    rows, v = videos(a)
    plain, slow = m["sinks_in_0.00_s"], [m[f"sinks_in_{s:.2f}_s"] for s in SLOW[1:]]
    marks = {"1_no_harm_mocap": plain["weighted"]["p90_abs_ms"] <= plain["in_use"]["p90_abs_ms"],
             "2_sinking_25_percent_better": all(s["weighted"]["mean_abs_ms"] <= .75 * s["in_use"]["mean_abs_ms"] and s["weighted"]["p90_abs_ms"] <= s["in_use"]["p90_abs_ms"] for s in slow),
             "3_videos_p90_within_200ms": v["weighted"]["p90_abs_ms"] is not None and v["weighted"]["p90_abs_ms"] <= 200,
             "4_no_harm_videos": v["weighted"]["mean_abs_ms_where_both"] <= v["in_use"]["mean_abs_ms_where_both"] + 10}
    d = {"what": __doc__.split("\n")[0], "error": "estimate - truth, ms", "source": "OpenBiomechanics Project, CC BY-NC-SA 4.0; ASPset-510 (CC0)", "passed": all(marks.values()), "marks": marks,
         "mocap": m, "videos": v, "views": rows}
    OUT.write_text(json.dumps(d, indent=1), encoding="utf-8")
    print(json.dumps({"passed": d["passed"], "marks": marks, "videos": v}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["run", "score"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--known", nargs=2)
    ap.add_argument("--cache")
    ap.add_argument("--half", default="test", choices=["dev", "test"], help="dev: only shows part A on the pitchers the rule was chosen on")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    if a.what == "score":
        score(a)
    else:
        with ThreadPoolExecutor(a.jobs) as ex:
            list(ex.map(lambda j: first.aspset(a, *j), VIEWS))
