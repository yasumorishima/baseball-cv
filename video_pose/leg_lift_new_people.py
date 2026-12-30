"""Second look at "front leg highest" (replay3d.leg_lift) with a repaired rule, on people not used before for the leg lift.

Why: with the first rule 90 % of 15 views were within 0.26 s (leg_lift_eval.py), above the 0.2 s limit, so the page gives no number. Two causes were found there:
  - the row was looked for after settle(), which lifts the whole picture just before the foot plant (2 of 15 views, and 0.83 s from straight behind);
  - a leg held high has no clear top, so the single highest row jumps about.
Repair: before settle(), the middle of the time the knee stays within 0.1 leg lengths of its top. On the same 15 views (development): 0.26 -> 0.04 s.

RULES (committed before any video of the test set was opened or run)
  Clips: ASPset-510 (CC0, 50 fps), chosen from the 3D joints alone, by hand from a list: people other than the five of leg_lift_eval.py, throwing hand 7 m/s or more and not
    more than 0.1 m below the neck when fastest, a step of 0.5 m or more, the other hand slower than 6 m/s, front knee 0.2 m or more higher than at the landing.
    8 throws of 6 people x 3 cameras = 24 views; all count. The videos of five of these throws were used for the wrist before, never for the leg.
  Changed before any clip was run: the data set gives only the left camera's video for 8a59, so 22 views (its 90 % is the 20th). Nothing else changed.
  Truth, error and the way the tool is run: as in leg_lift_eval.py (the single highest row of the front knee in the 3D joints). A wrong front leg or no row counts as infinitely far off.
  Old = the first rule on the same keypoints.
  PASS if all three hold:
    1. 90 % of the views (nearest rank) within 0.2 s
    2. more views within 50 ms than with the old rule
    3. not more views beyond 0.2 s than with the old rule
  Passed: the page shows the 90th percentile of |error| rounded up to 0.05 s, taken over these views and never less than 0.05 s. Failed: no number, as now, and the marks are not moved.
  Run once.

RESULT (run once, rules c7ce32a): PASSED. 90 % within 0.12 s (19 of 22 within 50 ms, none beyond 0.2 s).
  The rule was replaced again on 2026-12-30 (leg_lift_slow.py): `score` run today would use the newer one; this result is at commit d55d775.
  Not shown by it: that the repair is better. The old rule had 90 % within 0.06 s and 18 of 22 on these clips; all three misses of the new rule are one throw (7b5d-0062: leg held up, sinking slowly).

usage: python video_pose/leg_lift_new_people.py run|score --data <ASPset-510 folder> --work W [--jobs 4]
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import hidden_wrist_eval as hw
import leg_lift_eval as first

THROWS = "4448-0040l 7b5d-0062r 14ce-0058r b3c1-0046r b3c1-0066r bae6-0053r bae6-0073r 8a59-0053l".split()
VIEWS = [(n, c) for n in THROWS for c in hw.CAMS if n[:4] != "8a59" or c == "left"]
OUT = Path("data/output/video_pose/leg_lift_new_people.json")


def old_rule(folder, s, lead):
    """The rule of leg_lift_eval.py: highest row after settle()."""
    import replay3d as rp
    import world3d
    b, ev = np.load(folder / "body3d.npz"), s["events"]
    plant, end = ev["foot_plant"], ev["release_or_contact"]
    if s["lead_leg"] != lead or plant is None or end is None or plant >= end:
        return None
    W, _ = world3d.to_world(rp.smooth(b["joints"], s["fps"]), b["up"].astype(float), lead, plant, end)
    if W is None:
        return None
    W, _ = rp.settle(W, W[:, 23:], lead, plant, s["fps"])
    y = W[:plant + 1, 13 if lead == "left" else 14, 1]
    i = int(np.nanargmax(y)) if np.isfinite(y).any() else None
    return i if i is not None and i < plant else None


def score(a):
    rows = []
    for name in dict.fromkeys(n for n, _ in VIEWS):
        J, arm, k, _ = hw.joints(a.data, name)
        lead, s0 = "left" if arm == "right" else "right", max(0, k - 100)
        true = int(np.argmin(J[f"{lead}_knee"][s0:k, 1]))  # y points down
        for cam in [c for n, c in VIEWS if n == name]:
            f = Path(a.work) / "out" / f"{name}-{cam}"
            i, s = first.lift(f, lead)
            row = {"clip": f"{name[:-1]}-{cam}", "view": s["view"], "true_row": true, "plant": s["events"]["foot_plant"], "leg_right": s["lead_leg"] == lead}
            for key, r in (("old_ms", old_rule(f, s, lead)), ("new_ms", i)):
                row[key] = None if r is None else (r - true) * 1000 // hw.FPS
            rows.append(row)

    def of(key):
        d = first.summary([{"error_ms": r[key]} for r in rows])
        e = [np.inf if r[key] is None else abs(r[key]) for r in rows]
        return d | {"beyond_200ms": int(sum(x > 200 for x in e))}
    old, new = of("old_ms"), of("new_ms")
    marks = {"1_p90_within_200ms": new["p90_abs_ms"] is not None and new["p90_abs_ms"] <= 200, "2_more_within_50ms": new["within_50ms"] > old["within_50ms"],
             "3_not_more_beyond_200ms": new["beyond_200ms"] <= old["beyond_200ms"]}
    d = {"what": __doc__.split("\n")[0], "error": "estimate - truth, ms", "source": "ASPset-510 (CC0)", "passed": all(marks.values()), "marks": marks, "old": old, "new": new, "views": rows}
    OUT.write_text(json.dumps(d, indent=1), encoding="utf-8")
    print(json.dumps(d))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["run", "score"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    if a.what == "score":
        score(a)
    else:
        with ThreadPoolExecutor(a.jobs) as ex:
            list(ex.map(lambda j: first.aspset(a, *j), VIEWS))
