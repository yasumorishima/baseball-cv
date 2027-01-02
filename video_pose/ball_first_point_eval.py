"""A path that starts on the ball is taken before one that starts on the thrower's body (ball.py: `from_body`).

Why: looking at the answers of ball_shadow_eval.py, about a dozen paths had their first point on the shirt or a leg and only then followed the real ball. The release is found by following the path back, so it moves.
Rule: a path whose first point is less than 0.10 body heights from the lines of the skeleton (forearms left out) is used only if there is no other. So no answer can disappear, only change.
Development (seen before the rules): TU Delft, made scenes of 104 clips with known ball. At 120 fps the first point was off the ball in 29 of 586 answers, now 12; in the 20 answers that changed the release was 8.5 ms off on average (largest 13.3), now 1.5 (3.8). 240 fps: 1 of 299 changed (5.4 -> 0.8 ms).
  The last point stays on the ball in all 2521. OBP 8-camera throw: 6 of 292 scenes change, 39.2 ms late -> 8.3 early (camera 15), three on camera 21 by 4-8 ms, and two whole ones from the glove side get worse (camera 22: 7.8 and 5.0 early -> 15.6 and 11.7 late).
  Looked at: the new path there holds only the ball's points, the old one had a point from before the release, and its better time was the limit of the calculation, by luck; with clean points camera 22 is 12-19 ms late with the old rule as well (19.0 in the third start), camera 18 6-12. That is a fault of the distance to the wrist from the glove side, not repaired here.
  iPhone throw unchanged.

RULES (committed before the test; run once):
  Test: the 287 views of ball_shadow_eval.py (ASPset-510, 50 fps, 16 people, all kinds of movement) in the same 10 cut versions. I have seen the old answers there and noticed the error on them; the new rule has not been run on them and its numbers come from TU Delft only.
    Counted beforehand with the old answers: the path starts on the body in some version of 38 of the 121 views with an answer, so there is enough to see. No true release is known there, so the test looks at the points, not at milliseconds.
  Old = ball.py at commit f5ea671. Every path that differs is drawn, mixed with as many paths both give, in random order without saying which is which. Two subagents that did not make this answer for each: is the FIRST marked point the ball (any size, in the hand or flying)? Is the LAST one?
  Strict: a point of an old path is the ball if at least one says yes, a point of a new path only if both do. Counted per view (any version):
    better: first point not the ball -> first and last point the ball.   lost: last point the ball -> not.   worse: first point the ball -> not, or lost.
  PASS if all hold: 1. lost in at most 1 view; 2. better in at least 8 views; 3. worse in at most a fifth of the views with better.
  Passed: stays in use. Otherwise ball.py goes back to f5ea671.

RESULT (run once, 2027-01-02): FAILED mark 2: better in 6 views (mark 8), lost 0, worse 1. 52 of 2870 versions in 11 views changed; in the other 27 of the 38 views there was no other path to take. The judges agree on 65 of 66 first and 66 of 66 last points (each half of the pictures by its own pair;
  long paths shown with their first three pictures and the last one). In use all the same since the same day (owner's decision; the result stays failed).

usage: python video_pose/ball_first_point_eval.py run --cut C --work W     # as in ball_shadow_eval.py
       python video_pose/ball_first_point_eval.py score --work W --judges A.csv B.csv     # lines "number,yes,no" = first, last
Output: data/output/video_pose/ball_first_point_eval.json
"""
import csv
import json
from pathlib import Path

import ball_shadow_eval as base

base.OLD, base.SEED = "f5ea671", 20270105
OUT = Path("data/output/video_pose/ball_first_point_eval.json")


def score(a):
    W = Path(a.work)
    rows, key = json.loads((W / "answers.json").read_text()), json.loads((W / "key.json").read_text())
    J = [{r[0].strip(): [x.strip() == "yes" for x in r[1:3]] for r in csv.reader(open(f)) if r and r[0].strip().isdigit()} for f in a.judges]
    assert all(set(j) == set(key) and all(len(x) == 2 for x in j.values()) for j in J)
    number = {tuple(v): n for n, v in key.items()}
    V, changed = {k: set() for k in ("better", "lost", "worse")}, [r for r in rows if r["old"] != r["new"]]
    for r in changed:
        o, n = ([f(j[number[r["view"], json.dumps(r[k])]][i] for j in J) for i in (0, 1)] if r[k] else [False, False] for k, f in (("old", any), ("new", all)))
        if not o[0] and all(n):
            V["better"].add(r["view"])
        if o[1] and not n[1]:
            V["lost"].add(r["view"])
        if o[0] and not n[0] or o[1] and not n[1]:
            V["worse"].add(r["view"])
    n = {k: len(v) for k, v in V.items()}
    marks = {"1_lost": n["lost"] <= 1, "2_better": n["better"] >= 8, "3_worse": n["worse"] <= n["better"] / 5}
    res = {"what": __doc__.split("\n")[0], "source": "ASPset-510, CC0, 50 fps; sides and ground cut by us", "views": len({r["view"] for r in rows}), "versions": len(rows), "versions_with_an_answer": sum(r["old"] is not None for r in rows),
           "versions_changed": len(changed), "views_changed": len({r["view"] for r in changed}), **n, "views_counted": {k: sorted(v) for k, v in V.items()},
           "judged": {"paths": len(key), "judges_agree": {k: sum(J[0][x][i] == J[1][x][i] for x in key) for i, k in enumerate(("first", "last"))}}, "marks": marks, "result": "pass" if all(marks.values()) else "fail"}
    OUT.write_text(json.dumps({**res, "changed": changed}, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    base.score = score
    base.main()
