"""Agreement of the blind second look with Claude's Penn release labels, and video_pose re-scored against it.

The second look (2026-12-03) was done by eye on 11-frame strips (video-pose-eval penn_second_look_strips.py: 40 clips
seeded 20261204, the other 127 with offsets seeded 20261205); its per-clip result is the private
video-pose-eval results/penn_release_second_look.csv (Penn Action states no licence, so only aggregates are here).

usage: python video_pose/penn_second_look_eval.py --csv .../penn_release_second_look.csv --api-labels .../penn_release_claude_labels.json
         --root <Penn_Action> --cache <keypoint cache of penn_release_eval.py detect>
writes data/output/video_pose/penn_release_second_look.json
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from penn_release_eval import score_labels

WHAT = ("Second look at all 167 Claude (API) release labels of the Penn Action pitch clips, by eye, blind to the "
        "API label")
METHOD = ("11-frame strips cropped to Penn's box union +25 %, x2, window shifted at random (-3..+3) so the label's "
          "place is hidden; checker = Claude in the coding session (40 clips, seeded 10 per view) and six Claude "
          "subagents (127 clips), same release rule, not told the API label. Same model family as the labeller: not "
          "independent; no person checked.")


def agreement(d):
    d = np.array(d, float)
    return {"n": int(len(d)), "median_frames": float(np.median(d)), "within_1": int((np.abs(d) <= 1).sum()),
            "within_2": int((np.abs(d) <= 2).sum()), "over_2": int((np.abs(d) > 2).sum())}


def build(rows, api):
    """rows of the second-look csv, api = {clip: record} -> (agreement by group, labels for score_labels)."""
    groups = {"all": [], "ball_seen": [], "arm_only": []}
    lab = {}
    for r in rows:
        if int(r["api_label"]) != api[r["clip"]]["frame"]:
            raise SystemExit(f"{r['clip']}: csv api_label {r['api_label']} differs from the API labels file")
        d = int(r["second_look"]) - int(r["api_label"])
        if d != int(r["diff"]):
            raise SystemExit(f"{r['clip']}: diff column {r['diff']} is not second_look - api_label")
        groups["all"].append(d)
        groups["ball_seen" if r["basis"].startswith("ball") else "arm_only"].append(d)
        groups.setdefault(r["view"], []).append(d)
        lab[r["clip"]] = {**api[r["clip"]], "frame": int(r["second_look"])}
    order = ["all", "ball_seen", "arm_only"] + sorted(k for k in groups if k not in ("all", "ball_seen", "arm_only"))
    return {k: agreement(groups[k]) for k in order}, lab


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--csv", required=True)
    ap.add_argument("--api-labels", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", default="data/output/video_pose/penn_release_second_look.json")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.csv, encoding="utf-8")))
    agree, lab = build(rows, json.loads(Path(a.api_labels).read_text()))
    scored = score_labels(lab, a.root, a.cache)
    out = {"what": WHAT, "method": METHOD, "agreement_second_look_minus_api": agree,
           "video_pose_scored_against_second_look": scored["arms"], "source": scored["source"]}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(agree["all"]), "written:", a.out)


if __name__ == "__main__":
    main()
