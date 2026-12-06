"""Development half split by person: medians that set video_pose's view offsets.

Batters: CONTACT_OFFSET_MS[view] = -median(wrist peak - contact) and PLANT_TO_CONTACT_MS = median(contact - fp_100),
on the even-numbered hitters (sorted user id) seen by a virtual 60 fps camera (no view offset applied).
Pitchers: use validate_video_pose_pitching.py --split person --half dev --no-view (release error medians per view).
usage: python video_pose/dev_offsets_by_person.py --landmarks <hitting landmarks.csv> --metadata <baseball_hitting/data/metadata.csv>
"""
import argparse
import csv

import numpy as np

import validate_video_pose_hitting as V
import video_pose as vp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--landmarks", required=True)
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--fps", type=float, default=60.0)
    a = ap.parse_args()
    meta = list(csv.DictReader(open(a.metadata)))
    person = {r["session_swing"]: r["user"] for r in meta}
    data = V.load(a.landmarks)
    sw = sorted(s for s in data if s in person)
    dev_people = set(sorted({person[s] for s in sw})[0::2])
    sw = [s for s in sw if person[s] in dev_people]
    step = int(round(360 / a.fps))
    peak = {v: [] for v in V.VIEWS}
    fp2c, used = [], 0
    for s in sw:
        t, X, ev = data[s]
        if None in ev.values() or not np.isfinite(X[:, 5:17]).all():
            continue
        used += 1
        facing = np.cross(X[0, 5] - X[0, 6], [0, 0, 1.0])
        chest = np.sign(facing[1]) or 1.0
        idx = np.arange(0, len(t), step)
        fp2c.append(ev["contact_time"] - ev["fp_100_time"])
        for v, az in V.VIEWS.items():
            R, C = V.camera(X[0], az, chest)
            K = V.project(X[idx], R, C)
            K[:, :5] = np.nan
            S = np.ones((len(idx), 17))
            S[:, :5] = 0
            _, _, info = vp.analyse(K, S, a.fps, "bat")
            peak[v].append(t[idx[info["events"]["release_or_contact"]]] - ev["contact_time"])
    print(f"dev hitters {len(dev_people)}, swings used {used}, fps {a.fps}")
    for v in V.VIEWS:
        print(f"{V.TOOL_VIEW[v]:18s} contact offset = {-np.median(peak[v]) * 1000:6.1f} ms (n {len(peak[v])})")
    print(f"plant-to-contact = {np.median(fp2c) * 1000:.1f} ms")


if __name__ == "__main__":
    main()
