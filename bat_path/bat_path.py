"""3D bat path of one motion-capture swing: a web page to turn, play slowly and stop at contact (replay in the style of bat sensors).

Bat: OBP's bat markers (Marker1 = knob end, middle of Marker2 and Marker3 = barrel end). Body: OBP's joint centres, drawn as a plain
figure. Numbers: speed and direction of the sweet spot, as OBP defines it, from a quadratic fitted to 14 frames of its position.
Differences between neighbouring frames are not usable as they are: the frames' times are whole milliseconds, so a step is 3 or 2 ms, not 1/360 s
(`frame_times`). The drawn points are moved to even times and smoothed. The fit was
chosen on the hitters with an even number and tested once on the others (--check, data/output/bat_path/bat_check.json).

Usage:
    python bat_path/bat_path.py --cache data/cache --check          # against OBP's own bat speed and attack angle, 677 swings
    python bat_path/bat_path.py --cache data/cache --swing 204_8    # data/output/bat_path/bat_204_8.html (git-ignored)

Data: The OpenBiomechanics Project (Driveline Baseball), CC BY-NC-SA 4.0.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for folder in ("core", "body_efficiency", "video_pose"):
    sys.path.insert(0, str(ROOT / folder))
import obp_c3d  # noqa: E402
from build_speed_features import RAW, release_csv, xyz  # noqa: E402
from paths import RAW_DIR, output_path  # noqa: E402

FPS = 360.0
KMH = 3.6
MPH = 2.236936
WINDOW, AHEAD = 14, 3        # frames of the quadratic, of these after the frame itself
CONTACT = -2                 # frames from OBP's contact_time to the frame whose values are OBP's "at contact": just BEFORE the hit; the angle rises ~3 deg a frame
PLATE = (-0.45, -0.22)       # back tip of home plate, lab x / y (m): midway between the force plates (C3D corners), x from OBP's photo, +-0.1
SMOOTH = 9                   # frames of the quadratic that smooths what is drawn, before and after the hit separately
START = 0.20                 # the swing is drawn from where the sweet spot is faster than this share of its speed at contact
AFTER = 0.06                 # s drawn after contact
BODY = ["lsjc", "rsjc", "lejc", "rejc", "lwjc", "rwjc", "left_hip", "right_hip", "lkjc", "rkjc", "lajc", "rajc"]
HANDS = ["lhjc", "rhjc"]             # in the hitting tables these are the hands, not the hips
FEET = ["LTOE", "LHEE", "RTOE", "RHEE"]
HEAD = ["LFHD", "RFHD", "LBHD", "RBHD"]
KNOB, TIP = 18, 21           # rows of the page's points
TEMPLATE = Path(__file__).with_suffix(".html")


def frame_times(P, hit):
    """Seconds from the hit of each frame. The published frames are not 1/360 s apart: their times are whole milliseconds (3, 3, 3, 2 ..., 2.78 on
    average). Which steps are 2 and which 3 ms is found from the bat: the choice that changes the sweet spot's speed least from step to
    step (dynamic programming), over the 60 frames before the hit and, separately, the frames after it. Earlier frames: 1/360 s."""
    d = np.full(len(P) - 1, 1 / FPS)
    options = np.array([0.002, 0.003])
    for lo, hi in ((max(0, hit - 60), hit), (hit + 1, min(len(P) - 1, hit + 31))):
        step = np.linalg.norm(np.diff(P[lo:hi + 1], axis=0), axis=1)
        if len(step) < 5 or not (step > 0).all():  # (step > 0) is False for missing values too
            continue
        v = np.log(step[:, None] / options)
        cost, back = np.zeros(2), []
        for i in range(1, len(step)):
            c = cost[:, None] + np.abs(v[i] - v[i - 1][:, None])
            back.append(c.argmin(0))
            cost = c.min(0)
        q = [int(cost.argmin())]
        for b in back[::-1]:
            q.append(int(b[q[-1]]))
        ms = options[q[::-1]]
        if abs(ms.mean() - 1 / FPS) < 0.0001:  # a missing or doubled frame breaks the pattern: then 1/360 s
            d[lo:hi] = ms
    t = np.concatenate([[0], np.cumsum(d)])
    return t - t[hit]


def velocity(P, row):
    """m/s at a row: slope there of a quadratic through the WINDOW frames that end AHEAD frames after it."""
    lo = row + AHEAD - WINDOW + 1
    if lo < 0 or row + AHEAD >= len(P):
        return np.full(3, np.nan)
    x = np.arange(AHEAD - WINDOW + 1, AHEAD + 1) / FPS
    return np.linalg.pinv(np.vander(x, 3, increasing=True))[1] @ P[lo:lo + WINDOW]


def rise(v):
    """Angle of a direction above (+) or below (-) the horizontal, degrees; z up."""
    return float(np.degrees(np.arctan2(v[2], np.hypot(v[0], v[1]))))


def at_hit(P, hit, t):
    """m/s at the last frame before the hit, from the 8 frames up to it (no frame after the hit, true frame times)."""
    x = t[hit - 7:hit + 1]
    return np.linalg.pinv(np.vander(x - t[hit], 3, increasing=True))[1] @ P[hit - 7:hit + 1]


def steady(P, hit, t):
    """Positions for drawing (T, points, 3), 1/360 s apart: each from a quadratic through the SMOOTH frames around it, none of them across the hit."""
    out = np.array(P, float)
    for lo, hi in ((0, hit + 1), (hit + 1, len(P))):
        for i in range(lo, hi):
            a = min(max(lo, i - SMOOTH // 2), hi - SMOOTH)
            if a >= lo:
                w = np.linalg.pinv(np.vander(t[a:a + SMOOTH] - (i - hit) / FPS, 3, increasing=True))[0]
                out[i] = np.tensordot(w, P[a:a + SMOOTH], 1)
    return out


def contact_row(g):
    return int(round((g.contact_time.iloc[0] - g.time.iloc[0]) * FPS)) + CONTACT


def check(cache):
    """Speed and attack angle of every swing against the values in OBP's poi_metrics.csv."""
    d = release_csv("hitting_landmarks", cache, ["session_swing", "time", "contact_time"] + xyz("sweet_spot"))
    rows = []
    for swing, g in d.groupby("session_swing", sort=False):
        v = velocity(g[xyz("sweet_spot")].values, contact_row(g))
        rows.append((swing, np.linalg.norm(v) * MPH, rise(v)))
    r = pd.DataFrame(rows, columns=["session_swing", "speed", "angle"])
    r = r.merge(pd.read_csv(RAW.format("hitting", "poi/poi_metrics.csv"))[["session_swing", "bat_speed_mph_contact_x", "attack_angle_contact_x"]],
                on="session_swing", validate="1:1").merge(
        pd.read_csv(RAW.format("hitting", "metadata.csv"))[["session_swing", "user"]], on="session_swing", validate="1:1")
    out = {"what": "our value minus OBP's own (same recordings, so this checks the calculation, not the measuring system)", "frames": WINDOW}
    for name, part in (("chosen_on", r[r.user % 2 == 0]), ("tested_on", r[r.user % 2 == 1])):
        out[name] = {"hitters": int(part.user.nunique()), "swings_without_a_value": int((part.speed - part.bat_speed_mph_contact_x).isna().sum())}
        for key, a, b in (("bat_speed_mph", part.speed, part.bat_speed_mph_contact_x), ("attack_angle_deg", part.angle, part.attack_angle_contact_x)):
            e = (a - b).dropna()
            out[name][key] = {"swings": len(e), "median": round(e.median(), 2), "abs_90pct": round(e.abs().quantile(0.9), 2),
                              "abs_max": round(e.abs().max(), 2), "correlation": round(a[e.index].corr(b[e.index]), 3)}
    return out


def markers(path):
    from skeleton_c3d import load_c3d
    labels, points, _ = load_c3d(path)
    return {n: points[:3, i].T for i, n in enumerate(labels)}


def find_c3d(swing, g):
    """The C3D of a swing: OBP's tables do not name it, so the file of that session whose bat holds the table's sweet spot."""
    with obp_c3d.open_release("hitting") as zf:
        names = [n for n in obp_c3d.trial_members(zf, "hitting") if int(n.split("_")[1]) == int(swing.split("_")[0])]
    first = int(swing.split("_")[1]) - 1
    for name in sorted(names, key=lambda n: names.index(n) != first):
        obp_c3d.fetch([name])
        M = markers(RAW_DIR / name)
        if not {"Marker1", "Marker2", "Marker3", *FEET, *HEAD} <= set(M):
            continue
        if len(M["Marker1"]) == len(g):
            knob, tip = M["Marker1"], (M["Marker2"] + M["Marker3"]) / 2
            u = (tip - knob) / np.linalg.norm(tip - knob, axis=1, keepdims=True)
            d = g[xyz("sweet_spot")].values - knob
            if np.nanmedian(np.linalg.norm(d - (d * u).sum(1, keepdims=True) * u, axis=1)) < 0.001:
                return M
    raise SystemExit(f"no C3D of session {swing.split('_')[0]} fits swing {swing}")


def build(g, M, title):
    """Page data. Axes of the page: x toward the mound, y up, z = -(lab y); 0 = back tip of home plate."""
    end = contact_row(g)
    S = g[xyz("sweet_spot")].values
    V = np.array([velocity(S, i) for i in range(end + 1)])
    speed = np.linalg.norm(V, axis=1)
    slow = np.flatnonzero(~(speed > START * speed[end]))
    start = int(slow[-1]) + 1 if len(slow) else 0
    a, b = max(0, start - round(0.25 * FPS)), min(len(g), end + round(AFTER * FPS) + 1)
    knob, tip = M["Marker1"], (M["Marker2"] + M["Marker3"]) / 2
    points = [g[xyz(j)].values for j in BODY] + [M[n] for n in FEET] + [sum(M[n] for n in HEAD) / 4, (M["LFHD"] + M["RFHD"]) / 2]
    points += [knob, g[xyz("blast_hand")].values, S, tip] + [g[xyz(j)].values for j in HANDS]
    hit = end - CONTACT
    t = frame_times(S, hit)
    X = steady(np.stack(points, 1), hit, t)
    knob, axis = X[:, KNOB], X[:, TIP] - X[:, KNOB]
    axis = axis / np.linalg.norm(axis, axis=1, keepdims=True)
    for h in (TIP + 1, TIP + 2):  # the hand centres are 4-6 cm from the bat's axis: drawn at most 3 cm away, so the figure holds the bat
        q = knob + ((X[:, h] - knob) * axis).sum(1, keepdims=True) * axis
        off = X[:, h] - q
        X[:, h] = q + off * np.minimum(1, 0.03 / np.maximum(np.linalg.norm(off, axis=1, keepdims=True), 1e-9))
    tilt = [round(rise(u), 1) for u in axis[a:b]]
    X = (X[a:b] - [PLATE[0], PLATE[1], 0])[:, :, [0, 2, 1]] * [1, 1, -1]
    if not np.isfinite(X).all():
        raise SystemExit("a marker is missing during this swing: choose another one")
    n = end - a + 1
    return {"title": title, "fps": FPS, "start": start - a, "contact": end - a, "points": np.round(X, 4).reshape(len(X), -1).tolist(),
            "kmh": np.round(speed[a:end + 1] * KMH, 1).tolist()[:n], "attack": [round(rise(v), 1) for v in V[a:end + 1]],
            "tilt": tilt, "hit": round(rise(at_hit(S, hit, t)), 1),
            "dir": np.round((V[end] / speed[end])[[0, 2, 1]] * [1, 1, -1], 4).tolist()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", type=Path, required=True, help="folder for OBP's zips")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--swing", help="session_swing of OBP's tables, e.g. 204_8")
    ap.add_argument("--title", default="バットの軌道 3D")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)
    if a.check:
        r = check(a.cache)
        output_path("bat_path", "bat_check.json").write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(r, indent=1))
    if a.swing:
        import replay3d
        columns = ["session_swing", "time", "contact_time"] + sum((xyz(j) for j in BODY + HANDS + ["sweet_spot", "blast_hand"]), [])
        d = release_csv("hitting_landmarks", a.cache, columns)
        g = d[d.session_swing == a.swing].reset_index(drop=True)
        if g.empty:
            raise SystemExit(f"swing {a.swing} is not in OBP's table")
        data = build(g, find_c3d(a.swing, g), a.title)
        out = a.out or output_path("bat_path", f"bat_{a.swing}.html")
        out.write_text(replay3d.page(data, "データ: The OpenBiomechanics Project / Driveline Baseball (CC BY-NC-SA 4.0)", TEMPLATE), encoding="utf-8")
        c = data["contact"]
        print("written:", out, {k: data[k][c] for k in ("kmh", "attack", "tilt")}, "swing s", round((c - data["start"]) / FPS, 3))


if __name__ == "__main__":
    main()
