"""Pitcher filmed from the glove side: are the foot plant and the release of video_pose.py right on real video of several people?

Clips: ASPset-510 (Nibali et al. 2021, archive.org/details/aspset510, CC0): 5 amateurs, one baseball throw each, right-handed, 8 views from the glove side
  (camera 66-99 deg from the throwing direction), 50 fps (20 ms per frame), 3840x2160, grass, no mound. All views found in the data set are used (`CLIPS`).

RULES (committed before any label was made and before video_pose.py was run on these clips; each part run once):
  Seen before: contact sheets of 8 rough moments per view, when the clips were chosen (2026-12-25). Nothing measured. No setting is changed for this test.
  Run: video_pose.py --mode pitch --view side-glove, from 1.5 s before to 0.7 s after the fastest wrist of the data set's 3D joints; person picked with the data set's box. The people are only 15 % of
    the 4K picture's height, far from how a pitcher is filmed for this tool, so each clip is first cut to a fixed 16:9 window around the person's way (person 30-40 % of its height; not enlarged).
    Found on two cricket clips of the data set that are not in the test (4d9e-0065-right, d26c-0070-right): in the whole picture the person of one was lost.
  Truth = two Claude subagents who label every case on their own, from numbered crops (frame numbers with a random offset, random window start), without any estimate and without being told
    what is tested. Plant = first frame with the whole sole down and the foot stopped; touch = first contact (asked separately, reported only); release = first frame with a gap between ball and
    fingers. Used: the mean of the two; a case where they differ by more than 2 frames (40 ms), or one cannot judge, is left out and counted.
  LANDING passes if the median absolute error is at most 25 ms and at least 80 % of the judged views are within 50 ms (marks of plant_eval.py).
  RELEASE (from the wrist, there is no ball tracking at 50 fps) passes if the median error lies within +-25 ms and at least 80 % of the judged views are within 50 ms.
  A part with fewer than 6 judged views, or fewer than 4 people, counts as NOT TESTED. A view in which the tool follows someone else or finds no event counts as a miss.
  Also reported, not a mark: the old landing rule, errors per person, and the landing from the data set's 3D ankle (first frame within 20 mm of its lowest height).
RESULT (2026-12-25, run once with the code of commit dad54bd): LANDING passed (8 views, median -15 ms, 7 of 8 within 50 ms; the miss is 130 ms early: a shoe that keeps rolling for 0.1 s after the heel is down).
  RELEASE not tested: nobody is seen to let go of the ball (three views show it still in the hand after the arm has come through: mimed throws; the others are hidden, cut off or blurred).
AFTER THE RUN (not a rule; `after_the_run` in the JSON): the wrist, on which the release rests, is wrong from this side. While the throwing hand is behind the head or body the detector puts it on the
  other hand for a few frames (score 0.3-0.5) and that jump is taken for the fastest moment. Against the fastest moment of the data set's 3D wrist seen from the same camera the peak is up to 0.2 s early.
  The landing does not hang on it: with the right peak it moves by at most one frame.
Limits fixed beforehand: 5 throws (two views of one throw are not independent), labels by Claude, 20 ms frames, amateurs.

usage: python video_pose/glove_side_eval.py run|sheets|score --data <ASPset-510 folder> --work W     # W holds pictures of people: never commit
  labels: W/labels_1.csv, W/labels_2.csv (case,plant_frame,touch_frame,release_frame,note)
Output: data/output/video_pose/glove_side_eval.json (numbers only).
"""
import argparse
import csv
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

CLIPS = {"4d9e-0083": ("mid", "right"), "5ff4-0066": ("right",), "b8e1-0053": ("mid", "right"), "c9f8-0065": ("right",), "d26c-0054": ("mid", "right")}
FPS = 50
OUT = Path("data/output/video_pose/glove_side_eval.json")
VIEWS = [(c, v) for c, vs in CLIPS.items() for v in vs]


# video_pose.py unchanged, but one inference thread per process, so that several clips run side by side
ONE_THREAD = """import sys, runpy, cv2, onnxruntime as ort
cv2.setNumThreads(1); S = ort.InferenceSession
def one(path_or_bytes=None, sess_options=None, *a, **k):
    o = sess_options or ort.SessionOptions(); o.intra_op_num_threads = o.inter_op_num_threads = 1
    return S(path_or_bytes, o, *a, **k)
ort.InferenceSession = one; sys.argv = sys.argv[1:]; sys.path.insert(0, 'video_pose')
runpy.run_path(sys.argv[0], run_name='__main__')"""


def one(data, pattern):
    return next(iter(sorted(Path(data).rglob(pattern))))


def joints(data, clip):
    """3D joints (m, y down) and the row of the fastest right wrist."""
    import ezc3d
    c = ezc3d.c3d(str(one(data, f"{clip}.c3d")))
    names = c["parameters"]["POINT"]["LABELS"]["value"]
    X = c["data"]["points"][:3].transpose(2, 1, 0)
    J = {n: X[:, i] for i, n in enumerate(names)}
    v = np.r_[0, np.linalg.norm(np.diff(J["right_wrist"], axis=0), axis=1)]
    return J, int(np.argmax(v))


def to_image(data, clip, view, P):
    cam = json.loads(one(data, f"{clip[:4]}-{view}.json").read_text())
    M = np.reshape(cam["intrinsic_matrix"], (3, 4)) @ np.reshape(cam["extrinsic_matrix"], (4, 4))
    p = np.c_[P, np.ones(len(P))] @ M.T
    return p[:, :2] / p[:, 2:]


def cut(a, clip, view, s, e):
    """Fixed 16:9 window around the person's way (data set's boxes), the person 30-40 % of its height; frames s..e as a file of their own. Returns file, person's middle."""
    import cv2
    B = np.array([list(map(float, r)) for r in list(csv.reader(open(one(a.data, f"{clip}-{view}.csv"))))[1:]])[s:e]
    h = max((B[:, 3] - B[:, 1]).max() / .42, (B[:, 2].max() - B[:, 0].min()) * 1.15 * 9 / 16, (B[:, 3].max() - B[:, 1].min()) * 1.2)
    h, w = int(h) // 2 * 2, int(h * 16 / 9) // 2 * 2
    cap = cv2.VideoCapture(str(one(a.data, f"{clip}-{view}.mkv")))
    W, H = int(cap.get(3)), int(cap.get(4))
    x0 = int(np.clip((B[:, 0].min() + B[:, 2].max()) / 2 - w / 2, 0, W - w))
    y0 = int(np.clip((B[:, 1].min() + B[:, 3].max()) / 2 - h / 2, 0, H - h))
    f = Path(a.work) / "cut" / f"{clip}-{view}.mp4"
    f.parent.mkdir(parents=True, exist_ok=True)
    out = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "12",
                            "-pix_fmt", "yuv420p", str(f)], stdin=subprocess.PIPE)
    for i in range(e):
        if not cap.grab():
            break
        if i >= s:
            out.stdin.write(cap.retrieve()[1][y0:y0 + h, x0:x0 + w].tobytes())
    out.stdin.close()
    out.wait()
    f.with_suffix(".json").write_text(json.dumps({"start": s, "x0": x0, "y0": y0, "size": [w, h]}))
    return f, ((B[0, 0] + B[0, 2]) / 2 - x0, B[0, 1] + .35 * (B[0, 3] - B[0, 1]) - y0)


def run(a):
    def go(cv):
        clip, view = cv
        _, k = joints(a.data, clip)
        f, (x, y) = cut(a, clip, view, max(0, k - 75), k + 35)
        cmd = [sys.executable, "-c", ONE_THREAD, str(Path(__file__).with_name("video_pose.py")), "--input", str(f), "--mode", "pitch", "--view", "side-glove",
               "--pick", f"{x:.0f},{y:.0f}", "--out", str(Path(a.work) / "out" / f"{clip}-{view}")]
        r = subprocess.run(cmd, capture_output=True, text=True)
        print(clip, view, r.returncode, r.stderr[-300:] if r.returncode else "", flush=True)
    with ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(go, a.views))


def sheets(a):
    import cv2
    rng, key, w = np.random.default_rng(20261225), {}, Path(a.work) / "pics"
    w.mkdir(parents=True, exist_ok=True)
    names = [f"case{i:02d}" for i in rng.permutation(len(a.views)) + 1]
    for (clip, view), n in zip(a.views, names):
        J, k = joints(a.data, clip)
        ankle, wrist, head = (to_image(a.data, clip, view, J[j]) for j in ("left_ankle", "right_wrist", "head_top"))
        body = float(np.median((ankle - head)[max(0, k - 10):k + 5, 1]))
        foot = np.median(ankle[k - 5:k + 5], axis=0)
        off = int(rng.integers(100, 3000))
        cap, ims = cv2.VideoCapture(str(one(a.data, f"{clip}-{view}.mkv"))), []
        while cap.grab():
            ims.append(cap.retrieve()[1] if k - 60 <= len(ims) <= k + 30 else None)
        parts = {"foot": (k - int(rng.integers(24, 33)), 36, foot + [0, .03 * body], .55 * body, 6),
                 "hand": (k - int(rng.integers(6, 12)), 20, (wrist[k] + head[k]) / 2, 1.0 * body, 5)}
        for part, (st, m, c, side, cols) in parts.items():
            tiles, h = [], int(side / 2)
            for i in range(st, st + m):
                im = np.zeros((330, 330, 3), np.uint8)
                if 0 <= i < len(ims) and ims[i] is not None:
                    x, y = int(c[0]) + 2 * h, int(c[1]) + 2 * h
                    crop = cv2.copyMakeBorder(ims[i], 2 * h, 2 * h, 2 * h, 2 * h, cv2.BORDER_CONSTANT)[y - h:y + h, x - h:x + h]
                    im = cv2.resize(crop, (330, 330), interpolation=cv2.INTER_CUBIC)
                cv2.putText(im, str(off + i), (5, 22), 0, .7, (0, 0, 0), 4)
                cv2.putText(im, str(off + i), (5, 22), 0, .7, (0, 255, 255), 2)
                tiles.append(im)
            per = cols * 3 if part == "foot" else cols * 2
            for q in range(0, m, per):
                g = tiles[q:q + per]
                cv2.imwrite(str(w / f"{n}_{part}_{'abc'[q // per]}.jpg"), np.vstack([np.hstack(g[r:r + cols]) for r in range(0, per, cols)]), [1, 92])
        key[n] = {"clip": clip, "view": view, "offset": off}
    (Path(a.work) / "key.json").write_text(json.dumps(key))


def judge(rows, name):
    r = [x for x in rows if x[name] is not None]
    if len(r) < 6 or len({x["clip"] for x in r}) < 4:
        return {"judged": len(r), "result": "not tested"}
    e = np.array([np.inf if x[f"{name}_ms"] is None else x[f"{name}_ms"] for x in r])
    middle = float(np.median(abs(e))) if name == "plant" else abs(float(np.median(e)))
    within = float(np.mean(abs(e) <= 50))
    return {"judged": len(r), "median_ms": round(float(np.median(e)), 1), "median_abs_ms": round(float(np.median(abs(e))), 1), "within_50ms": round(within, 3),
            "result": "pass" if middle <= 25 and within >= .8 else "fail"}


def score(a):
    import video_pose as vp
    w = Path(a.work)
    key = json.loads((w / "key.json").read_text())
    labs = [{r["case"]: r for r in csv.DictReader(open(w / f"labels_{i}.csv"))} for i in (1, 2)]
    rows, peaks = [], []
    for n, k in sorted(key.items(), key=lambda x: (x[1]["clip"], x[1]["view"])):
        row = {"clip": k["clip"], "view": k["view"]}
        for part in ("plant", "touch", "release"):
            v = [lab[n][f"{part}_frame"].strip() for lab in labs]
            two = [float(x) - k["offset"] for x in v if x]
            row[f"{part}_labels"] = two
            row[part] = float(np.mean(two)) if len(two) == 2 and abs(two[0] - two[1]) <= 2 else None
        J, kk = joints(a.data, k["clip"])
        y = J["left_ankle"][:, 1]
        low = y[max(0, kk - 50):kk + 15].max()
        row["plant_from_3d_ankle"] = max(0, kk - 50) + int(np.argmax(y[max(0, kk - 50):kk + 15] >= low - 20))
        est = {"plant": None, "old_plant": None, "release": None}
        d = w / "out" / f"{k['clip']}-{k['view']}"
        if (d / "summary.json").exists():
            s, raw = json.loads((d / "summary.json").read_text()), np.load(d / "raw_keypoints.npz")
            box, ev = json.loads((w / "cut" / f"{k['clip']}-{k['view']}.json").read_text()), s["events"]
            first = box["start"] + int(raw["first"])
            K, _, now = vp.analyse(raw["keypoints"], raw["scores"], s["fps"], "pitch", s["view"])
            hip = to_image(a.data, k["clip"], k["view"], J["pelvis"])[first:first + len(K)] - [box["x0"], box["y0"]]
            body = np.median(np.linalg.norm(K[:len(hip), 11:13].mean(1) - hip, axis=1))
            row |= {"plant_rule": s.get("plant_rule"), "hip_px_from_data_set": round(float(body), 1), "active_arm": s["active_arm"]}
            if body < 60 and s["active_arm"] == "right":
                old = vp.events(K, s["fps"], now["lead_leg"], now["events"]["wrist_peak"], "bat")["foot_plant"]
                est = {n: None if i is None else first + float(i) for n, i in (("plant", ev["foot_plant"]), ("old_plant", old), ("release", ev["release_or_contact"]))}
            seen = to_image(a.data, k["clip"], k["view"], J["right_wrist"])[first:first + len(K)]
            true = int(np.nanargmax(np.linalg.norm(np.diff(seen, axis=0), axis=1))) + 1
            p = vp.events(K, s["fps"], now["lead_leg"], true, "pitch")["foot_plant"]
            peaks.append({"clip": k["clip"], "view": k["view"], "wrist_peak_minus_3d_wrist_ms": (ev["wrist_peak"] - true) / FPS * 1000,
                          "wrist_px_off_at_the_peak": round(float(np.linalg.norm(raw["keypoints"][ev["wrist_peak"], 10] + [box["x0"], box["y0"]] - seen[ev["wrist_peak"]])), 0),
                          "plant_with_the_3d_peak_ms": None if p is None or row["plant"] is None else round((first + p - row["plant"]) / FPS * 1000, 1)})
        for name, truth in (("plant", "plant"), ("old_plant", "plant"), ("release", "release")):
            row[f"{name}_est"] = est[name]
            row[f"{name}_ms"] = None if est[name] is None or row[truth] is None else round((est[name] - row[truth]) / FPS * 1000, 1)
        rows.append(row)
    old = [x["old_plant_ms"] for x in rows if x["old_plant_ms"] is not None]
    a3 = [x["plant_from_3d_ankle"] - x["plant"] for x in rows if x["plant"] is not None]
    res = {"what": __doc__.split("\n")[0], "error": "estimate - truth, ms (one frame = 20 ms)", "source": "ASPset-510, CC0", "views": len(rows), "landing": judge(rows, "plant"), "release": judge(rows, "release"),
           "old_landing_rule_median_ms": float(np.median(old)) if old else None, "label_minus_3d_ankle_median_ms": round(-float(np.median(a3)) * 20, 1) if a3 else None,
           "after_the_run": {"wrist_peak_median_ms": float(np.median([q["wrist_peak_minus_3d_wrist_ms"] for q in peaks])) if peaks else None, "views": peaks}, "rows": rows}
    print(json.dumps(res, indent=1))
    if not a.dry:
        OUT.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("part", choices=["run", "sheets", "score"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--dev", help="clip-view,... instead of the test clips (development; nothing is written to data/)")
    a = ap.parse_args()
    a.views = [tuple(x.rsplit("-", 1)) for x in a.dev.split(",")] if a.dev else VIEWS
    a.dry = bool(a.dev)
    {"run": run, "sheets": sheets, "score": score}[a.part](a)
