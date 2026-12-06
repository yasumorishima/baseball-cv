"""Motion blur on a real throw: OBP Computer Vision 360 fps videos (8 cameras, one throw with a ball) are turned into
30 / 60 fps clips by AVERAGING consecutive frames (the light a slower camera collects while its shutter is open),
then video_pose.detect + analyse (the same detector and rules as for a phone clip) are run on them.

exposure = how many 360 fps frames are averaged per output frame: 12 at 30 fps = shutter open the whole 1/30 s
(worst case, dim light); 6 = 1/60 s; 1 = no blur (a single sharp frame, same frame rate, for comparison). Phones in
daylight often use a shorter shutter (less blur); rolling shutter and compression are not reproduced (frames are
written losslessly, FFV1).
Each output frame's time = the middle of its exposure. Reference (fixed in pitching-pose-one-camera before this
check): release = video frame 975, foot plant = 861. Left-handed pitcher, lead leg right. Nothing is tuned.

usage: python video_pose/validate_video_pose_obp_blur.py --videos ../pitching-pose-one-camera/work/videos
       --kp2d ../pitching-pose-one-camera/results/kp2d [--cams 18,21] [--work /tmp/blur]
Output: data/output/video_pose/video_pose_obp_blur_validation.json (numbers only; OBP-derived -> CC BY-NC-SA 4.0).
"""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

import video_pose as vp
from validate_video_pose_obp_pitch import CAM_VIEW, RELEASE, FOOT_PLANT, ARM, LEAD, SRC_FPS

FIRST, LAST = 700, 1199
# (output fps, frames averaged, starting phases in source frames)
SETTINGS = [(30, 12, (0, 3, 6, 9)), (30, 6, (0, 3, 6, 9)), (30, 1, (0, 3, 6, 9)), (60, 6, (0, 3)),
            (60, 1, (0, 3))]


def read(video):
    import cv2
    cap = cv2.VideoCapture(str(video))
    fr = list(vp.read_frames(cap, FIRST, LAST))  # sequential decode (the old seek to 700 was exact on all 8 videos)
    cap.release()
    return np.stack(fr)


def blurred(frames, step, n, ph):
    """Output frames: mean of frames[k : k+n] for k = ph, ph+step, ...; and the source time (frame) of each."""
    ks = np.arange(ph, len(frames) - n + 1, step)
    out = [frames[k:k + n].mean(axis=0).round().astype(np.uint8) for k in ks]
    return out, FIRST + ks + (n - 1) / 2


def write(frames, fps, path):
    import cv2
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), fps, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()


def stats(e):
    e = np.array([x for x in e if x is not None], float)
    if not len(e):
        return None
    return {"n": int(len(e)), "median_ms": round(float(np.median(e)), 1), "min_ms": round(float(e.min()), 1),
            "max_ms": round(float(e.max()), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--kp2d", required=True)
    ap.add_argument("--cams", default="15,16,17,18,19,20,21,22")
    ap.add_argument("--work", default=None)
    ap.add_argument("--out", default="data/output/video_pose/video_pose_obp_blur_validation.json")
    ap.add_argument("--pose-mode", choices=["balanced", "performance"], default="balanced")
    ap.add_argument("--settings", default=None, help="only these fps:exposure pairs, e.g. 30:12,60:6")
    ap.add_argument("--kp-cache", default=None, help="folder for the detected keypoints of each blurred clip (npz); "
                    "reused when present, so a rule change needs no new detection. Keep it out of git.")
    a = ap.parse_args()
    settings = [s_ for s_ in SETTINGS if a.settings is None or f"{s_[0]}:{s_[1]}" in a.settings.split(",")]
    work = Path(a.work or tempfile.mkdtemp())
    work.mkdir(parents=True, exist_ok=True)
    res = json.loads(Path(a.out).read_text())["cameras"] if Path(a.out).exists() else {}
    for c in a.cams.split(","):
        cam = f"cam{c}"
        need = [s_ for s_ in settings for ph in s_[2] if not (a.kp_cache and (Path(a.kp_cache) / f"{cam}_{s_[0]}_{s_[1]}_{ph}.npz").exists())]
        frames = read(Path(a.videos) / f"{cam}.mp4") if need else None
        kb = np.load(Path(a.kp2d) / f"{cam}.npz")["box"]  # the study's pitcher box per frame: pick its centre
        res[cam] = {}
        for fps, n, phases in settings:
            step = int(round(SRC_FPS / fps))
            rows = []
            for ph in phases:
                cache = Path(a.kp_cache) / f"{cam}_{fps}_{n}_{ph}.npz" if a.kp_cache else None
                if cache is not None and cache.exists():
                    z = np.load(cache)
                    K, S, nbox, t = z["K"], z["S"], z["nbox"], z["t"]
                else:
                    out, t = blurred(frames, step, n, ph)
                    path = work / f"{cam}_{fps}_{n}_{ph}.avi"
                    write(out, fps, path)
                    b = kb[min(int(round(t[0])) - FIRST, len(kb) - 1)]
                    K, S, nbox, vfps, *_ = vp.detect(path, ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), None, None,
                                                  pose_mode=a.pose_mode, track="nearest")  # as its JSONs
                    path.unlink()
                    if cache is not None:
                        cache.parent.mkdir(parents=True, exist_ok=True)
                        np.savez(cache, K=K, S=S, nbox=nbox, t=np.asarray(t))
                r = {"phase": ph, "frames_without_person": int((nbox == 0).sum())}
                for view in (None, CAM_VIEW[cam]):
                    _, _, info = vp.analyse(K, S, fps, "pitch", view)
                    ev = info["events"]
                    ms = lambda i, ref: None if i is None else round((t[min(i, len(t) - 1)] - ref) / SRC_FPS * 1000, 1)
                    tag = "raw" if view is None else "view"
                    r.update({f"arm_{tag}": info["active_arm"], f"lead_{tag}": info["lead_leg"],
                              f"release_ms_{tag}": ms(ev["release_or_contact"], RELEASE),
                              f"plant_ms_{tag}": ms(ev["foot_plant"], FOOT_PLANT)})
                rows.append(r)
            res[cam][f"{fps}fps_exposure{n}"] = {
                "view": CAM_VIEW[cam], "arm_ok": f"{sum(r['arm_raw'] == ARM for r in rows)}/{len(rows)}",
                "lead_ok": f"{sum(r['lead_raw'] == LEAD for r in rows)}/{len(rows)}",
                "release_raw": stats([r["release_ms_raw"] for r in rows]),
                "release_view": stats([r["release_ms_view"] for r in rows]),
                "plant": stats([r["plant_ms_raw"] for r in rows]), "phases": rows}
            v = res[cam][f"{fps}fps_exposure{n}"]
            f = lambda s: "none" if s is None else f"{s['median_ms']:+.0f} [{s['min_ms']:+.0f},{s['max_ms']:+.0f}]"
            print(f"{cam} {fps}fps exp{n:2d}  arm {v['arm_ok']} lead {v['lead_ok']}  release {f(v['release_raw'])}"
                  f"  with view {f(v['release_view'])}  plant {f(v['plant'])}", flush=True)
        out = {"what": __doc__.split("\n")[0], "reference": {"release": RELEASE, "foot_plant": FOOT_PLANT},
               "pose_mode": a.pose_mode, "note": "error = estimate - reference (ms); exposure = 360 fps frames averaged per output frame",
               "licence": "derived from OpenBiomechanics Project data, CC BY-NC-SA 4.0", "cameras": res}
        Path(a.out).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
