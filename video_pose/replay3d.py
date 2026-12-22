"""One clip -> an interactive 3D replay page (replay.html): a mannequin on the ground, an event log, freeze-and-measure.

Input is the output folder of `video_pose.py --body3d`. The page holds joint positions only (no pixel of the video) and
draws a generic mannequin, not the person's shape. It is one self-contained file (three.js r128, MIT, is built in).
Shown measurements are only those that held up against the 8-camera reference (README, "3D replay"): stride, trunk tilt, elbow at
foot plant. Hip speed, hand height, hand speed and ball speed did not and are left out. With `video_pose.py --ball` the ball is drawn
as far as the camera saw it (direction within 8 deg on the 8-camera throw).

usage: python video_pose/replay3d.py data/private/my_pitch --height 178      -> data/private/my_pitch/replay.html
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import ball
import body3d
import video_pose as vp
import world3d

THREE_URL = "https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"
THREE_SHA256 = "9274bbcec8d96168626c732b5d31c775aa8cfb7eaa0599bec0c175908a2c1ce2"
TEMPLATE = Path(__file__).with_name("replay3d.html")


def three_js(cache=Path.home() / ".cache" / "video_pose"):
    import urllib.request
    f = cache / "three-r128.min.js"
    if not f.exists():
        cache.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(THREE_URL, f)
    if hashlib.sha256(f.read_bytes()).hexdigest() != THREE_SHA256:
        raise SystemExit(f"{f}: sha256 differs from the pinned value; delete it and retry")
    return f.read_text(encoding="utf-8")


def smooth(X, fps):
    Y = np.array(X, float)
    for j in range(Y.shape[1]):
        for d in range(Y.shape[2]):
            Y[:, j, d] = vp.lowpass(Y[:, j, d], fps)
    return Y


def leg_lift(W, lead, plant):
    """Row where the front knee is highest before the foot plant."""
    y = W[:plant + 1, 13 if lead == "left" else 14, 1]
    return int(np.nanargmax(y)) if np.isfinite(y).any() else None


def ball_path(b, J, W, scale, up, summary):
    """The ball in the page's world: position (m) = start + velocity * t + fall, t from the release; None if one camera does not fix it."""
    ev, arm = summary["events"], summary["active_arm"]
    end, hand = ev["release_or_contact"], 9 if arm == "left" else 10
    f = ball.flight(b, J[end, hand], up, float(b["release"]), summary["size"], summary["fps"], scale)
    if not f["speed_se"] <= ball.SPEED_SE_MAX * f["speed"]:
        return None
    d = body3d.target_direction(J, up, arm, end)
    A = np.stack([d, up, np.cross(d, up)])
    start = W[end, hand] + A @ (f["start"] - J[end, hand] * scale)
    r = lambda v: [round(float(x), 3) for x in v]
    return {"start": r(start), "velocity": r(A @ f["velocity"]), "release": round(float(b["release"]), 2), "last": int(b["rows"][-1])}


def build(J, up, K, summary, height_m=None, title="", flown=None):
    """Everything the page needs, as plain lists. J: (T, 23, 3) unsmoothed camera joints, K: (T, 17, 2) image keypoints."""
    fps, ev, lead, pitch = summary["fps"], summary["events"], summary["lead_leg"], summary["mode"] == "pitch"
    plant, end = ev.get("foot_plant"), ev.get("release_or_contact")
    if plant is None or end is None or plant >= end:
        raise SystemExit("needs a foot plant followed by a release / contact in summary.json")
    J = smooth(J, fps)
    W, scale = world3d.to_world(J, np.asarray(up, float), lead, plant, end, height_m)
    if W is None or not np.isfinite(W[[plant, end]]).all():
        raise SystemExit("the feet were not seen; no direction toward the target")
    m, at = world3d.measures(W, fps, lead, plant, end), summary["at_events"]
    arm = summary["active_arm"] if pitch else None
    events = [{"key": "plant", "row": plant, "name": "前の足が着く"},
              {"key": "end", "row": end, "name": ("リリース（ボールから）" if flown is not None else "リリース（手の速さから推定）") if pitch else "インパクト（手の速さから推定）"}]
    if pitch and (i := leg_lift(W, lead, plant)) is not None and i < plant:
        events.insert(0, {"key": "lift", "row": i, "name": "前の脚がいちばん高い"})
    trunk = "trunk_forward_tilt_3d" if pitch else "trunk_lean_3d"
    for e in events:
        a = at.get({"plant": "foot_plant", "end": "release_or_contact"}.get(e["key"]), {})
        e["trunk"] = a.get(trunk) if summary["body3d"]["camera_tilt_deg"] is not None else None  # without the tilt it was 30 deg off
        if e["key"] == "plant":
            e["stride_m"] = round(m["stride_m"], 3) if height_m else None
            e["stride_leg"] = round(m["stride_m"] / m["leg_m"], 2)
            e["elbow"] = a.get(f"elbow_flexion_3d_{arm}") if arm else None
    r = lambda X, n: [[None if not np.isfinite(v) else round(float(v), n) for v in x.ravel()] for x in X]
    return {"title": title, "pitch": pitch, "arm": arm, "lead": lead, "fps": fps, "size": summary["size"], "events": events,
            "tilt": summary["body3d"]["camera_tilt_deg"], "height_m": height_m, "scale": round(scale, 3),
            "ball": None if flown is None else ball_path(flown, J, W, scale, np.asarray(up, float), summary), "ball_seen": flown is not None,
            "joints": r(W, 3), "keypoints": r(smooth(K, fps), 0)}


def page(data, credit=""):
    html = TEMPLATE.read_text(encoding="utf-8")
    text = json.dumps({**data, "credit": credit}, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    return html.replace("/*DATA*/null", text).replace("/*THREE*/", three_js().replace("</script", "<\\/script"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder", type=Path, help="output folder of video_pose.py --body3d")
    ap.add_argument("--height", type=float, default=None, help="the person's height in cm; without it the size is ~10 %% too small "
                    "and the stride is given in leg lengths")
    ap.add_argument("--title", default="")
    ap.add_argument("--credit", default="", help="data source line shown in the page")
    ap.add_argument("--out", type=Path, default=None, help="default <folder>/replay.html")
    a = ap.parse_args()
    if a.height is not None and not 100 <= a.height <= 230:
        ap.error("--height is in cm (100-230)")
    if not (a.folder / "body3d.npz").exists():
        raise SystemExit(f"{a.folder}/body3d.npz not found: run video_pose.py with --body3d first")
    b, k = np.load(a.folder / "body3d.npz"), np.load(a.folder / "raw_keypoints.npz")
    if b["joints"].shape[1] != 23:
        raise SystemExit("body3d.npz has no head and feet (made by an older version): run video_pose.py --body3d again")
    K = np.where(k["scores"][..., None] >= vp.SCORE_MIN, k["keypoints"], np.nan)
    data = build(b["joints"], b["up"], K, json.loads((a.folder / "summary.json").read_text(encoding="utf-8")),
                 None if a.height is None else a.height / 100, a.title or a.folder.name,
                 np.load(a.folder / "ball.npz") if (a.folder / "ball.npz").exists() else None)
    out = a.out or a.folder / "replay.html"
    out.write_text(page(data, a.credit), encoding="utf-8")
    print("written:", out, f"({out.stat().st_size / 1e6:.1f} MB)")
    for e in data["events"]:
        print({**e, "time_s": round(e["row"] / data["fps"], 3)})


if __name__ == "__main__":
    main()
