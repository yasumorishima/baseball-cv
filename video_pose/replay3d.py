"""One clip -> an interactive 3D replay page (replay.html): a wire-mesh body on the ground, an event log, freeze-and-measure,
a bar coloured by phase, body parts that can be pressed, and a list of how every number was checked (replay_facts.py).

Input is the output folder of `video_pose.py --body3d`. The page holds joint and body-surface positions only (no pixel of the
video); the surface is an average body in the person's pose, not the person's shape (mesh3d.py). A body3d.npz made before 2026-12-24 has no
pose: then a mannequin is drawn from the joints. It is one self-contained file (three.js r128, MIT, is built in).
Shown measurements are only those that held up against the 8-camera reference (README, "3D replay"): stride, trunk tilt, elbow (not around
the release), from the glove side the front knee (2D), from both sides the time from foot plant to release. Hip speed, hand height, hand speed and ball speed did not and are left out. With `video_pose.py --ball` the ball is drawn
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
import mesh3d
import replay_facts as facts
import video_pose as vp
import world3d

THREE_URL = "https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"
THREE_SHA256 = "9274bbcec8d96168626c732b5d31c775aa8cfb7eaa0599bec0c175908a2c1ce2"
ELBOW_SPAN = (-0.49, 0.34)      # s around the release: the part of the throw that was checked
ELBOW_BLIND = 0.05              # s around the release left out: the median was up to 44 deg off there, single values up to 111
LIFT_NEAR, LIFT_POWER = 0.15, 4  # leg lengths: how near to its top the front knee counts as "up"; how much the higher rows count
MESH_FPS = 100                  # surface positions kept per second; the page interpolates
TEMPLATE = Path(__file__).with_name("replay3d.html")


def three_js(cache=Path.home() / ".cache" / "video_pose"):
    import urllib.request
    f = cache / "three-r128.min.js"
    if not f.exists():
        cache.mkdir(parents=True, exist_ok=True)
        part = f.with_suffix(".part")  # a download that breaks off must not stay as the file
        urllib.request.urlretrieve(THREE_URL, part)
        part.replace(f)
    if hashlib.sha256(f.read_bytes()).hexdigest() != THREE_SHA256:
        raise SystemExit(f"{f}: sha256 differs from the pinned value; delete it and retry")
    return f.read_text(encoding="utf-8")


def smooth(X, fps, whole=False):
    """Low-pass every coordinate. whole: a body surface, seen or not seen as a whole; the filter is linear, so it is applied as one matrix."""
    Y = np.array(X, float)
    if whole and (seen := np.isfinite(Y).all((1, 2))).any():
        unit = np.eye(len(Y))
        unit[~seen] = np.nan
        M = np.stack([vp.lowpass(c, fps) for c in unit[:, seen].T], 1)
        return np.einsum("ij,jkl->ikl", M, Y[seen], optimize=True)
    for j in range(Y.shape[1]):
        for d in range(Y.shape[2]):
            Y[:, j, d] = vp.lowpass(Y[:, j, d], fps)
    return Y


def knee_height(W, J, up, K, lead, plant):
    """Height of the front knee up to the plant, leg lengths around 0: the mean of three that err differently, on the ground, as the 3D model gives it, and in the picture
    (left out where the knee is not seen in it). W: before settle(), whose rise at the plant was once taken for the leg lift. J, K: smoothed."""
    j, leg = 13 if lead == "left" else 14, world3d.leg_length(W)
    size = lambda a: np.nanmedian(np.linalg.norm(K[:, a] - K[:, a + 2], axis=1) + np.linalg.norm(K[:, a + 2] - K[:, a + 4], axis=1)) if np.isfinite(K[:, [a, a + 2, a + 4]]).all((1, 2)).any() else 0
    three = [W[:plant + 1, j, 1] / leg, (J @ up)[:plant + 1, j] / leg]
    y, seen = -K[:plant + 1, j, 1], np.isfinite(K[:plant + 1, j, 1])
    if seen.sum() > 1 and (leg2 := max(size(11), size(12))) > 0:  # the longer leg in the picture: the other one may point at the camera
        three.append(np.interp(np.arange(plant + 1), np.flatnonzero(seen), y[seen]) / leg2)
    return np.mean([y - np.nanmean(y) for y in three], 0)


def high_centre(y):
    """Row in the middle of the time the knee is up: rows within LIFT_NEAR of the top, weighted by height. A leg held high has no clear top, and one that sinks slowly
    pulls a plain middle late. Its test (leg_lift_slow.py) failed one of four marks; in use by the owner's decision."""
    a = b = top = int(np.nanargmax(y))
    low = y[top] - LIFT_NEAR
    while a > 0 and y[a - 1] >= low:
        a -= 1
    while b < len(y) - 1 and y[b + 1] >= low:
        b += 1
    w = (y[a:b + 1] - low) ** LIFT_POWER
    return int(round(float((np.arange(a, b + 1) * w).sum() / w.sum())))


def leg_lift(W, J, up, K, lead, plant):
    """Row where the front leg is highest before the foot plant; None if it only comes down in the clip (cut after the leg lift)."""
    seen = np.flatnonzero(np.isfinite(W[:plant + 1, 13 if lead == "left" else 14, 1]))
    y = knee_height(W, J, up, K, lead, plant) if len(seen) else None
    return None if y is None or int(np.nanargmax(y)) <= seen[0] else high_centre(y)


def shown_angles(J, K, fps, arm, lead, end, view):
    """Angles written beside the body while it moves, degrees per row, None where the checks do not cover them.
    elbow: throwing arm, 3D. knee: front leg, 2D, only from the glove side (4-14 deg off, 3D 18-24); from
    the throwing-arm side the 2D knee was 20 deg off and the 3D one 8, on one development camera, so neither is shown."""
    t = (np.arange(len(J)) - end) / fps
    e = body3d.angles3d(J, np.array([0.0, -1, 0]))[f"elbow_flexion_3d_{arm}"].copy()
    if view == "behind":  # 30-55 deg off at the foot plant
        e[:] = np.nan
    e[(t < ELBOW_SPAN[0]) | (t > ELBOW_SPAN[1]) | (np.abs(t) <= ELBOW_BLIND)] = np.nan
    whole = lambda x: [None if not np.isfinite(v) else round(float(v)) for v in x]
    out = {"elbow": {"deg": whole(e), "err": facts.ELBOW_ERR} if np.isfinite(e).any() else None, "knee": None}
    if view == "side-glove":
        k = vp.angles(K)[f"knee_flexion_{lead}"].copy()
        k[(t < ELBOW_SPAN[0]) | (t > ELBOW_SPAN[1])] = np.nan
        out["knee"] = {"deg": whole(k), "err": facts.KNEE_ERR}
    return out


def settle(W, V, lead, plant, fps):
    """For the picture only: vertical moves that keep the feet on the ground. to_world changes the standing foot at the plant with both
    feet at one height; with an unknown camera tilt the body then jumps (11 cm on the iPhone clip), so that step is spread over
    the 0.25 s before. After that a row whose lowest point is under the ground is lifted, smoothly."""
    n, ramp = len(W), max(2, round(0.25 * fps))
    step = W[plant, 16 if lead == "left" else 15, 1] - world3d.ANKLE_HEIGHT
    s = np.clip((np.arange(n) - plant + ramp) / ramp, 0, 1)
    dy = np.where(np.arange(n) < plant, step * s * s * (3 - 2 * s), 0.0)
    low = (V if V.shape[1] else W[:, 15:] - [0, 0.04, 0])[..., 1].min(1) + dy
    need, h = np.where(np.isfinite(low), np.maximum(0, -low), 0), max(1, round(0.06 * fps))
    top = np.array([need[max(0, i - h):i + h + 1].max() for i in range(n)])  # widest need nearby, then its running mean: never below the need
    pad = np.pad(top, h, "edge")
    dy = dy + np.array([pad[i:i + 2 * h + 1].mean() for i in range(n)])
    return W + np.stack([0 * dy, dy, 0 * dy], 1)[:, None], V + np.stack([0 * dy, dy, 0 * dy], 1)[:, None]


DRAW_FRAMES, DRAW_S = 4, 0.04   # a ball seen in fewer pictures or for a shorter time has no usable direction (two points fit any direction with no error left; made-up throws with two pictures: 10 % off by more than 22-29 deg)


def ball_path(b, J, W, scale, up, summary):
    """The ball in the page's world: position (m) = start + velocity * t + fall, t from the release; None if one camera does not fix it."""
    if len(b["rows"]) < DRAW_FRAMES or (b["rows"][-1] - b["rows"][0]) / summary["fps"] < DRAW_S - 1e-3:
        return None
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


def phases(events, pitch, rows):
    """The movement cut at the events: name, first row, last row (the edge belongs to both)."""
    at = {e["key"]: e["row"] for e in events}
    cuts = ([("足を上げる", 0), ("踏み出す", at["lift"])] if "lift" in at else [("踏み出しまで", 0)]) + \
        [("着地からリリース" if pitch else "着地からインパクト", at["plant"]), ("振り終わり", at["end"])]
    ends = [r for _, r in cuts[1:]] + [rows - 1]
    return [{"name": n, "from": int(r), "to": int(e)} for (n, r), e in zip(cuts, ends)]


def build(J, up, K, summary, height_m=None, title="", flown=None, surface=None, pose=None):
    """Everything the page needs, as plain lists. J: (T, 23, 3) unsmoothed camera joints, K: (T, 17, 2) image keypoints.
    surface: mesh3d.Surface, pose: (T, 207) for the wire-mesh body."""
    fps, ev, lead, pitch = summary["fps"], summary["events"], summary["lead_leg"], summary["mode"] == "pitch"
    plant, end = ev.get("foot_plant"), ev.get("release_or_contact")
    if plant is None or end is None or plant >= end:
        raise SystemExit("needs a foot plant followed by a release / contact in summary.json")
    J, n = smooth(J, fps), J.shape[1]
    V = J if surface is None else np.concatenate([J, smooth(surface(pose), fps, whole=True)], 1)  # the surface gets the joints' own treatment
    W, scale = world3d.to_world(V, np.asarray(up, float), lead, plant, end, height_m)
    if W is None or not np.isfinite(W[[plant, end]]).all():
        raise SystemExit("the feet were not seen; no direction toward the target")
    W, V = W[:, :n], W[:, n:]
    m, at = world3d.measures(W, fps, lead, plant, end), summary["at_events"]
    K = smooth(K, fps)
    lift = leg_lift(W, J, np.asarray(up, float), K, lead, plant) if pitch else None
    W, V = settle(W, V, lead, plant, fps)
    arm = summary["active_arm"] if pitch else None
    events = [{"key": "plant", "row": plant, "name": "前の足が着く"},
              {"key": "end", "row": end, "name": ("リリース（ボールから）" if flown is not None else "リリース（手の速さから推定）") if pitch else "インパクト（手の速さから推定）"}]
    if lift is not None and lift < plant:
        events.insert(0, {"key": "lift", "row": lift, "name": "前の脚がいちばん高い"})
    trunk = "trunk_forward_tilt_3d" if pitch else "trunk_lean_3d"
    unsure = bool(pitch and ev.get("plant_at_wrist_peak"))  # the front foot still moved at the wrist peak: video_pose.py calls both moments unreliable
    for e in events:
        a = at.get({"plant": "foot_plant", "end": "release_or_contact"}.get(e["key"]), {})
        e["trunk"] = a.get(trunk) if summary["body3d"]["camera_tilt_deg"] is not None else None  # without the tilt it was 30 deg off
        e["trunk_err"] = facts.TRUNK_ERR.get(e["key"]) if pitch else None
        if e["key"] == "plant":
            e["stride_m"] = round(m["stride_m"], 3) if height_m else None
            e["stride_leg"] = round(m["stride_m"] / m["leg_m"], 2)
            e["elbow"] = a.get(f"elbow_flexion_3d_{arm}") if arm and summary.get("view") != "behind" and (end - plant) / fps <= -ELBOW_SPAN[0] and not unsure else None  # only where it was checked
            e["elbow_err"] = facts.ELBOW_ERR
        e["err"] = None if unsure and (e["key"] == "plant" or e["key"] == "end" and flown is None) else facts.event_err(e["key"], summary.get("view"), fps, flown is not None, pitch)
    angles = shown_angles(J, K, fps, arm, lead, end, summary.get("view")) if pitch else None
    rough = bool(pitch and summary.get("view") == "side-glove" and flown is None and fps < facts.WRIST_FPS)
    landing = {"s": round((end - plant) / fps, 2), "err": round(facts.LANDING_ERR[summary["view"]] + (0 if flown is not None else facts.event_err("end", summary["view"], fps, False)), 2)} \
        if pitch and summary.get("view") in facts.LANDING_ERR and not rough and not unsure else None
    mesh = None if surface is None else mesh3d.pack(V, [e["row"] for e in events], max(1, round(fps / MESH_FPS)))
    if mesh:
        mesh |= {"faces": surface.faces.ravel().tolist(), "arm": np.flatnonzero(surface.arm).tolist()}
    r = lambda X, n: [[None if not np.isfinite(v) else round(float(v), n) for v in x.ravel()] for x in X]
    parts = facts.parts(pitch, arm, lead, summary.get("view"), summary["body3d"]["camera_tilt_deg"], height_m, events)
    for p in parts:
        if unsure and p["key"] == "stride":
            p["err"], p["why"] = None, "手がいちばん速い瞬間にも前の足が動いていて、着地の判定が不確かです。この歩幅は当てになりません。"
    without = [p["key"] for p in parts if not p.get("rows") and not (p.get("live") and any(v is not None for v in (angles[p["live"]] or {"deg": []})["deg"]))]
    return {"title": title, "pitch": pitch, "arm": arm, "lead": lead, "fps": fps, "size": summary["size"], "events": events,
            "tilt": summary["body3d"]["camera_tilt_deg"], "height_m": height_m, "scale": round(scale, 3),
            "ball": None if flown is None else ball_path(flown, J, W, scale, np.asarray(up, float), summary), "ball_seen": flown is not None,
            "joints": r(W, 3), "keypoints": r(K, 0), "angles": angles, "landing": landing, "release_rough": rough, "unsure": unsure, "arm_doubtful": bool(pitch and summary.get("arm_doubtful")), "mesh": mesh,
            "phases": phases(events, pitch, len(W)), "stride_err": facts.STRIDE_ERR,
            "parts": parts,
            "proof": facts.proof(pitch, flown is not None, "peak_from" in summary, summary.get("view"), without)}


def page(data, credit="", template=TEMPLATE, back=None):
    html = template.read_text(encoding="utf-8")
    text = json.dumps({**data, "credit": credit, "back": back}, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    return html.replace("/*THREE*/", three_js().replace("</script", "<\\/script")).replace("/*DATA*/null", text)  # the data last: a title is never searched


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder", type=Path, help="output folder of video_pose.py --body3d")
    ap.add_argument("--height", type=float, default=None, help="the person's height in cm; without it the size is ~10 %% too small "
                    "and the stride is given in leg lengths")
    ap.add_argument("--title", default="")
    ap.add_argument("--credit", default="", help="data source line shown in the page")
    ap.add_argument("--back", default=None, help="address of a how-to page; puts a link 使い方に戻る on the page")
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
    summary = json.loads((a.folder / "summary.json").read_text(encoding="utf-8"))
    pose = b["pose"] if "pose" in b.files else None
    data = build(b["joints"], b["up"], K, summary,
                 None if a.height is None else a.height / 100, a.title or a.folder.name,
                 np.load(a.folder / "ball.npz") if (a.folder / "ball.npz").exists() else None,
                 None if pose is None else mesh3d.Surface(summary["active_arm"] if summary["mode"] == "pitch" else None), pose)
    if pose is None:
        print("body3d.npz has no pose (made before 2026-12-24): a mannequin is drawn; run video_pose.py --body3d again for the wire mesh")
    out = a.out or a.folder / "replay.html"
    out.write_text(page(data, a.credit, back=a.back), encoding="utf-8")
    print("written:", out, f"({out.stat().st_size / 1e6:.1f} MB)")
    for e in data["events"]:
        print({**e, "time_s": round(e["row"] / data["fps"], 3)})


if __name__ == "__main__":
    main()
