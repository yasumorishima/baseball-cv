"""Your own video (pitcher or batter, e.g. a phone clip) -> skeleton-lines-only video + joint angles.

No pixel of the original video is ever written: the output video draws the detected 2D skeleton on a dark
background. Outputs go to data/private/<video name>/ (git-ignored). Process videos on your own computer only, and
only with the consent of the person filmed (and of a guardian for minors).

What it measures (all in the IMAGE plane, from one camera, so they depend on where the camera stands):
  knee and elbow flexion (left and right), trunk tilt from image vertical, shoulder-line and hip-line angle to
  image horizontal, stride (ankle distance / lead-leg length). Sides are found from the motion:
  active arm = the faster wrist (pitcher: throwing arm); release / contact = peak speed of the active (pitcher) or
  both (batter) wrists; lead leg = the ankle that travels further up to that moment; foot plant = lead ankle
  comes to rest (below 20 % of its peak speed) before it. All rough 2D estimates.
Single-camera accuracy for one throw at 360 fps: github.com/yasumorishima/pitching-pose-one-camera
(knee 4-28 deg RMSE depending on the angle, elbow 14-41 deg from any one camera). Phone clips (30-240 fps,
rolling shutter, motion blur) are not measured there; treat every number as a rough guide.

Models: rtmlib (Apache-2.0) YOLOX-m + RTMPose-m, weights trained on research-only datasets -> non-commercial use.

usage: python video_pose.py --input my_clip.mp4 --mode pitch|bat [--pick X,Y] [--start S --end S]
"""
import argparse
import json
from pathlib import Path

import numpy as np

COCO_EDGES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (11, 12), (5, 11), (6, 12), (11, 13), (13, 15), (12, 14),
              (14, 16), (0, 5), (0, 6)]
BODY = list(range(5, 17))
SCORE_MIN = 0.3


# ---------------- person selection ----------------
def choose_box(boxes, prev_centre=None, pick=None):
    """First frame: the box containing `pick` (x, y), else the largest. Later: nearest centre to the previous."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    centre = (boxes[:, :2] + boxes[:, 2:]) / 2
    if prev_centre is not None:
        return int(np.argmin(np.linalg.norm(centre - prev_centre, axis=1)))
    if pick is not None:
        inside = [(i, (b[2] - b[0]) * (b[3] - b[1])) for i, b in enumerate(boxes)
                  if b[0] <= pick[0] <= b[2] and b[1] <= pick[1] <= b[3]]
        if inside:
            return min(inside, key=lambda t: t[1])[0]  # the smallest box that contains the point
        return int(np.argmin(np.linalg.norm(centre - np.asarray(pick, float), axis=1)))
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return int(np.argmax(area))


# ---------------- filtering ----------------
def butter2(fc, fs):
    k = np.tan(np.pi * fc / fs)
    n = 1 / (1 + np.sqrt(2) * k + k * k)
    return np.array([k * k, 2 * k * k, k * k]) * n, np.array([1.0, 2 * (k * k - 1) * n, (1 - np.sqrt(2) * k + k * k) * n])


def _lf(b, a, x):
    y = np.zeros_like(x)
    x1 = x2 = y1 = y2 = x[0]
    for i, xi in enumerate(x):
        yi = b[0] * xi + b[1] * x1 + b[2] * x2 - a[1] * y1 - a[2] * y2
        x2, x1, y2, y1 = x1, xi, y1, yi
        y[i] = yi
    return y


def lowpass(x, fs, fc=None):
    """Zero-phase 2nd-order Butterworth; cutoff 12 Hz or 0.4 x Nyquist if lower. NaNs bridged, then restored."""
    fc = min(12.0, 0.2 * fs) if fc is None else fc
    x = np.asarray(x, float)
    bad = np.isnan(x)
    if bad.all() or len(x) < 4:
        return x.copy()
    t = np.arange(len(x))
    z = np.interp(t, t[~bad], x[~bad])
    p = min(30, len(z) - 1)
    zp = np.concatenate([2 * z[0] - z[p:0:-1], z, 2 * z[-1] - z[-2:-p - 2:-1]])
    b, a = butter2(fc, fs)
    y = _lf(b, a, _lf(b, a, zp)[::-1])[::-1][p:p + len(z)]
    y[bad] = np.nan
    return y


# ---------------- angles ----------------
def _ang(u, v):
    c = np.sum(u * v, -1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1))
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def flexion(a, b, c):
    """0 = straight, at joint b (2D image)."""
    return 180.0 - _ang(a - b, c - b)


def line_angle(p, q):
    """Angle of the line p->q to image horizontal, folded to [-90, 90] (left/right order does not matter)."""
    d = q - p
    ang = np.degrees(np.arctan2(-d[..., 1], d[..., 0]))
    return (ang + 90) % 180 - 90


def angles(K):
    """K: (T, 17, 2) image coordinates (y down). Returns dict of (T,) series in degrees."""
    s = {}
    for side, (h, k, a, sh, el, wr) in {"left": (11, 13, 15, 5, 7, 9), "right": (12, 14, 16, 6, 8, 10)}.items():
        s[f"knee_flexion_{side}"] = flexion(K[:, h], K[:, k], K[:, a])
        s[f"elbow_flexion_{side}"] = flexion(K[:, sh], K[:, el], K[:, wr])
    hip_mid, sho_mid = (K[:, 11] + K[:, 12]) / 2, (K[:, 5] + K[:, 6]) / 2
    s["trunk_tilt_from_vertical"] = _ang(sho_mid - hip_mid, np.array([0.0, -1.0]))
    s["shoulder_line_to_horizontal"] = line_angle(K[:, 5], K[:, 6])
    s["hip_line_to_horizontal"] = line_angle(K[:, 11], K[:, 12])
    return s


def lead_leg(K, until=None):
    """'left'/'right': the ankle with the longer image path up to frame `until` (stride leg), and the path lengths.
    Stop at release/contact: afterwards the back leg often swings through and travels further."""
    K = K if until is None else K[:until + 1]
    path = {side: float(np.nansum(np.linalg.norm(np.diff(K[:, j], axis=0), axis=1)))
            for side, j in (("left", 15), ("right", 16))}
    return max(path, key=path.get), path


def fast_wrist(K, fps):
    """'left'/'right': the wrist with the higher 95th-percentile speed (px/s)."""
    sp = {side: float(np.nanpercentile(np.linalg.norm(np.diff(K[:, j], axis=0), axis=1), 95) * fps)
          for side, j in (("left", 9), ("right", 10))}
    return max(sp, key=sp.get), sp


def stride(K, lead):
    h, k, a = (11, 13, 15) if lead == "left" else (12, 14, 16)
    leg = np.linalg.norm(K[:, h] - K[:, k], axis=-1) + np.linalg.norm(K[:, k] - K[:, a], axis=-1)
    return np.linalg.norm(K[:, 15] - K[:, 16], axis=-1) / leg


def wrist_peak(K, fps, active, mode):
    """Frame of the peak speed of the active wrist (pitch) or of both wrists (bat): release / contact."""
    wr = [9 if active == "left" else 10] if mode == "pitch" else [9, 10]
    w = np.nanmean([np.linalg.norm(np.diff(K[:, j], axis=0), axis=1) for j in wr], axis=0) * fps
    return int(np.nanargmax(w)) + 1 if np.isfinite(w).any() else None


def events(K, fps, lead, rc):
    """Rough 2D events (frame indices or None). release_or_contact = rc (wrist peak). foot_plant: before rc, the
    first frame after the lead ankle's fastest moment where its speed drops below 20 % of that peak."""
    a = 15 if lead == "left" else 16
    end = len(K) - 1 if rc is None else rc
    v = np.linalg.norm(np.diff(K[:end + 1, a], axis=0), axis=1) * fps
    if not np.isfinite(v).any():
        return {"foot_plant": None, "release_or_contact": rc}
    pk = int(np.nanargmax(v))
    slow = np.flatnonzero(v[pk:] < 0.2 * v[pk])
    fp = pk + int(slow[0]) if len(slow) else None  # v[k] is k -> k+1: at rest from frame pk+slow
    return {"foot_plant": fp, "release_or_contact": rc}


# ---------------- drawing (skeleton only) ----------------
def draw(K, S, W, H, active, i, label):
    import cv2
    img = np.full((H, W, 3), 24, np.uint8)
    arm = {(5, 7), (7, 9)} if active == "left" else {(6, 8), (8, 10)}
    for p, q in COCO_EDGES:
        if S[i, p] >= SCORE_MIN and S[i, q] >= SCORE_MIN and np.isfinite(K[i, [p, q]]).all():
            col = (60, 60, 255) if (p, q) in arm else (80, 230, 80)
            cv2.line(img, tuple(map(int, K[i, p])), tuple(map(int, K[i, q])), col, max(2, W // 300))
    cv2.putText(img, label, (10, 30), 0, max(0.5, W / 1600), (230, 230, 230), 1)
    return img


# ---------------- main ----------------
def detect(video, pick, start_s, end_s):
    import cv2
    from rtmlib import Body
    body = Body(mode="balanced", backend="onnxruntime", device="cpu")
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    first = int(round((start_s or 0) * fps))
    last = int(round(end_s * fps)) if end_s else int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - 1
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    K, S, nbox, prev = [], [], [], None
    for _ in range(first, last + 1):
        ok, img = cap.read()
        if not ok:
            break
        boxes = np.asarray(body.det_model(img), float).reshape(-1, 4)
        nbox.append(len(boxes))
        if len(boxes) == 0:
            K.append(np.full((17, 2), np.nan)); S.append(np.zeros(17)); continue
        j = choose_box(boxes, prev, pick)
        prev = (boxes[j, :2] + boxes[j, 2:]) / 2
        k, s = body.pose_model(img, bboxes=[boxes[j].tolist()])
        K.append(np.asarray(k)[0]); S.append(np.asarray(s)[0])
    cap.release()
    return np.array(K, float), np.array(S, float), np.array(nbox), fps, W, H, first


def analyse(K, S, fps, mode):
    Kf = K.copy()
    Kf[S < SCORE_MIN] = np.nan
    for j in range(17):
        for d in range(2):
            Kf[:, j, d] = lowpass(Kf[:, j, d], fps)
    active, speed = fast_wrist(Kf, fps)
    rc = wrist_peak(Kf, fps, active, mode)
    lead, path = lead_leg(Kf, rc)
    A = angles(Kf)
    A["stride_over_leg_length"] = stride(Kf, lead)
    ev = events(Kf, fps, lead, rc)
    return Kf, A, {"lead_leg": lead, "ankle_path_px": path, "active_arm": active, "wrist_speed_p95_px_s": speed,
                   "events": ev}


def warnings_for(fps, S):
    w = []
    if fps < 120:
        w.append(f"{fps:.0f} fps: a fast arm moves far between frames and blurs; elbow, wrist and release are rough. "
                 "Slow motion (240 fps) helps.")
    body_ok = (S[:, BODY] >= SCORE_MIN).all(1)
    if body_ok.mean() < 0.9:
        w.append(f"all 12 body joints confident in only {100 * body_ok.mean():.0f} % of frames (body cut off, "
                 "blocked or blurred?)")
    w.append("2D angles depend on where the camera stands; side-on / front-quarter views suit the knee and stride, "
             "no single view measured the elbow well in the 8-camera study.")
    return w


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input", required=True)
    ap.add_argument("--mode", choices=["pitch", "bat"], required=True)
    ap.add_argument("--pick", default=None, help="X,Y pixel inside the target person on the first frame")
    ap.add_argument("--start", type=float, default=None, help="seconds")
    ap.add_argument("--end", type=float, default=None, help="seconds")
    ap.add_argument("--out", default=None, help="default data/private/<video name>")
    a = ap.parse_args()
    import cv2
    pick = tuple(float(v) for v in a.pick.split(",")) if a.pick else None
    K, S, nbox, fps, W, H, first = detect(a.input, pick, a.start, a.end)
    if len(K) == 0:
        raise SystemExit("no frame read")
    Kf, A, info = analyse(K, S, fps, a.mode)
    out = Path(a.out or Path("data/private") / Path(a.input).stem)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "raw_keypoints.npz", keypoints=K.astype(np.float32), scores=S.astype(np.float32),
                        n_boxes=nbox, fps=fps, first=first)
    # CSV: time, keypoints, angles
    cols = ["frame", "time_s"] + [f"kp{j}_{c}" for j in range(17) for c in ("x", "y", "score")] + list(A)
    rows = []
    for i in range(len(K)):
        r = [first + i, round((first + i) / fps, 4)]
        for j in range(17):
            r += [round(float(Kf[i, j, 0]), 1), round(float(Kf[i, j, 1]), 1), round(float(S[i, j]), 3)]
        r += [round(float(A[n][i]), 2) for n in A]
        rows.append(",".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in r))
    (out / "pose.csv").write_text(",".join(cols) + "\n" + "\n".join(rows) + "\n")
    # skeleton-only video
    vw = cv2.VideoWriter(str(out / "skeleton.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), min(fps, 60.0), (W, H))
    ev = info["events"]
    for i in range(len(K)):
        tag = " foot plant" if ev["foot_plant"] is not None and abs(i - ev["foot_plant"]) <= 1 else \
            (" release/contact" if ev["release_or_contact"] is not None and abs(i - ev["release_or_contact"]) <= 1 else "")
        vw.write(draw(Kf, S, W, H, info["active_arm"], i, f"t={(first + i) / fps:.3f}s{tag}"))
    vw.release()
    at = {}
    for name, i in ev.items():
        if i is not None:
            at[name] = {"frame": first + i, "time_s": round((first + i) / fps, 3),
                        **{k: (None if np.isnan(v[i]) else round(float(v[i]), 1)) for k, v in A.items()}}
    summary = {"input": Path(a.input).name, "mode": a.mode, "fps": round(fps, 2), "size": [W, H],
               "frames": len(K), "frames_without_person": int((nbox == 0).sum()),
               "frames_with_several_people": int((nbox > 1).sum()),
               "median_joint_score": round(float(np.nanmedian(S[:, BODY])), 3), **info, "at_events": at,
               "warnings": warnings_for(fps, S),
               "note": "2D image angles from one camera; rough guide only. No video pixels are saved."}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    print("written:", out)


if __name__ == "__main__":
    main()
