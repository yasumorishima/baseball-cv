"""Your own video (pitcher or batter, e.g. a phone clip) -> skeleton-lines-only video + joint angles.

No pixel of the original video is ever written: the output video draws the detected 2D skeleton on a dark
background. Outputs go to data/private/<video name>/ (git-ignored). Process videos on your own computer only, and
only with the consent of the person filmed (and of a guardian for minors).

What it measures (all in the IMAGE plane, from one camera, so they depend on where the camera stands):
  knee and elbow flexion (left and right), trunk tilt from image vertical, shoulder-line and hip-line angle to
  image horizontal, stride (ankle distance / lead-leg length). Sides are found from the motion:
  active arm = the faster wrist (pitcher: throwing arm); release / contact = peak speed of the active (pitcher) or
  both (batter) wrists; lead leg = the ankle with the longer (smoothed) path up to that moment;
  with --body3d a pitcher's arm and its fastest moment come from the 3D model's wrists, which lose a hidden hand less often (model_wrist_eval.py);
  pitcher --view shifts release by the typical lag of the wrist peak from that direction (RELEASE_OFFSET_MS); foot plant = the
  lead ankle comes to rest (pitcher; plant_eval.py) or gets within 5 % of its largest distance from its planted position (batter). All rough 2D estimates.
Single-camera accuracy for one throw at 360 fps: github.com/yasumorishima/pitching-pose-one-camera
(knee 4-28 deg RMSE depending on the angle, elbow 14-41 deg from any one camera). Phone clips (30-240 fps,
rolling shutter, motion blur) are not measured there; treat every number as a rough guide.

Batter: the bat is drawn in red where a COCO object detector (official YOLOX-m, Apache-2.0; weights fetched once and
sha256-checked) finds a "baseball bat" box near the hands: bat = that box's diagonal, from the corner nearest
the hands to the opposite one.
At 30 fps the fast part of the swing is blurred and the bat is usually not found there; it is then not drawn
from the detector. Optional (--bat-estimate, off by default) inside foot plant - 0.5 s ... contact + 0.3 s: a
body-only estimate (dashed):
k-nearest neighbours (k=10) on joint positions/velocities, built from OBP hitting swings (blast_hand -> sweet_spot)
seen by virtual cameras (estimate_bat_dev.py). Test hitters, mid-swing: 7-9 deg median, 22-30 deg 90th percentile;
on the owner's real clip (frames where the detector found the bat) 17 deg median, 49 deg p90; but mid-swing on that
30 fps clip it pointed roughly right in only 1 of 9 frames checked by eye (blurred wrists/elbows). Not reliable.

Optional (--body3d): elbow and trunk angles from a 3D body model (body3d.py) that reads the image itself; --tilt gives how
far the camera points down, which the trunk needs.

Models: rtmlib (Apache-2.0) YOLOX-m + RTMPose-m, weights trained on research-only datasets -> non-commercial use.

usage: python video_pose/video_pose.py --input my_clip.mp4 --mode pitch|bat [--pick X,Y] [--start S --end S]
"""
import argparse
import json
from pathlib import Path

import warnings

import numpy as np

import ball
import body3d

COCO_EDGES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (11, 12), (5, 11), (6, 12), (11, 13), (13, 15), (12, 14),
              (14, 16), (0, 5), (0, 6)]
BODY = list(range(5, 17))
SCORE_MIN = 0.3
# Batter contact = peak wrist speed + an offset that depends on where the camera stands. Offsets are the medians of
# (contact - wrist peak) over the development half (the 49 even-numbered hitters in sorted user-id order, 319 swings) of
# the OBP hitting landmarks seen by a virtual 60 fps camera (dev_offsets_by_person.py); the other hitters are kept for
# testing, so no hitter is in both halves (until 2026-12-02 the halves were split by swing). From directly in front
# or behind the wrist moves mostly toward the camera, so contact = foot plant + the median plant-to-contact time.
CONTACT_OFFSET_MS = {"side": 52.8, "pitcher45-chest": 27.8, "catcher45-chest": 75.0, "catcher45-back": 33.3,
                     "pitcher45-back": 69.4}
PLANT_TO_CONTACT_MS = 125.0
BAT_VIEWS = list(CONTACT_OFFSET_MS) + ["pitcher", "catcher"]
# Pitcher release = peak throwing-wrist speed - an offset that depends on where the camera stands (seen from the
# pitcher: home = toward home plate, behind = centre field, arm / glove = the throwing-arm / glove side; the arm side is
# the side the chest faces at the set position). Offsets = medians of (wrist peak - BR_time) over the development half
# (the 50 even-numbered pitchers in sorted user-id order, 192 pitches) of the OBP pitching landmarks seen by a virtual
# camera (validate_video_pose_pitching.py --split person --half dev --no-view; until 2026-12-02 split by pitch),
# one table for 30 fps clips (used below 45 fps) and one for 60 fps (used at 45 fps and above); the other pitchers
# are kept for testing.
RELEASE_OFFSET_MS = {
    30: {"home": 66.7, "home45-arm": 33.4, "side-arm": -5.5, "behind45-arm": -30.6, "behind": 66.7,
         "behind45-glove": 44.4, "side-glove": 11.1, "home45-glove": -13.9},
    60: {"home": 44.4, "home45-arm": 19.5, "side-arm": -8.4, "behind45-arm": -27.8, "behind": 36.2,
         "behind45-glove": 25.0, "side-glove": 2.8, "home45-glove": -16.7}}
PITCH_VIEWS = list(RELEASE_OFFSET_MS[60])
VIEWS = BAT_VIEWS + PITCH_VIEWS
# bat detector (batter mode): official YOLOX-m COCO weights, class 34 = baseball bat
BAT_MODEL_URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_m.onnx"
BAT_MODEL_SHA256 = "21ff6cfdeb53b013bac2249599e55f00bff3cfdfdab37ed7a4620818c1d15b3f"
COCO_BAT = 34
BAT_SCORE_MIN = 0.5
BAT_REACH = 1.0  # a bat box counts as held if it lies within this many box diagonals of the wrists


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


PERSON_SCORE_MIN = 0.5  # median body-joint score for a box to count as a person when there are several (owner's
#   clip: the person 0.68-0.87, a jacket on a clothes rack 0.19-0.30); if no box passes, all are kept


def person_boxes(scores, score_min=PERSON_SCORE_MIN):
    """scores: (n, 17) keypoint scores of n boxes. Indices of the boxes whose median body-joint (5-16) score is at
    least score_min; all of them if none passes (better a doubtful box than losing the person)."""
    med = np.median(np.asarray(scores, float)[:, BODY], axis=1)
    keep = np.where(med >= score_min)[0]
    return keep if len(keep) else np.arange(len(med))


# ---------------- bat ----------------
def pick_bat(cands, hands, score_min=BAT_SCORE_MIN, reach=BAT_REACH):
    """cands: (n, 5) [score, x0, y0, x1, y1]; hands: (2,) wrist midpoint (NaN if unknown). Takes the best-scoring bat
    box within `reach` x its diagonal of the hands (the wrist keypoints can sit well below hands raised at the chin)
    and returns the bat as that box's diagonal: (2, 2) [knob end = corner nearest the hands, far end], or NaN."""
    hands = np.asarray(hands, float)
    none = np.full((2, 2), np.nan)
    if not np.isfinite(hands).all():
        return none
    best = None
    for sc, x0, y0, x1, y1 in np.asarray(cands, float).reshape(-1, 5):
        gap = np.hypot(max(x0 - hands[0], 0, hands[0] - x1), max(y0 - hands[1], 0, hands[1] - y1))
        if sc < score_min or gap > reach * np.hypot(x1 - x0, y1 - y0):
            continue
        if best is None or sc > best[0]:
            best = (sc, x0, y0, x1, y1)
    if best is None:
        return none
    _, x0, y0, x1, y1 = best
    c = np.array([[x0, y0], [x0, y1], [x1, y0], [x1, y1]])
    k = int(np.argmin(np.linalg.norm(c - hands, axis=1)))
    return np.array([c[k], c[3 - k]])  # 3 - k = the opposite corner


def yolox_decode(o, size=640):
    """Raw YOLOX output (N, 85) at input `size` -> boxes in input pixels (cx, cy, w, h) + scores (as YOLOX demo)."""
    o = o.copy()
    grids, strides = [], []
    for st in (8, 16, 32):
        n = size // st
        yv, xv = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
        strides.append(np.full((n * n, 1), st))
    g, st = np.concatenate(grids), np.concatenate(strides)
    o[:, :2] = (o[:, :2] + g) * st
    o[:, 2:4] = np.exp(o[:, 2:4]) * st
    return o


class BatDetector:
    def __init__(self, cache=Path.home() / ".cache" / "video_pose"):
        import hashlib
        import urllib.request
        import onnxruntime as ort
        f = cache / "yolox_m.onnx"
        if not f.exists():
            cache.mkdir(parents=True, exist_ok=True)
            part = f.with_suffix(".part")  # a download that breaks off must not stay as the file
            urllib.request.urlretrieve(BAT_MODEL_URL, part)
            part.replace(f)
        if hashlib.sha256(f.read_bytes()).hexdigest() != BAT_MODEL_SHA256:
            raise SystemExit(f"{f}: sha256 differs from BAT_MODEL_SHA256; delete it and retry")
        self.s = ort.InferenceSession(str(f), providers=["CPUExecutionProvider"])
        self.name = self.s.get_inputs()[0].name

    def __call__(self, img, keep=0.1):
        """Bat candidates (n, 5) [score, x0, y0, x1, y1] in image pixels (score = objectness x class)."""
        import cv2
        H, W = img.shape[:2]
        r = min(640 / H, 640 / W)
        pad = np.full((640, 640, 3), 114, np.uint8)
        pad[:int(H * r), :int(W * r)] = cv2.resize(img, (int(W * r), int(H * r)))
        o = yolox_decode(self.s.run(None, {self.name: pad.transpose(2, 0, 1)[None].astype(np.float32)})[0][0])
        sc = o[:, 4] * o[:, 5 + COCO_BAT]
        o, sc = o[sc >= keep], sc[sc >= keep]
        b = o[:, :4] / r
        return np.c_[sc, b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2]


BAT_MODEL = Path(__file__).resolve().parents[1] / "data" / "output" / "video_pose" / "bat_direction_knn.npz"
BAT_K = 10
BAT_EST_WINDOW_S = (-0.5, 0.3)  # estimate only from foot plant - 0.5 s to contact + 0.3 s (the validated range)


def bat_features(K, fps):
    """Body-only features for the bat direction: joints 5-16 relative to the wrist midpoint and elbow/wrist velocity,
    in 2D torso lengths (per 0.1 s). Returns (T, 40) features, the wrist midpoint (T, 2) and the torso length."""
    h = (K[:, 9] + K[:, 10]) / 2
    s = np.nanmedian(np.linalg.norm((K[:, 5] + K[:, 6]) / 2 - (K[:, 11] + K[:, 12]) / 2, axis=1))
    rel = (K[:, 5:17] - h[:, None]) / s
    v = np.gradient(K[:, [7, 8, 9, 10]], axis=0) * fps / s / 10
    return np.concatenate([rel.reshape(len(K), -1), v.reshape(len(K), -1)], 1), h, s


def knn_predict(Fm, Ym, F, k=BAT_K):
    """Mean target of the k nearest model rows (features standardised by the model's mean / sd)."""
    mu, sd = Fm.mean(0), Fm.std(0) + 1e-9
    A, Z = (Fm - mu) / sd, (F - mu) / sd
    out = []
    for i in range(0, len(Z), 2000):
        d = (Z[i:i + 2000] ** 2).sum(1)[:, None] - 2 * Z[i:i + 2000] @ A.T + (A ** 2).sum(1)[None]
        out.append(Ym[np.argpartition(d, k, axis=1)[:, :k]].mean(1))
    return np.concatenate(out) if out else np.zeros((0, Ym.shape[1]))


def estimate_bat(Kf, fps, bat, ev, model=BAT_MODEL):
    """Fill frames without a detected bat (inside the validated window) from the body alone. bat: (T, 2, 2), NaN
    where not detected. Returns (bat filled, estimated mask). Length = median detected bat length in this clip
    (>= 5 detections), else the model's length in torso lengths."""
    est = np.zeros(len(Kf), bool)
    if ev.get("foot_plant") is None or ev.get("release_or_contact") is None or not Path(model).exists():
        return bat, est
    lo = ev["foot_plant"] + int(round(BAT_EST_WINDOW_S[0] * fps))
    hi = ev["release_or_contact"] + int(round(BAT_EST_WINDOW_S[1] * fps))
    F, h, s = bat_features(Kf, fps)
    need = np.zeros(len(Kf), bool)
    need[max(lo, 0):hi + 1] = True
    need &= ~np.isfinite(bat[:, 0, 0]) & np.isfinite(F).all(1)
    if not need.any():
        return bat, est
    m = np.load(model)
    p = knn_predict(m["F"], m["Y"], F[need])
    det = np.isfinite(bat[:, 0, 0])
    L = np.median(np.linalg.norm(bat[det, 1] - bat[det, 0], axis=1)) if det.sum() >= 5 else None
    u = p[:, :2] / np.linalg.norm(p[:, :2], axis=1, keepdims=True)
    ln = (np.full(len(p), L) if L is not None else p[:, 2] * s)[:, None]
    out = bat.copy()
    out[need, 0] = h[need]
    out[need, 1] = h[need] + u * ln
    est[need] = True
    return out, est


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


def lead_leg(K, until=None, fps=None):
    """'left'/'right': the stride leg = the ankle with the longer image path up to frame `until` (release/contact),
    measured after a 4 Hz low-pass (the stride is slow and large; this removes keypoint jitter that otherwise adds
    path to both feet). Stop at `until`: afterwards the back leg often swings through. Chosen on the development
    half of the OBP hitting swings (validate_video_pose_hitting.py). Batters only: analyse() gives pitchers the
    leg opposite the throwing arm."""
    K = (K if until is None else K[:until + 1]).copy()
    if fps:
        for j in (15, 16):
            for d in range(2):
                K[:, j, d] = lowpass(K[:, j, d], fps, min(4.0, 0.2 * fps))
    path = {side: float(np.nansum(np.linalg.norm(np.diff(K[:, j], axis=0), axis=1)))
            for side, j in (("left", 15), ("right", 16))}
    return max(path, key=path.get), path


def fast_wrist(K, fps):
    """'left'/'right': the wrist with the higher 95th-percentile speed (px/s)."""
    sp = {side: float(np.nanpercentile(np.linalg.norm(np.diff(K[:, j], axis=0), axis=1), 95) * fps)
          for side, j in (("left", 9), ("right", 10))}
    return max(sp, key=sp.get), sp


HANDS_APART = True     # in use by the owner's decision although it failed its registered test by one view (arm_eval.py)
HANDS_TOGETHER = 0.3   # leg lengths; wrists nearer than this may be one hand seen twice (arm_eval.py)


def apart_hands(K, S):
    """K without the wrist that is put on the other hand while it is hidden: where the wrists are nearly on one another, the one with the lower score
    (and below WRIST_TRUST) is replaced by the straight line between its other frames. Only for choosing the throwing arm: the jumps there and back are
    faster than the throw, so the glove arm was taken."""
    K, t = K.copy(), np.arange(len(K))
    legs = np.linalg.norm(K[:, 11:13] - K[:, 13:15], axis=2) + np.linalg.norm(K[:, 13:15] - K[:, 15:17], axis=2)
    if not np.isfinite(legs).any():
        return K
    near = np.linalg.norm(K[:, 9] - K[:, 10], axis=1) < HANDS_TOGETHER * np.nanpercentile(legs, 90)
    for j, o in ((9, 10), (10, 9)):
        bad = near & (S[:, j] < S[:, o]) & (S[:, j] < WRIST_TRUST)
        ok = np.isfinite(K[:, j, 0]) & ~bad
        if bad.any() and ok.sum() >= 4:
            K[bad, j] = np.stack([np.interp(t[bad], t[ok], K[ok, j, d]) for d in range(2)], axis=1)
    return K


def stride(K, lead):
    h, k, a = (11, 13, 15) if lead == "left" else (12, 14, 16)
    leg = np.linalg.norm(K[:, h] - K[:, k], axis=-1) + np.linalg.norm(K[:, k] - K[:, a], axis=-1)
    return np.linalg.norm(K[:, 15] - K[:, 16], axis=-1) / leg


def wrist_peak(K, fps, active, mode):
    """Frame of the peak speed of the active wrist (pitch) or of both wrists (bat): release / contact."""
    wr = [9 if active == "left" else 10] if mode == "pitch" else [9, 10]
    w = np.nanmean([np.linalg.norm(np.diff(K[:, j], axis=0), axis=1) for j in wr], axis=0) * fps
    return int(np.nanargmax(w)) + 1 if np.isfinite(w).any() else None


HIDDEN_HAND = False    # off: failed its registered test and makes motion-blurred clips worse (hidden_wrist_eval.py)
WRIST_TRUST = 0.6      # pitchers: a wrist below this score is often on the other hand while it is hidden. This and the next two: chosen on 5 people
WRIST_OFF = 0.2        # and on the OBP 8-camera throw (hidden_wrist_eval.py); leg lengths
WRIST_SEEN = 0.2       # with a smaller share of trusted frames the wrist is left as it is


def hidden_hand(K, S):
    """K with a wrist of low score replaced by the straight line between its trusted frames where it lies far off that line; only for finding
    the throwing arm and its fastest moment: a hidden throwing hand is put on the other hand, and that jump would count as the peak.
    A wrist trusted in too few of the frames it is seen in (WRIST_SEEN) is left as it is."""
    K = K.copy()
    t = np.arange(len(K))
    legs = np.linalg.norm(K[:, 11:13] - K[:, 13:15], axis=2) + np.linalg.norm(K[:, 13:15] - K[:, 15:17], axis=2)
    if not np.isfinite(legs).any():
        return K
    leg = np.nanpercentile(legs, 90)

    def line(j, ok):
        return np.stack([np.interp(t, t[ok], K[ok, j, d], left=np.nan, right=np.nan) for d in range(2)], axis=1)
    for j in (9, 10):
        seen = np.isfinite(K[:, j, 0])
        ok = seen & (S[:, j] >= WRIST_TRUST)
        if ok.sum() < max(2, WRIST_SEEN * seen.sum()):
            continue
        off = seen & ~ok & (np.linalg.norm(K[:, j] - line(j, ok), axis=1) > WRIST_OFF * leg)
        K[off, j] = line(j, seen & ~off)[off]
    return K


MODEL_WRISTS = True    # with --body3d: its wrists for the throwing arm and its fastest moment. Better on most clips, but it FAILED one of the four marks of its registered test (model_wrist_eval.py); in use by the owner's decision
JUMP_S, JUMP_LEGS = 0.06, 0.5  # chosen on the development clips of model_wrist_eval.py


def drop_jumps(K, fps):
    """K with wrist positions further than JUMP_LEGS leg lengths from the median position within JUMP_S replaced by the straight line between their
    neighbours: the 3D model, too, swaps the arms for a frame or two when a hand is hidden, and that jump would count as the fastest moment."""
    K = K.copy()
    legs = np.linalg.norm(K[:, 11:13] - K[:, 13:15], axis=2) + np.linalg.norm(K[:, 13:15] - K[:, 15:17], axis=2)
    seen = np.isfinite(K[:, 9:11]).all(2)
    if not np.isfinite(legs).any():
        return K
    leg, w, t = np.nanpercentile(legs, 90), max(1, int(round(JUMP_S * fps))), np.arange(len(K))
    for j in (9, 10):
        ok = seen[:, j - 9].copy()
        for i in np.flatnonzero(ok):
            near = K[max(0, i - w):i + w + 1, j]
            ok[i] = np.linalg.norm(K[i, j] - np.nanmedian(near, axis=0)) <= JUMP_LEGS * leg
        bad = seen[:, j - 9] & ~ok
        if ok.sum() > 2:
            K[bad, j] = np.stack([np.interp(t[bad], t[ok], K[ok, j, d]) for d in range(2)], axis=1)
    return K


PLANT_FRACTION = 0.05  # chosen on the development half of the OBP hitting swings (validate_video_pose_hitting.py)

PLANT_SPEED = 0.7      # pitchers: leg lengths per second; the planted ankle stays slower. Chosen on 50 motion-capture pitchers (plant_eval.py)
PLANT_SETTLE_S = 0.05  # the last moment before the wrist peak is not searched: the planted ankle can be pulled by the follow-through

PLANT_JITTER = 0.011   # of the leg length: with a shakier ankle the resting foot looks as if it moved, so the old rule is used (plant_eval.py, "Shaky keypoints")


def ankle_jitter(K, Kf, lead):
    """Frame-to-frame shake of the unfiltered lead ankle (robust sd of its third differences) as a share of the leg length."""
    a = 15 if lead == "left" else 16
    leg = np.linalg.norm(Kf[:, a - 4] - Kf[:, a - 2], axis=1) + np.linalg.norm(Kf[:, a - 2] - Kf[:, a], axis=1)
    d = np.diff(K[:, a], n=3, axis=0) / np.sqrt(20)  # sd of white noise after three differences
    if not np.isfinite(leg).any() or not np.isfinite(d).any():
        return 0.0
    return float(1.4826 * np.nanmedian(np.abs(d - np.nanmedian(d, axis=0))) / np.nanpercentile(leg, 90))


def pitch_plant(K, fps, lead, rc, far):
    """Foot plant of a pitcher: where the last fast movement ends, between the lead ankle's furthest point and the wrist peak (the ankle's
    speed falls below PLANT_SPEED). The old rule (within PLANT_FRACTION of the way) fired while the foot was still coming down."""
    a = 15 if lead == "left" else 16
    leg = np.linalg.norm(K[:, a - 4] - K[:, a - 2], axis=1) + np.linalg.norm(K[:, a - 2] - K[:, a], axis=1)
    if not np.isfinite(leg).any() or rc - far < 1:
        return None
    speed = np.linalg.norm(np.gradient(K[:, a], axis=0), axis=1) * fps / np.nanpercentile(leg, 90)
    fast = speed > PLANT_SPEED
    last = max(far, rc - int(round(PLANT_SETTLE_S * fps)))
    if fast[last]:  # still moving there: go on toward the wrist peak
        while last < rc and fast[last]:
            last += 1
        return last
    moving = np.flatnonzero(fast[far:last])
    if not len(moving):
        return None
    i = far + int(moving[-1])
    if not np.isfinite(speed[i + 1]):  # the ankle is not seen in the next frame
        return i + 1
    return i + int(round((speed[i] - PLANT_SPEED) / (speed[i] - speed[i + 1])))  # i or i + 1, whichever is nearer to the crossing


def events(K, fps, lead, rc, mode="bat"):
    """Rough 2D events (frame indices or None). release_or_contact = rc (wrist peak). foot_plant: the lead ankle's
    planted position is where it is at rc; after its furthest point from there, the first frame where it is within
    PLANT_FRACTION of that furthest distance (batters), or where it has come to rest (pitchers, pitch_plant)."""
    a = 15 if lead == "left" else 16
    end = len(K) - 1 if rc is None else rc
    P = K[end, a]
    if not np.isfinite(P).all():
        return {"foot_plant": None, "release_or_contact": rc}
    d = np.linalg.norm(K[:end + 1, a] - P, axis=1)
    if not np.isfinite(d).any() or np.nanmax(d) == 0:
        return {"foot_plant": None, "release_or_contact": rc}
    far = int(np.nanargmax(d))
    near = np.flatnonzero(d[far:] <= PLANT_FRACTION * d[far])
    fp = far + int(near[0]) if len(near) else None
    if mode == "pitch" and rc is not None:
        fp = pitch_plant(K, fps, lead, rc, far) or fp
    ev = {"foot_plant": fp, "release_or_contact": rc}
    if rc is not None and (fp is None or fp >= end - 1):
        # the lead foot was still moving at the wrist peak: owner's shadow rep 3 (a stride without an arm throw) had
        # the plant at the peak (440) while the foot was flat by eye at 452. Searching on to the end of the clip fixed
        # that rep but made OBP motion-capture pitches worse (when the throwing arm is wrong the plant went from within
        # 30 ms to 0.3-0.5 s late) and batters worse, so the events are only flagged.
        ev["plant_at_wrist_peak"] = True
    return ev


# ---------------- drawing (skeleton only) ----------------
def draw(K, S, W, H, active, i, label, bat_end=None, bat_estimated=False):
    """active: throwing arm drawn red ("left"/"right"), or None (batter: body one colour, the bat red)."""
    import cv2
    img = np.full((H, W, 3), 24, np.uint8)
    arm = {(5, 7), (7, 9)} if active == "left" else {(6, 8), (8, 10)} if active == "right" else set()
    for p, q in COCO_EDGES:
        if S[i, p] >= SCORE_MIN and S[i, q] >= SCORE_MIN and np.isfinite(K[i, [p, q]]).all():
            col = (60, 60, 255) if (p, q) in arm else (80, 230, 80)
            cv2.line(img, tuple(map(int, K[i, p])), tuple(map(int, K[i, q])), col, max(2, W // 300))
    if bat_end is not None and np.isfinite(bat_end).all():  # bat: (2, 2) knob end, far end
        a, b, th = np.asarray(bat_end[0], float), np.asarray(bat_end[1], float), max(3, W // 200)
        if not bat_estimated:  # detected: solid
            cv2.line(img, tuple(map(int, a)), tuple(map(int, b)), (60, 60, 255), th)
        else:  # estimated from the body: dashed
            for t0 in np.arange(0, 1, 0.125):
                p, q = a + (b - a) * t0, a + (b - a) * (t0 + 0.07)
                cv2.line(img, tuple(map(int, p)), tuple(map(int, q)), (60, 60, 255), th)
    cv2.putText(img, label, (10, 30), 0, max(0.5, W / 1600), (230, 230, 230), 1)
    return img


# ---------------- main ----------------
def read_frames(cap, first, last):
    """Frames first..last of an open capture, counted by sequential decoding from frame 0.
    Seeking (CAP_PROP_POS_FRAMES) is not used: on the OBP iPhone clip (200 fps copy) it landed one frame late from
    frame 515 on, and 3-4 frames early on the original MOV, while label.html, claude_label.py and the labels count
    frames from the start (audit 2026-12-03)."""
    for _ in range(first):
        if not cap.grab():
            return
    for _ in range(first, last + 1):
        ok, img = cap.read()
        if not ok:
            return
        yield img


TRACK_GATE = 0.5      # a box joins a track if its centre is within this many track box heights of the track's last box
TRACK_MAX_GAP = 5     # frames a track may go unseen and still be joined


def link_tracks(cands, gate=TRACK_GATE, max_gap=TRACK_MAX_GAP):
    """cands: per frame (boxes (n, 4), keypoints (n, 17, 2), scores (n, 17)). Greedy nearest-centre linking of every
    person box into tracks. Returns a list of tracks, each {frame index: candidate index}."""
    tracks, last = [], []  # last: (frame, centre, height) per track
    for i, (boxes, _, _) in enumerate(cands):
        boxes = np.asarray(boxes, float).reshape(-1, 4)
        c = (boxes[:, :2] + boxes[:, 2:]) / 2
        pairs = []
        for t, (fi, ct, h) in enumerate(last):
            if i - fi - 1 <= max_gap:  # unseen for at most max_gap frames
                d = np.linalg.norm(c - ct, axis=1) / max(h, 1.0)
                pairs += [(d[b], t, b) for b in range(len(boxes)) if d[b] < gate]
        used_t, used_b = set(), set()
        for d, t, b in sorted(pairs):
            if t in used_t or b in used_b:
                continue
            used_t.add(t); used_b.add(b)
            tracks[t][i] = b
            last[t] = (i, c[b], boxes[b, 3] - boxes[b, 1])
        for b in range(len(boxes)):
            if b not in used_b:
                tracks.append({i: b})
                last.append((i, c[b], boxes[b, 3] - boxes[b, 1]))
    return tracks


def track_motion(cands, track, min_frames=10):
    """How much a track's person moves their limbs: sum over wrists and ankles of the spread (sd of x and y combined)
    of the joint relative to the hip centre, in the track's median box heights. Per-frame paths were tried first and
    let keypoint jitter of a small, far bystander outscore the pitcher (TU Delft development clips pp07 fb_15, pp10
    fb_09); the spread does not add up jitter. Development clips: pitcher 0.57-0.91, everyone else <= 0.34."""
    R, H = [], []
    for i in sorted(track):
        b, k, s = (np.asarray(x[track[i]], float) for x in cands[i])
        if s[11] < 0.3 or s[12] < 0.3:
            continue
        hip = (k[11] + k[12]) / 2
        R.append([k[j] - hip if s[j] >= 0.3 else (np.nan, np.nan) for j in (9, 10, 15, 16)])
        H.append(b[3] - b[1])
    if len(R) < min_frames:
        return 0.0
    R = np.array(R, float) / max(float(np.median(H)), 1.0)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sd = np.sqrt(np.nanvar(R[..., 0], axis=0) + np.nanvar(R[..., 1], axis=0))
    return float(np.nansum(sd))


def select_person(cands, pick=None, track="motion"):
    """Per frame, the candidate index of the target person (None where not seen).
    track="nearest" (the rule up to 2026-12-03): first frame by `pick` or the largest box, then the box nearest the
      previous one in every frame (it can jump to another person and stay there).
    track="motion": link every box into tracks (link_tracks); with `pick`, the track holding the box choose_box picks in
      the first frame with boxes; else the track that moves most (track_motion). Frames where that track is not seen
      are left empty rather than filled with someone else."""
    if track == "nearest":
        out, prev = [], None
        for boxes, _, _ in cands:
            if len(boxes) == 0:
                out.append(None); continue
            j = choose_box(boxes, prev, pick if prev is None else None)
            prev = (np.asarray(boxes[j][:2], float) + np.asarray(boxes[j][2:], float)) / 2
            out.append(j)
        return out
    tracks = link_tracks(cands)
    if not tracks:
        return [None] * len(cands)
    if pick is not None:
        i0 = next(i for i, c in enumerate(cands) if len(c[0]))
        j0 = choose_box(cands[i0][0], pick=pick)
        best = next(t for t in tracks if t.get(i0) == j0)
    else:
        best = max(tracks, key=lambda t: track_motion(cands, t))
    return [best.get(i) for i in range(len(cands))]


def detect_candidates(video, start_s, end_s, bat=False, pose_mode="balanced"):
    """Every person box in every frame with its keypoints (boxes that do not look like a person are dropped, see
    person_boxes). Returns cands, file fps, W, H, first frame, bat boxes."""
    import cv2
    from rtmlib import Body
    body = Body(mode=pose_mode, backend="onnxruntime", device="cpu")
    batdet = BatDetector() if bat else None
    B, cands = [], []
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    first = int(round((start_s or 0) * fps))
    last = int(round(end_s * fps)) if end_s else int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - 1
    for img in read_frames(cap, first, last):
        if batdet is not None:
            B.append(batdet(img))
        boxes = np.asarray(body.det_model(img), float).reshape(-1, 4)
        if len(boxes) == 0:
            cands.append((np.zeros((0, 4)), np.zeros((0, 17, 2)), np.zeros((0, 17)))); continue
        kk, ss = (np.asarray(x).reshape(len(boxes), 17, -1) for x in body.pose_model(img, bboxes=boxes.tolist()))
        ss = ss[..., 0]
        if len(boxes) > 1:  # drop boxes that do not look like a person (e.g. a hanging jacket)
            keep = person_boxes(ss)
            boxes, kk, ss = boxes[keep], kk[keep], ss[keep]
        cands.append((boxes, kk, ss))
    cap.release()
    return cands, fps, W, H, first, B


def from_selection(cands, sel):
    K = np.array([c[1][j] if j is not None else np.full((17, 2), np.nan) for c, j in zip(cands, sel)], float)
    S = np.array([c[2][j] if j is not None else np.zeros(17) for c, j in zip(cands, sel)], float)
    return K, S, np.array([len(c[0]) for c in cands])


def detect(video, pick, start_s, end_s, bat=False, pose_mode="balanced", track="motion"):
    cands, fps, W, H, first, B = detect_candidates(video, start_s, end_s, bat, pose_mode)
    K, S, nbox = from_selection(cands, select_person(cands, pick, track))
    return K, S, nbox, fps, W, H, first, B


def run_body3d(video, first, boxes):
    """Second pass over the clip with the 3D model: raw joints and raw pose."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    pose = np.full((len(boxes), 207), np.nan, np.float32)
    raw = body3d.estimate(read_frames(cap, first, first + len(boxes) - 1), boxes, pose=pose)
    cap.release()
    return raw, pose


def add_body3d(raw, fps, A, info, mode, tilt=None):
    """Adds the angles of the 3D joints to A; returns the smoothed joints and the vertical."""
    J = raw.copy()
    for j in range(raw.shape[1]):
        for d in range(3):
            J[:, j, d] = lowpass(raw[:, j, d], fps)
    up = body3d.up_vector(tilt or 0.0)
    A.update(body3d.angles3d(J, up, *((info["active_arm"], info["events"]["release_or_contact"]) if mode == "pitch" else ())))
    return J, up


def body3d_warnings(mode, tilt):
    w = ["3D angles: tested on one real throw (8 cameras) only; elbow still off by 10-25 deg, and at release (where it "
         "straightens fast) a 30 fps clip gives no usable value. "
         "Knee: use the 2D value from the glove side; from the throwing-arm side it was 20 deg off."]
    if tilt is None:
        w.append("no --tilt given: the 3D trunk angles assume a level camera and are off by up to the camera's tilt.")
    if mode == "bat":
        w.append("3D angles of batters were never checked against a reference.")
    return w


def batter_contact(ev, wrist_peak_i, fps, view):
    """Contact frame for a batter clip given the camera view (see CONTACT_OFFSET_MS); None if not possible."""
    if view in CONTACT_OFFSET_MS and wrist_peak_i is not None:
        return wrist_peak_i + int(round(CONTACT_OFFSET_MS[view] / 1000 * fps))
    if view in ("pitcher", "catcher") and ev["foot_plant"] is not None:
        return ev["foot_plant"] + int(round(PLANT_TO_CONTACT_MS / 1000 * fps))
    return wrist_peak_i


def pitch_release(wrist_peak_i, fps, view):
    """Release frame for a pitcher clip given the camera view (see RELEASE_OFFSET_MS); the wrist peak if no view."""
    if wrist_peak_i is None or view not in PITCH_VIEWS:
        return wrist_peak_i
    return max(0, wrist_peak_i - int(round(RELEASE_OFFSET_MS[30 if fps < 45 else 60][view] / 1000 * fps)))


def analyse(K, S, fps, mode, view=None, wrists=None):
    """wrists: (T, 17, 2) image positions whose wrists are used to find a pitcher's throwing arm and its fastest moment instead of those in K
    (the 3D body model's, body3d.project: model_wrist_eval.py). Everything else, also the drawn skeleton, stays with K."""
    Kf = K.copy()
    Kf[S < SCORE_MIN] = np.nan
    for j in range(17):
        for d in range(2):
            Kf[:, j, d] = lowpass(Kf[:, j, d], fps)
    Kw = Kf
    if mode == "pitch" and HIDDEN_HAND:
        Kw = hidden_hand(np.where((S >= SCORE_MIN)[..., None], K, np.nan), S)
        for j in (9, 10):
            for d in range(2):
                Kw[:, j, d] = lowpass(Kw[:, j, d], fps)
    from_model = mode == "pitch" and wrists is not None and bool(np.isfinite(wrists[:, 9:11]).all(2).any(0).all())
    if from_model:
        Kw, wrists = Kf.copy(), drop_jumps(wrists, fps)
        for j in (9, 10):
            for d in range(2):
                Kw[:, j, d] = lowpass(wrists[:, j, d], fps)
    active, speed = fast_wrist(Kw, fps)
    doubtful = False
    if mode == "pitch" and HANDS_APART and not from_model:
        Ka = apart_hands(np.where((S >= SCORE_MIN)[..., None], K, np.nan), S)
        for j in (9, 10):
            for d in range(2):
                Ka[:, j, d] = lowpass(Ka[:, j, d], fps)
        plain, active = active, fast_wrist(Ka, fps)[0]
        doubtful = plain != active
    rc = wrist_peak(Kw, fps, active, mode)
    lead, path = lead_leg(Kf, rc, fps)
    if mode == "pitch":
        # a pitcher strides with the glove-side leg. The ankle-path rule fails from behind when the clip starts after
        # the leg lift: OBP 8-camera throw, cameras 15/16/20 with the study's 7-camera skeleton projected in, 0/12
        # at 30 fps (3D paths over 700-975: 1.86 vs 1.90 m). The path stays in the summary for reference.
        lead = "right" if active == "left" else "left"
    A = angles(Kf)
    A["stride_over_leg_length"] = stride(Kf, lead)
    shaky = mode == "pitch" and ankle_jitter(K, Kf, lead) > PLANT_JITTER
    ev = events(Kf, fps, lead, rc, "bat" if shaky else mode)
    if mode == "bat":
        ev["wrist_peak"] = rc
        c = batter_contact(ev, rc, fps, view)
        ev["release_or_contact"] = None if c is None else min(c, len(Kf) - 1)
    elif view is not None:
        ev["wrist_peak"] = rc
        c = pitch_release(rc, fps, view)
        ev["release_or_contact"] = None if c is None else min(c, len(Kf) - 1)
    return Kf, A, {"lead_leg": lead, "ankle_path_px": path, "active_arm": active, "wrist_speed_p95_px_s": speed,
                   "events": ev, "view": view, **({"plant_rule": "95 % of the way" if shaky else "ankle at rest"} if mode == "pitch" else {}),
                   **({"peak_from": "wrists of the 3D model"} if from_model else {}),
                   **({"arm_doubtful": True} if doubtful else {})}


def add_ball(video, first, Kf, fps, info):
    """Look for the ball after the release (ball.py). Found: it sets the release; the wrist-speed estimate is kept in the summary."""
    ev = info["events"]
    guess = ev["release_or_contact"]
    peak = ev.get("wrist_peak", guess)
    b = ball.find(video, first, Kf, info["active_arm"], peak, fps)
    if b is None:
        info["ball"] = {"found": False, "why": f"needs at least {ball.MIN_FPS} real frames per second (slow motion)" if fps < ball.MIN_FPS
                        else "no fast, steady path away from the hand"}
        return None
    ev["wrist_peak"], ev["release_or_contact"] = peak, min(int(round(b["release"])), len(Kf) - 1)
    info["ball"] = {"found": True, "release_row": round(b["release"], 2), "release_from_wrist": guess,
                    "seen_rows": [int(b["rows"][0]), int(b["rows"][-1])], "frames_seen": len(b["rows"])}
    return b


def at_events(ev, A, first, fps):
    """Frame, time and every angle at each event (frame numbers of the original clip); flags are not events."""
    at = {}
    for name, i in ev.items():
        if i is not None and name not in ("wrist_peak", "plant_at_wrist_peak"):
            at[name] = {"frame": first + i, "time_s": round((first + i) / fps, 3),
                        **{k: (None if np.isnan(v[i]) else round(float(v[i]), 1)) for k, v in A.items()}}
    return at


def warnings_for(fps, S, mode="pitch", view=None):
    w = []
    if mode == "bat" and view is None:
        w.append("no --view given: contact = peak wrist speed, which is 30-75 ms early from side and diagonal views "
                 "and unreliable from directly in front or behind. Pass --view.")
    if mode == "bat" and view in ("pitcher", "catcher"):
        w.append("front/behind view: contact = foot plant + 125 ms (typical); knee and elbow angles are poor here.")
    if mode == "pitch" and view is None:
        w.append("no --view given: release = peak wrist speed, about 35-70 ms late from directly in front or behind "
                 "(403 motion-capture pitches). Pass --view.")
    if mode == "pitch" and view in ("home", "behind"):
        w.append("front/behind view: the hand moves toward the camera, so release is rough; film from the side.")
    if mode == "pitch" and view == "behind45-arm":
        w.append("from diagonally behind on the arm side the release from the wrist can be 0.1-0.15 s off, above all with a low (sidearm / "
                 "submarine) arm: in the picture the wrist is then about as fast before the release as at it. Film from the side.")
    if mode == "pitch" and view in ("behind", "behind45-arm", "behind45-glove"):
        w.append("from behind, the stride goes away from the camera: foot plant was up to 0.3 s off on a real throw. "
                 "Film from the side for the foot plant.")
    if mode == "pitch":
        w.append("lead leg = the leg opposite the throwing arm (fastest wrist); if the throwing arm is wrong, so is it.")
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
    ap.add_argument("--view", choices=VIEWS, default=None,
                    help="where the camera stands. Batter: side, pitcher45-chest = toward the pitcher on the batter's "
                         "chest side, ..., pitcher = straight in front, catcher = straight behind. Pitcher: "
                         "side-arm / side-glove (square to the throwing-arm / glove side), home45-arm, home45-glove, "
                         "behind45-arm, behind45-glove, home (from home plate), behind (from centre field)")
    ap.add_argument("--pick", default=None, help="X,Y pixel inside the target person on the first frame")
    ap.add_argument("--start", type=float, default=None, help="seconds")
    ap.add_argument("--end", type=float, default=None, help="seconds")
    ap.add_argument("--out", default=None, help="default data/private/<video name>")
    ap.add_argument("--bat-estimate", action="store_true",
                    help="batter: draw a dashed body-only bat estimate where the bat is not detected (off by default: "
                         "it failed on a real 30 fps clip, see README)")
    ap.add_argument("--pose-mode", choices=["balanced", "performance"], default="balanced",
                    help="rtmlib model size: balanced = YOLOX-m + RTMPose-m; performance = YOLOX-x + RTMPose-x (slower)")
    ap.add_argument("--track", choices=["motion", "nearest"], default="motion",
                    help="which person to follow: motion = the one who moves their limbs most, never jumping to "
                         "someone else (default since 2026-12-03, TU Delft test: wrong person 0/20 vs 4/20); nearest = "
                         "the old rule (largest box first, then the nearest box)")
    ap.add_argument("--fps", type=float, default=None,
                    help="real frames per second when it differs from the file's rate (a slow-motion clip saved at "
                         "30 fps but filmed at 240: --fps 240). --start/--end stay in file seconds; frame numbers "
                         "are the file's; times and every rule (filters, offsets) use this rate.")
    ap.add_argument("--body3d", action="store_true",
                    help="also estimate a 3D body from the image: elbow and trunk angles in 3D and skeleton_3d.mp4 "
                         "(about 0.4 s per frame per CPU core; weights 96 MB, non-commercial; see README)")
    ap.add_argument("--tilt", type=float, default=None,
                    help="with --body3d: degrees the camera points DOWN from level (up = negative); a phone's level app shows it")
    ap.add_argument("--ball", action="store_true",
                    help="pitcher, fixed camera, 100+ real fps: find the ball after the release and take the release from it "
                         "(TU Delft test: 18 of 20 clips, median error 0 ms, largest 12.5; wrist speed: 21 ms early)")
    a = ap.parse_args()
    if a.ball and a.mode != "pitch":
        ap.error("--ball is for --mode pitch")
    if a.tilt is not None and (not a.body3d or not -90 < a.tilt < 90):
        ap.error("--tilt needs --body3d and an angle between -90 and 90")
    if a.fps is not None and a.fps <= 0:
        ap.error("--fps must be positive")
    if a.view is not None and a.view not in (BAT_VIEWS if a.mode == "bat" else PITCH_VIEWS):
        ap.error(f"--view {a.view} is not a {a.mode} view; choose from {BAT_VIEWS if a.mode == 'bat' else PITCH_VIEWS}")
    import cv2
    pick = tuple(float(v) for v in a.pick.split(",")) if a.pick else None
    cands, file_fps, W, H, first, B = detect_candidates(a.input, a.start, a.end, a.mode == "bat", a.pose_mode)
    sel = select_person(cands, pick, a.track)
    K, S, nbox = from_selection(cands, sel)
    fps = a.fps or file_fps
    if len(K) == 0:
        raise SystemExit("no frame read")
    raw3, pose3 = run_body3d(a.input, first, [None if j is None else c[0][j] for c, j in zip(cands, sel)]) if a.body3d else (None, None)
    Kf, A, info = analyse(K, S, fps, a.mode, a.view, body3d.project(raw3, W, H) if a.body3d and MODEL_WRISTS else None)
    flown = add_ball(a.input, first, Kf, fps, info) if a.ball else None
    if a.body3d:
        J3, up = add_body3d(raw3, fps, A, info, a.mode, a.tilt)
        info["body3d"] = {"model": "InstantHMR medium fit2", "camera_tilt_deg": a.tilt}
    bat = np.array([pick_bat(B[i], (Kf[i, 9] + Kf[i, 10]) / 2) for i in range(len(K))]) if B else None
    bat_est = np.zeros(len(K), bool)
    if bat is not None:
        info["bat_found_frames"] = f"{int(np.isfinite(bat[:, 0, 0]).sum())}/{len(K)}"
        if a.bat_estimate:
            bat, bat_est = estimate_bat(Kf, fps, bat, info["events"])
            info["bat_estimated_frames"] = f"{int(bat_est.sum())}/{len(K)} (dashed; body-only kNN, see README)"
    out = Path(a.out or Path("data/private") / Path(a.input).stem)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "raw_keypoints.npz", keypoints=K.astype(np.float32), scores=S.astype(np.float32),
                        n_boxes=nbox, fps=fps, file_fps=file_fps, first=first,
                        **({"bat": bat.astype(np.float32), "bat_estimated": bat_est} if bat is not None else {}))
    if a.body3d:
        np.savez_compressed(out / "body3d.npz", joints=raw3.astype(np.float32), up=up, pose=pose3)  # metres, camera axes, unsmoothed
    if flown is not None:
        np.savez_compressed(out / "ball.npz", rows=flown["rows"], points=flown["points"], release=flown["release"])
    else:
        (out / "ball.npz").unlink(missing_ok=True)  # of an earlier run
    # CSV: time, keypoints, angles
    cols = ["frame", "time_s"] + [f"kp{j}_{c}" for j in range(17) for c in ("x", "y", "score")] + list(A) + (["bat_knob_x", "bat_knob_y", "bat_end_x", "bat_end_y", "bat_estimated"] if bat is not None else [])
    rows = []
    for i in range(len(K)):
        r = [first + i, round((first + i) / fps, 4)]
        for j in range(17):
            r += [round(float(Kf[i, j, 0]), 1), round(float(Kf[i, j, 1]), 1), round(float(S[i, j]), 3)]
        r += [round(float(A[n][i]), 2) for n in A]
        if bat is not None:
            r += [round(float(v), 1) for v in bat[i].ravel()] + [int(bat_est[i])]
        rows.append(",".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in r))
    (out / "pose.csv").write_text(",".join(cols) + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    # skeleton-only video
    vw = cv2.VideoWriter(str(out / "skeleton.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), min(file_fps, 60.0), (W, H))
    ev = info["events"]
    for i in range(len(K)):
        tag = " foot plant" if ev["foot_plant"] is not None and abs(i - ev["foot_plant"]) <= 1 else \
            (" release/contact" if ev["release_or_contact"] is not None and abs(i - ev["release_or_contact"]) <= 1 else "")
        vw.write(draw(Kf, S, W, H, info["active_arm"] if a.mode == "pitch" else None, i,
                      f"t={(first + i) / fps:.3f}s{tag}", None if bat is None else bat[i], bool(bat_est[i])))
    vw.release()
    if a.body3d:
        vw = cv2.VideoWriter(str(out / "skeleton_3d.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), min(file_fps, 60.0), (960, 480))
        for i in range(len(K)):
            vw.write(body3d.draw3d(J3, up, i, info["active_arm"] if a.mode == "pitch" else None,
                                   f"t={(first + i) / fps:.3f}s", COCO_EDGES))
        vw.release()
    at = at_events(ev, A, first, fps)
    summary = {"input": Path(a.input).name, "mode": a.mode, "fps": round(fps, 2), "file_fps": round(file_fps, 3), "size": [W, H],
               "frames": len(K), "frames_without_person": int((nbox == 0).sum()),
               "frames_with_several_people": int((nbox > 1).sum()),
               "median_joint_score": round(float(np.nanmedian(S[:, BODY])), 3), **info, "at_events": at,
               "warnings": warnings_for(fps, S, a.mode, a.view) + (
                   [f"throwing arm: {info['active_arm']} was chosen because the other hand seemed to be the same hand seen twice; check it, a wrong arm makes the landing and the release wrong too"]
                   if info.get("arm_doubtful") else []) + (
                   ["the lead foot was still moving at the wrist-speed peak: foot plant and release / contact are "
                    "unreliable (no throw or swing in this clip, or the throwing arm was picked wrong)."]
                   if a.mode == "pitch" and info["events"].get("plant_at_wrist_peak") else []) + (
                   ["the front ankle shakes too much from frame to frame: foot plant from the older rule, usually 0.03-0.15 s early."]
                   if info.get("plant_rule") == "95 % of the way" else []) + (
                   body3d_warnings(a.mode, a.tilt) if a.body3d else []) + (
                   [f"--ball: not found ({info['ball']['why']}); release is still the wrist-speed estimate."]
                   if a.ball and flown is None else []) + (
                   ["--ball: release from the ball; from in front or behind it was 10-48 ms off on the 8-camera throw."]
                   if flown is not None and a.view in ("home", "behind", "home45-arm", "home45-glove", "behind45-arm", "behind45-glove") else []),
               "note": "2D image angles from one camera; rough guide only. No video pixels are saved."}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    print("written:", out)


if __name__ == "__main__":
    main()
