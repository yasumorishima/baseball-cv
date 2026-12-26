"""Foot plant of a pitcher from the toe and the heel (video_pose.py's 17 keypoints end at the ankle).
NOT USED by video_pose.py: failed its test on 2026-12-26 (one of four marks; foot_plant_eval.py).

A second pass over the clip runs RTMPose-m "halpe26" (rtmlib, Apache-2.0; 26 keypoints, 6 of them on the feet) in the box of the person
that video_pose.py follows, about 40 ms per frame. The 17 body keypoints and everything made from them stay as they are.

Rule (`plant`), for cameras from the side or from the home-plate side (`VIEWS`), between `SEARCH_S` before the wrist peak and `SETTLE_S` before it:
  1. the last moment at which the big toe or the heel still comes DOWN faster than `DOWN` leg lengths per second,
  2. if the toe still glides over the ground faster than `GLIDE` then (a foot put down flat and low), go on until it does not.
It aims at the first frame with the whole sole on the ground. A foot that slides on after that counts as planted.
From behind the pitcher the foot comes down toward the picture's depth and the rule does not work: the ankle rule of video_pose.py stays there,
and also where the feet are not seen or shake more than `JITTER`. Settings and test: foot_plant_eval.py.
"""
import numpy as np

URL = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.zip"
VIEWS = ("side-arm", "side-glove", "home45-arm", "home45-glove")
FEET = {"left": (20, 24), "right": (21, 25)}  # big toe, heel
CUTOFF_HZ = 10.0
DOWN = 0.6
GLIDE = 1.2
SEARCH_S = 0.6
SETTLE_S = 0.05
JITTER = 0.022  # leg lengths; test clips of development 0.003-0.006, 0.8 % of body height added noise 0.014


def detect(images, K, S, score_min=0.3):
    """images: the clip's frames; K, S: raw 17 keypoints and scores of the followed person. Returns (n, 26, 3): x, y, score."""
    from rtmlib import RTMPose
    model = RTMPose(URL, model_input_size=(192, 256), backend="onnxruntime", device="cpu")
    out = np.full((len(K), 26, 3), np.nan)
    for i, img in enumerate(images):
        seen = S[i] >= score_min
        if seen.sum() < 6:
            continue
        (x0, y0), (x1, y1) = K[i][seen].min(0), K[i][seen].max(0)
        h = y1 - y0
        k, s = model(img, bboxes=[[x0 - .08 * h, y0 - .08 * h, x1 + .08 * h, y1 + .1 * h]])
        out[i] = np.c_[k[0], s[0]]
    return out


def _crossing(v, i, limit):
    """Moment (fraction of a frame) at which v falls below limit between i - 1 and i."""
    return i - 1 + (v[i - 1] - limit) / (v[i - 1] - v[i]) if v[i - 1] > limit >= v[i] else float(i)


def plant(feet, K, fps, lead, peak):
    """feet: detect()'s output (raw); K: filtered 17 keypoints; peak: row of the fastest wrist. Returns the row (float), or None if the
    feet are not seen well enough or no foot comes down before the peak."""
    from video_pose import lowpass
    a = 15 if lead == "left" else 16
    F = np.asarray(feet, float)[:, FEET[lead], :2]
    lo, hi = max(1, peak - int(SEARCH_S * fps)), max(1, peak - int(round(SETTLE_S * fps)))
    leg = np.linalg.norm(K[:, a - 4] - K[:, a - 2], axis=1) + np.linalg.norm(K[:, a - 2] - K[:, a], axis=1)
    if hi <= lo or not np.isfinite(leg[lo:peak + 1]).any() or not np.isfinite(F[lo:peak + 1]).all():
        return None
    leg = np.nanpercentile(leg[lo:peak + 1], 90)
    d = np.diff(F, n=3, axis=0) / np.sqrt(20)
    if 1.4826 * np.nanmedian(np.abs(d - np.nanmedian(d, axis=0))) / leg > JITTER:
        return None
    fc = min(CUTOFF_HZ, 0.2 * fps)
    F = np.stack([[lowpass(F[:, q, c], fps, fc) for c in (0, 1)] for q in (0, 1)]).transpose(2, 0, 1)
    V = np.gradient(F, axis=0) * fps / leg
    down, glide = V[:, :, 1].max(axis=1), np.linalg.norm(V[:, 0], axis=1)
    falling = np.flatnonzero(down[lo:hi + 1] > DOWN)
    i = lo + int(falling[-1]) + 1 if len(falling) else lo
    while i < peak and down[i] > DOWN:
        i += 1
    t = _crossing(down, i, DOWN) if len(falling) else float(i)
    if glide[i] > GLIDE:
        while i < peak and glide[i] > GLIDE:
            i += 1
        t = _crossing(glide, i, GLIDE)
    return None if i == lo and not len(falling) else t
