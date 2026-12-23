"""Finds the ball from the release to the catcher in a video from behind home plate (fixed camera, 200+ fps) and gives it to pitch_flight.py.

No trained model (CLAUDE.md, "Ball flight, patent limits"):
1. Spots: small round differences from the background (median picture of the clip), a few sizes, inside the part of the picture where a
   pitch can be.
2. Tracks: spots of neighbouring frames joined while they move smoothly.
3. Which track is the pitch: for a range of speeds the ball's distance along the way is known, so a track can be tested as a throw
   from the mound to the plate (start near the pitcher, end near the plate, only gravity and a spin force on the way). The one that explains
   the ball in most frames wins; pitch_flight.fit then fits it properly and collects the spots along its path again.
The spot's size only decides what may be the ball; it is never used for its distance.

STATUS: passed on synthetic balls drawn into real footage; its check on a real ball (spots only) failed; never tried on real pitches filmed
from behind the plate (flight_ball_eval.py). Without "release_height" the ball of a low release (below about 0.9 m) is often missed.

usage: python video_pose/flight_ball.py pitch.mp4 pitch.json      pitch.json as in pitch_flight.py without "ball", plus
       "release": the first frame in which the ball has left the hand, chosen by a person (label.html of video-pose-eval). It is needed:
       a ball first seen 36 frames late gave a speed 30 km/h wrong with a stated error of 3.
       Optional "release_height": height of the release above home plate in m, about (+-0.25); needed for submarine and low sidearm throws.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import pitch_flight as pf

MIN_FPS = 200
SPOT_MIN = 5.0          # grey levels, contrast of a spot
SPOTS = 500             # kept per frame, strongest first; with 80 the ball was lost against a restless background
JOIN = 2.5              # px, distance from the predicted place when spots are joined to a track
STEP_MAX = 25.0         # px per frame at 240 fps
TRACK_MIN = 10          # frames
SPEEDS = np.arange(70, 171, 7.0) / 3.6
SIZE_OK = (0.45, 2.2)   # spot size / size expected at that distance
MOVE_MIN = 40.0         # px, the pitch moves at least this far in the picture
AT_PLATE = (1.1, -0.3, 2.0)  # m, |x| and lowest / highest z of a pitch at the plate
MISSING = 0.3           # points lost for each frame without the ball
SPOT_SD = 1.3           # px; measured on 24 drawn videos: 0.6 for one spot, 1.25 when neighbouring frames that err together are allowed for
SHADE_SD = 0.05         # share of the ball's diameter
ROUNDS = 2              # fits of the whole path, each on the spots near the last one
LAST = 3                # frames left out at the end, where the catcher begins to hide the ball
STEADY = (6.0, 15.0)    # km/h, cm: no number if the answer changes more than this when a sixth of the path is left out (jackknife standard error)
MAX_SE = (4.5, 7.0)     # km/h, cm: one standard error above which no number is given
RIVAL = 0.8             # refused if the second best reaches this share of the best score
NEAR = 3.0              # px, spots that belong to the fitted path
FILLED = 0.5            # share of the frames of the path in which the ball must be found
FLIGHT = 0.5            # s, a low release must rise to reach the same place at the plate
RELEASE_SD = 1.0        # frames, error of the release frame that was chosen
AFTER_S = 0.75          # searched after the release (70 km/h needs 0.85 s to the plate, seen until about 0.75)
SECONDS = 0.30          # shortest part of the flight that must be seen


def region(c, size, height=None):
    """x0, y0, x1, y1 of the picture part in which a pitch can be."""
    box = [[x, y, z] for x in (-1.3, 1.3) for y, zs in ((17.5, (.6 if height is None else min(.6, height - .4), 2.6)), (9.0, (.3, 2.6)), (pf.PLATE_FRONT, (0.0, 2.0))) for z in zs]
    p = pf.project(np.array(box), c, size)
    lo, hi = np.maximum(p.min(0) - 20, 0), np.minimum(p.max(0) + 20, size)
    return int(lo[0]), int(lo[1]), int(hi[0]), int(hi[1])


def spots(video, c, size, release, fps, height=None):
    """[(n, 4) array per frame from the release on: x, y, contrast, diameter in px] and the number of the first frame."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    x0, y0, x1, y1 = region(c, size, height)
    start, stop = max(0, release - 2), min(n, release + int(AFTER_S * fps))
    lo, hi = max(0, release - int(fps)), min(n, release + int(1.5 * fps))
    F, B = [], []
    cap.set(cv2.CAP_PROP_POS_FRAMES, lo)
    for k in range(lo, hi):
        if not cap.grab():
            break
        if start <= k < stop or k % 10 == 0:
            g = cv2.cvtColor(cap.retrieve()[1][y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
            if start <= k < stop:
                F.append(g)
            if k % 10 == 0:
                B.append(g)
    if not F:
        return [], start
    back = np.median(np.stack(B), axis=0).astype(np.float32)
    f = np.exp(c[6])
    small, large = f * pf.BALL_M / (17.5 - c[1]), f * pf.BALL_M / (pf.PLATE_FRONT - c[1])
    return spots_in(F, back, small, large, x0, y0), start


def spots_in(F, back, small, large, x0=0, y0=0, keep=None):
    """Spots of `small` to `large` px in grey pictures F, against the background; x0, y0 = place of their corner in the whole picture;
    keep: number of spots per picture (80 in the recorded checks on the real throw)."""
    import cv2
    sizes = np.geomspace(max(small, 3.0), max(large, 4.0) * 1.2, 6)
    out = []
    for g in F:
        d = g.astype(np.float32) - back
        best, which = np.zeros(d.shape, np.float32), np.zeros(d.shape, np.uint8)
        for k, s in enumerate(sizes):
            sg = s / 2.83
            r = 2.0 * np.abs(cv2.GaussianBlur(d, (0, 0), sg) - cv2.GaussianBlur(d, (0, 0), 1.6 * sg))
            m = r > best
            best[m], which[m] = r[m], k
        top = (best >= cv2.dilate(best, np.ones((5, 5), np.uint8))) & (best > SPOT_MIN)
        top[:2], top[-2:], top[:, :2], top[:, -2:] = False, False, False, False
        y, x = np.nonzero(top)
        o = np.argsort(-best[y, x])[:keep or SPOTS]
        y, x = y[o], x[o]
        v = best[y, x]

        def sub(a, b):  # top of the parabola through three pixels
            q = a - 2 * v + b
            return np.where(q < -1e-3, np.clip(0.5 * (a - b) / np.where(q < -1e-3, q, -1), -.5, .5), 0)
        out.append(np.column_stack([x + sub(best[y, x - 1], best[y, x + 1]) + x0, y + sub(best[y - 1, x], best[y + 1, x]) + y0, v, sizes[which[y, x]]]))
    return out


def tracks(S, fps):
    """Lists of (frame index, spot index) that move smoothly, longest first."""
    used, out, step = set(), [], STEP_MAX * 240 / fps
    for f in range(len(S) - 1):
        for i in range(len(S[f])):
            if (f, i) in used:
                continue
            d = np.linalg.norm(S[f + 1][:, :2] - S[f][i, :2], axis=1) if len(S[f + 1]) else np.empty(0)
            best = []
            for j in np.flatnonzero(d < step)[:6]:
                if (f + 1, j) in used:
                    continue
                T, miss, g = [(f, i), (f + 1, int(j))], 0, f + 2
                while miss < 3 and g < len(S):
                    last = T[-10:]
                    t = np.array([a for a, _ in last], float)
                    p = np.array([S[a][b, :2] for a, b in last])
                    e = np.array([np.polyval(np.polyfit(t - g, p[:, k], 2 if len(last) >= 7 else 1), 0) for k in (0, 1)])
                    q = np.linalg.norm(S[g][:, :2] - e, axis=1) if len(S[g]) else np.array([np.inf])
                    k = int(np.argmin(q))
                    if q[k] < JOIN:
                        T.append((g, k))
                        miss = 0
                    else:
                        miss += 1
                    g += 1
                if len(T) > len(best):
                    best = T
            if len(best) >= TRACK_MIN:
                used.update(best)
                out.append(best)
    return sorted(out, key=len, reverse=True)


def padded(S):
    """All spots as one array (frame, spot, 4), empty places far away."""
    P = np.full((len(S), max(1, max((len(s) for s in S), default=1)), 4), 1e6)
    for f, s in enumerate(S):
        P[f, :len(s)] = s
    return P


def steadiness(g, xy, first, release, *camera, height=None):
    """Standard error of speed (km/h) and of movement (cm, the larger of the two) from fits that each leave out one sixth of the path. Unlike the
    errors of the fit it also sees positions that are wrong together. inf when fewer than four of the six can be fitted."""
    val = []
    for out in np.array_split(np.arange(len(g)), 6):
        k = np.delete(np.arange(len(g)), out)
        r = pf.fit(g[k], xy[k], *camera, late=(g[k[0]] + first - release, RELEASE_SD), from_release=True, ball_sd=SPOT_SD, shade_sd=SHADE_SD, max_se=(np.inf, np.inf), release_height=height)
        if r["ok"]:
            val.append([r["speed_kmh"], r["movement_side_cm"], r["movement_up_cm"]])
    if len(val) < 4:
        return np.inf, np.inf
    se = np.std(val, 0) * np.sqrt(len(val) - 1)
    return float(se[0]), float(se[1:].max())


def height_prior(height):
    return (pf.RELEASE_Z, 0.35) if height is None else (height, pf.HEIGHT_SD)


def as_pitch(T, S, c, size, fps, release, P=None, height=None):
    """Best (frames with the ball, score, {frame: spot}) if track T is part of a pitch, over all speeds; release = index of that frame;
    height of the release above home plate in m, if known."""
    P = padded(S) if P is None else P
    R, f, k, best = _axes(c), np.exp(c[6]), pf.DRAG, (0, 0.0, {})
    ft = np.array([a for a, _ in T])
    p0 = P[ft, [b for _, b in T]]
    z, z_sd = height_prior(height)
    prior = np.array([[0, 1.0], [0, 1.6], [0, 4.0], [z, z_sd], [(pf.RELEASE_Z - z) / FLIGHT, 2.0], [-pf.G + 2, 4.0]])
    centre = np.array(size) / 2

    def rows(fr, uv, y, t):
        a = (uv - centre) * [1, -1] / f    # line of sight: right, up
        n = a[:, :, None] * R[2] - np.stack([R[0], R[1]])   # n . (X - camera) = 0
        w = (f / (y - c[1]) / 1.5)[:, None]
        B = np.stack([t * 0 + 1, t, t * t / 2], -1)[:, None]
        A = np.concatenate([n[:, :, 0, None] * B, n[:, :, 2, None] * B], -1) * w[..., None]
        return A.reshape(-1, 6), ((n @ c[:3] - n[:, :, 1] * y[:, None]) * w).ravel()
    for v in SPEEDS:
        T_end = (np.exp(k * (pf.RELEASE_Y - pf.PLATE_FRONT)) - 1) / (k * v)
        if ft[-1] > release + T_end * fps + 3 or ft[0] < release - 2:
            continue
        for f0 in (release - 1.5, release + 1.5):
            t = (ft - f0) / fps
            y = pf.RELEASE_Y - np.log1p(k * v * t) / k
            if not SIZE_OK[0] < np.median(p0[:, 3] * (y - c[1])) / (f * pf.BALL_M) < SIZE_OK[1]:
                continue
            A, b = rows(ft, p0[:, :2], y, t)
            q = _solve(A, b, prior)
            if np.sqrt(np.mean((A @ q - b) ** 2)) > 2.5 or (np.abs(q - prior[:, 0]) > 3 * prior[:, 1]).any():
                continue
            fr = np.arange(max(0, int(np.ceil(f0))), min(len(S) - 1, int(f0 + T_end * fps)) + 1)
            t = (fr - f0) / fps
            y = pf.RELEASE_Y - np.log1p(k * v * t) / k
            want = f * pf.BALL_M / (y - c[1])
            lw = np.log(np.minimum(P[fr, :, 3], 1e3) / want[:, None])
            good = np.zeros(0)
            for _ in range(3):
                X = np.column_stack([q[0] + q[1] * t + q[2] * t * t / 2, y, q[3] + q[4] * t + q[5] * t * t / 2])
                px = pf.project(X, c, size)
                if np.linalg.norm(px[-1] - px[0]) < MOVE_MIN or abs(X[-1, 0]) > AT_PLATE[0] or not AT_PLATE[1] < X[-1, 2] < AT_PLATE[2]:
                    good = np.zeros(0)
                    break
                e = np.hypot(P[fr, :, 0] - px[:, None, 0], P[fr, :, 1] - px[:, None, 1])
                e[(lw < np.log(SIZE_OK[0])) | (lw > np.log(SIZE_OK[1]))] = np.inf
                j = np.argmin(e, 1)
                e = e[np.arange(len(fr)), j]
                good = np.flatnonzero(e < 5)
                if len(good) < TRACK_MIN:
                    break
                A, b = rows(fr[good], P[fr[good], j[good], :2], y[good], t[good])
                q = _solve(A, b, prior)
            if len(good) < TRACK_MIN:
                continue
            missing = good[-1] + 1 - len(good)   # from the release to the last frame in which it is seen
            score = np.sum(1 - (e[good] / 5) ** 2 - (lw[good, j[good]] / 0.6) ** 2) - MISSING * missing - 0.5 * np.sum(((q - prior[:, 0]) / prior[:, 1]) ** 2)
            if score > best[1]:
                best = (len(good), float(score), {int(fr[g]): int(j[g]) for g in good})
    return best


def _axes(c):
    (sp, st, sr), (cp, ct, cr) = np.sin(c[3:6]), np.cos(c[3:6])
    ahead, right = np.array([sp * ct, cp * ct, st]), np.array([cp, -sp, 0.0])
    up = np.cross(right, ahead)
    return cr * right + sr * up, cr * up - sr * right, ahead


def _solve(A, b, prior):
    W = np.diag(prior[:, 1] ** -2.0)
    return np.linalg.solve(A.T @ A + W, A.T @ b + W @ prior[:, 0])


def find(S, first, fps, size, camera, plate, rubber, rubber_height=0.25, *, release, height=None):
    """dict of pitch_flight.fit plus "ball" = [[frame, x, y], ...]; ok False with "why" when no pitch is found."""
    c, why, _ = pf.fit_camera(size, camera, plate, rubber, rubber_height)
    if why:
        return {"ok": False, "why": why}
    P = padded(S)
    seen = [(*as_pitch(T, S, c, size, fps, release - first, P, height), i) for i, T in enumerate(tracks(S, fps))]
    seen = sorted((s for s in seen if s[0]), key=lambda s: -s[1])[:6]
    fits = []
    f = np.exp(c[6])
    z, z_sd = height_prior(height)
    for n, _, got, _ in seen:
        if len(got) < pf.MIN_POINTS + LAST:
            continue
        g = np.array(sorted(got))
        spot = np.array([P[a, got[a]] for a in g])
        if any(np.mean([(int(a), got[a]) in o[4] for a in g]) > 0.5 for o in fits):
            continue   # the same ball again, from another piece of its track
        g, spot = g[:-LAST], spot[:-LAST]
        for _ in range(ROUNDS):
            late = (g[0] + first - release, RELEASE_SD)
            r = pf.fit(g, spot[:, :2], fps, size, camera, plate, rubber, rubber_height, late=late, from_release=True, ball_sd=SPOT_SD, shade_sd=SHADE_SD, max_se=MAX_SE, release_height=height, full=True)
            if "q" not in r:
                break
            q = r["q"]
            T_end = (pf.PLATE_FRONT - q[1]) / q[4] * 1.03
            fr = np.arange(g[0], min(len(S), g[0] + int(T_end * fps)))
            if len(fr) < pf.MIN_POINTS:
                r = {}
                break
            X = pf.path(q[:9], (fr - g[0]) / fps)
            e = np.linalg.norm(P[fr, :, :2] - pf.project(X, q[9:16], size)[:, None], axis=2)
            j = np.argmin(e, 1)
            e = e[np.arange(len(fr)), j]
            near = e < NEAR
            near[np.flatnonzero(near)[-LAST:]] = False
            if near.sum() < pf.MIN_POINTS:
                r = {}
                break
            g, spot, e = fr[near], P[fr[near], j[near]], e[near]
            lw = np.log(spot[:, 3] * (X[near, 1] - q[10]) / (f * pf.BALL_M))
        if "q" not in r:
            continue
        prior = ((np.linalg.norm(q[3:6]) - 33) / 8) ** 2 + (q[7] ** 2 + q[8] ** 2) / pf.SPIN_SD ** 2 + ((q[2] - z) / z_sd) ** 2 + (q[0] / 0.8) ** 2
        score = np.sum(1 - (e / NEAR) ** 2 - ((lw - np.median(lw)) / 0.4) ** 2) - MISSING * (g[-1] + first - release + 1 - len(g)) - 0.5 * prior
        fits.append((float(score), r, g, spot, set(zip(g.tolist(), j[near].tolist()))))
    if not fits:
        return {"ok": False, "why": "no pitch found"}
    fits.sort(key=lambda o: -o[0])
    score, r, g, spot, _ = fits[0]
    r.pop("q")
    ball = [[int(a + first), round(float(x), 1), round(float(y), 1)] for a, (x, y) in zip(g, spot[:, :2])]
    if (g[-1] - g[0]) / fps < SECONDS or len(g) < FILLED * (g[-1] - g[0] + 1):
        r = {"ok": False, "why": f"the ball is seen in only {len(g)} frames over {(g[-1] - g[0]) / fps:.2f} s"}
    elif len(fits) > 1 and fits[1][0] > RIVAL * score:
        r = {"ok": False, "why": "two things in the picture move like the pitch"}
    elif r["ok"]:
        s = steadiness(g, spot[:, :2], first, release, fps, size, camera, plate, rubber, rubber_height, height=height)
        if not (s[0] < STEADY[0] and s[1] < STEADY[1]):
            r = {"ok": False, "why": "the answer changes too much when a part of the path is left out (speed %.0f km/h, movement %.0f cm)" % s, "held_back": r}
    return {**r, "ball": ball}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("video")
    ap.add_argument("setup")
    a = ap.parse_args()
    d = json.loads(Path(a.setup).read_text())
    if d["fps"] < MIN_FPS:
        raise SystemExit(f"{MIN_FPS} fps or more are needed (slow motion); this is {d['fps']}")
    c, why, _ = pf.fit_camera(d["size"], d["camera"], d["plate"], d["rubber"], d.get("rubber_height", 0.25))
    if why:
        raise SystemExit(why)
    S, first = spots(a.video, c, d["size"], d["release"], d["fps"], d.get("release_height"))
    r = find(S, first, d["fps"], d["size"], d["camera"], d["plate"], d["rubber"], d.get("rubber_height", 0.25), release=d["release"], height=d.get("release_height"))
    print(json.dumps({**r, "status": "not yet checked on real pitches"}, indent=1))


if __name__ == "__main__":
    main()
