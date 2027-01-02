"""The ball after release, from one fixed camera (no trained model): video_pose.py --ball.

1. Moving blobs: pixels that differ from the frame a few ms before AND from the one a few ms after (so what the ball uncovers is not
   counted), joined into blobs, kept if as thick as a ball can be next to the person's height in the picture.
2. The ball = the blobs, one per frame, on the path of near-constant velocity that is fast, passes the throwing hand around the
   wrist-speed peak and goes away from it (a ball that leaves the picture: also two blobs, if they look like a fast ball) and does not end on the thrower's skeleton; first those that go the way the hand goes, then the one that travels furthest. Without such a path nothing is reported.
3. Release = the moment that path is RELEASE_GAP body heights from the wrist (a fitted time between frames).
The camera must stand still. Constants were chosen on the development clips named in ball_eval.py.
"""
import numpy as np

BALL_OF_HEIGHT = 0.041       # 74 mm / 1.8 m
THICK = (0.35, 2.6)          # blob thickness, in ball diameters
LONG = 14.0                  # longest blur streak, in ball diameters
DIFF_MIN = (18, 12)          # grey levels: the second only when the first finds no ball, and only for a ball that leaves the picture (a white ball before a white wall)
LAG_S = 0.010                # frame distance of the difference (at least one frame)
WINDOW_S = (-0.08, 0.30)     # searched, around the wrist-speed peak
V_MIN, V_MAX = 3.0, 27.0     # slowest / fastest ball in the picture, body heights per second (27 = 48 m/s for 1.8 m)
FIT_TOL = 0.035              # distance of a blob from the path, body heights
HAND_NEAR = 0.22             # the path must come this close to the wrist, body heights
HAND_S = (-0.09, 0.09)       # ... within this time of the wrist-speed peak
MIN_FRAMES = 3
MIN_S, MIN_WAY = 0.020, 0.35  # shortest path accepted: seconds with a blob, body heights travelled
MIN_FPS = 100                # below this the ball is seen in 2-4 frames and other things look like it (development clips thinned to 60 / 30 fps)
SPEED_CHANGE = 0.5           # largest change of the speed in the picture along the path (perspective, gravity), share of its mean
AWAY = 0.35                  # the last point is at least this far from the wrist, body heights
HOLES = 0.5                  # share of the frames of the path in which the blob is found
OUT_WAY, OUT_HOLES, OUT_V, OUT_LATE_S, OUT_AWAY = 0.20, 0.75, 6.0, 0.015, 0.25  # a ball that leaves the picture: see leaves_picture
FEW, FEW_EARLY_S = 3, 0.010    # so few frames are believed only if the ball does not leave the hand earlier than this before the wrist-speed peak
SAME_WAY, SAME_WAY_S = 0.3, 0.02  # a path counts as going the hand's way if the cosine to the hand's movement, this long before to after its speed peak, is larger
TWO_V, TWO_THICK, TWO_ANGLE, TWO_BLUR, TWO_AHEAD = (8.0, 24.0), (0.6, 1.9), 20.0, 1.15, 0.03  # a ball seen in two pictures only: see two_pictures
OFF_BODY = 0.15              # the last point is at least this far from the lines of the skeleton, body heights (an arm or a leg that swings past the hand stays on them)
FOOT, FOOT_S = 0.25, 0.06    # the same round each ankle (the skeleton ends there, the shoe does not), but only this long after the wrist-speed peak: the back leg swings through 0.09-0.13 s after it, a ball thrown from below passes the foot within 0.03
FROM_BODY = 0.10             # a path that starts this close to the lines of the skeleton, the forearms left out (body heights), has a point of the shirt or the leg before the ball's own: any other path comes first
BONES = ((5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (11, 12), (5, 11), (6, 12), (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6))
RELEASE_GAP = 0.17           # wrist to ball centre when the ball is seen to leave the fingers, body heights
NEAR_GAP, NEAR_S = 0.07, 0.05  # leaves(): body heights beyond the closest point of ball and wrist, seconds of path back at most
NEAR_V, NEAR_MIN = 16.0, 0.02  # below this speed in the picture (body heights per second) NEAR_GAP shrinks in proportion, down to NEAR_MIN
TIP, TIP_GAP = 0.5, 0.06      # leaves(): finger tips = wrist + TIP x (elbow to wrist) in the picture; body heights beyond the closest point of ball and finger tips
CARRY_S, CARRY_NEAR, CARRY_GAP = 0.06, 0.07, 0.075  # without_hand(): start of the path looked at (s), the ball comes at least this close to the finger tips, still carried while within this of its closest (both body heights)
BEND_S, BEND_MIN, BEND_SIGMA = 0.10, 1.5, 3  # way_back(): part of the path used (s); a ball that comes towards the camera at least this fast (share of the distance per second) and clearly, in standard errors
HELD_S, HELD_TOL, HELD_NEAR = 0.05, 0.02, 0.13  # last_held(): start of the path looked at (s), still as close as the closest (body heights), closer than this to the wrist


def body_height_px(K):
    """Standing height in pixels from trunk + leg lengths (0.29 + 0.49 of height), 90th percentile over the clip."""
    n = lambda a, b: np.linalg.norm(K[:, a] - K[:, b], axis=1)
    trunk = np.linalg.norm((K[:, 5] + K[:, 6] - K[:, 11] - K[:, 12]) / 2, axis=1)
    leg = np.fmax(n(11, 13) + n(13, 15), n(12, 14) + n(14, 16))
    return float(np.nanpercentile(trunk, 90) + np.nanpercentile(leg, 90)) / 0.78


def blobs(prev, img, nxt, height_px, diff=DIFF_MIN[0]):
    """[(x, y, thickness, length, angle of the long side)] of ball-sized moving blobs in `img` (BGR frames)."""
    import cv2
    d = np.minimum(cv2.absdiff(img, prev).max(2), cv2.absdiff(img, nxt).max(2))
    m = cv2.morphologyEx((cv2.GaussianBlur(d, (3, 3), 0) > diff).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    b, out = BALL_OF_HEIGHT * height_px, []
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if area < 0.4 * (THICK[0] * b) ** 2 or max(w, h) > LONG * b:
            continue
        pts = np.argwhere(lab[y:y + h, x:x + w] == i)[:, ::-1].astype(np.float32)
        (_, (p, q), deg) = cv2.minAreaRect(pts)
        t, l = min(p, q) + 1, max(p, q) + 1
        if THICK[0] * b <= t <= THICK[1] * b and area > 0.45 * t * l:
            out.append((cen[i][0], cen[i][1], t, l, np.radians(deg if p >= q else deg + 90) % np.pi))
    return out


def candidates(frames, first, height_px, fps, diff=DIFF_MIN[0]):
    """frames: list of consecutive BGR images, first = row of frames[0]. -> {row: (n, 5) array}"""
    k = max(1, int(round(LAG_S * fps)))
    return {first + i: np.array(blobs(frames[i - k], frames[i], frames[i + k], height_px, diff), float).reshape(-1, 5)
            for i in range(k, len(frames) - k)}


def fit(t, P):
    """Path coefficients (deg+1, 2): straight for few points, else with constant acceleration."""
    return np.polyfit(t, P, 2 if len(t) >= 6 else 1)


def at(c, t):
    return np.stack([np.polyval(c[:, 0], t), np.polyval(c[:, 1], t)], -1)


def leaves_picture(rows, P, wrist, peak, H, fps, size):
    """A ball that flies out of the picture soon after the hand: a short path, but at its end the next frame is outside, it starts at the hand, has hardly a hole and goes the way the hand goes."""
    if size is None or len(rows) < MIN_FRAMES:
        return False
    t = rows / fps
    v = np.polyfit(t, P, 1)[0]
    n, (x, y) = np.linalg.norm(v), P[-1] + 1.5 * v / fps
    k = max(1, int(round(0.02 * fps)))
    i = int(np.clip(rows[0], k, len(wrist) - 1))
    hand = wrist[i] - wrist[i - k]
    rel = release_time({"rows": rows, "points": P}, wrist, peak, H, fps)
    return bool((x < 0 or y < 0 or x >= size[0] or y >= size[1]) and OUT_V * H <= n <= V_MAX * H and (np.diff(P @ v) > 0).all()
                and len(rows) >= OUT_HOLES * (rows[-1] - rows[0] + 1) and np.linalg.norm(P[-1] - P[0]) >= OUT_WAY * H
                and v @ hand > 0.5 * n * np.linalg.norm(hand) and rel is not None and rows[0] - rel <= OUT_LATE_S * fps + 1
                and not np.linalg.norm(P[-1] - wrist[min(rows[-1], len(wrist) - 1)]) < OUT_AWAY * H)


def two_pictures(cands, wrist, peak, H, fps, size, body=None):
    """A ball that is out of the picture after two pictures. Two points always lie on a line, so the blobs themselves must look like a fast ball: both as thick as one, the streak along the path
    and not longer than the way it can make while the shutter is open; it is ahead of the hand from the first one on; otherwise as leaves_picture."""
    b, k, best = BALL_OF_HEIGHT * H, max(1, int(round(0.02 * fps))), None
    for r in sorted(cands):
        if r + 1 not in cands or not peak - FEW_EARLY_S * fps <= r <= peak + HAND_S[1] * fps:
            continue
        i = int(np.clip(r, k, len(wrist) - 1))
        hand = wrist[i] - wrist[i - k]
        for p in cands[r]:
            for q in cands[r + 1]:
                d = q[:2] - p[:2]
                n, out = np.linalg.norm(d), q[:2] + 1.5 * d
                inside = (out >= 0).all() and (out < np.array(size)).all()
                if inside or not TWO_V[0] * H <= n * fps <= TWO_V[1] * H or not d @ hand > 0.5 * n * np.linalg.norm(hand):
                    continue
                if not (p[:2] - wrist[min(r, len(wrist) - 1)]) @ d >= TWO_AHEAD * H * n:  # also when the wrist is not known there
                    continue
                cut = (np.minimum(q[:2], np.array(size) - q[:2]) < q[3] / 2 + 2).any()  # the edge cuts the second one: its shape says nothing
                whole = [p] if cut else [p, q]
                if not all(TWO_THICK[0] * b <= x[2] <= TWO_THICK[1] * b and x[3] - x[2] <= TWO_BLUR * n for x in whole):
                    continue
                turn = [abs((x[4] - np.arctan2(d[1], d[0]) + np.pi / 2) % np.pi - np.pi / 2) for x in whole if x[3] > 1.4 * x[2]]
                if turn and np.degrees(max(turn)) > TWO_ANGLE:
                    continue
                tr = {"rows": np.array([r, r + 1]), "points": np.array([p[:2], q[:2]]), "hands_way": True}
                rel = release_time(tr, wrist, peak, H, fps)
                if rel is None or not -FEW_EARLY_S * fps <= rel - peak or r - rel > OUT_LATE_S * fps + 1:
                    continue
                if (best is None or n > best[0]) and not on_body(r + 1, q[:2], body, H, r + 1 > peak + FOOT_S * fps):
                    best = n, {**tr, "path": fit(tr["rows"] / fps, tr["points"])}
    return best and best[1]


def on_body(row, p, body, H, late=False):
    """Is the point on the thrower's own skeleton in that picture? body: (T, 17, 2) or None (not checked); joints that are not known are left out. late: the leg is swinging through, so the shoes count too."""
    if body is None:
        return False
    K = body[min(int(row), len(body) - 1)]
    a, d = K[[i for i, _ in BONES]], K[[j for _, j in BONES]] - K[[i for i, _ in BONES]]
    s = np.clip(((p - a) * d).sum(1) / np.maximum((d ** 2).sum(1), 1e-9), 0, 1)
    return bool((np.linalg.norm(p - a - s[:, None] * d, axis=1) < OFF_BODY * H).any() or late and (np.linalg.norm(K[[15, 16]] - p, axis=1) < FOOT * H).any())


def from_body(row, p, body, H):
    """Does the path start on the thrower's trunk, head, legs or upper arms? A ball leaves the hand."""
    if body is None:
        return False
    K = body[min(int(row), len(body) - 1)]
    i, j = np.array([b for b in BONES if b not in ((7, 9), (8, 10))]).T
    a, d = K[i], K[j] - K[i]
    s = np.clip(((p - a) * d).sum(1) / np.maximum((d ** 2).sum(1), 1e-9), 0, 1)
    return bool((np.linalg.norm(p - a - s[:, None] * d, axis=1) < FROM_BODY * H).any())


def same_way(P, wrist, peak, fps):
    """Does the path go the way the hand goes at its fastest? The trunk and the legs swing back and down after the release and pass the hand too."""
    k = max(1, int(round(SAME_WAY_S * fps)))
    w = wrist[max(0, int(peak) - k):int(peak) + k + 1]
    w = w[np.isfinite(w).all(1)]
    if len(w) < 2:
        return False
    hand, v = w[-1] - w[0], P[-1] - P[0]
    return bool(v @ hand > SAME_WAY * np.linalg.norm(v) * np.linalg.norm(hand))


def one_run(m, rows, fps):
    """The longest part of the members without a long hole."""
    cut = np.flatnonzero(np.diff(rows[m]) > max(2, 0.03 * fps))
    return max(np.split(m, cut + 1), key=len)


def is_ball(rows, P, wrist, H, fps):
    """Fast all along, steady, forward only, and far from the hand in the end."""
    t = rows / fps
    c = fit(t, P)
    v = np.stack([np.polyval(np.polyder(c[:, d]), t[[0, -1]]) for d in (0, 1)], -1)
    n, mean = np.linalg.norm(v, axis=1), np.linalg.norm(P[-1] - P[0]) / (t[-1] - t[0])
    ahead = np.diff(P @ (P[-1] - P[0]))
    w = wrist[min(rows[-1], len(wrist) - 1)]
    return bool(min(*n, mean) >= V_MIN * H and mean <= V_MAX * H and np.linalg.norm(v[1] - v[0]) <= SPEED_CHANGE * mean and (ahead > 0).all()
                and len(rows) >= max(MIN_S * fps, HOLES * (rows[-1] - rows[0] + 1))
                and np.linalg.norm(P[-1] - P[0]) >= MIN_WAY * H and not np.linalg.norm(P[-1] - w) < AWAY * H)


def track(cands, wrist, peak, height_px, fps, size=None, out_only=False, body=None):
    """The ball's path or None. size: (width, height) of the picture, out_only: only a ball that leaves it. wrist: (T, 2) smoothed throwing wrist, peak: row of its speed peak."""
    H, rows = height_px, sorted(cands)
    pts = [(r, *p[:2]) for r in rows for p in cands[r]]
    if not pts:
        return None
    A = np.array(pts)
    t, P = A[:, 0] / fps, A[:, 1:]
    near = np.arange(max(0, int(peak + HAND_S[0] * fps)), min(len(wrist), int(np.ceil(peak + HAND_S[1] * fps)) + 1))
    span, best = max(2, int(round(0.03 * fps))), None

    def members(c):
        e = np.linalg.norm(at(c, t) - P, axis=1)
        idx = [g[np.argmin(e[g])] for g in groups]
        return np.array([i for i in idx if e[i] < FIT_TOL * H]), e
    groups = [np.flatnonzero(A[:, 0] == r) for r in rows if len(cands[r])]
    for i in range(len(A)):
        for j in np.flatnonzero((A[:, 0] > A[i, 0]) & (A[:, 0] <= A[i, 0] + span)):
            v = (P[j] - P[i]) / (t[j] - t[i])
            if not V_MIN * H <= np.linalg.norm(v) <= V_MAX * H:
                continue
            gap = P[i] + v * (near / fps - t[i])[:, None] - wrist[near]
            g = np.linalg.norm(gap, axis=1)
            if not (np.nanmin(g) < HAND_NEAR * H if np.isfinite(g).any() else False):
                continue
            c = np.stack([v, P[i] - v * t[i]])
            m, e = members(c)
            if len(m) < MIN_FRAMES:
                continue
            for _ in range(2):
                c = fit(t[m], P[m])
                m2, e = members(c)
                if len(m2) < MIN_FRAMES:
                    break
                m = m2
            m = one_run(m, A[:, 0].astype(int), fps)
            if len(m) < MIN_FRAMES:
                continue
            out = leaves_picture(A[m, 0].astype(int), P[m], wrist, peak, H, fps, size)
            if not (out or not out_only and is_ball(A[m, 0].astype(int), P[m], wrist, H, fps)):
                continue
            rel = release_time({"rows": A[m, 0], "points": P[m]}, wrist, peak, H, fps)
            if rel is None or len(m) <= FEW and rel < peak - FEW_EARLY_S * fps:
                continue
            # a path that goes the hand's way (leaves_picture asks for that too) comes first, then one that does not start on the body, then the one that travels furthest
            s = out or same_way(P[m], wrist, peak, fps), not from_body(A[m[0], 0], P[m[0]], body, H), float(np.linalg.norm(P[m[-1]] - P[m[0]])) * len(m) / (A[m[-1], 0] - A[m[0], 0] + 1)
            if (best is None or s > best[0]) and not on_body(A[m[-1], 0], P[m[-1]], body, H, A[m[-1], 0] > peak + FOOT_S * fps):
                best = (s, m)
    if best is None:
        return None
    m = best[1]
    return {"rows": A[m, 0].astype(int), "points": P[m], "path": fit(t[m], P[m]), "hands_way": best[0][0], "from_body": not best[0][1]}


def release_time(tr, wrist, peak, height_px, fps, gap=RELEASE_GAP):
    """Row (with a fraction) where the ball's path, followed back from the first frame it is seen in, is `gap` from the wrist."""
    n = len(wrist)
    lo, hi = max(0, peak + HAND_S[0] * fps), min(n - 1, tr["rows"][0] + 0.02 * fps)
    x = np.arange(lo, hi, 0.05)
    w = np.stack([np.interp(x, np.arange(n), wrist[:, d]) for d in (0, 1)], -1)
    head = slice(0, max(MIN_FRAMES, int(0.05 * fps)))  # the first 50 ms: what matters is the path near the hand
    c = np.polyfit(tr["rows"][head] / fps, tr["points"][head], 1)
    d = np.linalg.norm(at(c, x / fps) - w, axis=1) / height_px
    far = np.flatnonzero(d < gap)
    return float(x[far[-1]]) if len(far) else None


def search(frames, first, wrist, peak, height_px, fps, body=None):
    """`track` on the pictures (frames[0] = row `first`). If the usual difference finds no path that goes the hand's way and does not start on the body, the lower one is tried, then a ball seen in two pictures only, before any other path is taken."""
    other, size, seen = None, frames[0].shape[1::-1], []
    for diff in DIFF_MIN:
        seen.append(candidates(frames, first, height_px, fps, diff))
        tr = track(seen[-1], wrist, peak, height_px, fps, size, out_only=diff != DIFF_MIN[0], body=body)
        if tr is not None and tr["hands_way"] and not tr["from_body"]:
            return tr
        if other is None or tr is not None and tr["hands_way"] > other["hands_way"]:
            other = tr
    for c in seen:
        tr = two_pictures(c, wrist, peak, height_px, fps, size, body)
        if tr is not None:
            return tr
    return other


def find(video, first, Kf, arm, peak, fps):
    """The ball in a clip analysed by video_pose: Kf (T, 17, 2) smoothed keypoints from file frame `first`, throwing arm, row of the
    wrist-speed peak. -> {"rows", "points", "release"} (rows count from `first`) or None."""
    import cv2

    import video_pose as vp
    if peak is None or fps < MIN_FPS:
        return None
    k = max(1, int(round(LAG_S * fps)))
    a = max(0, int(peak + WINDOW_S[0] * fps) - k)
    b = min(len(Kf) - 1, int(np.ceil(peak + WINDOW_S[1] * fps)) + k)
    cap = cv2.VideoCapture(str(video))
    frames = list(vp.read_frames(cap, first + a, first + b))
    cap.release()
    H, wrist = body_height_px(Kf), Kf[:, 9 if arm == "left" else 10]
    tr = search(frames, a, wrist, peak, H, fps, Kf)
    if tr is None:
        return None
    return {"rows": tr["rows"], "points": tr["points"], "release": release(tr, wrist, peak, H, fps, Kf[:, 7 if arm == "left" else 8])}


def last_held(tr, wrist, height_px, fps):
    """Last row at which the ball is seen as close to the wrist as it ever is at the start of the path, i.e. still in the hand. None = no such row after the first one."""
    rows = np.asarray(tr["rows"]).astype(int)
    d = np.linalg.norm(tr["points"] - wrist[np.clip(rows, 0, len(wrist) - 1)], axis=1) / height_px
    head = (rows <= rows[0] + HELD_S * fps) & np.isfinite(d)
    if head.sum() < 2:
        return None
    k = np.flatnonzero(head & (d <= d[head].min() + HELD_TOL) & (d < HELD_NEAR))
    return float(rows[k[-1]]) if len(k) and k[-1] > 0 else None


def release(tr, wrist, peak, height_px, fps, elbow=None):
    """Row of the release as it is given out: `leaves`, but not before the last picture in which the ball is still in the hand. A path that starts with pictures of the ball in the hand bends there, and the line through its first 50 ms then gives a release too early:
    with the elbow known those pictures are left out (without_hand)."""
    r, held = leaves(tr, wrist, peak, height_px, fps, elbow), last_held(tr, wrist, height_px, fps)
    r = r if r is None or held is None else max(r, held)
    return r if r is None or elbow is None else without_hand(tr, wrist, peak, height_px, fps, elbow, r)


def without_hand(tr, wrist, peak, height_px, fps, elbow, r):
    """`r`, or the release from the path without its first pictures, if the ball moves with the finger tips there. A picture is left out while the release from the pictures after it lies after it.
    Not later than the moment at which the ball is seen to get away from the finger tips, else a slow ball would lose one flying picture after the other."""
    rows, P = np.asarray(tr["rows"], float), np.asarray(tr["points"], float)
    tips = wrist + TIP * (wrist - elbow)
    d = np.linalg.norm(P - tips[np.clip(rows.astype(int), 0, len(wrist) - 1)], axis=1) / height_px
    head = np.flatnonzero((rows <= rows[0] + CARRY_S * fps) & np.isfinite(d))
    if len(head) < 2 or d[head].min() > CARRY_NEAR:
        return r
    speed = float(np.median(np.linalg.norm(np.diff(P, axis=0), axis=1) / np.diff(rows))) * fps / height_px
    off = d[head].min() + max(NEAR_MIN, CARRY_GAP * min(1.0, speed / NEAR_V))
    last = int(head[d[head] < off][-1])
    away = np.inf
    if last + 1 < len(rows) and d[last + 1] > d[last]:
        away = rows[last] + (off - d[last]) / (d[last + 1] - d[last]) * (rows[last + 1] - rows[last])
    k, x = 0, None
    while k <= last + 1 and len(rows) - k > MIN_FRAMES:
        x = leaves({"rows": rows[k:], "points": P[k:]}, wrist, peak, height_px, fps, elbow)
        if x is None:
            return r
        if x <= rows[k]:
            break
        k += 1
    return r if k == 0 else float(min(max(x, rows[k - 1]), away))


def way_back(tr, fps):
    """(the path as a function of the row, its speed in the picture in px per row). A line through the first 50 ms; for a ball that clearly comes towards the camera x = (a + b t) / (1 + c t), c < 0, which is a constant speed seen in perspective:
    such a ball gets faster in the picture, and a line leads back to a wrong place."""
    rows, P = np.asarray(tr["rows"], float), np.asarray(tr["points"], float)
    head = slice(0, max(MIN_FRAMES, int(0.05 * fps)))
    line = np.polyfit(rows[head], P[head], 1)
    straight = (lambda x: at(line, x)), float(np.linalg.norm(line[0]))
    t = (rows - rows[0]) / fps
    m = t <= BEND_S
    if m.sum() < 5:
        return straight
    t, Q = t[m], P[m] - P[0]
    o, z, w = np.ones_like(t), np.zeros_like(t), np.ones_like(t)
    for _ in range(3):
        A = np.r_[np.c_[o, t, z, z, -t * Q[:, 0]] * w[:, None], np.c_[z, z, o, t, -t * Q[:, 1]] * w[:, None]]
        y = np.r_[Q[:, 0] * w, Q[:, 1] * w]
        p = np.linalg.lstsq(A, y, rcond=None)[0]
        w = 1 / np.maximum(0.2, 1 + p[4] * t)
    try:
        se = np.sqrt(np.sum((A @ p - y) ** 2) / (len(y) - 5) * np.linalg.inv(A.T @ A)[4, 4])
    except np.linalg.LinAlgError:
        return straight
    if not (p[4] < -BEND_MIN and -p[4] > BEND_SIGMA * se):
        return straight
    def bent(x):
        u = (np.asarray(x, float) - rows[0]) / fps
        return P[0] + np.stack([p[0] + p[1] * u, p[2] + p[3] * u], -1) / np.maximum(0.05, 1 + p[4] * u)[..., None]
    return bent, float(np.linalg.norm(bent(rows[0] + 1) - bent(rows[0])))


def leaves(tr, wrist, peak, height_px, fps, elbow=None):
    """Row where the path, followed back, leaves the hand: the earliest of three. RELEASE_GAP from the wrist fits a camera at the side of the arm. From the glove side the ball starts close to the wrist in the picture and the hand follows it, so that distance is reached too late:
    there, NEAR_GAP (less for a ball that is slow in the picture, as from behind: NEAR_V) more than where the path back comes closest to the wrist. From diagonally in front the ball flies back past the wrist, and the closest point itself is late:
    with the elbow known, TIP_GAP more than where it comes closest to the finger tips. The last two only if the ball was seen within NEAR_S of that moment (a longer way back is not exact enough)."""
    way, speed = way_back(tr, fps)
    first = float(tr["rows"][0])
    x = np.arange(max(0.0, peak + HAND_S[0] * fps), min(len(wrist) - 1.0, first + 0.02 * fps), 0.05)
    if not len(x):
        return None
    slow = min(1.0, speed * fps / height_px / NEAR_V)
    dist = lambda q: np.linalg.norm(way(x) - np.stack([np.interp(x, np.arange(len(q)), q[:, i]) for i in (0, 1)], -1), axis=1) / height_px
    d = dist(wrist)
    far = np.flatnonzero(d < RELEASE_GAP)
    if not len(far):
        return None
    out = [float(x[far[-1]])]
    for d, gap, limit in [(d, max(NEAR_MIN, NEAR_GAP * slow), RELEASE_GAP)] + ([] if elbow is None else [(dist(wrist + TIP * (wrist - elbow)), max(NEAR_MIN, TIP_GAP * slow), 0.08 + TIP_GAP)]):
        if np.isfinite(d).any():
            near = int(np.nanargmin(d))
            if d[near] + gap < limit and first - x[near] <= NEAR_S * fps:
                out.append(float(x[np.flatnonzero(d < d[near] + gap)[-1]]))
    return min(out)


# ---------------- 3D ----------------
SPEED_SE_MAX = 0.12          # a speed is given only if its standard error is below this share of it


def flight(tr, start, up, release, size, fps, metres=1.0):
    """The flight in 3D from one camera. `start`: the throwing hand at release in camera axes; its depth fixes the ball's
    depth at release. How the ball's motion in the picture slows down or speeds up then gives the velocity along the line of sight.
    Free fall and constant velocity otherwise (no drag). metres = real metres per unit of `start`. Returns the start (3,), the
    velocity (3,) in m/s, camera axes, their standard error of the speed (from the scatter of the points only) and the residual (px)."""
    import math

    import body3d
    f = body3d.FOCAL_DIAG * math.hypot(*size)
    q = (tr["points"] - np.array(size) / 2) / f
    t, z0, g = (tr["rows"] - release) / fps, start[2] * metres, -9.81 * np.asarray(up, float)
    fall, depth = g * t[:, None] ** 2 / 2, np.full(len(t), z0)
    # x - q z = 0 with x = x0 + vx t + gx t2 / 2, z = z0 + vz t + gz t2 / 2; unknown x0, y0, vx, vy, vz
    for _ in range(10):
        rows, rhs = [], []
        for d in (0, 1):
            r = np.zeros((len(t), 5))
            r[:, d], r[:, 2 + d], r[:, 4] = 1, t, -q[:, d] * t
            rows.append(r / depth[:, None])
            rhs.append((q[:, d] * (z0 + fall[:, 2]) - fall[:, d]) / depth)
        M, y = np.concatenate(rows), np.concatenate(rhs)
        s, *_ = np.linalg.lstsq(M, y, rcond=None)
        depth = np.maximum(z0 + s[4] * t + fall[:, 2], 0.2 * z0)
    e = M @ s - y
    cov = np.linalg.pinv(M.T @ M) * (e @ e) / max(1, len(e) - 5)
    v = s[2:]
    n = v / np.linalg.norm(v)
    return {"start": np.array([s[0], s[1], z0]), "velocity": v, "speed": float(np.linalg.norm(v)),
            "speed_se": float(np.sqrt(n @ cov[2:, 2:] @ n)), "residual_px": float(np.sqrt(np.mean(e ** 2)) * f)}
