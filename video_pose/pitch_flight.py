"""Ball speed and movement of a pitch from the ball's picture positions over its flight, one fixed camera behind home plate.

Method: the equations of motion (gravity, air drag, a sideways force from spin) and the camera are fitted together to the positions, by
least squares, for every pitch anew. Nothing is trained and no table of simulated pitches is used: published patents cover learning a model
from generated trajectories and finding the ball's place from the rectangle around it, so neither may be added here (CLAUDE.md, "Ball flight").
The ball's size in the picture is not used either.

Axes: origin = back tip of home plate, x to the first-base side (right as the catcher sees it), y to the mound, z up; metres, seconds.
Movement = where the ball crosses the front of the plate minus where the same throw without the spin force would, cm (+ = first-base
side / up, i.e. it drops less). It is computed over the flight that was fitted, from the first position given.

STATUS: checked on simulated pitches only (pitch_flight_eval.py). Do not show the numbers to anyone as measured before real pitches with a
radar gun have been compared.

usage: python video_pose/pitch_flight.py pitch.json
  {"fps": 240, "size": [1080, 1920],              real frames per second; width, height of the picture
   "camera": [0.2, -5.0, 1.5],                    camera position measured with a tape (x, y, z)
   "plate": [[u, v] x 5],                         home plate: front left, front right, right, left (as the catcher sees it), back tip
   "rubber": [[u, v] x 2], "rubber_height": 0.25, front edge of the pitcher's plate: left end, right end; height above home plate
   "ball": [[frame, u, v], ...]}                  ball centres from just after the release on; gaps are allowed
  optional "release_height": 0.6                 height of the release above home plate, about; needed for submarine and low sidearm throws
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

G = 9.80665
PLATE_FRONT = 0.432
BALL_M = 0.0735
PLATE = np.array([[-.216, .432, 0], [.216, .432, 0], [.216, .216, 0], [-.216, .216, 0], [0, 0, 0]])
RUBBER_Y, RUBBER_HALF = 18.44, 0.305
CAMERA_SD = (0.08, 0.15, 0.06)     # tape measure error of the camera position, m
CAMERA_FIT_MAX = 25.0              # sum of squared errors / sd^2 of clicks and tape; 4-12 when both are right
CLICK_SD, BALL_SD = 1.5, 1.0       # px
FOCAL, FOCAL_SD = 0.76, 0.5        # focal length / longer side of the picture (phone main camera), wide: zoom is allowed
RELEASE_Y, RELEASE_Y_SD = 16.6, 0.25   # release 1.85 m in front of the rubber
RELEASE_Z, RELEASE_Z_SD, HEIGHT_SD = 1.7, 0.6, 0.25   # release height above home plate, m: usual; error of a height that was given
LATE, LATE_SD = 1.5, 1.2           # frames between the release and the first position given
WIND_SD = 1.0                      # m/s across; it moves the ball like spin does and cannot be told apart
DRAG, DRAG_SD = 0.0062, 0.0008     # 1/m, 0.5 * air density * Cd (0.35) * area / mass
SPIN_SD = 0.0045                   # 1/m, spin force / speed^2 / mass; about 25 cm of movement
MIN_POINTS, MIN_SECONDS = 10, 0.25
MAX_SPEED_SE, MAX_MOVE_SE = 4.0, 6.0  # km/h, cm: above this no number is given
MAX_RESIDUAL = 4.0                 # px, median distance of the ball positions from the fitted path
STEPS = 32


def acceleration(b, v, spin=True):
    k, cx, cz = b[6], *(b[7:9] if spin else (0.0, 0.0))
    s = np.sqrt(v @ v)
    h = np.hypot(v[0], v[1])
    side = np.array([-v[1], v[0], 0.0]) / h
    up = np.array([v[1] * side[2] - v[2] * side[1], v[2] * side[0] - v[0] * side[2], v[0] * side[1] - v[1] * side[0]]) / s
    a = -k * s * v + s * s * (cx * side + cz * up)
    a[2] -= G
    return a


def path(b, t, spin=True):
    """Positions at times t (first = 0) for b = position, velocity, drag, spin force (sideways, up). Runge-Kutta + cubic between steps."""
    def acc(v):
        return acceleration(b, v, spin)
    h = max(t[-1], 1e-3) / STEPS
    X, V = np.empty((STEPS + 1, 3)), np.empty((STEPS + 1, 3))
    X[0], V[0] = b[:3], b[3:6]
    for i in range(STEPS):
        x, v = X[i], V[i]
        a1 = acc(v); a2 = acc(v + h / 2 * a1); a3 = acc(v + h / 2 * a2); a4 = acc(v + h * a3)
        X[i + 1] = x + h * v + h * h / 6 * (a1 + a2 + a3)
        V[i + 1] = v + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
    i = np.clip((t / h).astype(int), 0, STEPS - 1)
    s = (t / h - i)[:, None]
    return ((2 * s ** 3 - 3 * s ** 2 + 1) * X[i] + (s ** 3 - 2 * s ** 2 + s) * h * V[i]
            + (3 * s ** 2 - 2 * s ** 3) * X[i + 1] + (s ** 3 - s ** 2) * h * V[i + 1])


def project(X, c, size):
    """Picture positions of X for c = camera position, pan (+ = to the right), tilt (+ = up), roll, log(focal length in px)."""
    (sp, st, sr), (cp, ct, cr) = np.sin(c[3:6]), np.cos(c[3:6])
    ahead = np.array([sp * ct, cp * ct, st])
    right = np.array([cp, -sp, 0.0])
    up = np.cross(right, ahead)
    right, up = cr * right + sr * up, cr * up - sr * right
    d = X - c[:3]
    f = np.exp(c[6]) / (d @ ahead)
    return np.column_stack([size[0] / 2 + f * (d @ right), size[1] / 2 - f * (d @ up)])


def landmarks(rubber_height):
    return np.vstack([PLATE, [[-RUBBER_HALF, RUBBER_Y, rubber_height], [RUBBER_HALF, RUBBER_Y, rubber_height]]])


def at_plate(b, spin=True):
    """Position where the path crosses the front of the plate."""
    t = np.linspace(0, 1.5 * (b[1] - PLATE_FRONT) / -b[4], 200)
    X = path(b, t, spin)
    i = int(np.argmax(X[:, 1] < PLATE_FRONT))
    w = (X[i - 1, 1] - PLATE_FRONT) / (X[i - 1, 1] - X[i, 1])
    return X[i - 1] + w * (X[i] - X[i - 1])


def earlier(b, dt):
    """b as it was dt seconds before (steps of the same equations backwards)."""
    if dt <= 0:
        return b
    b, n = b.copy(), 20
    h = dt / n
    for _ in range(n):
        a = acceleration(b, b[3:6])
        a = acceleration(b, b[3:6] - h / 2 * a)
        b[:3], b[3:6] = b[:3] - h * b[3:6] + h * h * a / 2, b[3:6] - h * a
    return b


def numbers(b):
    m = (at_plate(b) - at_plate(b, False)) * 100
    return np.array([np.linalg.norm(b[3:6]) * 3.6, m[0], m[2]])


def fit_camera(size, camera, plate, rubber, rubber_height=0.25):
    """(camera vector for project(), error text or "", residual function) from the clicked marks and the tape measure."""
    size, camera = np.asarray(size, float), np.asarray(camera, float)
    marks, seen = landmarks(rubber_height), np.vstack([plate, rubber]).astype(float)

    def cam_res(c):
        return np.r_[((project(marks, c, size) - seen) / CLICK_SD).ravel(), (c[:3] - camera) / CAMERA_SD,
                     (c[6] - np.log(FOCAL * size.max())) / FOCAL_SD]
    aim = marks[5:].mean(0) - camera
    c0 = np.r_[camera, np.arctan2(aim[0], aim[1]), np.arctan2(aim[2], np.hypot(*aim[:2])), 0, np.log(FOCAL * size.max())]
    cs = least_squares(cam_res, c0, x_scale=np.r_[.1, .1, .1, .05, .05, .05, .1])
    miss = float(np.median(np.linalg.norm(project(marks, cs.x, size) - seen, axis=1)))
    why = "" if 2 * cs.cost <= CAMERA_FIT_MAX else \
        f"home plate and rubber do not fit the measured camera position ({miss:.0f} px off, misfit {2 * cs.cost:.0f})"
    return cs.x, why, cam_res


def fit(frames, uv, fps, size, camera, plate, rubber, rubber_height=0.25, late=(LATE, LATE_SD), from_release=False, ball_sd=BALL_SD, shade_sd=0.0,
        max_se=(MAX_SPEED_SE, MAX_MOVE_SE), release_height=None, full=False):
    """dict: ok, why (if not ok), speed_kmh, movement_side_cm, movement_up_cm, each with *_se (one standard error).
    late = frames between the release and the first position, and its standard deviation;
    from_release: speed and movement from the release on, late[0] frames before the first position;
    ball_sd: px error of one position, larger if neighbouring positions err together; shade_sd: the position found may sit above or
    below the centre by this share of the ball's diameter (sun, shadow), fitted; release_height: m above home plate, about (+-0.25), needed for low releases; full: also the fitted parameters, as "q"."""
    frames, uv, size = np.asarray(frames, float), np.asarray(uv, float), np.asarray(size, float)
    order = np.argsort(frames)
    t, uv = (frames[order] - frames.min()) / fps, uv[order]
    if len(t) < MIN_POINTS or t[-1] < MIN_SECONDS:
        return {"ok": False, "why": f"the ball is seen in {len(t)} frames over {t[-1] if len(t) else 0:.2f} s; needed: {MIN_POINTS} and {MIN_SECONDS}"}
    cam, why, cam_res = fit_camera(size, camera, plate, rubber, rubber_height)
    if why:
        return {"ok": False, "why": why}

    step = 33 / fps  # way of the ball between two frames, m
    start_y = RELEASE_Y - late[0] * step
    z, z_sd = (RELEASE_Z, RELEASE_Z_SD) if release_height is None else (release_height, HEIGHT_SD)
    prior = np.r_[0, start_y, z, 0, -33, 0, DRAG, 0, 0]
    psd = np.r_[1.5, np.hypot(RELEASE_Y_SD, late[1] * step), z_sd, 5, 15, 5, DRAG_SD, SPIN_SD, SPIN_SD]
    # start: the first and the last position on straight lines of sight, at the usual depths
    b0 = prior.copy()

    def ray(p, y):
        c = cam
        g = least_squares(lambda q: (project(np.array([[q[0], y, q[1]]]), c, size)[0] - p) / 100, [0, 1.2]).x
        return np.array([g[0], y, g[1]])
    b0[4] = -15.5 / max(t[-1], 0.35)
    A = ray(uv[0], start_y)
    j = int(np.argmin(np.abs(t - 0.7 * t[-1])))
    B = ray(uv[j], start_y + b0[4] * t[j])
    b0[:3], b0[3:6] = A, (B - A) / t[j] + [0, 0, G * t[j] / 2]

    def ball_px(q):
        X = path(q[:9], t)
        p = project(X, q[9:16], size)
        if shade_sd:
            p[:, 1] += q[16] * np.exp(q[15]) * BALL_M / (X[:, 1] - q[10])
        return p - uv

    def res(q, w=1.0):
        return np.r_[(w * ball_px(q) / ball_sd).ravel(), (q[:9] - prior) / psd, cam_res(q[9:16]), q[16:] / (shade_sd or 1)]
    q = np.r_[b0, cam, [0.0] * bool(shade_sd)]
    scale = np.r_[.1, .3, .1, .5, 1, .5, .001, .002, .002, .1, .1, .1, .01, .01, .01, .05, [.05] * bool(shade_sd)]
    w = np.ones((len(t), 1))
    for i in range(6):  # Cauchy weights: single wrong positions lose their say
        s = least_squares(lambda x: res(x, np.sqrt(w)), q, x_scale=scale, max_nfev=40)
        q = s.x
        r = np.linalg.norm(ball_px(q), axis=1)
        sd = max(BALL_SD, 1.2 * np.median(r))
        new = 1 / (1 + (r / (2.5 * sd)) ** 2)[:, None]
        if np.abs(new - w).max() < 0.01:
            break
        w = new
    off = float(np.median(r))
    J = s.jac.copy()
    J[:2 * len(t)] /= max(1.0, off / (1.18 * ball_sd))
    C = np.linalg.inv(J.T @ J)
    back = max(0.0, late[0]) / fps if from_release else 0.0

    def result(b):
        return numbers(earlier(b, back))
    val = result(q[:9])
    D = np.zeros((3, len(q)))
    for i in range(9):
        e = np.zeros(9)
        e[i] = scale[i] * 0.01
        D[:, i] = (result(q[:9] + e) - result(q[:9] - e)) / (2 * e[i])
    se = np.sqrt(np.diag(D @ C @ D.T))
    flown = (q[1] - PLATE_FRONT) / -q[4] + back
    se[1] = np.hypot(se[1], q[6] * np.linalg.norm(q[3:6]) * WIND_SD * flown ** 2 / 2 * 100)
    out = {"ok": True, "speed_kmh": val[0], "speed_se": se[0], "movement_side_cm": val[1], "movement_side_se": se[1],
           "movement_up_cm": val[2], "movement_up_se": se[2], "residual_px": off, "frames": len(t), "seconds": float(t[-1])}
    out = {k: v if isinstance(v, (bool, int)) else round(float(v), 2) for k, v in out.items()}
    why = ("the path does not fit a thrown ball (%.1f px off)" % off if not off <= MAX_RESIDUAL else
           "too uncertain (speed %.1f km/h, movement %.0f / %.0f cm)" % tuple(se) if not (se[0] <= max_se[0] and se[1:].max() <= max_se[1]) else "")
    out = {"ok": False, "why": why} if why else out
    return {**out, "q": q} if full else out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("pitch")
    d = json.loads(Path(ap.parse_args().pitch).read_text())
    b = np.array(d["ball"], float)
    r = fit(b[:, 0], b[:, 1:], d["fps"], d["size"], d["camera"], d["plate"], d["rubber"], d.get("rubber_height", 0.25), release_height=d.get("release_height"))
    print(json.dumps({**r, "status": "method checked on simulated pitches only, not on real ones"}, indent=1))


if __name__ == "__main__":
    main()
