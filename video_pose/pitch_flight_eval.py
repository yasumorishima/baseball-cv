"""Test of pitch_flight.py on simulated pitches (a check of the fit only: nothing is learned from them).

The simulator is made different from the model that is fitted: drag changes with speed and from ball to ball, the spin force follows
Nathan's lift curve and falls with speed and spin decay, there is wind, the lens bends a little, rows are read one after the other,
the tape measure, the clicks on plate and rubber and the rubber height are off, ball positions have noise, gaps and wrong points, and the
catcher hides the ball at the end.

Development: --seed 1 (constants may be changed). TEST: --seed 20261223, run once after the commit that fixes these rules:
  240 fps, 300 pitches of 90-150 km/h, camera 4-6 m behind the plate.
  PASS if a number is given for at least 80 % of the pitches, and among those
    speed:    median error <= 2 km/h and 90 % within 5 km/h
    movement: median error <= 3 cm and 90 % within 8 cm, both sideways and up
    and each true value lies within 1.645 standard errors in 80-99 % (the stated uncertainty can be trusted; a little too wide does no harm).
  60 fps is reported, no pass mark. Compared with: speed = usual distance / time seen; movement = 0.
usage: python video_pose/pitch_flight_eval.py --seed 1 [--n 100] [--save]
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import pitch_flight as pf

OUT = Path("data/output/video_pose/pitch_flight_eval.json")
AREA_MASS = np.pi * 0.0368 ** 2 / 0.1455
SIZE = (1080, 1920)


def simulate(rng, fps, scene=None, heights=(1.2, 2.0)):
    """(true speed and movement, input of pitch_flight.fit); scene: a dict that gets what is needed to draw the pitch."""
    kmh = rng.uniform(90, 150)
    v0 = kmh / 3.6
    x0 = np.array([rng.choice([-1, 1]) * rng.uniform(0.2, 0.9), pf.RUBBER_Y - rng.uniform(1.5, 2.1), rng.uniform(*heights)])
    rho, cd = rng.uniform(1.13, 1.25), rng.uniform(0.31, 0.40)
    active, clock = rng.uniform(300, 2400) * 2 * np.pi / 60, rng.uniform(0, 2 * np.pi)
    wind = np.array([rng.normal(0, 1.0), rng.normal(0, 1.5), 0])

    def run(v, spin, dt=0.0005, T=1.0):
        x, X = x0.copy(), []
        for i in range(int(T / dt)):
            X.append(x)
            u = v - wind
            s = np.linalg.norm(u)
            S = 0.0368 * active * np.exp(-i * dt / 25) / s
            cl = 1 / (2.32 + 0.4 / S) if spin else 0
            side = np.cross([0, 0, 1], u); side = side / np.linalg.norm(side)
            up = np.cross(u, side) / s
            c = cd * (1 + 0.004 * (36 - s))
            a = 0.5 * rho * AREA_MASS * s * (-c * u + cl * s * (np.sin(clock) * side + np.cos(clock) * up)) - [0, 0, pf.G]
            x, v = x + v * dt + a * dt * dt / 2, v + a * dt
        return np.array(X)
    # aim: the throw goes through a point near the strike zone
    aim = np.array([rng.normal(0, .25), pf.PLATE_FRONT, rng.uniform(.35, 1.2)])
    d = aim - x0
    for _ in range(4):
        v = d / np.linalg.norm(d) * v0
        X = run(v, True)
        i = int(np.argmax(X[:, 1] < pf.PLATE_FRONT))
        d = d + [aim[0] - X[i, 0], 0, aim[2] - X[i, 2]]
    Y = run(v, False)
    j = int(np.argmax(Y[:, 1] < pf.PLATE_FRONT))
    first = int(rng.integers(0, 4)) / fps
    speed = np.linalg.norm(X[int(first / .0005) + 1] - X[int(first / .0005)]) / .0005 * 3.6
    truth = np.array([speed, (X[i, 0] - Y[j, 0]) * 100, (X[i, 2] - Y[j, 2]) * 100])

    cam = np.array([rng.uniform(-.8, .8), -rng.uniform(4, 6), rng.uniform(1.2, 2.0)])
    f = pf.FOCAL * 1920 * rng.uniform(0.95, 1.6)
    look = np.array([rng.normal(0, .3), 18, rng.uniform(.2, 1.0)]) - cam
    c = np.r_[cam, np.arctan2(look[0], look[1]), np.arctan2(look[2], look[1]) - rng.uniform(0, .10), rng.normal(0, .015), np.log(f)]
    bend = rng.normal(0, .01)

    def picture(P):
        p = (pf.project(P, c, SIZE) - np.array(SIZE) / 2) / f
        return p * (1 + bend * (p ** 2).sum(1, keepdims=True)) * f + np.array(SIZE) / 2
    height = rng.uniform(.10, .26)
    marks = picture(pf.landmarks(height)) + rng.normal(0, 1.0, (7, 2))
    if (marks < 0).any() or (marks > SIZE).any():
        return simulate(rng, fps, scene, heights)  # the plate or the rubber is outside the picture: filmed again
    end = int(np.argmax(X[:, 1] < -0.6))
    t = np.arange(first, end * .0005, 1 / fps)
    at = lambda s: np.column_stack([np.interp(s, np.arange(len(X)) * .0005, X[:, k]) for k in range(3)])
    P = picture(at(t))
    uv = picture(at(t + .004 * P[:, 1] / SIZE[1]))   # rows are read within 4 ms
    # the catcher: 0.7 m wide, 1.1 m high, 0.8 m behind the plate
    B = at(t)
    w = (-.8 - cam[1]) / (B[:, 1] - cam[1])
    hit = cam + w[:, None] * (B - cam)
    see = ~((np.abs(hit[:, 0]) < .35) & (hit[:, 2] < 1.1)) & (uv >= 0).all(1) & (uv < SIZE).all(1)
    if scene is not None:
        scene.update(at=at, picture=picture, cam=cam, f=f, first=first, end=end * .0005, height=x0[2], true_uv=uv.copy(), see=see.copy())
    uv = uv + rng.normal(0, rng.uniform(.5, 1.5), uv.shape)
    wrong = rng.random(len(t)) < .03
    uv[wrong] += rng.normal(0, 25, (wrong.sum(), 2))
    keep = see & (rng.random(len(t)) > .10)
    frames = np.round((t - first) * fps).astype(int)
    tape = cam + rng.normal(0, (.05, .10, .04))
    return truth, dict(frames=frames[keep], uv=uv[keep], fps=fps, size=SIZE, camera=tape, plate=marks[:5], rubber=marks[5:],
                       rubber_height=height + rng.normal(0, .02))


def one(job):
    seed, i, fps = job
    truth, a = simulate(np.random.default_rng([seed, i]), fps)
    r = pf.fit(**a)
    T = np.ptp(a["frames"]) / fps if len(a["frames"]) > 1 else np.nan
    return truth, r, 16.4 * 1.05 / T * 3.6 if T > 0 else np.nan


NAMES = ("speed_kmh", "movement_side_cm", "movement_up_cm")
SES = ("speed_se", "movement_side_se", "movement_up_se")


def score(rows):
    ok = [r for r in rows if r[1]["ok"]]
    out = {"pitches": len(rows), "given": round(len(ok) / len(rows), 3), "refused": sorted({r[1]["why"][:45] for r in rows if not r[1]["ok"]})[:6]}
    T = np.array([r[0] for r in ok])
    E = np.array([[r[1][n] for n in NAMES] for r in ok]) - T
    S = np.array([[r[1][n] for n in SES] for r in ok])
    naive = np.column_stack([[r[2] for r in ok] - T[:, 0], -T[:, 1:]])
    for k, n in enumerate(NAMES):
        a = np.abs(E[:, k])
        out[n] = {"median_abs": round(float(np.median(a)), 2), "p90_abs": round(float(np.percentile(a, 90)), 2), "max_abs": round(float(a.max()), 2),
                  "bias": round(float(E[:, k].mean()), 2), "median_se": round(float(np.median(S[:, k])), 2),
                  "within_90pct_interval": round(float((a <= 1.645 * S[:, k]).mean()), 3),
                  "simple_rule_median_abs": round(float(np.median(np.abs(naive[:, k]))), 2)}
    s, m = out[NAMES[0]], [out[n] for n in NAMES[1:]]
    out["pass"] = bool(out["given"] >= .8 and s["median_abs"] <= 2 and s["p90_abs"] <= 5 and all(x["median_abs"] <= 3 and x["p90_abs"] <= 8 for x in m)
                       and all(.80 <= out[n]["within_90pct_interval"] <= .99 for n in NAMES))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    res = {"what": __doc__.split("\n")[0], "seed": a.seed}
    with Pool(4) as p:
        for fps in (240, 60):
            res[f"{fps}fps"] = score(p.map(one, [(a.seed, i, fps) for i in range(a.n)], chunksize=2))
    res["60fps"].pop("pass")
    print(json.dumps(res, indent=1, ensure_ascii=False))
    if a.save:
        OUT.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
