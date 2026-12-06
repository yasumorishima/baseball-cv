"""usage: python video_pose/estimate_bat_dev.py --landmarks L --metadata M [--noise 0.02] | --test\nBat direction in the image from the body alone (for frames where the bat detector loses the blurred bat).
Data: OBP hitting landmarks.csv (see validate_video_pose_hitting.py), bat = blast_hand (knob sensor) -> sweet_spot.
Virtual phone cameras as in validate_video_pose_hitting.py. Development half only here (even-numbered sessions, i.e. hitters), split again
into fit / check halves to choose the model; the test half is scored once by score_bat_estimate.py.
"""
import argparse, csv, json
from collections import defaultdict
import numpy as np
import validate_video_pose_hitting as vh
import video_pose as vp

JC = dict(vh.JC); BAT = ("blast_hand", "sweet_spot")


def load(path):
    by = defaultdict(list)
    for r in csv.DictReader(open(path)):
        by[r["session_swing"]].append(r)
    out = {}
    for s, rows in by.items():
        X = np.full((len(rows), 19, 3), np.nan)
        for j, k in list(JC.items()) + [(17, BAT[0]), (18, BAT[1])]:
            X[:, j] = [[float(r[f"{k}_{a}"] or "nan") for a in "xyz"] for r in rows]
        ev = {k: (float(rows[0][k]) if rows[0][k] not in ("", "nan") else None) for k in ("fp_10_time", "contact_time")}
        out[s] = (np.array([float(r["time"]) for r in rows]), X, ev)
    return out


def features(K, fps):
    return vp.bat_features(K, fps)


def build(data, swings, fps, noise, rng, views=vh.VIEWS):
    step = int(round(360 / fps)); F, Y, M = [], [], []
    for sw in swings:
        t, X, ev = data[sw]
        if None in ev.values() or not np.isfinite(X[:, 5:19]).all():
            continue
        idx = np.arange(0, len(t), step)
        tt = t[idx]; win = (tt >= ev["fp_10_time"] - 0.5) & (tt <= ev["contact_time"] + 0.3)
        facing = np.cross(X[0, 5] - X[0, 6], [0, 0, 1.0]); chest = np.sign(facing[1]) or 1.0
        for v, az in views.items():
            R, C = vh.camera(X[0], az, chest)
            P = vh.project(X[idx], R, C)
            K = P[:, :17].copy()
            if noise:
                hgt = np.nanmax(K[:, 5:17, 1]) - np.nanmin(K[:, 5:17, 1])
                K = K + rng.normal(0, noise * hgt, K.shape)
            f, h, s = features(K, fps)
            s = np.full(len(K), s)
            d = P[:, 18] - P[:, 17]
            ang = np.arctan2(d[:, 1], d[:, 0]); ln = np.linalg.norm(d, axis=1) / s
            phase = (tt - ev["contact_time"])
            F.append(f[win]); Y.append(np.c_[np.cos(ang), np.sin(ang), ln][win])
            M.append(np.c_[np.full(win.sum(), hash(sw) % 10**6), np.full(win.sum(), list(views).index(v)), phase[win],
                           np.degrees(np.arctan2(*(K[:, 9] - K[:, 7])[:, ::-1].T))[win] if False else
                           np.degrees(np.arctan2((K[:, 9] + K[:, 10] - K[:, 7] - K[:, 8])[:, 1],
                                                 (K[:, 9] + K[:, 10] - K[:, 7] - K[:, 8])[:, 0]))[win]])
    return np.concatenate(F), np.concatenate(Y), np.concatenate(M)


def angerr(y, p):
    a = np.degrees(np.arctan2(y[:, 1], y[:, 0]) - np.arctan2(p[:, 1], p[:, 0]))
    return np.abs((a + 180) % 360 - 180)


class Knn:
    def __init__(self, k=10): self.k = k
    def fit(self, F, Y): self.F, self.Y = F, Y; return self
    def predict(self, F): return vp.knn_predict(self.F, self.Y, F, self.k)


class Ridge:
    def __init__(self, lam=1.0): self.lam = lam
    def _x(self, F):
        Z = (F - self.mu) / self.sd
        return np.c_[np.ones(len(Z)), Z, Z ** 2]
    def fit(self, F, Y):
        self.mu, self.sd = F.mean(0), F.std(0) + 1e-9; X = self._x(F)
        self.W = np.linalg.solve(X.T @ X + self.lam * np.eye(X.shape[1]), X.T @ Y); return self
    def predict(self, F): return self._x(F) @ self.W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--landmarks", required=True); ap.add_argument("--metadata", required=True)
    ap.add_argument("--fps", type=float, default=30.0); ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--test", action="store_true", help="score the test sessions once (k=10, chosen on the development half)")
    ap.add_argument("--save", default="data/output/video_pose/bat_direction_knn.npz")
    ap.add_argument("--out", default="data/output/video_pose/bat_direction_validation.json")
    a = ap.parse_args()
    side = {r["session_swing"]: r["hitter_side"] for r in csv.DictReader(open(a.metadata))}
    data = load(a.landmarks)
    sw = sorted(s for s in data if s in side)
    if a.test:
        r = score_test(a, data, sw)
        open(a.out, "w").write(json.dumps(r, indent=1) + "\n"); return
    ses = sorted({x.split("_")[0] for x in sw}, key=int)
    dses = ses[0::2]  # development = even-numbered sessions (hitters); test = the others
    fit = [x for x in sw if x.split("_")[0] in dses[0::2]]; chk = [x for x in sw if x.split("_")[0] in dses[1::2]]
    res0 = {"sessions": len(ses), "dev_sessions": len(dses)}
    rng = np.random.default_rng(0)
    Ff, Yf, _ = build(data, fit, a.fps, a.noise, rng)
    Fc, Yc, Mc = build(data, chk, a.fps, a.noise, rng)
    res = {**res0, "fit_samples": len(Ff), "check_samples": len(Fc)}
    fore = np.c_[np.cos(np.radians(Mc[:, 3])), np.sin(np.radians(Mc[:, 3]))]
    e = angerr(Yc, fore); res["forearm_direction"] = [round(float(np.median(e)), 1), round(float(np.percentile(e, 90)), 1)]
    for name, m in [("knn5", Knn(5)), ("knn10", Knn(10)), ("knn20", Knn(20)), ("ridge_q", Ridge(1.0)), ("ridge_q10", Ridge(10.0))]:
        p = m.fit(Ff, Yf).predict(Fc); e = angerr(Yc, p)
        swing = (Mc[:, 2] >= -0.25) & (Mc[:, 2] <= 0.1)
        res[name] = {"all": [round(float(np.median(e)), 1), round(float(np.percentile(e, 90)), 1)],
                     "swing_-250_+100ms": [round(float(np.median(e[swing])), 1), round(float(np.percentile(e[swing], 90)), 1)],
                     "length_ratio_mae": round(float(np.mean(np.abs(p[:, 2] - Yc[:, 2]))), 3)}
        print(name, res[name], flush=True)
    print(json.dumps(res, indent=1))



def score_test(a, data, sw):
    """Fit on every development session, score the test sessions once; save the model for video_pose.py."""
    ses = sorted({x.split("_")[0] for x in sw}, key=int)
    dset, tset = set(ses[0::2]), set(ses[1::2])
    dev = [x for x in sw if x.split("_")[0] in dset]; test = [x for x in sw if x.split("_")[0] in tset]
    rng = np.random.default_rng(0)
    Fd, Yd, _ = build(data, dev, 30.0, 0.0, rng)
    keep = np.random.default_rng(1).choice(len(Fd), min(20000, len(Fd)), replace=False)
    Fd, Yd = Fd[keep].astype(np.float32), Yd[keep].astype(np.float32)  # the model shipped (20,000 rows)
    m = Knn(10).fit(Fd, Yd)
    out = {"model": "kNN k=10 on standardised features, 20,000 rows drawn from the development sessions at 30 fps", "dev_sessions": len(dset),
           "test_sessions": len(tset), "test_swings": len(test), "rows": {}}
    names = list(vh.VIEWS)
    for fps in (30.0, 60.0):
        for noise in (0.0, 0.02):
            F, Y, M = build(data, test, fps, noise, rng)
            e = angerr(Y, m.predict(F)); sw_ = (M[:, 2] >= -0.25) & (M[:, 2] <= 0.1)
            fore = np.c_[np.cos(np.radians(M[:, 3])), np.sin(np.radians(M[:, 3]))]; ef = angerr(Y, fore)
            row = {"swing_-250_+100ms_deg": [round(float(np.median(e[sw_])), 1), round(float(np.percentile(e[sw_], 90)), 1)],
                   "forearm_rule_deg": [round(float(np.median(ef[sw_])), 1), round(float(np.percentile(ef[sw_], 90)), 1)],
                   "by_view_median_deg": {n: round(float(np.median(e[sw_ & (M[:, 1] == k)])), 1) for k, n in enumerate(names)}}
            out["rows"][f"{fps:.0f}fps_noise{noise}"] = row; print(fps, noise, row, flush=True)
    np.savez_compressed(a.save, F=Fd, Y=Yd)
    out["saved_model"] = f"{a.save} (20,000 development samples, float32)"
    return out


if __name__ == "__main__":
    main()
