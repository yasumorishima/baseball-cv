"""What goes with ball speed, on all 100 pitchers and 98 hitters of the OpenBiomechanics Project.

Replaces the withdrawn "efficient throwing / hitting" models. The questions, variables, statistics and
decision rules were fixed in body_efficiency/SPEED_MODEL_PLAN.md before this was run on the real data.

Usage:
    python body_efficiency/build_speed_features.py --cache <folder>   # once
    python body_efficiency/speed_model.py

Output: data/output/body_efficiency/speed_model.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))  # shared paths
from paths import output_path  # noqa: E402

SIZE = ["height", "mass"]
SPEED = {"pitching": "arm_speed", "hitting": "bat_speed"}
MECHANICS = {
    "pitching": ["stride", "cog_speed", "lead_grf", "knee_extension", "pelvis_velo", "torso_velo",
                 "separation", "layback"],
    "hitting": ["stride", "cog_speed", "lead_grf", "pelvis_velo", "torso_velo", "separation"],
}
CONTACT = ["attack_angle", "impact_x", "impact_y", "impact_z"]
N_PERM, N_BOOT, N_CV, FOLDS, SEED = 10000, 5000, 200, 10, 20261222


def design(d, cols):
    return np.column_stack([np.ones(len(d))] + [d[c].to_numpy(float) for c in cols])


def fit(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def r2(y, pred):
    return 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def cv_r2(X, y, seed=SEED, repeats=N_CV):
    """R2 of predictions for people who were not used in the fit (mean over random splits)."""
    out = []
    for k in range(repeats):
        fold = np.random.default_rng([seed, k]).permutation(len(y)) % FOLDS
        pred = np.empty(len(y))
        for f in range(FOLDS):
            pred[fold == f] = X[fold == f] @ fit(X[fold != f], y[fold != f])
        out.append(r2(y, pred))
    return float(np.mean(out))


def f_stat(X0, X1, Y):
    """Partial F of X1 over X0 for each column of Y."""
    rss = [((Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]) ** 2).sum(axis=0) for X in (X0, X1)]
    df1, df2 = X1.shape[1] - X0.shape[1], len(Y) - X1.shape[1]
    return ((rss[0] - rss[1]) / df1) / (rss[1] / df2)


def permutation_p(X0, X1, y, seed=SEED, n=N_PERM):
    """Freedman-Lane: shuffle the residuals of the smaller model between people."""
    fitted = X0 @ fit(X0, y)
    rng = np.random.default_rng(seed)
    res = rng.permuted(np.tile(y - fitted, (n, 1)), axis=1).T
    observed = f_stat(X0, X1, y[:, None])[0]
    return float((1 + (f_stat(X0, X1, fitted[:, None] + res) >= observed).sum()) / (n + 1))


def holm(p):
    """Holm-adjusted p values, in the order given."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty(len(p))
    out[order] = np.minimum(adj, 1)
    return out


def people(d, cols, target, how="mean"):
    """One row per person from the trials complete in every column that any of the compared models uses."""
    d = d.dropna(subset=cols + [target])
    g = d.groupby("user")
    out = g[cols].mean()
    out[target] = getattr(g[target], how)()
    return out


def compare(p, target, base, added):
    """base vs base + added on the same people; coefficients in target units per 1 SD of the predictor."""
    y = p[target].to_numpy(float)
    z = p.copy()
    z[base + added] = (p[base + added] - p[base + added].mean()) / p[base + added].std()
    X0, X1 = design(z, base), design(z, base + added)
    k = len(base) + 1
    beta = fit(X1, y)
    rng = np.random.default_rng(SEED)
    boot = np.array([fit(X1[i], y[i]) for i in rng.integers(0, len(y), (N_BOOT, len(y)))])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    single = [permutation_p(np.delete(X1, k + j, axis=1), X1, y) for j in range(len(added))]
    return {
        "n_people": len(y), "base": base, "added": added,
        "r2_base": r2(y, X0 @ fit(X0, y)), "r2_full": r2(y, X1 @ beta),
        "cv_r2_base": cv_r2(X0, y), "cv_r2_full": cv_r2(X1, y),
        "p_block": permutation_p(X0, X1, y),
        "effects": {c: {"per_sd": beta[k + j], "ci95": [lo[k + j], hi[k + j]], "sd": float(p[c].std()),
                        "p": single[j], "p_holm": h}
                    for j, (c, h) in enumerate(zip(added, holm(single)))},
    }


def one_at_a_time(p, target, base, cols):
    """Each variable alone on top of base (the other variables not held equal); Holm over all of them."""
    each = {c: compare(p, target, base, [c])["effects"][c] for c in cols}
    for c, h in zip(cols, holm([each[c]["p"] for c in cols])):
        each[c]["p_holm"] = h
    return {"n_people": len(p), "base": base, "effects": each}


def speed_alone(p, target, speed):
    y, X = p[target].to_numpy(float), design(p, [speed])
    beta = fit(X, y)
    rng = np.random.default_rng(SEED)
    boot = [np.corrcoef(p[speed].to_numpy()[i], y[i])[0, 1] ** 2
            for i in rng.integers(0, len(y), (N_BOOT, len(y)))]
    return {"n_people": len(y), "r2": r2(y, X @ beta), "ci95": list(np.percentile(boot, [2.5, 97.5])),
            "cv_r2": cv_r2(X, y), "per_unit": beta[1],
            "residual_sd": float(np.sqrt(((y - X @ beta) ** 2).sum() / (len(y) - 2))),
            "total_sd": float(y.std(ddof=1))}


def within_person(d, target, cols):
    """Trial-to-trial differences inside the same person; standard errors clustered by person."""
    d = d.dropna(subset=cols + [target])
    d = d[d.groupby("user").user.transform("size") >= 2]
    w = d[cols + [target]] - d.groupby("user")[cols + [target]].transform("mean")
    groups = d.user.to_numpy()
    n, g, k = len(d), d.user.nunique(), len(cols)
    sd = w[cols].std() * np.sqrt((n - 1) / (n - g))
    X, y = (w[cols] / sd).to_numpy(), w[target].to_numpy()
    beta = fit(X, y)
    e = y - X @ beta
    bread = np.linalg.inv(X.T @ X)
    score = pd.DataFrame(X * e[:, None]).groupby(groups).sum().to_numpy()
    cov = bread @ (score.T @ score) @ bread * g / (g - 1) * (n - 1) / (n - g - k)
    se = np.sqrt(np.diag(cov))
    p = 2 * stats.t.sf(np.abs(beta / se), g - 1)
    t = stats.t.ppf(0.975, g - 1)
    return {"n_people": g, "n_trials": n, "r2_within": r2(y, X @ beta),
            "within_sd": float(np.sqrt((y ** 2).sum() / (n - g))),
            "effects": {c: {"per_sd": beta[j], "ci95": [beta[j] - t * se[j], beta[j] + t * se[j]],
                            "sd": sd[c], "p": p[j], "p_holm": h}
                        for j, (c, h) in enumerate(zip(cols, holm(p)))}}


def reliability(d, target):
    """Share of the variance of person means that is stable between people (one-way ANOVA)."""
    d = d.dropna(subset=[target])
    g = d.groupby("user")[target]
    n, k = len(d), g.ngroups
    size = g.size()
    msw = ((d[target] - g.transform("mean")) ** 2).sum() / (n - k)
    msb = (size * (g.mean() - d[target].mean()) ** 2).sum() / (k - 1)
    n0 = (n - (size ** 2).sum() / n) / (k - 1)
    between = max((msb - msw) / n0, 0)
    return {"between_sd": float(np.sqrt(between)), "within_sd": float(np.sqrt(msw)),
            "reliability_of_person_mean": float(between / (between + msw * (1 / size).mean()))}


def analyse(d, mode):
    speed, mech = SPEED[mode], MECHANICS[mode]
    cols = [speed] + SIZE + mech
    p = people(d, cols, "ball_speed")
    d = d.assign(old=(d.age > 0) * d.age, pro=d.level.isin(["milb", "independent"]).astype(float),
                 school=(d.level == "high_school").astype(float))
    extra = ["old", "pro", "school"]
    p_adj = people(d, cols + extra, "ball_speed")
    out = {
        "Q0_reliability": reliability(d, "ball_speed"),
        "Q1_speed_alone": speed_alone(people(d, [speed], "ball_speed"), "ball_speed", speed),
        "Q2_beyond_speed": compare(p, "ball_speed", [speed] + SIZE, mech),
        "Q3_without_speed": compare(p, "ball_speed", SIZE, mech),
        "Q4_speed_itself": compare(p, speed, SIZE, mech),
        "Q5_same_person": within_person(d, "ball_speed", [speed] + mech),
        "S1_Q2_with_age_level": compare(p_adj, "ball_speed", [speed] + SIZE + extra, mech),
        "S2_Q2_best_trial": compare(people(d, cols, "ball_speed", "max"), "ball_speed", [speed] + SIZE, mech),
        "S3_Q3_with_age_level": compare(p_adj, "ball_speed", SIZE + extra, mech),
    }
    # Added after the first run (post hoc), see the plan's "Changes after the first run"
    out["P3_one_at_a_time"] = one_at_a_time(p, "ball_speed", SIZE, mech)
    out["P4_Q4_with_age_level"] = compare(p_adj, speed, SIZE + extra, mech)
    out["P5_curved_speed"] = compare(p.assign(speed2=(p[speed] - p[speed].mean()) ** 2), "ball_speed",
                                     [speed], ["speed2"])
    if mode == "pitching":
        for name, force in (("P1", "lead_grf_late"), ("P2", "lead_grf_push")):
            cols2 = [c if c != "lead_grf" else force for c in mech]
            q = people(d, [speed] + SIZE + cols2, "ball_speed")
            out[f"{name}_Q2_{force}"] = compare(q, "ball_speed", [speed] + SIZE, cols2)
            out[f"{name}_Q3_{force}"] = compare(q, "ball_speed", SIZE, cols2)
    if mode == "hitting":
        c = d.assign(impact_x2=(d.impact_x - d.impact_x.mean()) ** 2, impact_y2=(d.impact_y - d.impact_y.mean()) ** 2)
        out["Q6_same_person_contact"] = within_person(
            c, "ball_speed", ["bat_speed"] + CONTACT + ["impact_x2", "impact_y2", "pitch_in"])
        out["S4_hand_speed_alone"] = speed_alone(people(d, ["hand_speed"], "ball_speed"), "ball_speed", "hand_speed")
    return out


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, list):
        return [rounded(v) for v in x]
    return float(f"{x:.4g}") if isinstance(x, float) else x


if __name__ == "__main__":
    result = {m: analyse(pd.read_csv(output_path("body_efficiency", f"speed_features_{m}.csv")), m)
              for m in ("pitching", "hitting")}
    path = output_path("body_efficiency", "speed_model.json")
    path.write_text(json.dumps(rounded(result), indent=1) + "\n")
    print(path)
