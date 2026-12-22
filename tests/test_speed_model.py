"""speed_model.py on made-up data with a known answer."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "body_efficiency"))
import speed_model as sm  # noqa: E402
import build_speed_features as bf  # noqa: E402


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    for name, n in (("N_PERM", 300), ("N_BOOT", 300), ("N_CV", 10)):
        monkeypatch.setattr(sm, name, n)
    monkeypatch.setattr(sm.permutation_p, "__defaults__", (sm.SEED, 300))
    monkeypatch.setattr(sm.cv_r2, "__defaults__", (sm.SEED, 10))


def table(n=120, effect=3.0, seed=0):
    rng = np.random.default_rng(seed)
    p = pd.DataFrame(rng.normal(size=(n, 4)), columns=["speed", "height", "a", "b"])
    p["a"] = 10 + 2 * p.a
    p["ball_speed"] = 80 + 4 * p.speed + effect * (p.a - 10) / 2 + rng.normal(size=n)
    return p


def test_compare_finds_the_planted_effect_only():
    t = table()
    out = sm.compare(t, "ball_speed", ["speed", "height"], ["a", "b"])
    truth = 3 * t.a.std() / 2  # effects are per SD of the sample
    a, b = out["effects"]["a"], out["effects"]["b"]
    assert a["per_sd"] == pytest.approx(truth, abs=0.3) and a["ci95"][0] < truth < a["ci95"][1]
    assert a["p_holm"] < 0.05 < b["p_holm"] and out["p_block"] < 0.01
    assert out["cv_r2_full"] > out["cv_r2_base"] + 0.2 and out["r2_full"] > out["r2_base"]


def test_permutation_p_is_right_without_an_effect():
    p = [sm.permutation_p(sm.design(t, ["speed"]), sm.design(t, ["speed", "a", "b"]), t.ball_speed.to_numpy())
         for t in (table(40, 0, s) for s in range(200))]
    assert 0.01 <= np.mean(np.array(p) < 0.05) <= 0.10 and 0.4 < np.mean(p) < 0.6


def test_cv_r2_punishes_noise_predictors():
    rng = np.random.default_rng(1)
    t = table(40, 0)
    y = t.ball_speed.to_numpy()
    X = sm.design(t, ["speed"])
    noisy = np.column_stack([X, rng.normal(size=(40, 15))])
    assert sm.r2(y, noisy @ sm.fit(noisy, y)) > sm.r2(y, X @ sm.fit(X, y))
    assert sm.cv_r2(noisy, y) < sm.cv_r2(X, y)


def test_holm():
    assert sm.holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_people_uses_the_same_trials_for_every_model():
    d = pd.DataFrame({"user": [1, 1, 2, 3], "x": [1.0, 3, 5, 7], "y": [1.0, np.nan, 2, np.nan], "ball_speed": [10.0, 99, 20, 30]})
    p = sm.people(d, ["x", "y"], "ball_speed")
    assert list(p.index) == [1, 2] and p.loc[1, "ball_speed"] == 10 and p.loc[1, "x"] == 1


def trials(within, between, people=60, each=6, seed=0):
    """ball speed = within * (x inside the person) + between * (the person's mean x)."""
    rng = np.random.default_rng(seed)
    user = np.repeat(np.arange(people), each)
    mean = rng.normal(size=people)[user] * 5
    dev = rng.normal(size=len(user))
    dev -= pd.Series(dev).groupby(user).transform("mean").to_numpy()
    return pd.DataFrame({"user": user, "x": mean + dev, "z": rng.normal(size=len(user)),
                         "ball_speed": 80 + within * dev + between * mean + rng.normal(size=len(user)) * 0.5})


def test_within_person_ignores_differences_between_people():
    out = sm.within_person(trials(-2, 5), "ball_speed", ["x", "z"])
    e = out["effects"]
    assert e["x"]["per_sd"] / e["x"]["sd"] == pytest.approx(-2, abs=0.15) and e["x"]["p_holm"] < 0.001
    assert e["z"]["ci95"][0] < 0 < e["z"]["ci95"][1] and out["n_people"] == 60


def test_within_person_clusters():
    """Trials that repeat inside a person must not count as independent."""
    d = trials(0, 0, people=30, each=20)
    twice = pd.concat([d, d], ignore_index=True)
    a, b = (sm.within_person(t, "ball_speed", ["x"])["effects"]["x"]["ci95"] for t in (d, twice))
    assert (b[1] - b[0]) / (a[1] - a[0]) == pytest.approx(1, abs=0.1)


def test_reliability():
    rng = np.random.default_rng(3)
    user = np.repeat(np.arange(400), 4)
    d = pd.DataFrame({"user": user, "ball_speed": rng.normal(size=400)[user] * 3 + rng.normal(size=1600) * 4})
    out = sm.reliability(d, "ball_speed")
    assert out["between_sd"] == pytest.approx(3, abs=0.3) and out["within_sd"] == pytest.approx(4, abs=0.2)
    assert out["reliability_of_person_mean"] == pytest.approx(9 / 13, abs=0.05)


def test_feature_helpers():
    t = np.arange(0, 1, 0.01)
    xyz = np.column_stack([t ** 2, 0 * t, 0 * t])
    assert bf.peak_speed(t, xyz, 0.2, 0.5) == pytest.approx(1.0, abs=0.02)
    a, b = np.column_stack([t, 0 * t, 5 + t]), np.zeros((len(t), 3))
    assert bf.ankle_distance(t, a, b, 0.4, 0.9) == pytest.approx(0.4)
    assert np.isnan(bf.ankle_distance(t, a, b, 0.95, 0.9)) and np.isnan(bf.ankle_distance(t, a, b, np.nan, 0.9))
    assert bf.at_least(pd.Series([0.02, 2.0]), 0.5).isna().tolist() == [True, False]


@pytest.mark.parametrize("mode,speed", [("pitching", "arm_speed"), ("hitting", "bat_speed")])
def test_committed_result_matches_the_committed_table(mode, speed):
    import json
    root = Path(__file__).resolve().parents[1] / "data" / "output" / "body_efficiency"
    d = pd.read_csv(root / f"speed_features_{mode}.csv")
    out = json.loads((root / "speed_model.json").read_text())[mode]
    p = sm.people(d, [speed], "ball_speed")
    assert sm.speed_alone(p, "ball_speed", speed)["r2"] == pytest.approx(out["Q1_speed_alone"]["r2"], abs=1e-4)
    q = out["Q2_beyond_speed"]
    p = sm.people(d, q["base"] + q["added"], "ball_speed")
    assert len(p) == q["n_people"]
    now = sm.compare(p, "ball_speed", q["base"], q["added"])
    assert now["r2_full"] == pytest.approx(q["r2_full"], abs=1e-4)
    for name, e in q["effects"].items():
        assert now["effects"][name]["per_sd"] == pytest.approx(e["per_sd"], abs=1e-3)
