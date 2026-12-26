import numpy as np
import pytest

import foot_plant as fp

FPS = 240


def clip(down=100, n=200, glide_until=None, noise=0.0, lead="left", late=0):
    """Lead foot comes down at 2 leg lengths/s (leg = 200 px) until row `down`; the heel `late` rows after the toe."""
    a = 15 if lead == "left" else 16
    K, F = np.full((n, 17, 2), 500.0), np.full((n, 26, 3), 500.0)
    K[:, a - 4], K[:, a - 2], K[:, a] = (500, 300), (500, 400), (500, 500)
    t = np.arange(n)
    for q, d in zip(fp.FEET[lead], (down, down + late)):
        F[:, q, 1] = 500 - np.clip(d - t, 0, None) * 400 / FPS
    if glide_until:
        F[:, fp.FEET[lead][0], 0] = 500 - np.clip(glide_until - t, 0, None) * 600 / FPS
    F[..., :2] += np.random.default_rng(0).normal(0, noise, F[..., :2].shape)
    return F, K


@pytest.mark.parametrize("lead", ["left", "right"])
def test_finds_the_moment_the_foot_is_down(lead):
    assert fp.plant(*clip(lead=lead), FPS, lead, 150) == pytest.approx(100, abs=4)


def test_waits_for_the_later_of_toe_and_heel():
    F, K = clip(late=15)
    assert fp.plant(F, K, FPS, "left", 150) == pytest.approx(115, abs=4)


def test_a_flat_foot_gliding_low_is_not_down_yet():
    F, K = clip(down=60, glide_until=100)
    assert fp.plant(F, K, FPS, "left", 150) == pytest.approx(100, abs=5)


def test_same_answer_whatever_the_cut():
    F, K = clip()
    assert fp.plant(F[20:], K[20:], FPS, "left", 130) + 20 == pytest.approx(fp.plant(F, K, FPS, "left", 150), abs=.2)


def test_works_at_30_fps():
    F, K = clip()
    assert fp.plant(F[::8], K[::8], FPS / 8, "left", 150 // 8) * 8 == pytest.approx(100, abs=8)


def test_no_answer_when_the_feet_are_missing_shaky_or_never_come_down():
    F, K = clip()
    G = F.copy()
    G[120] = np.nan
    assert fp.plant(G, K, FPS, "left", 150) is None
    assert fp.plant(*clip(noise=8), FPS, "left", 150) is None
    F[:, :, 1] = 500
    assert fp.plant(F, K, FPS, "left", 150) is None
