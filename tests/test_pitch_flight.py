import numpy as np
import pytest

import pitch_flight as pf

SIZE = (1080, 1920)
CAM = np.array([0.3, -5.0, 1.6])
C = np.r_[CAM, -0.02, -0.08, 0.01, np.log(1700)]


def pitch(cx=0.0, cz=0.0, kmh=120, fps=240, n=115, z=1.7, vz=-0.6):
    b = np.r_[-0.5, 16.4, z, 0.7, -kmh / 3.6, vz, pf.DRAG, cx, cz]
    f = np.arange(n)
    marks = pf.project(pf.landmarks(0.25), C, SIZE)
    return b, dict(frames=f, uv=pf.project(pf.path(b, f / fps), C, SIZE), fps=fps, size=SIZE, camera=CAM, plate=marks[:5], rubber=marks[5:])


def test_path_without_air_is_a_parabola():
    b = np.r_[0, 16, 2, 1, -30, 1, 0, 0, 0]
    t = np.linspace(0, .5, 60)
    X = pf.path(b, t)
    assert np.allclose(X, np.array([0, 16, 2]) + t[:, None] * [1, -30, 1] - 0.5 * pf.G * t[:, None] ** 2 * [0, 0, 1], atol=1e-6)


def test_project_first_base_side_is_right_and_up_is_up():
    c = np.r_[0, -5, 1.5, 0, 0, 0, np.log(1500)]
    u, v = pf.project(np.array([[1.0, 10, 2.5]]), c, SIZE)[0]
    assert u == pytest.approx(540 + 100) and v == pytest.approx(960 - 100)


@pytest.mark.parametrize("cx,cz", [(0.004, 0.0), (-0.003, 0.004), (0.0, -0.003)])
def test_known_pitch_comes_back(cx, cz):
    b, a = pitch(cx, cz)
    r, want = pf.fit(**a), pf.numbers(b)
    assert r["ok"], r
    assert all(np.sign(w) == np.sign(c) and abs(w) > 30 for w, c in zip(want[1:], (cx, cz)) if c)  # + = first-base side / up
    assert abs(r["speed_kmh"] - want[0]) < 1 and abs(r["movement_side_cm"] - want[1]) < 2 and abs(r["movement_up_cm"] - want[2]) < 2


def test_wrong_points_and_gaps_do_not_move_the_result():
    b, a = pitch(0.003, 0.003)
    clean = pf.fit(**a)
    a["uv"][[10, 40, 41, 80]] += [[60, -40], [-80, 30], [25, 90], [40, 40]]
    keep = np.r_[0:20, 28:60, 63:115]
    a["frames"], a["uv"] = a["frames"][keep], a["uv"][keep]
    r = pf.fit(**a)
    assert r["ok"] and abs(r["speed_kmh"] - clean["speed_kmh"]) < 1 and abs(r["movement_up_cm"] - clean["movement_up_cm"]) < 2


def test_no_number_when_it_cannot_be_known():
    _, a = pitch(n=30)
    assert "seen in 30 frames" in pf.fit(**a)["why"]
    _, a = pitch()
    a["camera"] = [0.3, -9.0, 1.6]
    assert "camera position" in pf.fit(**a)["why"]
    _, a = pitch()
    a["uv"] = a["uv"] + np.random.default_rng(0).normal(0, 40, a["uv"].shape)
    assert not pf.fit(**a)["ok"]


def test_first_seen_late_gives_the_numbers_from_the_release():
    b, a = pitch(-0.003, 0.003)
    X = pf.earlier(np.r_[pf.path(b, np.array([0, .1]))[1], (pf.path(b, np.array([0, .1, .1001]))[2] - pf.path(b, np.array([0, .1, .1001]))[1]) / 1e-4, b[6:]], .1)
    assert np.allclose(X[:3], b[:3], atol=0.01) and np.allclose(X[3:6], b[3:6], atol=0.05)
    a["frames"], a["uv"] = a["frames"][30:], a["uv"][30:]
    r, want = pf.fit(**a, late=(30, 1), from_release=True), pf.numbers(b)
    assert r["ok"], r
    assert abs(r["speed_kmh"] - want[0]) < 2.5 and abs(r["movement_side_cm"] - want[1]) < 3 and abs(r["movement_up_cm"] - want[2]) < 3
