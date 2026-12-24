import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bat_path"))
import bat_path as bp  # noqa: E402

UP = np.radians(8)


def swing(n=200, contact_time=150, hand_side=1):
    """Sweet spot speeding up along a straight line toward the mound, 8 deg upward; bat across it, level."""
    t = np.arange(n) / bp.FPS
    s = np.where(t > 0.2, 60 * (t - 0.2) ** 2, 0.0)  # m
    d = np.array([np.cos(UP), 0, np.sin(UP)])
    sweet = [0, 0, 1.0] + s[:, None] * d
    across = np.array([0, -hand_side, 0.0])
    g = pd.DataFrame({"time": t, "contact_time": contact_time / bp.FPS})
    def put(name, P):
        g[bp.xyz(name)] = P
    put("sweet_spot", sweet)
    put("blast_hand", sweet - 0.54 * across)
    for k, j in enumerate(bp.BODY + bp.HANDS):
        put(j, np.tile([k / 10, hand_side, 1.0], (n, 1)))
    M = {m: np.tile([k / 10, hand_side, 1.5], (n, 1)) for k, m in enumerate(bp.FEET + bp.HEAD)}
    M |= {"Marker1": sweet - 0.7 * across, "Marker2": sweet + 0.15 * across + [0.02, 0, 0], "Marker3": sweet + 0.15 * across - [0.02, 0, 0]}
    return g, M


def test_velocity_is_exact_on_a_parabola_and_nan_at_the_edges():
    t = np.arange(40) / bp.FPS
    P = np.stack([3 * t, 5 * t ** 2, 1 - 2 * t], 1)
    assert np.allclose(bp.velocity(P, 20), [3, 10 * t[20], -2])
    assert np.isnan(bp.velocity(P, 5)).all() and np.isnan(bp.velocity(P, 38)).all()


def test_rise_sign():
    assert np.isclose(bp.rise([1, 0, 1]), 45) and np.isclose(bp.rise([0, -2, -2]), -45)


def test_page_numbers_at_contact():
    g, M = swing()
    D = bp.build(g, M, "x")
    c = D["contact"]
    true = 120 * (148 / bp.FPS - 0.2) * 3.6
    assert abs(D["kmh"][c] - true) < 0.1 and abs(D["attack"][c] - 8) < 0.05 and D["tilt"][c] == 0
    assert len(D["kmh"]) == len(D["attack"]) == c + 1 < len(D["points"]) == len(D["tilt"])  # no speed after contact
    assert D["kmh"][D["start"]] > bp.START * D["kmh"][c] >= D["kmh"][D["start"] - 1]


def test_page_axes_are_not_mirrored():
    g, M = swing()
    D = bp.build(g, M, "x")
    P = np.array(D["points"][D["contact"]]).reshape(-1, 3)
    knob, tip = P[18], P[21]
    assert tip[2] - knob[2] > 0.8  # lab -y (away from the right-handed box) is page +z
    assert np.allclose(np.cross([1, 0, 0], [0, 1, 0]), [0, 0, 1]) and D["dir"][0] > 0.9 and D["dir"][1] > 0.1


def test_steady_keeps_a_parabola_and_does_not_mix_across_the_hit():
    t = np.arange(40.0)
    P = np.where(t < 21, t ** 2, 900 - 3 * t)[:, None, None] * np.ones((1, 2, 3))
    assert np.allclose(bp.steady(P, 20, (t - 20) / bp.FPS), P)


def test_steady_removes_a_short_step_in_every_fourth_frame():
    x = np.cumsum(np.where(np.arange(60) % 4 == 0, 0.66, 1.0))[:, None, None]
    assert np.ptp(np.diff(bp.steady(x, 50, (np.arange(len(x)) - 50) / bp.FPS)[:50, 0, 0])[5:-5]) < 0.12 < np.ptp(np.diff(x[:, 0, 0]))


def whole_ms_swing(phase, hit=80, n=110):
    """A speeding-up, curving bat seen at 1/360 s but stamped in whole milliseconds; slower after the hit."""
    ms = np.round(np.arange(n) * 1000 / 360 + phase) / 1000
    ms -= ms[hit]
    s = 30 * ms + 40 * ms ** 2
    s = np.where(ms > 0, 15 * ms, s)
    return ms, np.stack([s, 0 * s, 0.1 * s ** 2], 1)


def test_frame_times_are_found_from_the_bat():
    for phase in (0.0, 0.3, 0.45):
        ms, P = whole_ms_swing(phase)
        t = bp.frame_times(P, 80)
        assert np.allclose(t[20:81], ms[20:81]) and np.allclose(t[82:] - t[81], ms[82:] - ms[81])
        drawn = np.linalg.norm(np.diff(bp.steady(P[:, None], 80, t)[30:80, 0], axis=0), axis=1)
        raw = np.linalg.norm(np.diff(P[30:80], axis=0), axis=1)
        assert np.abs(np.diff(drawn)).max() < 0.03 * drawn.mean() < 0.15 * raw.mean() < np.abs(np.diff(raw)).max()


def test_even_or_broken_times_stay_at_360():
    x = np.arange(110.0)[:, None] * [0.08, 0, 0]
    t = bp.frame_times(x, 80)
    assert np.allclose(np.diff(t), 1 / 360)
    x[50] = np.nan
    assert np.allclose(np.diff(bp.frame_times(x, 80))[:80], 1 / 360)


def test_angle_at_the_hit_uses_no_frame_after_it():
    ms, P = whole_ms_swing(0.3)
    v = bp.at_hit(P, 80, bp.frame_times(P, 80))
    assert np.allclose(v, [30, 0, 0], atol=0.1)
