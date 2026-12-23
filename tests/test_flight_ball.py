import numpy as np
import pytest

import flight_ball as fb
import pitch_flight as pf
from test_pitch_flight import C, CAM, SIZE, pitch

FPS = 240


def scene(ball=True, clutter=15, second=False, seed=0):
    """Spots per frame: the ball of a known pitch (released in frame 100) among spots that jump about, and one that stands still."""
    rng = np.random.default_rng(seed)
    b, a = pitch(0.002, 0.003, n=112)
    X = pf.path(b, a["frames"] / FPS)
    S = []
    for i in range(150):
        s = [[*rng.uniform([350, 700], [750, 1150]), 20, rng.uniform(5, 15)] for _ in range(clutter)] + [[520 + rng.normal(0, .3), 900, 60, 8]]
        if i < 112:
            d = np.exp(C[6]) * pf.BALL_M / (X[i, 1] - CAM[1])
            s += [[*(a["uv"][i] + rng.normal(0, .4, 2)), 50, d]] if ball else []
            s += [[*(a["uv"][i] + [25, 0] + rng.normal(0, .4, 2)), 50, d]] if second else []
        S.append(np.array(s))
    return b, a, S


def find(a, S, release=100):
    return fb.find(S, 100, FPS, SIZE, a["camera"], a["plate"], a["rubber"], release=release)


def test_the_ball_is_found_among_other_spots():
    b, a, S = scene()
    r, want = find(a, S), pf.numbers(b)
    assert r["ok"], r
    F = {f: (x, y) for f, x, y in r["ball"]}
    assert len(F) > 90 and max(np.linalg.norm(np.array(F[f]) - a["uv"][f - 100]) for f in F) < 3
    assert abs(r["speed_kmh"] - want[0]) < 6 and abs(r["movement_side_cm"] - want[1]) < 8 and abs(r["movement_up_cm"] - want[2]) < 8


def test_no_number_without_a_ball_or_with_two():
    _, a, S = scene(ball=False)
    assert not find(a, S)["ok"]
    _, a, S = scene(second=True)
    assert "two things" in find(a, S)["why"]


def test_spots_in_finds_a_drawn_ball_to_half_a_pixel():
    cv2 = pytest.importorskip("cv2")
    back = np.full((200, 300), 90, np.uint8)
    im = np.zeros((200 * 8, 300 * 8), np.uint8) + 90
    cv2.circle(im, (int(120.3 * 8 + 4), int(80.6 * 8 + 4)), 5 * 8, 220, -1)
    im = cv2.resize(im, (300, 200), interpolation=cv2.INTER_AREA)
    s = fb.spots_in([im], back.astype(np.float32), 5, 25, 1000, 2000)[0]
    assert np.linalg.norm(s[0, :2] - [1120.3, 2080.6]) < 0.5 and 6 < s[0, 3] < 16


def test_label_score_counts_visible_frames_only_and_misses():
    pytest.importorskip("cv2")
    import flight_ball_labels as fl
    s = np.array([[100.0, 100, 50, 10]])
    r = fl.score([(1, 1, 101, 101), (2, 1, 110, 100), (3, 0, 0, 0), (4, 1, 100, 100)], {1: s, 2: s, 3: s, 4: s[:0]})
    assert r["visible"] == 3 and r["found_of_visible"] == 0.333 and r["found_of_all"] == 0.25 and r["missed_frames"] == [2, 4]
