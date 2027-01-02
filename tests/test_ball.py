"""Known-answer tests for ball.py on made-up pictures and paths (no video, no download)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "video_pose"))
import ball  # noqa: E402
import body3d as b3  # noqa: E402

FPS, H, PEAK, REL = 240.0, 600.0, 40, 44


def wrist():
    w = np.full((120, 2), 300.0)
    w[:, 0] += np.clip(np.arange(120) - 30, 0, 14) * 10.0  # moves right, stops at 440
    return w


def flying(v=2500.0, first=48, last=75):
    """Ball path in pixels: leaves the wrist (440, 300) at row REL."""
    return {r: np.array([[440 + v * (r - REL) / FPS, 300.0, 20, 30]]) for r in range(first, last)}


def test_release_is_when_the_path_is_one_gap_from_the_wrist():
    tr = ball.track(flying(first=52), wrist(), PEAK, H, FPS)
    assert list(tr["rows"]) == list(range(52, 75))
    want = REL + ball.RELEASE_GAP * H / 2500 * FPS
    assert ball.release_time(tr, wrist(), PEAK, H, FPS) == pytest.approx(want, abs=0.1)


def test_slow_backward_unconnected_or_too_short_paths_are_not_a_ball():
    far = {r: p + [0, 250, 0, 0] for r, p in flying().items()}  # passes 250 px below the hand
    for c in (flying(v=1000.0), far, flying(last=51), {}):
        assert ball.track(c, wrist(), PEAK, H, FPS) is None


def test_a_short_path_counts_only_if_the_ball_leaves_the_picture():
    c = flying(v=5000.0, first=46, last=53)  # last seen at x = 607, 21 px further in each frame
    assert ball.track(c, wrist(), PEAK, H, FPS, (630, 720)) is not None
    assert ball.track(c, wrist(), PEAK, H, FPS, (1280, 720)) is None
    assert ball.track(flying(), wrist(), PEAK, H, FPS, (5000, 720), out_only=True) is None


def test_three_frames_that_left_the_hand_long_before_the_wrist_peak_are_not_a_ball():
    w = np.full((120, 2), 300.0)  # the hand stands still, the ball leaves it at row 44
    c = {r: np.array([[300 + 75 * (r - REL), 300.0, 20, 30]]) for r in range(47, 50)}
    assert ball.track(c, w, 45, 400.0, 120.0) is not None and ball.track(c, w, 50, 400.0, 120.0) is None


def two(dx=100.0, angle=0.0, thick=1.0, first=(470, 300)):
    b = ball.BALL_OF_HEIGHT * H
    return {42 + i: np.array([[first[0] + i * dx, first[1], thick * b, 2 * b, angle]]) for i in range(2)}


def test_a_ball_seen_in_two_pictures_only_must_look_like_one():
    w, fps = wrist(), 120.0
    see = lambda c, s: ball.two_pictures(c, w, PEAK, H, fps, s)
    w0 = w[42]
    at = (w0[0] + 0.15 * H, w0[1])
    size = (int(at[0] + 140), 720)
    assert see(two(first=at), size) is not None
    assert see(two(first=at), (1280, 720)) is None            # does not leave the picture
    assert see(two(first=at, thick=2.5), size) is None        # too thick
    assert see(two(first=at, angle=np.pi / 2), size) is None  # streak across the path
    assert see(two(first=(w0[0] - 0.1 * H, w0[1])), (int(w0[0] + 40), 720)) is None  # starts behind the hand


def test_a_path_that_ends_on_the_skeleton_is_not_the_ball():
    w, c = wrist(), flying()
    body = np.full((120, 17, 2), np.nan)
    assert ball.track(c, w, PEAK, H, FPS, body=body) is not None  # joints not known: not checked
    end = ball.track(c, w, PEAK, H, FPS)["points"][-1]
    body[:, 14], body[:, 16] = end + [0, -60], end + [0, 60]
    assert ball.track(c, w, PEAK, H, FPS, body=body) is None
    body[:, 14] += [0, 200]
    body[:, 16] += [0, 200]
    assert ball.track(c, w, PEAK, H, FPS, body=body) is not None


def test_a_path_the_hands_way_comes_before_a_longer_one_that_swings_back():
    leg = {r: np.array([[420 - 14.0 * (r - 42), 320 + 22.0 * (r - 42), 30, 60]]) for r in range(43, 70)}
    w = wrist()
    assert ball.track(leg, w, PEAK, H, FPS)["hands_way"] is False  # alone it is still taken
    tr = ball.track({r: np.vstack([x[r] for x in (flying(v=5000.0, first=48, last=60), leg) if r in x]) for r in range(43, 70)}, w, PEAK, H, FPS)
    assert tr["hands_way"] and np.allclose(tr["points"][:, 1], 300)


def test_the_ball_is_chosen_among_body_blobs():
    c = {r: np.vstack([p, [[430 + 3 * (r - 48), 380 + 4 * (r - 48), 25, 60]]]) for r, p in flying().items()}
    assert np.allclose(ball.track(c, wrist(), PEAK, H, FPS)["points"][:, 1], 300)


def test_blobs_find_a_moving_disc_and_ignore_a_still_one():
    cv2 = pytest.importorskip("cv2")

    def img(x):
        im = np.full((400, 700, 3), 60, np.uint8)
        cv2.circle(im, (100, 100), 12, (255, 255, 255), -1)
        cv2.circle(im, (x, 250), 12, (255, 255, 255), -1)
        return im
    b = ball.blobs(img(260), img(320), img(380), H)
    assert len(b) == 1 and b[0][:2] == pytest.approx((320, 250), abs=1)


@pytest.mark.parametrize("v", [(25.0, 3.0, 0.0), (15.0, 2.0, 18.0), (-12.0, 1.0, -20.0)])
def test_flight_recovers_speed_and_direction_from_one_camera(v):
    up, start, t = b3.up_vector(10), np.array([0.5, 0.2, 40.0 if v[2] < 0 else 5.0]), np.arange(2, 30) / FPS
    X = start + np.outer(t, v) - 9.81 / 2 * np.outer(t ** 2, up)
    f = b3.FOCAL_DIAG * np.hypot(1280, 720)
    tr = {"rows": t * FPS + 10, "points": X[:, :2] / X[:, 2:] * f + [640, 360]}
    r = ball.flight(tr, start / 1.1, up, 10, (1280, 720), FPS, 1.1)
    assert r["velocity"] == pytest.approx(v, abs=0.01) and r["residual_px"] < 1e-3


def test_no_ball_is_looked_for_below_100_fps():
    assert ball.find("missing.mp4", 0, None, "left", 10, 60.0) is None


def test_the_shoe_beyond_the_ankle_is_on_the_body():
    """The skeleton ends at the ankle: the toe of the leg that swings through is 0.15-0.16 body heights from it."""
    K = np.full((1, 17, 2), np.nan)
    K[0, 14], K[0, 16] = (0, 0), (0, 100)
    for dy, on in ((0.16, True), (0.24, True), (0.26, False)):
        assert ball.on_body(0, np.array([0, 100 + dy * H]), K, H, late=True) is on
    assert not ball.on_body(0, np.array([0, 100 + 0.16 * H]), K, H)  # a ball thrown from below passes the foot right after the release
    assert not ball.on_body(0, np.array([0, -0.16 * H]), K, H, late=True)  # at the knee the usual width holds


def test_a_point_on_the_trunk_is_not_the_start_but_one_at_the_forearm_may_be():
    K = np.full((1, 17, 2), np.nan)
    K[0, 5], K[0, 11], K[0, 7], K[0, 9] = (0, 0), (0, 200), (100, 0), (200, 0)
    assert ball.from_body(0, np.array([0.05 * H, 100]), K, H)
    assert not ball.from_body(0, np.array([0.15 * H, 100]), K, H)
    assert not ball.from_body(0, np.array([190.0, 0]), K, H) and not ball.from_body(0, np.array([0, 100.0]), None, H)


def test_from_body_path_is_used_only_if_there_is_no_other(monkeypatch):
    bad, good = {"hands_way": True, "from_body": True, "n": 1}, {"hands_way": True, "from_body": False, "n": 2}
    monkeypatch.setattr(ball, "candidates", lambda *a: {})
    monkeypatch.setattr(ball, "two_pictures", lambda *a: None)
    for answers, n in (((bad, good), 2), ((bad, None), 1), ((None, bad), 1), (({**good, "hands_way": False}, bad), 1)):
        it = iter(answers)
        monkeypatch.setattr(ball, "track", lambda *a, **k: next(it))
        assert ball.search([np.zeros((4, 4, 3))], 0, None, 0, H, 100)["n"] == n


def test_a_ball_that_leaves_close_to_the_wrist_is_not_given_late():
    """From the glove side the path starts at the wrist in the picture: the fixed distance is reached late, the closest point is not."""
    fps, H = 120, 400.0
    w = np.tile([500.0, 300.0], (40, 1))
    rows = np.arange(22, 30)
    tr = {"rows": rows, "points": np.stack([500 + 30.0 * (rows - 20), np.full(8, 300.0)], -1)}      # at the wrist in row 20
    assert ball.release_time(tr, w, 18, H, fps) == pytest.approx(22.27, abs=0.1)
    assert ball.release(tr, w, 18, H, fps) == pytest.approx(20.53, abs=0.1)      # 9 body heights per second: 0.07 * 9 / 16 = 0.039 = 16 px
    far = {"rows": rows, "points": tr["points"] + [0, 0.14 * H]}                                     # passes the wrist far off: as before
    assert ball.release(far, w, 18, H, fps) == ball.release_time(far, w, 18, H, fps)
    late = {"rows": rows + 7, "points": tr["points"] + [210.0, 0]}                                    # first seen 0.075 s after the closest point: as before
    assert ball.release(late, w, 18, H, fps) == ball.release_time(late, w, 18, H, fps)


def test_release_is_not_before_the_last_picture_with_the_ball_in_the_hand():
    fps, H = 240, 400.0
    rows = np.arange(10, 40)
    w = np.stack([300.0 + 8 * np.minimum(np.arange(60), 20), np.full(60, 300.0)], -1)                # the hand moves up to row 20
    P = np.stack([w[rows, 0] + 20 + 25.0 * np.clip(rows - 20, 0, None), np.full(30, 300.0)], -1)       # in the hand up to row 20, then away
    tr = {"rows": rows, "points": P}
    assert ball.last_held(tr, w, H, fps) == 20
    assert ball.leaves(tr, w, 15, H, fps) < 19 and ball.release(tr, w, 15, H, fps) == 20
    flying = {"rows": rows[12:], "points": P[12:]}                                                    # first seen after the release: nothing changes
    assert ball.last_held(flying, w, H, fps) is None
    assert ball.release(flying, w, 15, H, fps) == ball.leaves(flying, w, 15, H, fps)


def test_a_ball_slow_in_the_picture_is_released_at_a_shorter_distance():
    """From behind the ball hardly moves in the picture: the full distance would be reached late."""
    fps, H = 240, 400.0
    w = np.tile([500.0, 300.0], (60, 1))
    rows = np.arange(22, 40)
    slow = {"rows": rows, "points": np.stack([500 + 4.0 * (rows - 20), np.full(18, 300.0)], -1)}       # 2.4 body heights per second
    assert ball.leaves(slow, w, 18, H, fps) == pytest.approx(22.0, abs=0.1)                            # 0.02 body heights = 8 px after row 20
    fast = {"rows": rows, "points": np.stack([500 + 30.0 * (rows - 20), np.full(18, 300.0)], -1)}      # 18 per second: the full distance
    assert ball.leaves(fast, w, 18, H, fps) == pytest.approx(20 + 28 / 30, abs=0.1)


def test_a_ball_coming_towards_the_camera_is_followed_back_in_perspective():
    fps, rows = 240, np.arange(22, 44)
    way = lambda r: np.stack([500 + 900 * (np.asarray(r, float) - 20) / fps, 300 + 300 * (np.asarray(r, float) - 20) / fps], -1) / (1 - 4 * (np.asarray(r, float) - 20) / fps)[..., None]
    back, _ = ball.way_back({"rows": rows, "points": way(rows)}, fps)
    assert np.allclose(back(np.array([18.0, 20.0])), way([18, 20]), atol=0.5)
    line = {"rows": rows, "points": np.stack([500 + 9.0 * (rows - 20), np.full(len(rows), 300.0)], -1)}      # across the picture: the line as before
    assert np.allclose(ball.way_back(line, fps)[0](np.array([20.0])), [[500, 300]], atol=1e-6) and ball.way_back(line, fps)[1] == pytest.approx(9.0)


def test_release_is_looked_for_at_the_finger_tips():
    """The path passes the finger tips at row 20 and comes closest to the wrist later (camera diagonally in front)."""
    fps, H = 240, 400.0
    w, e = np.tile([500.0, 300.0], (60, 1)), np.tile([500.0, 400.0], (60, 1))      # finger tips at (500, 250)
    rows = np.arange(22, 40)
    tr = {"rows": rows, "points": np.stack([500 + 24.0 * (rows - 20), 250 + 12.0 * (rows - 20)], -1)}
    assert ball.release(tr, w, 20, H, fps, e) == pytest.approx(20 + 24 / np.hypot(24, 12), abs=0.1)
    assert ball.release(tr, w, 20, H, fps) > 21


def test_pictures_of_the_ball_in_the_hand_are_left_out_of_the_path():
    """The ball moves slowly with the finger tips until row 20 and then flies off another way."""
    fps, H = 240, 400.0
    rows = np.arange(0, 40)
    t = np.arange(60)
    w = np.stack([500 + 6.0 * (np.minimum(t, 20) - 20), np.full(60, 300.0)], -1)
    e = w + [0, 100]                                                                  # finger tips 50 px above the wrist
    tip = w + [0, -50]
    P = np.array([tip[r] if r <= 20 else tip[20] + [20.0 * (r - 20), -20.0 * (r - 20)] for r in rows])
    carried = {"rows": rows[9:], "points": P[9:]}                                     # first seen 46 ms before the release
    clean = {"rows": rows[21:], "points": P[21:]}
    full = ball.release(clean, w, 20, H, fps, e)
    assert abs(full - 20) < 1.5
    assert ball.release(carried, w, 20, H, fps, e) == pytest.approx(full, abs=0.5)
    assert ball.release(clean, w, 20, H, fps, e) == ball.leaves(clean, w, 20, H, fps, e)       # no ball in the hand: as before
