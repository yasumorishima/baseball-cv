"""Known-answer tests for video_pose.py (no model, no video)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import video_pose as vp  # noqa: E402


def test_choose_box_pick_largest_and_tracking():
    boxes = [[0, 0, 100, 200], [300, 0, 500, 400], [320, 50, 380, 150]]
    assert vp.choose_box(boxes) == 1  # largest
    assert vp.choose_box(boxes, pick=(350, 100)) == 2  # smallest box containing the point
    assert vp.choose_box(boxes, pick=(50, 50)) == 0
    assert vp.choose_box(boxes, prev_centre=np.array([45.0, 95])) == 0
    # the point lies inside the big box but nearer the centre of a small box that does not contain it
    assert vp.choose_box([[0, 0, 400, 400], [410, 0, 450, 40]], pick=(390, 30)) == 0


def test_flexion_and_line_angle():
    assert np.isclose(vp.flexion(np.array([0.0, 0]), np.array([0.0, 1]), np.array([0.0, 2])), 0)
    assert np.isclose(vp.flexion(np.array([0.0, 0]), np.array([0.0, 1]), np.array([1.0, 1])), 90)
    p, q = np.array([0.0, 0]), np.array([1.0, -1])  # up-right in image (y down)
    assert np.isclose(vp.line_angle(p, q), 45) and np.isclose(vp.line_angle(q, p), 45)  # order-free


def body(T=60):
    K = np.zeros((T, 17, 2))
    K[:, 11], K[:, 12] = [100, 200], [120, 200]
    K[:, 13], K[:, 14] = [100, 300], [120, 300]
    K[:, 15], K[:, 16] = [100, 400], [120, 400]
    K[:, 5], K[:, 6] = [100, 100], [120, 100]
    K[:, 7], K[:, 8] = [90, 150], [130, 150]
    K[:, 9], K[:, 10] = [90, 200], [130, 200]
    return K


def test_trunk_upright_zero_and_angles_keys():
    A = vp.angles(body())
    assert np.allclose(A["trunk_tilt_from_vertical"], 0) and np.allclose(A["knee_flexion_left"], 0)
    assert np.allclose(A["shoulder_line_to_horizontal"], 0)


def test_lead_leg_fast_wrist_and_events():
    K = body()
    t = np.arange(60)
    K[:, 16, 0] = 120 + np.clip(t - 10, 0, 20) * 10  # right ankle strides 200 px, stops at frame 30
    K[:, 9] = [90, 200]
    ang = np.clip((t - 40) * 0.15, 0, np.pi / 2)
    K[:, 9, 0] = 90 + 80 * np.sin(ang)  # left wrist: one whip from frame 40, fastest right at its start
    act, _ = vp.fast_wrist(K, 60)
    rc = vp.wrist_peak(K, 60, act, "pitch")
    K[45:, 15, 0] = 100 + (np.arange(15)) * 30  # after release the back (left) foot swings through 420 px
    assert vp.lead_leg(K)[0] == "left"  # the whole clip would pick the wrong leg
    lead, _ = vp.lead_leg(K, rc, 60)
    J = K.copy()
    J[:, 15] += np.random.default_rng(1).normal(0, 6, (60, 2))  # a jittery back-foot keypoint (raw path 406 px)
    assert vp.lead_leg(J, rc, 60)[0] == "right" and vp.lead_leg(J, rc)[0] == "left"  # smoothing is what saves it
    assert lead == "right" and act == "left" and 40 <= rc <= 42
    K[50:, 16, 0] += np.arange(10) * 50  # the lead foot also hops fast after release: must not count
    ev = vp.events(K, 60, lead, rc)
    assert ev["foot_plant"] == 29 and ev["release_or_contact"] == rc  # within 5 % of 200 px: 1 frame before rest


def test_lowpass_keeps_slow_and_nans():
    t = np.arange(240) / 60.0
    x = np.sin(2 * np.pi * 1 * t)
    x[100:103] = np.nan
    y = vp.lowpass(x, 60)
    assert np.isnan(y[100:103]).all() and np.nanmax(np.abs(y[20:90] - x[20:90])) < 0.02


def test_batter_contact_offsets_by_view():
    ev = {"foot_plant": 20}
    assert vp.batter_contact(ev, 30, 60, "side") == 30 + 3  # 55.5 ms at 60 fps
    assert vp.batter_contact(ev, 30, 60, "catcher45-chest") == 30 + 4  # 75 ms
    assert vp.batter_contact(ev, 30, 60, "pitcher") == 20 + 8  # foot plant + 127.8 ms
    assert vp.batter_contact(ev, 30, 60, None) == 30
    assert vp.batter_contact({"foot_plant": None}, 30, 60, "catcher") == 30


def test_pick_bat_diagonal_held_and_best_score():
    hands = np.array([100.0, 100])
    # bat from the hands up-right: box (100,20)-(180,100) -> knob (100,100), end (180,20)
    assert np.allclose(vp.pick_bat([[0.9, 100, 20, 180, 100]], hands), [[100, 100], [180, 20]])
    # bat down-left
    assert np.allclose(vp.pick_bat([[0.9, 20, 100, 100, 180]], hands), [[100, 100], [20, 180]])
    # wrists 60 px below a box of diagonal ~113 px: still held; the knob is the corner nearest the wrists
    assert np.allclose(vp.pick_bat([[0.9, 60, -40, 140, 40]], hands), [[60, 40], [140, -40]])
    # below the score threshold, more than one diagonal away, or hands unknown -> none
    assert np.isnan(vp.pick_bat([[0.4, 100, 20, 180, 100]], hands)).all()
    assert np.isnan(vp.pick_bat([[0.9, 400, 400, 480, 420]], hands)).all()
    assert np.isnan(vp.pick_bat([[0.9, 0, 80, 40, 110]], hands)).all()  # box 60 px left of the wrists, diagonal 50
    assert np.isnan(vp.pick_bat([[0.9, 100, 20, 180, 100]], [np.nan, 1])).all()
    # the higher score wins
    two = [[0.6, 110, 20, 190, 95], [0.8, 20, 105, 95, 180]]
    assert np.allclose(vp.pick_bat(two, hands)[1], [20, 180])


def test_yolox_decode_grid_and_stride():
    o = np.zeros((8400, 85))
    o[1, :4] = [0.5, 0.5, 0, np.log(2)]  # stride-8 cell (x=1, y=0)
    o[6401, :2] = [0.0, 1.0]  # stride-16 cell (x=1, y=0), offset y+1
    d = vp.yolox_decode(o)
    assert np.allclose(d[1, :4], [12, 4, 8, 16])
    assert np.allclose(d[6401, :2], [16, 16])
    assert np.allclose(d[6400 + 40, :2], [0, 16])  # row 1 of the 40x40 grid starts at y=16
