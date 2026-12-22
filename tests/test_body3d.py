"""Known-answer tests for body3d.py (no model, no video)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "video_pose"))
import body3d as b3  # noqa: E402
import video_pose as vp  # noqa: E402


def person(lean_deg, up, d, T=3):
    """Left-handed pitcher: trunk leaning lean_deg toward d, front (right) foot ahead along d, left elbow bent 90."""
    side = np.cross(up, d)
    ax = np.cos(np.radians(lean_deg)) * up + np.sin(np.radians(lean_deg)) * d
    J = np.full((17, 3), np.nan)
    J[11], J[12] = side * 0.1, -side * 0.1
    J[5], J[6] = ax * 0.5 + side * 0.2, ax * 0.5 - side * 0.2
    J[7], J[9] = J[5] + side * 0.3, J[5] + side * 0.3 + up * 0.25
    J[8], J[10] = J[6] - side * 0.3, J[6] - side * 0.55
    J[15], J[16] = -up * 0.9 - d * 0.5, -up * 0.8 + d * 0.8
    return np.repeat(J[None] + [0.3, 0.1, 5], T, 0)


@pytest.mark.parametrize("tilt", [-15, 0, 30])
@pytest.mark.parametrize("lean", [-20, 0, 35])
def test_trunk_and_elbow_do_not_depend_on_camera_tilt(tilt, lean):
    up = b3.up_vector(tilt)
    d = np.cross(up, [1.0, 0, 0]) * 0.6 + np.array([0.8, 0, 0])
    A = b3.angles3d(person(lean, up, d), up, "left", 1)
    assert A["trunk_forward_tilt_3d"] == pytest.approx(lean, abs=1e-6)
    assert A["trunk_lean_3d"] == pytest.approx(abs(lean), abs=1e-4)
    assert A["elbow_flexion_3d_left"] == pytest.approx(90) and A["elbow_flexion_3d_right"] == pytest.approx(0, abs=1e-4)


def test_tilt_sign_camera_looking_down_sees_the_vertical_tip_toward_it():
    # looking down 30 deg: the point above a person is nearer the camera (z smaller) than the person
    assert b3.up_vector(30)[2] == pytest.approx(-0.5) and b3.up_vector(0) == pytest.approx([0, -1, 0])


def test_forward_tilt_needs_the_ankles_and_batters_get_none():
    J = person(10, b3.up_vector(), np.array([1.0, 0, 0]))
    K = J.copy()
    K[:, 15] = np.nan
    assert np.isnan(b3.angles3d(K, b3.up_vector(), "left")["trunk_forward_tilt_3d"]).all()
    assert "trunk_forward_tilt_3d" not in b3.angles3d(J, b3.up_vector())


def test_target_direction_is_taken_at_the_widest_stride_before_release():
    up, d, side = b3.up_vector(), np.array([1.0, 0, 0]), np.array([0, 0, 1.0])
    J = person(10, up, d, T=6)
    J[0, 16] = J[0, 15] + 0.2 * side  # feet close together before the stride
    J[4, 16] = J[4, 15] - 3 * d       # after release the back leg swings through
    assert b3.target_direction(J, up, "left", 3) == pytest.approx(d)
    assert b3.target_direction(J, up, "left") == pytest.approx(-d)


def test_estimate_keeps_frame_order_and_leaves_unseen_frames_empty():
    boxes = [None if i % 7 == 3 else [0, 0, i, 1] for i in range(50)]
    out = b3.estimate(iter(range(50)), boxes, workers=4, model=lambda img, box: np.full((b3.N_JOINTS, 3), img * 100 + box[2]))
    for i in range(50):
        assert np.isnan(out[i]).all() if i % 7 == 3 else (out[i] == i * 101).all()


def test_draw3d_side_view_is_the_depth():
    J = person(0, b3.up_vector(), np.array([0.0, 0, 1]))  # strides away from the camera
    img = b3.draw3d(J, b3.up_vector(), 0, "left", "", vp.COCO_EDGES)
    assert img.shape == (480, 960, 3)
    lit = lambda a: np.ptp(np.flatnonzero((a[60:440].max(2) > 100).any(0)))
    J[:, 5:11] = np.nan  # legs only
    img = b3.draw3d(J, b3.up_vector(), 0, None, "", [(11, 12), (11, 15), (12, 16)])
    assert lit(img[:, 480:]) > 3 * lit(img[:, :480])
