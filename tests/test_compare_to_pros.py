"""compare_to_pros: lead / back / throwing sides follow analyse(); hip columns are checked."""
import numpy as np
import pytest

import compare_to_pros as C
import validate_video_pose_hitting as vh


def test_values_follow_lead_leg_and_arm():
    A = {f"knee_flexion_{s}": np.full(5, v) for s, v in (("left", 10.0), ("right", 50.0))}
    A.update({f"elbow_flexion_{s}": np.full(5, v) for s, v in (("left", 20.0), ("right", 90.0))})
    A.update(trunk_tilt_from_vertical=np.full(5, 7.0), stride_over_leg_length=np.full(5, 1.5))
    info = {"lead_leg": "left", "active_arm": "right", "events": {"foot_plant": 2, "release_or_contact": 4,
                                                                    "wrist_peak": 4}}
    v = C.values(np.zeros((5, 17, 2)), A, info)
    assert v[("foot_plant", "lead_knee")] == 10 and v[("foot_plant", "back_knee")] == 50
    assert v[("release_or_contact", "throwing_elbow")] == 90 and v[("foot_plant", "stride")] == 1.5
    assert not any(k[0] == "wrist_peak" for k in v)


def test_hip_check_catches_hands_as_hips():
    X = np.zeros((1, 17, 3))
    X[0, [5, 6], 2], X[0, [11, 12], 2], X[0, [13, 14], 2] = 1.5, 1.0, 0.5
    vh.check_hips({"a": (None, X, None)})
    X[0, [11, 12], 2] = 1.6  # hands at chest height read as hips (the 2026-12-03 bug)
    with pytest.raises(ValueError):
        vh.check_hips({"a": (None, X, None)})


def test_stride_sign():
    K = np.zeros((4, 17, 2))
    K[:, 15, 0] = [0, 5, 10, 20]
    assert C.stride_sign(K, "left") == 1 and C.stride_sign(K, "right") == 0
