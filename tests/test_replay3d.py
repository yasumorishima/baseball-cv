"""Known-answer tests for world3d.py and replay3d.py (no model, no video, no download)."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "video_pose"))
import body3d as b3  # noqa: E402
import replay3d as rp  # noqa: E402
import world3d as w3  # noqa: E402

T, PLANT, END = 60, 30, 45


def throw(up, d, size=1.0, drift=0.0):
    """Left-hander: right foot steps 1 m along d until PLANT and stays; the whole body also drifts (depth noise)."""
    side = np.cross(d, up)
    J = np.zeros((T, 23, 3))
    for i in range(T):
        s = min(i / PLANT, 1.0)
        hip = 0.9 * up + 0.5 * s * d
        J[i, 5:11] = hip + 0.5 * up + 0.1 * d
        J[i, 11], J[i, 12] = hip - 0.1 * side, hip + 0.1 * side
        J[i, 15] = 0.0 * up - 0.1 * side
        J[i, 16] = s * d + 0.1 * side + 0.3 * up * (0 if i >= PLANT else np.sin(np.pi * s))
        J[i, 13], J[i, 14] = (J[i, 11] + J[i, 15]) / 2, (J[i, 12] + J[i, 16]) / 2
        J[i] = J[i] * size + [drift * np.sin(i), 0, 5 + drift * i / T]
    return J


@pytest.mark.parametrize("tilt", [0, 25])
def test_feet_stand_still_stride_and_axes_are_right_despite_drift(tilt):
    up = b3.up_vector(tilt)
    d = np.cross(up, [1.0, 0, 0])
    W, scale = w3.to_world(throw(up, d, drift=0.4), up, "right", PLANT, END)
    assert scale == 1
    assert np.ptp(W[:PLANT + 1, 15], axis=0) == pytest.approx(0, abs=1e-9)
    assert np.ptp(W[PLANT:, 16], axis=0) == pytest.approx(0, abs=1e-9)
    m = w3.measures(W, 30, "right", PLANT, END)
    assert m["stride_m"] == pytest.approx(np.hypot(1, 0.2), abs=1e-6)
    assert W[PLANT, 16, 0] > 0.9 and W[PLANT, 5, 1] > 1.3  # x = target, y = up
    assert W[PLANT, 12, 2] > W[PLANT, 11, 2]  # facing the target, the right hip is on the right (+z)


def test_height_sets_the_size_whatever_the_model_size():
    up = b3.up_vector()
    for size in (0.8, 1.0, 1.3):
        W, _ = w3.to_world(throw(up, np.array([1.0, 0, 0]), size), up, "right", PLANT, END, 1.80)
        assert w3.leg_length(W) == pytest.approx(0.491 * 1.80)


def summary():
    at = {"trunk_forward_tilt_3d": 20.0, "elbow_flexion_3d_left": 80.0}
    return {"fps": 30.0, "mode": "pitch", "lead_leg": "right", "active_arm": "left", "size": [640, 360],
            "events": {"foot_plant": PLANT, "release_or_contact": END}, "at_events": {"foot_plant": at, "release_or_contact": at},
            "body3d": {"camera_tilt_deg": None}}


def test_page_data_shows_no_elbow_at_release_and_is_valid_json(monkeypatch):
    monkeypatch.setattr(rp, "three_js", lambda: "/*three*/")
    J = throw(b3.up_vector(), np.array([1.0, 0, 0]))
    J[3] = np.nan
    J[:3], K = np.nan, np.full((T, 17, 2), 100.0)
    D = rp.build(J, b3.up_vector(), K, summary(), None, "a </script> title")
    ev = {e["key"]: e for e in D["events"]}
    assert ev["plant"]["elbow"] == 80 and "elbow" not in ev["end"] and ev["plant"]["stride_m"] is None
    assert ev["lift"]["row"] < PLANT and D["joints"][0][0] is None and len(D["joints"][10]) == 69
    html = rp.page(D)
    assert html.count("</script>") == 2 and "/*DATA*/" not in html
    assert json.loads(re.search(r"const D=(.*);\n", html).group(1))["title"] == "a </script> title"


def test_trunk_tilt_only_with_the_camera_tilt_and_ball_in_the_world():
    up, d = b3.up_vector(), np.array([1.0, 0, 0])
    J, s = throw(up, d), summary()
    J[:, 9] = J[:, 5] + [0.3, 0.0, 0.0]
    K = np.zeros((T, 17, 2))
    assert all(e["trunk"] is None for e in rp.build(J, up, K, s)["events"])
    s["body3d"]["camera_tilt_deg"] = 0.0
    t = np.arange(1, 16) / 240
    s["fps"] = 240.0
    X = J[END, 9] + np.outer(t, [30.0, 0, 0]) - 4.905 * np.outer(t ** 2, up)
    f = b3.FOCAL_DIAG * np.hypot(640, 360)
    b = {"rows": END + np.arange(1, 16), "points": X[:, :2] / X[:, 2:] * f + [320, 180], "release": END}
    D = rp.build(J, up, K, s, None, "", b)
    assert D["events"][1]["trunk"] == 20 and D["events"][-1]["name"] == "リリース（ボールから）"
    v = D["ball"]["velocity"]  # the stride line itself is 11-12 deg off d here (feet 0.2 m apart sideways)
    assert np.linalg.norm(v) == pytest.approx(30, abs=0.05) and -12.5 < np.degrees(np.arctan2(v[2], v[0])) < -11
    assert D["ball"]["last"] == END + 15


def test_direction_is_taken_at_the_landing_not_when_the_back_leg_swings_round():
    up = b3.up_vector()
    J = throw(up, np.array([1.0, 0, 0]))
    J[40:46, 15] = J[40:46, 16] - [0.3, 0, 1.0]  # back foot off the ground, further away and to the side
    assert b3.target_direction(J, up, "left", END)[0] > 0.95


def test_build_refuses_a_clip_without_a_foot_plant():
    s = summary()
    s["events"]["foot_plant"] = None
    with pytest.raises(SystemExit):
        rp.build(throw(b3.up_vector(), np.array([1.0, 0, 0])), b3.up_vector(), np.zeros((T, 17, 2)), s)
