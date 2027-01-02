"""Known-answer tests for world3d.py and replay3d.py (no model, no video, no download)."""
import base64
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "video_pose"))
import body3d as b3  # noqa: E402
import mesh3d as m3  # noqa: E402
import replay3d as rp  # noqa: E402
import replay_facts as facts  # noqa: E402
import video_pose as vp  # noqa: E402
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
    assert rp.build(J, b3.up_vector(), K, summary())["events"][1]["elbow"] is None  # landing 0.5 s before the release: not checked there
    D = rp.build(J, b3.up_vector(), K, summary() | {"fps": 40.0}, None, "a </script> title")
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


# ---------------- wire-mesh body, live angles, landing-to-release time (2026-12-24) ----------------
def ball_mesh(n=24):
    """Closed triangle mesh of a unit sphere."""
    a, b = np.meshgrid(np.linspace(0, np.pi, n)[1:-1], np.arange(n) * 2 * np.pi / n, indexing="ij")
    v = np.vstack([np.stack([np.sin(a) * np.cos(b), np.cos(a), np.sin(a) * np.sin(b)], -1).reshape(-1, 3), [[0, 1, 0], [0, -1, 0]]])
    f, r = [], n - 2
    for i in range(r - 1):
        for k in range(n):
            p, q = i * n + k, i * n + (k + 1) % n
            f += [[p, q, p + n], [q, q + n, p + n]]
    for k in range(n):
        f += [[r * n, (k + 1) % n, k], [r * n + 1, (r - 1) * n + k, (r - 1) * n + (k + 1) % n]]
    return v, np.array(f)


def test_coarse_net_is_even_and_closed():
    v, f = ball_mesh(40)
    rows, t = m3.coarse(v, f, None, 150)
    assert len(rows) == 150 == len(set(rows)) and set(t.ravel()) == set(range(150))
    e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1)
    u, n = np.unique(e, axis=0, return_counts=True)
    assert (n == 2).all() and 150 - len(u) + len(t) == 2  # closed, sphere-like
    length = np.linalg.norm(v[rows][u[:, 0]] - v[rows][u[:, 1]], axis=1)
    assert length.max() < 3.5 * length.min()


def test_part_of_picks_the_arm():
    J = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]])
    assert m3.part_of(np.array([[0.9, 0.1, 0], [0.1, 0.8, 0]]), J, [(0, 1), (0, 2)], [(0, 1)]).tolist() == [True, False]


def test_surface_gets_the_same_filter_as_the_joints_also_with_a_gap():
    X = np.random.default_rng(1).normal(size=(40, 30, 3)).cumsum(0)
    X[:3], X[20:22] = np.nan, np.nan
    each = np.stack([rp.smooth(X[:, j:j + 1], 120.0)[:, 0] for j in range(30)], 1)
    assert np.allclose(rp.smooth(X, 120.0, whole=True), each, atol=1e-9, equal_nan=True) and np.isnan(each[21]).all()


class FakeSurface:
    faces, arm = np.array([[0, 1, 2]]), np.array([False, True, False])

    def __call__(self, pose):
        return pose


def test_page_mesh_is_on_the_body_and_keeps_the_event_rows():
    up = b3.up_vector()
    J, s = throw(up, np.array([1.0, 0, 0]), drift=0.2), summary()
    s["fps"] = 400.0
    J[:2] = np.nan
    D = rp.build(J, up, np.zeros((T, 17, 2)), s, 1.8, "", None, FakeSurface(), J[:, [9, 16, 0]])
    M = D["mesh"]
    assert {PLANT, END, 2, T - 1} <= set(M["keys"]) and M["keys"][:3] == [2, 6, 10] and M["arm"] == [1]
    xyz = np.frombuffer(base64.b64decode(M["xyz"]), "<i2").reshape(len(M["keys"]), 3, 3) / 1000
    W = np.array([D["joints"][k] for k in M["keys"]]).reshape(-1, 23, 3)
    assert np.abs(xyz - W[:, [9, 16, 0]]).max() < 0.0011


def test_one_unseen_joint_does_not_blank_the_others():
    K = np.random.default_rng(2).normal(size=(30, 17, 2))
    K[10:13, 0] = np.nan
    assert np.isfinite(rp.smooth(K, 30.0)[:, 1:]).all()


def test_body_does_not_jump_at_the_plant_or_sink():
    up = b3.up_vector(12)  # tilt not told to the page: the feet end up at different heights
    J, s = throw(up, np.cross(up, [1.0, 0, 0])), summary()
    s["fps"] = 60.0
    W, _ = w3.to_world(rp.smooth(J, 60.0), b3.up_vector(), "right", PLANT, END)
    S, _ = rp.settle(W, W[:, :0], "right", PLANT, 60.0)
    hip = lambda X: np.abs(np.diff(X[:, 11, 1])).max()
    assert hip(W) > 0.1 and hip(S) < 0.045 and (S[:, 15:, 1] >= 0.04 - 1e-9).all()
    assert np.allclose(S[..., [0, 2]], W[..., [0, 2]])


@pytest.mark.parametrize("fps", [30.0, 60.0])
def test_angles_are_shown_only_where_they_were_checked(fps):
    J, K = throw(b3.up_vector(), np.array([1.0, 0, 0])), np.random.default_rng(0).normal(size=(T, 17, 2))
    J[:, 9] = J[:, 7] + [0, 0.3, 0]
    J[:, 7] = J[:, 5] + [0.3, 0, 0]
    a = rp.shown_angles(J, K, fps, "left", "right", END, "side-glove")
    e = a["elbow"]["deg"]
    assert e[END] is None and e[END - 5] is not None
    assert e[END - int(0.5 * fps) - 1] is None and a["knee"]["deg"][END] is not None
    for view in ("side-arm", "behind", "home45-arm", None):
        assert rp.shown_angles(J, K, fps, "left", "right", END, view)["knee"] is None


def test_landing_to_release_time_only_from_the_side():
    J, K, s = throw(b3.up_vector(), np.array([1.0, 0, 0])), np.zeros((T, 17, 2)), summary()
    assert rp.build(J, b3.up_vector(), K, s)["landing"] is None
    s["view"] = "side-arm"
    d = rp.build(J, b3.up_vector(), K, s)
    assert d["landing"] == {"s": 0.5, "err": 0.2} and not d["release_rough"]
    s["view"] = "side-glove"  # slow video without the ball: the hidden hand makes the release unusable
    d = rp.build(J, b3.up_vector(), K, s)
    assert d["landing"] is None and d["release_rough"]
    s["fps"] = 120.0
    d = rp.build(J, b3.up_vector(), K, s)
    assert d["landing"] is not None and not d["release_rough"]


def test_no_error_is_promised_where_video_pose_calls_the_landing_unreliable():
    J, K, s = throw(b3.up_vector(), np.array([1.0, 0, 0])), np.zeros((T, 17, 2)), {**summary(), "view": "side-arm", "fps": 120.0}
    d = rp.build(J, b3.up_vector(), K, s)
    assert not d["unsure"] and all(e["err"] for e in d["events"] if e["key"] != "lift")
    s["events"] = {**s["events"], "plant_at_wrist_peak": True}
    d = rp.build(J, b3.up_vector(), K, s)
    assert next(p for p in d["parts"] if p["key"] == "stride")["err"] is None
    assert d["unsure"] and d["landing"] is None and not any(e["err"] for e in d["events"] if e["key"] != "lift")


# ---------------- phases, body parts, how the numbers were checked (2026-12-30) ----------------
def result(name):
    return json.loads((Path(__file__).resolve().parents[1] / "data/output/video_pose" / f"{name}.json").read_text())


def text(rows, name):
    r = next(r for r in rows if r["name"] == name)
    return r["how"] + r["result"]


def test_phases_cover_the_clip_without_a_gap():
    J, K, s = throw(b3.up_vector(), np.array([1.0, 0, 0])), np.zeros((T, 17, 2)), summary()
    D = rp.build(J, b3.up_vector(), K, s)
    p, lift = D["phases"], D["events"][0]["row"]
    assert [(x["from"], x["to"]) for x in p] == [(0, lift), (lift, PLANT), (PLANT, END), (END, T - 1)]
    s["mode"] = "swing"
    p = rp.build(J, b3.up_vector(), K, s)["phases"]
    assert [x["name"] for x in p] == ["踏み出しまで", "着地からインパクト", "振り終わり"] and p[0]["to"] == PLANT


def test_event_errors_only_where_they_were_checked():
    e = facts.event_err
    assert e("plant", "side-arm", 240, False) == 0.10 and e("plant", "behind", 240, True) is None and e("end", None, 240, True) is None
    assert [e("end", "side-arm", 240, True), e("end", "side-arm", 240, False), e("end", "side-arm", 30, False), e("end", "side-glove", 50, False)] == [0.02, 0.04, 0.10, 0.20]
    assert e("plant", "side-arm", 240, True, pitch=False) is None


@pytest.mark.parametrize("arm, lead", [("left", "right"), ("right", "left")])
def test_parts_sit_on_the_right_joints_and_say_why_there_is_no_number(arm, lead):
    ev = [{"key": "plant", "row": 1, "stride_m": 1.0, "stride_leg": 1.1, "trunk": None}, {"key": "end", "row": 2, "trunk": None}]
    a, k = (0, 1) if arm == "left" else (1, 0)
    for view in ("side-glove", "side-arm", "behind", "home", None):
        p = {x["key"]: x for x in facts.parts(True, arm, lead, view, None, 1.8, ev)}
        assert (p["elbow"]["joints"], p["hand"]["joints"], p["knee"]["joints"], p["stride"]["joints"]) == ([7 + a], [9 + a], [13 + k], [15 + k])
        assert ("live" in p["knee"]) == (view == "side-glove") and p["trunk"]["rows"] == []
    for pitch in (True, False):
        for x in facts.parts(pitch, arm if pitch else None, lead, "side-arm", None, None, ev):
            assert x.get("rows") or x["off"]


def test_every_part_has_its_proof():
    ev = [{"key": "plant", "row": 1, "stride_m": 1.0, "stride_leg": 1.1, "trunk": 5}, {"key": "end", "row": 2, "trunk": 9}]
    for ball in (True, False):
        keys = {r["key"] for r in facts.proof(True, ball, True)}
        assert {"hip" if p["key"] == "hand" else p["key"] for p in facts.parts(True, "left", "right", "side-arm", 5, 1.8, ev)} <= keys
        assert {"lift", "plant", "end", "arm"} <= keys and ("ball" in keys) == ball


def test_numbers_in_the_proof_are_those_of_the_result_files():
    P, Q = facts.proof(True, True, True), facts.proof(True, False, True)
    runs = result("world3d_obp_validation")["runs"].values()
    of = lambda k: [c[k] for r in runs for n, c in r.items() if n != "theia"]
    off = max(abs(c["stride_m"] - r["theia"]["stride_m"]) for r in runs for n, c in r.items() if n != "theia")
    assert f"{min(of('stride_m')):.2f}〜{max(of('stride_m')):.2f} m" in text(P, "歩幅") and f"{off:.2f} m" in text(P, "歩幅") and off <= facts.STRIDE_ERR
    v, h = of("hip_speed_max_m_s"), of("wrist_height_m")
    assert f"{min(v):.1f}〜{max(v):.1f}" in text(P, "腰の速さ・手の高さ") and f"{min(h):.1f}〜{max(h):.1f}" in text(P, "腰の速さ・手の高さ")
    S, C = result("body3d_obp_validation")["summary"].values(), result("body3d_obp_validation")["cameras"]
    at = lambda m, k, cams=C: sorted(abs(x[m][k]) for c in cams for r in C[c].values() if isinstance(r, list) for x in r)  # all 8 cameras, not only the 6 scored
    for key, k in (("plant", "at_plant"), ("end", "at_release")):
        v = at("trunk_3d", k)
        assert len(v) == 40 and v[35] <= facts.TRUNK_ERR[key] < v[35] + 1 and f"最大{v[-1]:.0f}°" in text(P, "体の前への傾き")
    assert f"最大は{at('elbow_3d', 'at_release')[-1]:.0f}°" in text(P, "ひじ") and at("elbow_3d", "at_plant", [c for c in C if c != "16"])[-1] <= facts.ELBOW_ERR
    v = at("elbow_3d", "at_plant", ["16"])
    assert f"{v[0]:.0f}〜{v[-1]:.0f}°" in text(P, "ひじ") and max(at("elbow_3d", "rmse")) <= facts.ELBOW_ERR + .5
    o = [abs(c["ball_ms"]) for c in result("ball_eval")["obp_test"]["cameras"].values() if c["found"]]
    assert len(o) == 7 and sum(x <= 20 for x in o) == 6 and f"{max(o) / 1000:.3f}秒" in text(P, "リリース（ボールから）")
    rm = lambda m, d="3d": [x for s in S for x in s[m][f"rmse_{d}"].values()]
    assert f"{min(rm('elbow')):.0f}〜{max(rm('elbow')):.0f}°" in text(P, "ひじ") and max(rm("elbow")) <= facts.ELBOW_ERR + .5
    assert "・".join(f"{s['elbow']['3d_lower_on']}台" for s in S) in text(P, "ひじ") and f"{max(s['elbow']['median_abs_error_at_release_3d'] for s in S):.0f}°" in text(P, "ひじ")
    assert f"{min(at('trunk_3d', 'rmse')):.0f}〜{max(at('trunk_3d', 'rmse')):.0f}°" in text(P, "体の前への傾き")
    assert {s["trunk"]["3d_lower_on"] for s in S} == {6} and {s["knee"]["3d_lower_on"] for s in S} == {4}
    glove = [s["knee"]["rmse_2d"][c] for s in S for c in ("18", "22")]
    assert f"{min(glove):.0f}〜{max(glove):.0f}°" in text(P, "前のひざ") and max(glove) <= facts.KNEE_ERR
    real, new = result("plant_eval")["real"], text(P, "着地（実際の動画）")
    assert f"{real['new']['n']}本中{round(real['new']['within_50ms'] * real['new']['n'])}本（{real['new']['within_50ms']:.1%}）" in new
    assert all(abs(r["new_ms"]) < abs(r["old_ms"]) for r in real["rows"])
    assert f"{result('foot_plant_eval')['ankle_rule']['240fps']['within_50ms']:.1%}" in new and "62本" in new
    g = result("glove_side_eval")["landing"]
    assert f"{g['judged']}本中{round(g['within_50ms'] * g['judged'])}本" in text(P, "着地（グラブ側から）")
    b = result("ball_eval")["tud_test"]
    assert f"{b['found']}本" in text(P, "リリース（ボールから）") and f"{b['ball_release']['max_abs_ms'] / 1000}秒" in text(P, "リリース（ボールから）")
    e = result("release_eval")
    hi, lo = e["test_1_240fps"], e["test_2_120fps"]
    assert hi["result"] == lo["result"] == "pass" and f"別の{e['judged']}本" in text(P, "リリース（ボールから）")
    assert f"240コマ/秒で{hi['found']}本、ずれは最大{hi['ball']['max_abs_ms'] / 1000}秒" in text(P, "リリース（ボールから）") and f"120コマ/秒では{lo['found']}本" in text(P, "リリース（ボールから）")
    assert all(x["views"]["side-arm"]["shown_without_ball"]["max_abs_ms"] / 1000 <= facts.WRIST_ERR for x in (hi, lo))
    n = result("ball_wall_eval")
    assert n["result"] == "pass" and f"別の{n['judged']}本" in text(P, "リリース（ボールから）")
    for f in ("240fps", "120fps"):
        assert f"{f[:3]}コマ/秒で{n['judged']}本中{n[f]['new']['right']}本（最大{round(max(abs(r[f]['new']) for r in n['rows'] if r[f]['new'] is not None) / 1000, 4)}秒）" in text(P, "リリース（ボールから）")
    z = result("ball_body_eval")
    two = z["by_scene"]["120 fps, ball in 2"]
    assert z["result"] == "pass" and f"{two['scenes']}場面のうち{two['new']['right']}で0.02秒以内、{two['new']['false']}つは誤り、{two['new']['none']}は" in text(P, "リリース（ボールから）")
    y = result("ball_way_eval")
    assert y["result"] == "pass" and y["new"]["wrong"] == 0 and f"{y['clips']}本中{y['new']['right']}本が0.02秒以内（最大{y['new']['max_abs_ms'] / 1000}秒）、残り{y['clips'] - y['new']['found']}本" in text(P, "リリース（ボールから）")
    a = [round(r["direction_error_deg"]) for c, r in result("ball_eval")["obp_again_2027_01_02"]["cameras"].items() if c not in ("17", "21") and r.get("shown")]
    assert f"{min(a)}〜{max(a)}°" in text(P, "ボールの向き")
    assert result("release_offset_eval")["result"] == "fail" and vp.RELEASE_OFFSET_MS[60]["side-arm"] == -8.4  # so the tried offset is not in use
    assert max(x["old"]["max_abs_ms"] for x in (result("release_offset_eval")[f] for f in ("240fps", "120fps"))) / 1000 <= facts.WRIST_ERR
    w = result("model_wrist_eval")
    c = w["clear_throws"]
    assert not w["passed"] and f"{c['glove_side']['views']}本中{c['glove_side']['new']['within_50_ms']}本" in text(Q, "リリース（手の速さから）")
    assert f"{c['all_sides']['new']['within_50_ms']}本が0.05秒以内、{c['all_sides']['new']['over_100_ms']}本が0.1秒" in text(Q, "リリース（手の速さから）")
    assert f"{w['all_throws']['all_sides']['new']['wrong_arm_or_none']}本" in text(P, "投げる腕の左右")
    old = facts.proof(True, False, False)
    assert f"{c['all_sides']['old']['within_50_ms']}本、{c['all_sides']['old']['over_100_ms']}本" in text(old, "リリース（手の速さから）")
    assert f"{w['all_throws']['all_sides']['old']['wrong_arm_or_none']}本" in text(old, "投げる腕の左右")
    slow = np.sort([np.inf if r["new_ms"] is None else abs(r["new_ms"]) for r in w["views"] if 22 <= r["azimuth_deg"] <= 158 and r["clear"]])
    assert slow[int(np.ceil(.9 * len(slow))) - 1] / 1000 <= facts.WRIST_ERR_SLOW


def test_every_row_says_first_what_the_number_is_good_for_and_every_number_has_its_error_beside_it():
    for pitch, ball, new in ((True, True, True), (True, False, True), (True, False, False), (False, False, False)):
        P = facts.proof(pitch, ball, new)
        assert all(r["use"] for r in P) and {r["name"] for r in P if r["where"] == "never"} <= {"球速", "腰の速さ・手の高さ"}
        assert not any("--" in r[k] or "Theia" in r[k] for r in P for k in ("use", "how", "result"))
    ev = [{"key": "plant", "row": 1, "stride_m": None, "stride_leg": 1.1}, {"key": "end", "row": 2}]
    assert "--" not in json.dumps([facts.parts(p, "left", "right", "side-arm", None, None, ev) for p in (True, False)], ensure_ascii=False)
    html = rp.TEMPLATE.read_text(encoding="utf-8")
    assert ".tag.live small{display:none}" not in html
    for name in ("D.stride_err", "e.trunk_err", "e.elbow_err"):  # the event list, not only the picture
        assert f"pm({name}" in html


def test_landing_to_release_carries_the_error_of_both_ends_and_no_elbow_from_behind():
    J, K, s = throw(b3.up_vector(), np.array([1.0, 0, 0])), np.full((T, 17, 2), 100.0), summary()
    J[:, 7], J[:, 9] = J[:, 5] + [0.3, 0, 0], J[:, 5] + [0.3, 0.25, 0]
    s |= {"view": "side-arm", "fps": 50.0}
    assert rp.build(J, b3.up_vector(), K, s)["landing"]["err"] == pytest.approx(facts.LANDING_ERR["side-arm"] + facts.WRIST_ERR_SLOW)
    at = {r["name"]: r["where"] for r in rp.build(J, b3.up_vector(), K, s)["proof"]}
    assert at["ひじ"] == "here" and {at["前のひざ"], at["体の前への傾き"], at["着地（グラブ側から）"]} == {"not"} and at["腰の速さ・手の高さ"] == "never"
    s["view"] = "behind"
    D = rp.build(J, b3.up_vector(), K, s)
    assert D["angles"]["elbow"] is None and all(e.get("elbow") is None for e in D["events"]) and "live" not in D["parts"][0]


def test_batter_proof_covers_every_card_and_event():
    keys = {r["key"] for r in facts.proof(False, False, False)}
    assert {"contact", "stride", "plant"} <= keys
    v = result("video_pose_hitting_validation_60fps_byperson")["views"]
    lo, hi = v["chest side"]["foot_plant_error_ms"]["p10_p90"]
    t = text(facts.proof(False, False, False), "着地")
    assert f"{-lo / 1000:.3f}秒早い" in t and all(x["foot_plant_error_ms"]["p10_p90"][1] <= 32.0 for k, x in v.items() if k in ("chest side", "back side"))
    assert f"{v['pitcher (front)']['contact_error_ms']['median'] / 1000:.3f}秒" in text(facts.proof(False, False, False), "インパクトの瞬間")


def test_leg_lift_text_says_what_the_failed_test_showed():
    t, d = facts.LIFT_ROW["how"] + facts.LIFT_ROW["result"], result("leg_lift_slow")
    old, new = d["videos"]["in_use"], d["videos"]["weighted"]
    both = [r for r in d["views"] if r["weighted_ms"] is not None]
    most = lambda key: max(abs(r[key]) for r in both) / 1000
    assert not d["passed"] and facts.LIFT_ROW["kind"] == "fail" and [k for k, v in d["marks"].items() if not v] == ["3_videos_p90_within_200ms"]
    assert f"{len(d['views'])}本中{new['none_or_wrong_leg']}本" in t and f"残り{len(both)}本" in t and f"投手{d['mocap']['pitchers']}人" in t
    assert f"平均{new['mean_abs_ms_where_both'] / 1000:.3f}秒、最大{most('weighted_ms'):.2f}秒" in t and f"{old['mean_abs_ms_where_both'] / 1000:.3f}秒と{most('in_use_ms'):.2f}秒" in t
    before = result("leg_lift_new_people")
    assert before["passed"] and f"{before['new']['views']}本で合格" in t and facts.LIFT_ERR == pytest.approx(np.ceil(before["new"]["p90_abs_ms"] / 50) * .05)
    assert most("weighted_ms") < facts.LIFT_ERR
    assert facts.event_err("lift", "behind", 60, False) is None and facts.event_err("lift", "side-arm", 60, False) == facts.LIFT_ERR


def test_leg_lift_is_near_the_top_even_if_the_leg_sinks_slowly():
    up, y = np.array([0.0, 1, 0]), np.interp(np.arange(60), [0, 10, 20, 40, 46, 59], [0, 0, .5, .42, 0, 0])  # up in 10 rows, sinks in 20
    W = np.zeros((60, 23, 3))
    W[:, [11, 12], 1], W[:, [13, 14], 1], W[:, [15, 16], 1] = 1.0, 0.5, 0.0
    W[:, 13, 1] += y
    K = -W[:, :17, :2] * 300
    assert 20 <= rp.leg_lift(W, W, up, K, "left", 50) <= 26
    K[:, 13] = np.nan  # the knee is not seen in the picture
    assert 20 <= rp.leg_lift(W, W, up, K, "left", 50) <= 26
    assert rp.leg_lift(W[27:], W[27:], up, K[27:], "left", 23) is None  # the clip starts after the top: where the leg is only coming down is no leg lift
    W[:, 13, 1] = np.nan
    assert rp.leg_lift(W, W, up, K, "left", 50) is None


def test_bend_is_named_and_the_way_back_is_only_there_when_asked(monkeypatch):
    monkeypatch.setattr(rp, "three_js", lambda: "/*three*/")
    events = [{"key": k, "stride_m": 1.0, "stride_leg": 1.1} for k in ("plant", "end")]
    by = {p["key"]: p for p in facts.parts(True, "left", "right", "side-glove", None, 1.8, events)}
    for k in ("elbow", "knee"):  # a bare "7 deg" does not say whether the arm is bent or straight
        assert by[k]["label"].endswith("の曲がり") and "まっすぐ伸ばすと0°" in by[k]["means"]
    data = lambda **k: json.loads(re.search(r"const D=(.*);\n", rp.page({"title": "x"}, **k)).group(1))
    assert data()["back"] is None and data(back="./")["back"] == "./"
    assert "#back[hidden]{display:none}" in rp.TEMPLATE.read_text(encoding="utf-8")


def test_published_sample_has_the_current_page_around_its_data():
    """data/output/video_pose/guide_replay.html is made from replay3d.html: make it again when the page changes."""
    html = (Path(__file__).resolve().parents[1] / "data/output/video_pose/guide_replay.html").read_text(encoding="utf-8")
    start, rest = rp.TEMPLATE.read_text(encoding="utf-8").split("/*THREE*/")
    before, after = rest.split("/*DATA*/null")
    assert html.startswith(start) and before in html and html.endswith(after)


def test_a_ball_seen_in_two_or_three_pictures_is_not_drawn():
    """Two points fit any direction without an error, so the standard error cannot refuse it."""
    for fps, n in ((60.0, 3), (120.0, 2), (240.0, 8)):
        b = {"rows": np.arange(20, 20 + n), "points": np.stack([600 + 30.0 * np.arange(n), np.full(n, 300.0)], 1), "release": 19.5}
        assert rp.ball_path(b, None, None, None, None, {"fps": fps}) is None


def test_the_page_states_the_failed_test_of_the_back_leg():
    d = json.loads((Path(__file__).parents[1] / "data/output/video_pose/ball_foot_eval.json").read_text())
    text = json.dumps(facts.proof(True, True, True, "side-arm", []), ensure_ascii=False)
    assert d["result"] == "fail" and d["held"]["old"]["wrong"] == d["held"]["new"]["wrong"]
    assert f"{d['held']['scenes']}場面で{d['held']['new']['wrong']}回答え" in text


def test_the_page_states_the_failed_test_of_the_first_point():
    d = json.loads((Path(__file__).parents[1] / "data/output/video_pose/ball_first_point_eval.json").read_text())
    text = json.dumps(facts.proof(True, True, True, "side-arm", []), ensure_ascii=False)
    assert d["result"] == "fail" and f"直った映像は{d['better']}つ" in text and f"悪くなった映像が{d['worse']}つ、ボールを失った映像は{d['lost']}" in text
