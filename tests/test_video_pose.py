"""Known-answer tests for video_pose.py (no model, no video)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "video_pose"))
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


def test_throwing_arm_survives_a_glove_hand_put_on_the_throwing_hand(monkeypatch):
    t = np.arange(120)
    K = body(120)
    x = 90 + 700 / (1 + np.exp(-(t - 60) / 3.0))  # the right wrist throws; sizes as in the TU Delft clips that went wrong
    K[:, 10], K[:, 9] = np.c_[x, np.full(120, 150.0)], [440, 400]
    K[54:58, 9] = K[54:58, 10]  # the hidden left one is put on it for four frames, twice
    K[62:66, 9] = K[62:66, 10]
    S = np.ones((120, 17))
    S[54:66, 9] = 0.4
    i = vp.analyse(K, S, 60, "pitch", "home")[2]
    assert i["active_arm"] == "right" and i["lead_leg"] == "left" and i["arm_doubtful"]
    assert "arm_doubtful" not in vp.analyse(body(120) + K * 0, S, 60, "pitch", "home")[2]
    monkeypatch.setattr(vp, "HANDS_APART", False)
    assert vp.analyse(K, S, 60, "pitch", "home")[2]["active_arm"] == "left"  # apart_hands is what saves it


def test_apart_hands_touches_only_the_doubtful_wrist_on_the_other_hand():
    K, S = body(20), np.ones((20, 17))
    K[:, 9], K[:, 10] = [90, 200], [300, 200]
    K[5:8, 9] = K[5:8, 10]
    assert np.array_equal(vp.apart_hands(K, S), K)  # both sure: hands really together
    S[5:8, 9] = 0.4
    A = vp.apart_hands(K, S)
    assert np.allclose(A[:, 9], [90, 200]) and np.array_equal(A[:, 10], K[:, 10])
    S[:] = 0.4
    S[:, 10] = 0.5
    K[:, 9] = [90, 200]
    assert np.array_equal(vp.apart_hands(K, S), K)  # low score but far apart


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
    assert "plant_at_wrist_peak" not in ev
    M = K.copy()
    M[:, 16, 0] = 120 + np.clip(t - 25, 0, 30) * 10  # a stride still going at the wrist peak (no throw)
    em = vp.events(M, 60, lead, rc)
    assert em.get("plant_at_wrist_peak") is True and em["foot_plant"] >= rc - 1


def test_lowpass_keeps_slow_and_nans():
    t = np.arange(240) / 60.0
    x = np.sin(2 * np.pi * 1 * t)
    x[100:103] = np.nan
    y = vp.lowpass(x, 60)
    assert np.isnan(y[100:103]).all() and np.nanmax(np.abs(y[20:90] - x[20:90])) < 0.02


def test_batter_contact_offsets_by_view():
    ev = {"foot_plant": 20}
    assert vp.batter_contact(ev, 30, 60, "side") == 30 + 3  # 52.8 ms at 60 fps
    assert vp.batter_contact(ev, 30, 60, "catcher45-chest") == 30 + 4  # 75 ms
    assert vp.batter_contact(ev, 30, 60, "pitcher") == 20 + 8  # foot plant + 125.0 ms
    assert vp.batter_contact(ev, 30, 60, None) == 30
    assert vp.batter_contact({"foot_plant": None}, 30, 60, "catcher") == 30


def test_pitch_release_offsets_by_view_and_fps():
    assert vp.pitch_release(100, 60, "home") == 100 - int(round(41.7 / 1000 * 60))
    assert vp.pitch_release(100, 60, "home") == 97  # 41.7 ms = 2.5 frames -> 3
    assert vp.pitch_release(100, 60, "behind45-arm") == 100 + 2  # -25 ms: release after the wrist peak
    assert vp.pitch_release(100, 30, "home") == 98  # 30 fps table: 66.7 ms -> 2 frames
    assert vp.pitch_release(100, 40, "behind45-glove") == 98  # 30 fps table 41.6 ms -> 1.66 -> 2 (60 fps table: 1)
    assert vp.pitch_release(100, 44, "behind") == 100 - int(round(63.9 / 1000 * 44))  # below 45 fps: 30 fps table
    assert vp.pitch_release(100, 45, "behind") == 100 - int(round(36.2 / 1000 * 45))  # 45 fps and up: 60 fps table
    assert vp.pitch_release(100, 60, None) == 100 and vp.pitch_release(100, 60, "side") == 100  # batter name: none
    assert vp.pitch_release(None, 60, "home") is None
    assert vp.pitch_release(1, 120, "home") == 0  # never before the first frame


def test_analyse_pitch_view_moves_release_only():
    T, fps = 120, 60.0
    K = np.zeros((T, 17, 2))
    K[:, 5:17] = [[100.0, 100]] * 12
    t = np.arange(T)
    K[:, 10, 0] = 100 + 200 / (1 + np.exp(-(t - 60) / 2.0))  # right wrist: fastest at frame 60
    K[:, 15, 0] = 100 + 50 / (1 + np.exp(-(t - 40) / 4.0))  # left ankle strides
    S = np.ones((T, 17))
    _, _, a = vp.analyse(K, S, fps, "pitch")
    _, _, b = vp.analyse(K, S, fps, "pitch", "home")
    assert "wrist_peak" not in a["events"] and b["events"]["wrist_peak"] == a["events"]["release_or_contact"]
    assert b["events"]["release_or_contact"] == a["events"]["release_or_contact"] - 3
    assert b["events"]["foot_plant"] == a["events"]["foot_plant"] and b["view"] == "home"


def test_analyse_pitch_lead_is_glove_side_bat_uses_path():
    T, fps = 120, 60.0
    K = np.zeros((T, 17, 2))
    K[:, 5:17] = [[100.0, 100]] * 12
    t = np.arange(T)
    K[:, 9, 0] = 100 + 200 / (1 + np.exp(-(t - 60) / 2.0))  # left wrist fastest: left-handed thrower
    K[:, 15, 0] = 100 + 80 / (1 + np.exp(-(t - 40) / 4.0))  # left ankle moves more (back foot drag seen from behind)
    K[:, 16, 0] = 100 + 30 / (1 + np.exp(-(t - 40) / 4.0))
    S = np.ones((T, 17))
    _, _, p = vp.analyse(K, S, fps, "pitch")
    _, _, b = vp.analyse(K, S, fps, "bat")
    assert p["active_arm"] == "left" and p["lead_leg"] == "right"
    assert p["ankle_path_px"]["left"] > p["ankle_path_px"]["right"] and b["lead_leg"] == "left"
    K[:, 9, 0], K[:, 10, 0] = 100, 100 + 200 / (1 + np.exp(-(t - 60) / 2.0))
    assert vp.analyse(K, S, fps, "pitch")[2]["lead_leg"] == "left"  # right-handed thrower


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


def test_knn_predict_nearest_rows():
    Fm = np.array([[0.0, 0], [0, 1], [10, 0], [10, 1]])
    Ym = np.array([[1.0], [3], [100], [200]])
    assert np.allclose(vp.knn_predict(Fm, Ym, np.array([[0.0, 0.5], [10, 0.5]]), k=2), [[2], [150]])
    assert np.allclose(vp.knn_predict(Fm, Ym, np.array([[9.0, 0.9]]), k=1), [[200]])
    # features are standardised: a step of 1 in a feature with sd 0.5 outweighs a step of 4 in one with sd ~47
    Fm = np.array([[0.0, 0], [5, 1], [100, 0], [100, 1]])
    assert np.allclose(vp.knn_predict(Fm, np.array([[1.0], [2], [9], [9]]), np.array([[4.0, 0]]), k=1), [[1]])


def test_estimate_bat_window_missing_only_and_length(tmp_path):
    T = 60
    K = body(T)
    F, _, _ = vp.bat_features(K, 30.0)
    model = tmp_path / "m.npz"
    np.savez(model, F=np.repeat(F[:1], 20, 0) + np.arange(20)[:, None] * 1e-3,
             Y=np.tile([0.0, -1.0, 2.0], (20, 1)))  # always "straight up, 2 torso lengths"
    bat = np.full((T, 2, 2), np.nan)
    bat[10] = [[110, 200], [110, 120]]  # detections are kept as they are, also inside the window
    bat[35] = [[110, 200], [190, 200]]
    ev = {"foot_plant": 30, "release_or_contact": 40}  # window 30-15 .. 40+9 at 30 fps
    out, est = vp.estimate_bat(K, 30.0, bat, ev, model)
    assert np.allclose(out[10], bat[10]) and not est[10]
    assert np.allclose(out[35], bat[35]) and not est[35]
    assert est[15:35].all() and est[36:50].all() and not est[:15].any() and not est[50:].any()
    assert np.isnan(out[14]).all()
    # knob at the wrist midpoint (110, 200); up = -y; length = 2 torso lengths (torso 100 px; < 5 detections)
    assert np.allclose(out[20], [[110, 200], [110, 0]])
    # with >= 5 detections the clip's median detected length (80 px) is used
    for i in (0, 1, 2, 3, 4):
        bat[i] = [[110, 200], [110, 120]]
    out, est = vp.estimate_bat(K, 30.0, bat, ev, model)
    assert np.allclose(out[20], [[110, 200], [110, 120]])
    # no events -> nothing estimated
    assert not vp.estimate_bat(K, 30.0, bat, {"foot_plant": None, "release_or_contact": 40}, model)[1].any()


def test_person_boxes_drops_low_score_boxes():
    S = np.zeros((3, 17))
    S[0, 5:17] = 0.8          # a person
    S[1, 5:17] = 0.25         # a jacket
    S[2, 5:17] = 0.5          # on the threshold: kept
    S[1, :5] = 0.99           # head points do not count
    assert vp.person_boxes(S).tolist() == [0, 2]
    assert vp.person_boxes(S[[1]]).tolist() == [0]        # none passes: keep all
    S2 = np.full((2, 17), 0.9); S2[1, 5:11] = 0.1           # half the body joints weak: median 0.5 -> kept
    assert vp.person_boxes(S2).tolist() == [0, 1]
    S2[1, 5:12] = 0.1                                       # most body joints weak -> dropped
    assert vp.person_boxes(S2).tolist() == [0]
    S3 = np.full((2, 17), 0.9); S3[1, 5:17] = 0.6; S3[1, 5:10] = 0.0  # 5 joints hidden, 7 at 0.6: median 0.6
    assert vp.person_boxes(S3).tolist() == [0, 1]                       # (a mean, 0.35, would drop it)


def test_at_events_skips_flags_and_wrist_peak():
    A = {"knee": np.arange(10.0)}
    at = vp.at_events({"foot_plant": 4, "release_or_contact": None, "wrist_peak": 6, "plant_at_wrist_peak": True},
                      A, 100, 10.0)
    assert list(at) == ["foot_plant"] and at["foot_plant"]["frame"] == 104 and at["foot_plant"]["knee"] == 4.0


def test_read_frames_counts_from_start_without_seeking():
    class Cap:  # decodes frame numbers in order; seeking is forbidden (it lands off by frames on phone clips)
        def __init__(self, n):
            self.i, self.n = 0, n

        def grab(self):
            if self.i >= self.n:
                return False
            self.i += 1
            return True

        def read(self):
            if self.i >= self.n:
                return False, None
            self.i += 1
            return True, self.i - 1

        def set(self, *a):
            raise AssertionError("read_frames must not seek")

    assert list(vp.read_frames(Cap(10), 3, 6)) == [3, 4, 5, 6]
    assert list(vp.read_frames(Cap(5), 3, 9)) == [3, 4]
    assert list(vp.read_frames(Cap(2), 3, 9)) == []
    assert list(vp.read_frames(Cap(4), 0, 1)) == [0, 1]


def _cands_two_people(T=30, miss=()):
    """A large bystander standing still at x 100-300 and a smaller thrower at x 600-750 whose wrists and ankles move;
    the thrower's box is missing in the frames listed in `miss`."""
    out = []
    for i in range(T):
        bys_k = np.tile([200.0, 300.0], (17, 1))
        thr_k = np.tile([675.0, 300.0], (17, 1))
        thr_k[[9, 10, 15, 16], 0] += 40 * np.sin(i / 2)
        boxes, kk = [[100, 0, 300, 600]], [bys_k]
        if i not in miss:
            boxes.append([600, 100, 750, 500]); kk.append(thr_k)
        out.append((np.array(boxes, float), np.array(kk), np.ones((len(boxes), 17))))
    return out


def test_select_person_motion_picks_the_mover_not_the_largest():
    c = _cands_two_people()
    assert set(vp.select_person(c, track="nearest")) == {0}  # largest box = bystander
    assert set(vp.select_person(c, track="motion")) == {1}


def test_select_person_motion_does_not_jump_to_another_person():
    c = _cands_two_people(miss=(10, 11))
    near = vp.select_person(c, pick=(675, 300), track="nearest")
    assert near[9] == 1 and near[10] == 0 and near[20] == 0  # jumped to the bystander and stayed
    mot = vp.select_person(c, track="motion")
    assert mot[10] is None and mot[11] is None and mot[12] == 1 and mot[29] == 1


def test_link_tracks_gate():
    c = [(np.array([[0, 0, 100, 100.0]]), np.zeros((1, 17, 2)), np.ones((1, 17))),
         (np.array([[30, 0, 130, 100.0]]), np.zeros((1, 17, 2)), np.ones((1, 17))),   # 0.3 heights: same track
         (np.array([[130, 0, 230, 100.0]]), np.zeros((1, 17, 2)), np.ones((1, 17)))]  # 1.0 height: new track
    assert vp.link_tracks(c) == [{0: 0, 1: 0}, {2: 0}]


def test_link_tracks_max_gap():
    one = lambda x: (np.array([[x, 0, x + 100, 100.0]]), np.zeros((1, 17, 2)), np.ones((1, 17)))
    none = (np.zeros((0, 4)), np.zeros((0, 17, 2)), np.zeros((0, 17)))
    c = [one(0)] + [none] * vp.TRACK_MAX_GAP + [one(10)]          # seen again within the gap: same track
    assert vp.link_tracks(c) == [{0: 0, vp.TRACK_MAX_GAP + 1: 0}]
    c = [one(0)] + [none] * (vp.TRACK_MAX_GAP + 1) + [one(10)]    # one frame too late: a new track
    assert len(vp.link_tracks(c)) == 2


def descending_foot(fps, drop_until=0.55, drop=28, n_s=1.0):
    """Lead (left) ankle: goes forward until 0.40 s, then comes down `drop` px until drop_until s, then rests. Leg 200 px."""
    t = np.arange(int(n_s * fps)) / fps
    K = np.zeros((len(t), 17, 2))
    K[:, 15, 0] = 600 * np.clip(t / 0.40, 0, 1)
    K[:, 15, 1] = 400 + drop * np.clip((t - 0.40) / (drop_until - 0.40), 0, 1)
    K[:, 13] = K[:, 15] - [0, 100]
    K[:, 11] = K[:, 15] - [0, 200]
    return K


def test_pitcher_foot_plant_waits_until_the_foot_is_down():
    for fps in (30, 60, 240):
        K = descending_foot(fps)
        rc = int(0.8 * fps)
        assert vp.events(K, fps, "left", rc)["foot_plant"] <= 0.41 * fps + 1  # batters: the old rule
        ev = vp.events(K, fps, "left", rc, "pitch")
        assert abs(ev["foot_plant"] / fps - 0.55) <= 1.01 / fps and "plant_at_wrist_peak" not in ev


def test_pitcher_foot_plant_flags_a_moving_foot_and_survives_gaps():
    K = descending_foot(60, drop_until=0.9, drop=150)
    ev = vp.events(K, 60, "left", 48, "pitch")  # wrist peak at 0.8 s, the foot still coming down
    assert ev["foot_plant"] == 48 and ev["plant_at_wrist_peak"] is True
    K = descending_foot(60)
    K[33:36, 15] = np.nan  # ankle lost just as it lands
    assert 31 <= vp.events(K, 60, "left", 48, "pitch")["foot_plant"] <= 34


def test_shaky_ankle_goes_back_to_the_older_plant_rule():
    K = descending_foot(60) + np.zeros((60, 17, 2))
    K[:, 9] = [300, 200]
    K[:, 9, 0] += 150 / (1 + np.exp(-(np.arange(60) - 48) * 0.8))  # left wrist whips at 0.8 s
    K[:, 10], K[:, 5], K[:, 6], K[:, 7], K[:, 8] = [300, 210], [290, 100], [310, 100], [290, 150], [310, 150]
    K[:, 12], K[:, 14], K[:, 16] = K[:, 11] + 5, K[:, 13] + 5, K[:, 15] + 5
    S = np.ones((60, 17))
    assert vp.analyse(K, S, 60, "pitch")[2]["plant_rule"] == "ankle at rest"
    noisy = K + np.random.default_rng(0).normal(0, 8, K.shape)  # 4 % of the 200 px leg
    Kf, _, info = vp.analyse(noisy, S, 60, "pitch")
    assert info["plant_rule"] == "95 % of the way"
    assert info["events"]["foot_plant"] == vp.events(Kf, 60, info["lead_leg"], info["events"]["release_or_contact"])["foot_plant"]
    assert "plant_rule" not in vp.analyse(noisy, S, 60, "bat")[2]


def test_hidden_throwing_hand_put_on_the_other_hand_is_not_the_peak():
    K, S = np.zeros((60, 17, 2)), np.full((60, 17), 0.9)
    K[:, 13:15, 1], K[:, 15:17, 1] = 50, 100
    K[:, 10, 0] = 60 * np.tanh((np.arange(60) - 40) / 6)
    K[:, 9] = [80, 40]
    bad = K.copy()
    bad[20:24, 10], S[20:24, 10] = K[20:24, 9], 0.35
    assert vp.wrist_peak(bad, 50, "right", "pitch") in (20, 24)
    fixed = vp.hidden_hand(bad, S)
    assert abs(vp.wrist_peak(fixed, 50, "right", "pitch") - 40) <= 1
    np.testing.assert_allclose(fixed[:20], K[:20])
    near = K.copy()
    near[30, 10] += 2  # low score but on the line: kept
    S[30, 10] = 0.35
    assert vp.hidden_hand(near, S)[30, 10, 0] == near[30, 10, 0]
    S[:, 10] = 0.35  # never trusted: left as it is
    np.testing.assert_array_equal(vp.hidden_hand(bad, S), bad)


def test_release_after_the_last_frame_is_held_at_the_end():
    K, S = np.zeros((60, 17, 2)), np.full((60, 17), 0.9)
    K[:, 11:13, 1], K[:, 13:15, 1], K[:, 15:17, 1] = 100, 150, 200
    K[:, 10, 0] = np.r_[np.zeros(55), 20, 60, 120, 200, 300]
    for view in vp.PITCH_VIEWS if hasattr(vp, "PITCH_VIEWS") else ("home", "behind45-arm", "behind"):
        _, A, info = vp.analyse(K, S, 50, "pitch", view)
        assert info["events"]["release_or_contact"] <= 59
        vp.at_events(info["events"], A, 0, 50)


def test_wrists_of_the_3d_model_set_only_the_arm_and_the_peak():
    K, S = np.zeros((60, 17, 2)), np.full((60, 17), 0.9)
    K[:, 11:13, 1], K[:, 13:15, 1], K[:, 15:17, 1] = 100, 150, 200
    good = K.copy()
    good[:, 10, 0] = 60 * np.tanh((np.arange(60) - 40) / 6)
    K[:, 9, 0] = 90 * np.tanh((np.arange(60) - 15) / 3)  # the 2D detector sees the other hand move
    jump = good.copy()
    jump[20:22, 10] += [150, 0]  # arms swapped for two frames
    plain, new = (vp.analyse(K, S, 50, "pitch", "home", w) for w in (None, jump))
    assert plain[2]["active_arm"] == "left" and new[2]["active_arm"] == "right"
    assert "peak_from" not in plain[2] and new[2]["peak_from"] == "wrists of the 3D model"
    assert abs(new[2]["events"]["wrist_peak"] - 40) <= 1
    np.testing.assert_array_equal(plain[0], new[0])  # the skeleton stays the detector's
    np.testing.assert_allclose(vp.drop_jumps(good, 50), good)  # a fast but steady wrist is kept
    lost = np.full_like(good, np.nan)
    assert vp.analyse(K, S, 50, "pitch", "home", lost)[2]["active_arm"] == "left"


def test_diagonally_behind_on_the_arm_side_warns_about_the_release():
    S = np.ones((10, 17))
    says = lambda view: any("0.1-0.15 s off" in w for w in vp.warnings_for(240, S, "pitch", view))
    assert says("behind45-arm") and not says("side-arm")
