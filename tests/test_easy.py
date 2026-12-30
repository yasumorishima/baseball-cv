"""easy.py: finding the throw in a clip and the plain-Japanese notes (no model, no video)."""
import json
from pathlib import Path

import numpy as np

import easy


def clip(fps, peaks, length=12.0):
    """Keypoints of a still person whose right wrist swings fast around the times in `peaks` {t: px}."""
    t = np.arange(int(length * fps)) / fps
    K, S = np.zeros((len(t), 17, 2)), np.ones((len(t), 17))
    for p, size in peaks.items():
        K[:, 10, 0] += size * np.tanh((t - p) / 0.05)
    return K, S


def test_finds_the_fastest_throw_first_and_lists_the_others():
    K, S = clip(15, {3.0: 200, 8.0: 300, 10.8: 40})
    times = easy.moves(easy.wrist_speed(K, S, 15), 15)
    assert len(times) == 2 and abs(times[0] - 8.0) < 0.15 and abs(times[1] - 3.0) < 0.15


def test_nobody_moving_gives_nothing():
    K, S = clip(15, {})
    assert easy.moves(easy.wrist_speed(K, S, 15), 15) == []


def test_window_stays_in_the_clip_and_follows_slow_motion():
    assert easy.window(1.0, 3.0) == (0.0, 1.8)
    assert easy.window(5.0, 5.2) == (3.0, 5.2)
    assert easy.window(3.0, 5.0, slow=8) == (8.0, 30.4)  # filmed at 240, saved at 30: 8 file seconds per real second


def summary(**k):
    return {"mode": "pitch", "fps": 240.0, "frames": 600, "frames_without_person": 0, "active_arm": "right", "view": "side-arm",
            "events": {"foot_plant": 400, "release_or_contact": 440}, "ball": {"found": True}, "body3d": {"camera_tilt_deg": 0.0}, **k}


def test_notes_only_when_something_is_wrong():
    assert easy.notes(summary(), "right") == []
    assert "腕を右と間違え" in easy.notes(summary(), "left")[0]
    assert any("--fps 240" in n for n in easy.notes(summary(fps=30.0), "right"))
    assert any("ボールが見つから" in n for n in easy.notes(summary(ball={"found": False}), "right"))


def test_notebook_uses_options_that_exist():
    nb = json.loads((Path(easy.HERE) / "phone_replay.ipynb").read_text(encoding="utf-8"))
    code = "".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    source = Path(easy.__file__).read_text(encoding="utf-8")
    for o in ("--no-open", "--out", "--height", "--swing", "--arm", "--see", "--fps", "--tilt", "--at"):
        assert f'"{o}"' in code and f'"{o}"' in source
