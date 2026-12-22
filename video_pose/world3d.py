"""Put the 3D body of body3d.py on the ground: true vertical, target direction, real size, feet that do not slide.

Raw model joints float (depth from one camera is noisy: on the OBP throw the planted foot wandered 0.2-0.9 m) and are about
10 % too small. So the standing foot is held still (back foot until foot plant, front foot after it) and the size is
set from the person's height when given. World axes: x = toward the target, y = up, z = to the right when facing the target (metres);
origin = the ground under the back ankle at foot plant. The back foot's drag before the plant is therefore not shown.
"""
import numpy as np

import body3d

LEG_OF_HEIGHT = 0.491  # hip-to-ankle joint length / body height (Winter, Biomechanics and Motor Control: 0.245 + 0.246)
ANKLE_HEIGHT = 0.08    # ankle joint above the ground when standing


def leg_length(J):
    seg = [np.linalg.norm(J[:, a] - J[:, b], axis=1) for a, b in ((11, 13), (13, 15), (12, 14), (14, 16))]
    return float(np.nanmedian(seg[0] + seg[1]) + np.nanmedian(seg[2] + seg[3])) / 2


def to_world(J, up, lead, plant, end, height_m=None):
    """J: (T, N, 3) smoothed joints, camera axes, COCO order first. lead = 'left' / 'right' front leg, plant / end = foot-plant
    and release (contact) rows. Returns (T, N, 3) world joints and the scale used, or (None, scale) if the direction is unseen."""
    scale = 1.0 if height_m is None else LEG_OF_HEIGHT * height_m / leg_length(J)
    d = body3d.target_direction(J, up, "right" if lead == "left" else "left", end)
    if d is None or plant is None:
        return None, scale
    side = np.cross(d, up)
    W = np.stack([J @ d, J @ up, J @ side], -1) * scale
    back, front = (16, 15) if lead == "left" else (15, 16)
    root = W[:, back].copy()
    step = W[plant, front] - W[plant, back]
    step[1] = 0.0  # both feet on the same ground
    root[plant:] = W[plant:, front] - step
    return W - root[:, None] + [0, ANKLE_HEIGHT, 0], scale


def measures(W, fps, lead, plant, end):
    """Stride (ankle to ankle along the ground at foot plant), leg length, hip speed toward the target (peak up to `end`),
    height of the throwing wrist at `end`; metres and m/s."""
    back, front = (16, 15) if lead == "left" else (15, 16)
    hip = (W[:, 11] + W[:, 12]) / 2
    v = np.gradient(hip[:, 0]) * fps
    s = W[plant, front] - W[plant, back]
    return {"stride_m": float(np.hypot(s[0], s[2])), "leg_m": leg_length(W), "hip_speed_max_m_s": float(np.nanmax(v[:end + 1])),
            "wrist_height_m": float(W[end, 10 if lead == "left" else 9, 1])}
