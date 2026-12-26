"""3D body from one camera for video_pose.py --body3d: the elbow and the trunk, which 2D image angles measure badly.

Model: InstantHMR "medium" with its kinematic fit on 2 crops (arXiv 2611.09195, 2026-11): one video frame + the person's
box -> 3D joints in metres, camera axes (x right, y down, z forward). Runs on a CPU, about 0.4 s per frame per core.
Weights (96 MB) are fetched once from huggingface.co and sha256-checked; SAM License, the medium model non-commercial only.
Pre- and post-processing follow instanthmr/inference.py (Apache-2.0, github.com/Naturalpad-studio/InstantHMR commit 6b187ea).
Tested on one throw seen by 8 cameras: github.com/yasumorishima/pitching-pose-one-camera (PLAN_A3I.md) for the model alone,
validate_body3d_obp.py for this tool on 30 / 60 fps clips made from it. The knee is NOT reported in 3D: it was not better there.
"""
import hashlib
import math
import os
from pathlib import Path

import numpy as np

HF = "https://huggingface.co/momolesang/InstantHMR/resolve/fcde80ffe1181c946ef99251484c80083e8faede/"
FILES = {"instanthmr-medium-fit2.onnx": "47bc5b64616bb5993f579be6f92a8ed37b79ee0b0dcf4848d4922f4be43d33f3",
         "mhr-body.onnx": "eca2224d724f91b9e4f4bd7c86f6eafc74ab59ff0494bfb462e375cd04dac0fb"}
# model joint -> row of the output: COCO 0-16 as in video_pose.py, then the feet (17-19 left big toe, small toe, heel; 20-22 right)
N_JOINTS = 23
MODEL_TO_COCO = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 15: 17, 16: 18, 17: 19, 18: 20, 19: 21, 20: 22, 5: 5, 6: 6, 7: 7, 8: 8, 62: 9, 41: 10, 9: 11, 10: 12, 11: 13, 12: 14, 13: 15, 14: 16}
BOX_SCALE, CROP_EXPAND, FOCAL_DIAG = 1 / 0.866, 1.2, 1.05  # InstantHMR's constants


def fetch(cache=Path.home() / ".cache" / "video_pose"):
    import urllib.request
    cache.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        f = cache / name
        if not f.exists():
            part = f.with_suffix(".part")
            urllib.request.urlretrieve(HF + name, part)
            part.rename(f)
        if hashlib.sha256(f.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"{f}: sha256 differs from the pinned value; delete it and retry")
    return cache


def crop(rgb, box, scale, focal, size):
    """Square crop (uint8), its camera-aware condition vector and its pixel square."""
    import cv2
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = box
    cx, cy, s = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1) * scale
    cond = [math.atan((cx - w / 2) / focal), math.atan((cy - h / 2) / focal), s / focal]
    side = s * CROP_EXPAND
    ix1, iy1 = math.floor(cx - side / 2), math.floor(cy - side / 2)
    ix2, iy2 = math.ceil(cx + side / 2), math.ceil(cy + side / 2)
    sx, sy = (ix2 - ix1) / size, (iy2 - iy1) / size
    m = np.array([[sx, 0, ix1 + 0.5 * sx - 0.5], [0, sy, iy1 + 0.5 * sy - 0.5]])
    img = cv2.warpAffine(rgb, m, (size, size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    return img, np.float32(cond), np.float32([ix1, iy1, ix2 - ix1, iy2 - iy1])


class Body3D:
    def __init__(self):
        import onnxruntime as ort
        root = fetch()
        o = ort.SessionOptions()
        o.intra_op_num_threads = 1  # frames run in parallel threads instead
        self.net, self.body = (ort.InferenceSession(str(root / f), o, providers=["CPUExecutionProvider"]) for f in FILES)
        meta = self.net.get_modelmeta().custom_metadata_map
        self.size, self.scales = int(meta.get("image_size", 288)), [float(v) for v in meta["crop_scales"].split(",")]

    def __call__(self, bgr, box):
        """(N_JOINTS, 3) joints in metres, camera axes."""
        return self.solve(bgr, box)[0]

    def solve(self, bgr, box):
        """Joints as above, and the pose that mesh3d.py needs to draw a body surface: 204 body-model parameters + place (m)."""
        rgb = bgr[..., ::-1].copy()
        h, w = rgb.shape[:2]
        box = np.asarray(box, float)
        focal, mid, half = FOCAL_DIAG * math.hypot(h, w), (box[:2] + box[2:]) / 2, (box[2:] - box[:2]) / 2 * BOX_SCALE
        im, cond, sq = zip(*(crop(rgb, np.r_[mid - half, mid + half], s, focal, self.size) for s in self.scales))
        p, s, t = self.net.run(["mhr_params", "shape_params", "cam_trans"], {
            "image": np.stack(im), "cliff_cond": np.stack(cond), "crop_box": np.stack(sq),
            "cam": np.float32([[focal, w / 2, h / 2]])})
        x = self.body.run(["joints_3d"], {"mhr_params": p, "shape_params": s})[0][0] + t[0]
        out = np.full((N_JOINTS, 3), np.nan)
        out[list(MODEL_TO_COCO.values())] = x[list(MODEL_TO_COCO)]
        return out, np.r_[p[0], t[0]]


def estimate(images, boxes, workers=None, model=None, pose=None):
    """images: iterable of BGR frames; boxes: one box per frame, None where the person is not seen. -> (T, N_JOINTS, 3).
    pose: an array (T, 207) to be filled with Body3D.solve's second value."""
    from concurrent.futures import ThreadPoolExecutor
    model = model or Body3D()
    workers = workers or os.cpu_count() or 1
    out, batch = np.full((len(boxes), N_JOINTS, 3), np.nan), []
    with ThreadPoolExecutor(workers) as ex:
        def flush():  # a few frames at a time, so that a long clip is never held in memory
            for i, r in ex.map(lambda b: (b[0], model(b[1], b[2]) if pose is None else model.solve(b[1], b[2])), batch):
                if pose is None:
                    out[i] = r
                else:
                    out[i], pose[i] = r
            batch.clear()
        for i, (img, box) in enumerate(zip(images, boxes)):
            if box is not None:
                batch.append((i, img, box))
            if len(batch) >= 4 * workers:
                flush()
        flush()
    return out


def project(J, W, H):
    """Image positions (pixels) of 3D joints (camera axes) in a W x H picture, with the camera the model assumes."""
    f = FOCAL_DIAG * math.hypot(W, H)
    return J[..., :2] / J[..., 2:] * f + np.array([W / 2, H / 2])


# ---------------- angles ----------------
def up_vector(tilt_deg=0.0):
    """True vertical in camera axes for a camera pointing `tilt_deg` below the horizon (negative = above), no roll."""
    t = math.radians(tilt_deg)
    return np.array([0.0, -math.cos(t), -math.sin(t)])


def trunk_axis(J):
    return (J[:, 5] + J[:, 6]) / 2 - (J[:, 11] + J[:, 12]) / 2


def target_direction(J, up, arm, end=None):
    """Horizontal unit vector back ankle -> front ankle where the ankles first come within 5 % of their largest distance on
    the ground up to row `end` (release), i.e. around the landing. The largest distance itself can come after the back foot has left the
    ground and swung round: 25 deg off on the OBP iPhone clip (seen 2026-12-22 because the ball showed the real direction). The foot-plant estimate was used first: from behind it comes late and the direction was wrong
    (validate_body3d_obp.py, first run); this rule was chosen on the development cameras 17 and 21. None if not seen."""
    back, front = (15, 16) if arm == "left" else (16, 15)
    d = J[:, front] - J[:, back]
    d = d - (d @ up)[:, None] * up
    n = np.linalg.norm(d, axis=1)[:None if end is None else end + 1]
    if not np.isfinite(n).any() or np.nanmax(n) == 0:
        return None
    i = int(np.flatnonzero(n >= 0.95 * np.nanmax(n))[0])
    return d[i] / n[i]


def angles3d(J, up, arm=None, end=None):
    """J: (T, 17+, 3) smoothed joints. Series in degrees: elbow flexion (0 = straight), trunk lean = trunk axis against
    the vertical in any direction, and for a pitcher (arm = 'left' / 'right', end = release row) the trunk's
    forward tilt: + = toward the target (target_direction)."""
    def ang(u, v):
        c = np.sum(u * v, -1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1))
        return np.degrees(np.arccos(np.clip(c, -1, 1)))
    ax = trunk_axis(J)
    out = {"elbow_flexion_3d_left": ang(J[:, 7] - J[:, 5], J[:, 9] - J[:, 7]),
           "elbow_flexion_3d_right": ang(J[:, 8] - J[:, 6], J[:, 10] - J[:, 8]),
           "trunk_lean_3d": ang(ax, up)}
    if arm is not None:
        out["trunk_forward_tilt_3d"] = np.full(len(J), np.nan)
        d = target_direction(J, up, arm, end)
        if d is not None:
            out["trunk_forward_tilt_3d"] = np.degrees(np.arctan2(ax @ d, ax @ up))
    return out


def draw3d(J, up, i, arm, label, edges, size=480):
    """Lines only: the 3D body of row i as the camera sees it (left) and from 90 degrees to the side (right)."""
    import cv2
    img = np.full((size, 2 * size, 3), 24, np.uint8)
    red = {(5, 7), (7, 9)} if arm == "left" else {(6, 8), (8, 10)} if arm == "right" else set()
    fwd = np.array([0.0, 0, 1]) - up[2] * up
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up)  # camera right, for y down / z forward axes
    P = J[i] - (J[i, 11] + J[i, 12]) / 2
    for k, (h, name) in enumerate(((right, "camera side"), (fwd, "from 90 deg"))):
        q = np.stack([k * size + size / 2 + P @ h * size / 2.6, size * 0.52 - P @ up * size / 2.6], 1)
        for a, b in edges:
            if min(a, b) >= 5 and np.isfinite(q[[a, b]]).all():
                cv2.line(img, tuple(map(int, q[a])), tuple(map(int, q[b])),
                         (60, 60, 255) if (a, b) in red else (80, 230, 80), 3, cv2.LINE_AA)
        cv2.putText(img, name, (k * size + 10, size - 12), 0, 0.5, (150, 150, 150), 1, cv2.LINE_AA)
    cv2.putText(img, label, (10, 24), 0, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
    return img
