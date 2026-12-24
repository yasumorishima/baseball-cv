"""Body surface for the 3D replay: an even, coarse net over the body model's own mesh, moved by the pose of each frame.

The body model is Meta's Momentum Human Rig (MHR, Apache-2.0) inside InstantHMR's mhr-body.onnx (fetched by body3d.py, SAM License).
The person's own body shape is NOT used: its 45 shape numbers are set to 0, so the surface is the model's average body with the
bone lengths and the pose from the video (on the OBP iPhone throw this moves no joint by more than 0.5 cm, 5 frames).
"""
import base64

import numpy as np

import body3d

LEFT_WRIST, RIGHT_WRIST = 62, 41  # rows of the model's own 70 joints
POINTS = 2600


def coarse(v, f, fine=None, n=POINTS):
    """Evenly spaced net over a triangle mesh. v (N, 3), f (F, 3), fine: weight per vertex (2 = points twice as close).
    n points by farthest-point sampling; every vertex goes to the nearest point along the surface; a triangle whose corners
    belong to three points joins these. -> (rows of v, triangles in rows of that list)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    w = np.ones(len(v)) if fine is None else fine
    at, d = [0], np.linalg.norm(v - v[0], axis=1) * w
    while len(at) < min(n, len(v)):
        i = int(d.argmax())
        at.append(i)
        d = np.minimum(d, np.linalg.norm(v - v[i], axis=1) * w)
    at = np.sort(at)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.unique(np.sort(e, 1), axis=0)
    g = coo_matrix((np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1), (e[:, 0], e[:, 1])), (len(v),) * 2).tocsr()
    source = dijkstra(g, False, indices=at, min_only=True, return_predecessors=True)[2]
    t = np.searchsorted(at, source)[f]
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 2] != t[:, 0])]
    return at, t[np.unique(np.sort(t, 1), axis=0, return_index=True)[1]]


def part_of(v, J, bones, chosen):
    """True where the nearest bone (pairs of rows of J) of a point is one of `chosen`."""
    d = []
    for a, b in bones:
        u = J[b] - J[a]
        t = np.clip((v - J[a]) @ u / (u @ u), 0, 1)
        d.append(np.linalg.norm(v - J[a] - t[:, None] * u, axis=1))
    return np.isin(np.argmin(d, 0), [bones.index(c) for c in chosen])


class Surface:
    def __init__(self, arm=None):
        import onnxruntime as ort
        self.net = ort.InferenceSession(str(body3d.fetch() / "mhr-body.onnx"), providers=["CPUExecutionProvider"])
        faces = np.frombuffer(base64.b64decode(self.net.get_modelmeta().custom_metadata_map["mesh_faces"]), "<i4").reshape(-1, 3)
        J, v = self._run(np.zeros((1, 204)))
        J, v = J[0], v[0]
        wrist = np.minimum(np.linalg.norm(v - J[LEFT_WRIST], axis=1), np.linalg.norm(v - J[RIGHT_WRIST], axis=1))
        fine = np.where(wrist < 0.2, 2.2, np.where(np.linalg.norm(v - J[0], axis=1) < 0.22, 1.5, 1.0))
        self.rows, self.faces = coarse(v, faces, fine)
        self.arm = np.zeros(len(self.rows), bool)
        if arm:  # the throwing arm, drawn in its own colour
            L, R = (5, 7, LEFT_WRIST), (6, 8, RIGHT_WRIST)
            hands = [2 * J[s[2]] - J[s[1]] for s in (L, R)]  # as far beyond the wrist as the elbow is before it
            J = np.vstack([J, hands])
            arms = [[(s[0], s[1]), (s[1], s[2]), (s[2], 70 + k)] for k, s in enumerate((L, R))]
            rest = [(0, 5), (0, 6), (5, 6), (5, 9), (6, 10), (9, 11), (10, 12), (11, 13), (12, 14)]
            self.arm = part_of(v[self.rows], J, arms[0] + arms[1] + rest, arms[0] if arm == "left" else arms[1])

    def _run(self, p):
        return self.net.run(["joints_3d", "vertices"], {"mhr_params": np.float32(p), "shape_params": np.zeros((len(p), 45), np.float32)})

    def __call__(self, pose):
        """pose: (T, 207) from body3d.Body3D.solve -> (T, points, 3) in metres, camera axes; NaN where the person is not seen."""
        out = np.full((len(pose), len(self.rows), 3), np.nan)
        for i in np.flatnonzero(np.isfinite(pose).all(1)):
            out[i] = self._run(pose[i:i + 1, :204])[1][0][self.rows] + pose[i, 204:]
        return out


def pack(V, rows, every):
    """Page data: positions of `every`-th frame and of the event rows (`rows`), in mm as 16-bit integers, base64. Frames in
    between are drawn by interpolation."""
    seen = np.flatnonzero(np.isfinite(V).all((1, 2)))
    if not len(seen):
        return None
    keys = np.array(sorted({int(r) for r in rows} | set(range(int(seen[0]), int(seen[-1]) + 1, every)) | {int(seen[-1])}))
    keys = keys[np.isin(keys, seen)]
    mm = np.round(V[keys] * 1000)
    if np.abs(mm).max() > 32767:
        raise SystemExit("body surface more than 32 m from the back foot: the 3D body is not usable")
    return {"keys": keys.tolist(), "xyz": base64.b64encode(mm.astype("<i2").tobytes()).decode()}
