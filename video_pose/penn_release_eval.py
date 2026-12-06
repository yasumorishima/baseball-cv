"""video_pose's pitcher release estimate on real broadcast-style video: Penn Action baseball_pitch clips, with the
release frame labelled by Claude (checked first on the OBP 8-camera throw: label_events_claude.py, release passed).

Pre-registered (2026-12-03, written before any Penn label request or score):
  Clips: all 167 Penn Action baseball_pitch sequences (Zhang, Zhu & Derpanis, ICCV 2013; YouTube clips, frames
    <= 480 px). Penn states no frame rate: 30 fps is assumed for video_pose; errors are reported in frames (and ms at 30).
  Labels (`label`): Claude Opus 5.5, effort high, one request per clip with every frame of the clip, numbered,
    cropped to the union of Penn's person boxes +25 % (same crop for all frames), long side 512 px. Same release
    definition as the OBP check (first frame with a gap between ball and fingertips). The reply may say the release
    cannot be judged (null): such clips are excluded and counted. Cost cap $30.
  Scored (`score`), estimate - label, in frames:
    A  detector keypoints (rtmlib balanced, box nearest Penn's box, every frame), video_pose.analyse(view=None)
    B  Penn's human-labelled keypoints instead of the detector (separates the detector from the rule)
    C  as A with the --view release offset where Penn's view label maps to one: back -> behind, front -> home
       (left/right stay raw: arm side vs glove side is unknown)
    0  do-nothing baseline: the middle frame of the clip
  Reported: n, median signed error, median |error|, share within 1 and 2 frames, by Penn view and pooled. Nothing in
  video_pose is changed on these results.
Limits stated with the result: the labels are Claude's (its accuracy on blurred broadcast frames is not known; on
sharp OBP frames it was within 1 frame at 30 and 60 fps), the frame rate is assumed.
Penn Action states no licence: images go to the API only; per-clip labels are kept in the private video-pose-eval;
only aggregates are committed here.

usage: python video_pose/penn_release_eval.py detect --root <dir>/Penn_Action --cache <dir> [--shard i/n]
       python video_pose/penn_release_eval.py label  --root <dir>/Penn_Action --labels <file.json>
       python video_pose/penn_release_eval.py score  --root <dir>/Penn_Action --cache <dir> --labels <file.json> --out <json>
"""
import argparse
import base64
import json
import os
from pathlib import Path

import cv2
import numpy as np

MODEL = "claude-opus-5-5"
PRICE_IN, PRICE_OUT = 4.0 / 1e6, 20.0 / 1e6
COST_CAP = 30.0
FPS = 30.0
VIEW = {"back": "behind", "front": "home"}
PENN2COCO = {1: 6, 2: 5, 3: 8, 4: 7, 5: 10, 6: 9, 7: 12, 8: 11, 9: 14, 10: 13, 11: 16, 12: 15}  # see validate_video_pose_penn.py
TASK = ("Find the RELEASE frame: the first frame in which there is a visible gap between the ball and the pitcher's "
        "fingertips (the ball has left the hand). If the ball is hard to see, use the hand and arm motion to give your "
        "best estimate. If the clip does not contain the release, or it cannot be judged at all, answer null.")
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["frame", "confidence", "notes"],
          "properties": {"frame": {"type": ["integer", "null"]},
                         "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
                         "notes": {"type": "string"}}}


def clips(root):
    from scipy.io import loadmat
    out = []
    for f in sorted((Path(root) / "labels").glob("*.mat")):
        L = loadmat(f)
        if str(L["action"][0]) == "baseball_pitch":
            out.append((f.stem, L))
    return out


def frame(root, sid, i):
    return cv2.imread(str(Path(root) / "frames" / sid / f"{i + 1:06d}.jpg"))


def detect(a):
    from rtmlib import Body
    body = Body(mode="balanced", backend="onnxruntime", device="cpu")
    k, n = (int(x) for x in a.shard.split("/"))
    Path(a.cache).mkdir(parents=True, exist_ok=True)
    for j, (sid, L) in enumerate(clips(a.root)):
        if j % n != k or (Path(a.cache) / f"{sid}.npz").exists():
            continue
        T, BB = int(L["nframes"][0][0]), L["bbox"]
        K, S = np.zeros((T, 17, 2)), np.zeros((T, 17))
        for i in range(T):
            img = frame(a.root, sid, i)
            boxes = np.asarray(body.det_model(img), float).reshape(-1, 4) if img is not None else np.zeros((0, 4))
            if len(boxes) == 0:
                continue
            gb = BB[min(i, len(BB) - 1)]
            b = int(np.argmin(np.linalg.norm((boxes[:, :2] + boxes[:, 2:]) / 2 - (gb[:2] + gb[2:]) / 2, axis=1)))
            kk, ss = body.pose_model(img, bboxes=[boxes[b].tolist()])
            K[i], S[i] = np.asarray(kk)[0], np.asarray(ss)[0]
        np.savez_compressed(Path(a.cache) / f"{sid}.npz", keypoints=K, scores=S)
        print(sid, T, flush=True)


def label(a):
    import anthropic
    client = anthropic.Anthropic(api_key=os.environ.get("SCOREBOOK_API_KEY") or os.environ.get("ANTHROPIC_API_KEY"))
    done = json.loads(Path(a.labels).read_text()) if Path(a.labels).exists() else {}
    cost = sum(v.get("cost_usd", 0) for v in done.values())
    for sid, L in clips(a.root):
        if sid in done:
            continue
        if cost > COST_CAP:
            print("cost cap reached", flush=True)
            break
        T, BB = int(L["nframes"][0][0]), L["bbox"]
        imgs = [frame(a.root, sid, i) for i in range(T)]
        H, W = imgs[0].shape[:2]
        x0, y0 = BB[:, 0].min(), BB[:, 1].min()
        x1, y1 = BB[:, 2].max(), BB[:, 3].max()
        mx, my = 0.25 * (x1 - x0), 0.25 * (y1 - y0)
        x0, y0, x1, y1 = int(max(0, x0 - mx)), int(max(0, y0 - my)), int(min(W, x1 + mx)), int(min(H, y1 + my))
        content = [{"type": "text", "text": f"These are {T} consecutive frames, numbered 0 to {T - 1}, from a video of "
                    f"one baseball pitch (one camera; every frame is cropped the same way). {TASK} Answer with the frame number."}]
        for i, im in enumerate(imgs):
            c = im[y0:y1, x0:x1]
            s = 512 / max(c.shape[:2])
            c = cv2.resize(c, (int(c.shape[1] * s), int(c.shape[0] * s)), interpolation=cv2.INTER_CUBIC)
            ok, buf = cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, 90])
            content += [{"type": "text", "text": f"Frame {i}"},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                     "data": base64.standard_b64encode(buf.tobytes()).decode()}}]
        r = client.beta.messages.create(
            model=MODEL, max_tokens=16000, betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            output_config={"effort": "high", "format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[{"role": "user", "content": content}])
        u = r.usage
        cc = u.input_tokens * PRICE_IN + u.output_tokens * PRICE_OUT
        cost += cc
        rec = {"view": str(L["pose"][0]), "nframes": T, "stop_reason": r.stop_reason, "model_served": r.model,
               "input_tokens": u.input_tokens, "output_tokens": u.output_tokens, "cost_usd": round(cc, 4)}
        text = next((b.text for b in r.content if b.type == "text"), None)
        if r.stop_reason == "end_turn" and text:
            rec.update(json.loads(text))
        done[sid] = rec
        Path(a.labels).write_text(json.dumps(done, indent=1, ensure_ascii=False) + "\n")
        print(sid, rec["view"], T, rec.get("frame"), rec.get("confidence"), f"${cc:.3f} total ${cost:.2f}", flush=True)


def summarise(err):
    e = np.array(err, float)
    if not len(e):
        return None
    return {"n": int(len(e)), "median_frames": float(np.median(e)), "median_abs_frames": float(np.median(np.abs(e))),
            "within_1": round(float(np.mean(np.abs(e) <= 1)), 3), "within_2": round(float(np.mean(np.abs(e) <= 2)), 3),
            "p90_abs_frames": float(np.percentile(np.abs(e), 90))}


def score(a):
    out = score_labels(json.loads(Path(a.labels).read_text()), a.root, a.cache)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


def score_labels(lab, root, cache):
    """video_pose against labels {clip: {"frame": ..}} (also used by penn_second_look_eval.py)."""
    import video_pose as vp
    arms = {k: {} for k in ("A_detector", "B_penn_keypoints", "C_detector_view_offset", "0_middle_frame")}
    excluded = {"claude_null_or_no_reply": 0, "no_estimate": {}}
    for sid, L in clips(root):
        rec = lab.get(sid)
        if rec is None or rec.get("frame") is None:
            excluded["claude_null_or_no_reply"] += 1
            continue
        y, view, T = rec["frame"], str(L["pose"][0]), int(L["nframes"][0][0])
        z = np.load(Path(cache) / f"{sid}.npz")
        G, Sg = np.zeros((T, 17, 2)), np.zeros((T, 17))
        for p, c in PENN2COCO.items():
            G[:, c] = np.c_[L["x"][:T, p], L["y"][:T, p]]
            Sg[:, c] = L["visibility"][:T, p]
        runs = {"A_detector": (z["keypoints"], z["scores"], None), "B_penn_keypoints": (G, Sg, None),
                "C_detector_view_offset": (z["keypoints"], z["scores"], VIEW.get(view))}
        for arm, (K, S, v) in runs.items():
            _, _, info = vp.analyse(K.astype(float), S.astype(float), FPS, "pitch", v)
            e = info["events"].get("release_or_contact")
            if e is None:
                excluded["no_estimate"][arm] = excluded["no_estimate"].get(arm, 0) + 1
                continue
            arms[arm].setdefault(view, []).append(e - y)
        arms["0_middle_frame"].setdefault(view, []).append(T // 2 - y)
    out = {"what": __doc__.split("\n")[0], "fps_assumed": FPS, "labels": "Claude Opus 5.5 (effort high), see docstring",
           "source": "Penn Action, Zhang, Zhu & Derpanis, ICCV 2013 (licence not stated; aggregates only)",
           "excluded": excluded, "arms": {}}
    for arm, byv in arms.items():
        out["arms"][arm] = {"all": summarise(sum(byv.values(), [])), **{v: summarise(e) for v, e in sorted(byv.items())}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["detect", "label", "score"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--cache")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--labels")
    ap.add_argument("--out", default="data/output/video_pose/penn_release_eval.json")
    a = ap.parse_args()
    {"detect": detect, "label": label, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
