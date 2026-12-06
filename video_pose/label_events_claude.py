"""Can Claude label pitching events from video frames? Checked on the OBP 8-camera throw, where the answer is known.

Pre-registered (2026-12-03, written before any API call):
  Truth: release = source frame 975 (first frame with a gap between ball and fingertips, cameras 17 / 21 by eye,
    pitching-pose-one-camera PLAN.md); foot plant = 861 (Theia3D foot-flat rule). Both 0-based decoder indices at 360 fps.
  Cases: 8 cameras x {30, 60, 120} fps x {release, plant} = 48 requests, one each. Frames are decimated from the 360 fps
    video with a seeded random phase; a 0.5 s window starts 0.15-0.35 s (seeded) before the truth, so the event is
    never at a fixed place. The truth in a case = the first window frame at or after the true source frame.
  Crop: the pitcher's box over the window (rtmlib boxes in results/kp2d), +15 %, the same crop for every frame,
    long side 640 px. Frames are numbered 0..N-1 in the request text.
  Model: claude-opus-5-5, effort high, adaptive thinking, JSON output {frame, confidence, notes}; one request per case.
  Decision: Claude is used as a labeller for an event only if, at 60 fps, the median |error| over the 8 cameras is
    <= 1 frame AND no camera is off by more than 3 frames. 30 and 120 fps are reported, not used for the decision.
  Cost cap: stop when the running cost passes $15 (Opus 5.5: $4 / $20 per million input / output tokens).
Images go to the API only; nothing with the athlete's pixels is saved or committed. Replies (numbers and notes) are
saved under data/output/video_pose/ (derived from OpenBiomechanics Project data: CC BY-NC-SA 4.0).

usage: python video_pose/label_events_claude.py --videos <pitching-pose-one-camera>/work/videos --kp2d <...>/results/kp2d
       [--out data/output/video_pose/claude_labeller_obp.json] [--dry-run]
The API key is read from SCOREBOOK_API_KEY (cloud environment) or ANTHROPIC_API_KEY.
"""
import argparse
import base64
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

SRC_FPS = 360
TRUTH = {"release": 975, "plant": 861}
CAMS = [15, 16, 17, 18, 19, 20, 21, 22]
FPS = [30, 60, 120]
MODEL = "claude-opus-5-5"
PRICE_IN, PRICE_OUT = 4.0 / 1e6, 20.0 / 1e6
COST_CAP = 15.0
WINDOW_S = 0.5
TASK = {
    "release": "Find the RELEASE frame: the first frame in which there is a visible gap between the ball and the "
               "pitcher's fingertips (the ball has left the hand). If the ball is hard to see, use the hand and "
               "arm motion to give your best estimate.",
    "plant": "Find the FOOT PLANT frame: the first frame in which the pitcher's lead (stride) foot is flat on the "
             "ground and has stopped moving (heel and toe both down).",
}
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["frame", "confidence", "notes"],
          "properties": {"frame": {"type": "integer"}, "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
                         "notes": {"type": "string"}}}


def case_frames(event, fps, rng):
    """Source frame indices of the window and the index (in the window) of the truth."""
    step = SRC_FPS // fps
    phase = int(rng.integers(step))
    start = TRUTH[event] - int(round(rng.uniform(0.15, 0.35) * SRC_FPS))
    s0 = start + (phase - start) % step
    src = list(range(s0, start + int(WINDOW_S * SRC_FPS), step))
    truth = next(i for i, s in enumerate(src) if s >= TRUTH[event])
    return src, truth


def crop_box(kp, src, W, H):
    frames = list(kp["frames"])
    boxes = np.array([kp["box"][frames.index(min(frames, key=lambda f: abs(f - s)))] for s in src])
    x0, y0 = boxes[:, 0].min(), boxes[:, 1].min()
    x1, y1 = boxes[:, 2].max(), boxes[:, 3].max()
    mx, my = 0.15 * (x1 - x0), 0.15 * (y1 - y0)
    return int(max(0, x0 - mx)), int(max(0, y0 - my)), int(min(W, x1 + mx)), int(min(H, y1 + my))


def read_frames(video, src, kp):
    cap = cv2.VideoCapture(str(video))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    x0, y0, x1, y1 = crop_box(kp, src, W, H)
    want, out, i = set(src), {}, 0
    while i <= max(src):
        ok, fr = cap.read()
        if not ok:
            break
        if i in want:
            c = fr[y0:y1, x0:x1]
            s = 640 / max(c.shape[:2])
            out[i] = cv2.resize(c, (int(c.shape[1] * s), int(c.shape[0] * s)), interpolation=cv2.INTER_AREA)
        i += 1
    cap.release()
    return [out[s] for s in src]


def request(client, event, fps, imgs):
    content = [{"type": "text", "text": f"These are {len(imgs)} consecutive frames, numbered 0 to {len(imgs) - 1}, "
                f"from a video of one baseball pitch filmed at {fps} frames per second (one fixed camera; every frame "
                f"is cropped the same way). {TASK[event]} Answer with the frame number."}]
    for i, im in enumerate(imgs):
        ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90])
        content += [{"type": "text", "text": f"Frame {i}"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                 "data": base64.standard_b64encode(buf.tobytes()).decode()}}]
    return client.beta.messages.create(
        model=MODEL, max_tokens=16000, betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        output_config={"effort": "high", "format": {"type": "json_schema", "schema": SCHEMA}},
        messages=[{"role": "user", "content": content}])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--kp2d", required=True)
    ap.add_argument("--out", default="data/output/video_pose/claude_labeller_obp.json")
    ap.add_argument("--dry-run", action="store_true", help="build the cases and frames, no API call")
    a = ap.parse_args()
    rng = np.random.default_rng(20261203)
    cases = [(c, f, e) for c in CAMS for f in FPS for e in ("release", "plant")]
    plan = {k: case_frames(k[2], k[1], rng) for k in cases}
    client = None
    if not a.dry_run:
        import anthropic
        client = anthropic.Anthropic(api_key=os.environ.get("SCOREBOOK_API_KEY") or os.environ.get("ANTHROPIC_API_KEY"))
    out = {"what": __doc__.split("\n")[0], "model": MODEL, "effort": "high", "truth_source_frames": TRUTH,
           "licence": "derived from OpenBiomechanics Project data, CC BY-NC-SA 4.0", "cases": []}
    cost = 0.0
    for c, f, e in cases:
        src, truth = plan[(c, f, e)]
        kp = np.load(Path(a.kp2d) / f"cam{c}.npz")
        imgs = read_frames(Path(a.videos) / f"cam{c}.mp4", src, kp)
        rec = {"camera": c, "fps": f, "event": e, "n_frames": len(src), "first_source_frame": src[0],
               "truth_index": truth}
        if a.dry_run:
            rec["image_size"] = list(imgs[0].shape[:2])
        else:
            if cost > COST_CAP:
                rec["skipped"] = "cost cap"
                out["cases"].append(rec)
                continue
            t0 = time.time()
            r = request(client, e, f, imgs)
            u = r.usage
            cc = u.input_tokens * PRICE_IN + u.output_tokens * PRICE_OUT
            cost += cc
            rec.update(stop_reason=r.stop_reason, model_served=r.model, input_tokens=u.input_tokens,
                       output_tokens=u.output_tokens, cost_usd=round(cc, 4), seconds=round(time.time() - t0, 1))
            text = next((b.text for b in r.content if b.type == "text"), None)
            if r.stop_reason == "end_turn" and text:
                ans = json.loads(text)
                rec.update(answer=ans["frame"], confidence=ans["confidence"], notes=ans["notes"],
                           error_frames=ans["frame"] - truth)
            print(f"cam{c} {f:3d}fps {e:7s} n={len(src):2d} truth {truth:2d} answer {rec.get('answer')} "
                  f"err {rec.get('error_frames')} ({rec.get('confidence')}) ${cc:.3f} total ${cost:.2f}", flush=True)
        out["cases"].append(rec)
    if a.dry_run:
        for r in out["cases"][:6]:
            print(r)
        print(len(out["cases"]), "cases")
        return
    summ = {}
    for e in ("release", "plant"):
        for f in FPS:
            err = [r["error_frames"] for r in out["cases"] if r["event"] == e and r["fps"] == f and "error_frames" in r]
            if err:
                summ[f"{e} {f}fps"] = {"n": len(err), "median_abs": float(np.median(np.abs(err))),
                                       "max_abs": int(np.max(np.abs(err))), "signed": err}
    dec = {e: (lambda s: s is not None and s["n"] == 8 and s["median_abs"] <= 1 and s["max_abs"] <= 3)(summ.get(f"{e} 60fps"))
           for e in ("release", "plant")}
    out.update(summary=summ, decision_usable_at_60fps=dec, total_cost_usd=round(cost, 3))
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(summ, indent=1), "\ndecision", dec, f"\ntotal ${cost:.2f}")


if __name__ == "__main__":
    main()
