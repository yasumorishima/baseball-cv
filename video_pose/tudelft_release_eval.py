"""video_pose's pitcher release estimate on real 240 Hz lab video with a ball: TU Delft fastball pitching dataset
(4TU.ResearchData, DOI 10.4121/17021966, CC BY-NC 4.0; Kinematics.zip, "video data of 15 fastball pitches of 11
pitchers sampled at 240Hz"; files are saved at 25 fps, so every rule runs with --fps 240).

Pre-registered (2026-12-03, written before any label request or score on these clips):
  Looked at before writing this (excluded from the sample): pp01_video_fb_01_fc (out of focus, front view; video_pose
    run on it), pp04_video_fb_01_fc (frames 1018-1125 by eye: sharp, side view, ball near the hand ~1045-1048), the
    ends of pp03 fb_01/02 _crop, and a coarse 8-frame strip of fb_01 of every pitcher (views: pp02-04 side-on in one
    lab, pp05-11 front three-quarter in another lab, other people in the background; pp09 fb_01 has only 321 frames).
  Sample (`sample`): pitchers pp02-pp11 (pp01 out: out of focus), files *_fc.mp4 only (no _crop / _Check_Cut copies),
    pp04_video_fb_01 removed; 2 files per pitcher drawn with numpy default_rng(20261207) from the sorted list = 20 clips.
  Labels, Claude Opus 5.5 (effort high), never shown any video_pose output:
    `coarse`: 48 evenly spaced whole frames (long side 480 px, numbered by file frame) -> the shown frame closest to
      the release, or null (no throw / not judgeable: the clip is excluded and counted).
    `detect`: video_pose.py --mode pitch --fps 240 (no --view, balanced model) on file frames coarse-360 .. coarse+120
      (1.5 s before, 0.5 s after at 240 Hz), i.e. a clip trimmed around the throw as a user would.
    `fine`: 72 consecutive file frames centred on the coarse frame, cropped to the union of the detected person's
      keypoints (score >= 0.3) over those frames +25 %, long side 768 px -> release = first frame with a visible gap between ball and
      fingertips (the same definition as label_events_claude.py / penn_release_eval.py), or null. A label within 3
      frames of the window's edge is flagged (coarse step missed) and still scored; no request is repeated.
    Cost cap $15 for both stages together.
  Scored (`score`), estimate - label in ms at 240 Hz: video_pose's release (wrist-speed peak, no --view) vs the fine
    label; n, median signed error, p10-p90, share within 1 / 3 / 10 frames (4.2 / 12.5 / 41.7 ms), pooled and by
    setup (side lab pp02-04, front three-quarter lab pp05-11). Nothing in video_pose is changed on these results.
Limits stated with the result: labels are Claude's (not a person's); 10 amateur pitchers, two labs, two views;
240 Hz frames from a camera with a short exposure, unlike a 30 fps phone video.
Images go to the API only; nothing with a person's pixels is committed. Per-clip numbers and aggregates go to
data/output/video_pose/tudelft_release_eval.json (CC BY-NC 4.0 source; attribution in DATA_SOURCES.md).

usage: python video_pose/tudelft_release_eval.py sample|coarse|detect|fine|score --work <dir>
"""
import argparse
import base64
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

URL = "https://data.4tu.nl/file/c9b20867-ecb0-4f4f-9d98-63ce487b3df4/fdc8a114-f845-4a9f-aad6-e8d8aa7c1235"
MODEL = "claude-opus-5-5"
PRICE_IN, PRICE_OUT = 4.0 / 1e6, 20.0 / 1e6
COST_CAP = 15.0
REAL_FPS, FILE_FPS = 240.0, 25.0
SEED = 20261207
LOOKED_AT = {"pp04_video_fb_01_fc.mp4"}
TASK = ("Find the RELEASE frame: the first frame in which there is a visible gap between the ball and the pitcher's "
        "fingertips (the ball has left the hand). If the ball is hard to see, use the hand and arm motion to give your "
        "best estimate. If the frames do not contain the release, or it cannot be judged at all, answer null.")
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["frame", "confidence", "notes"],
          "properties": {"frame": {"type": ["integer", "null"]},
                         "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
                         "notes": {"type": "string"}}}


def jload(p, default):
    return json.loads(Path(p).read_text()) if Path(p).exists() else default


def jsave(p, obj):
    Path(p).write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n")


def sample(a):
    from remotezip import RemoteZip
    z = RemoteZip(URL)
    names = sorted(i.filename for i in z.infolist() if i.filename.endswith("_fc.mp4")
                   and not i.filename.split("/")[-1].startswith("._"))
    rng = np.random.default_rng(SEED)
    out = []
    for p in range(2, 12):
        c = [n for n in names if f"/pp{p:02d}/" in n and n.split("/")[-1] not in LOOKED_AT]
        out += [c[i] for i in sorted(rng.choice(len(c), 2, replace=False))]
    for n in out:
        if not (Path(a.work) / n).exists():
            z.extract(n, a.work)
    jsave(Path(a.work) / "sample.json", out)
    print("\n".join(out))


def frames(path, want):
    """Sequential decode (no seek); returns {index: image} for the wanted file frames and the frame count."""
    want, got, cap, i = set(want), {}, cv2.VideoCapture(str(path)), 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i in want:
            got[i] = f
        i += 1
    return got, i


def img_block(im, long_side):
    s = long_side / max(im.shape[:2])
    im = cv2.resize(im, (int(im.shape[1] * s), int(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                        "data": base64.standard_b64encode(buf.tobytes()).decode()}}


def ask(client, content):
    r = client.beta.messages.create(
        model=MODEL, max_tokens=16000, betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        output_config={"effort": "high", "format": {"type": "json_schema", "schema": SCHEMA}},
        messages=[{"role": "user", "content": content}])
    u = r.usage
    rec = {"stop_reason": r.stop_reason, "model_served": r.model, "input_tokens": u.input_tokens,
           "output_tokens": u.output_tokens, "cost_usd": round(u.input_tokens * PRICE_IN + u.output_tokens * PRICE_OUT, 4)}
    text = next((b.text for b in r.content if b.type == "text"), None)
    if r.stop_reason == "end_turn" and text:
        rec.update(json.loads(text))
    return rec


def spent(work):
    return sum(v.get("cost_usd", 0) for f in ("coarse.json", "fine.json") for v in jload(Path(work) / f, {}).values())


def client():
    import anthropic
    return anthropic.Anthropic(api_key=os.environ.get("SCOREBOOK_API_KEY") or os.environ.get("ANTHROPIC_API_KEY"))


def coarse(a):
    W, cl = Path(a.work), client()
    done = jload(W / "coarse.json", {})
    for n in jload(W / "sample.json", []):
        if n in done:
            continue
        if spent(W) > COST_CAP:
            sys.exit("cost cap reached")
        _, N = frames(W / n, [])
        idx = np.linspace(0, N - 1, 48).round().astype(int).tolist()
        got, _ = frames(W / n, idx)
        content = [{"type": "text", "text": f"These are 48 frames, evenly spaced over a whole video of one baseball pitch "
                    f"(one fixed camera, 240 Hz slow motion; the number is the frame index in the file). Which of the "
                    f"shown frames is closest to the moment the ball leaves the pitcher's hand? Answer with that frame "
                    f"number, or null if the video contains no throw."}]
        for i in idx:
            content += [{"type": "text", "text": f"Frame {i}"}, img_block(got[i], 480)]
        rec = ask(cl, content)
        rec.update(nframes=N, shown=idx)
        done[n] = rec
        jsave(W / "coarse.json", done)
        print(n.split("/")[-1], N, rec.get("frame"), rec.get("confidence"), f"${rec['cost_usd']:.3f} total ${spent(W):.2f}",
              flush=True)


def detect(a):
    W = Path(a.work)
    for n, rec in jload(W / "coarse.json", {}).items():
        c, out = rec.get("frame"), W / "vp" / Path(n).stem
        if c is None or (out / "summary.json").exists():
            continue
        s, e = max(0, c - 360) / FILE_FPS, (c + 120) / FILE_FPS
        subprocess.run([sys.executable, str(Path(__file__).with_name("video_pose.py")), "--input", str(W / n),
                        "--mode", "pitch", "--fps", str(REAL_FPS), "--start", f"{s:.3f}", "--end", f"{e:.3f}",
                        "--out", str(out)], check=True, stdout=subprocess.DEVNULL)
        print(Path(n).name, "done", flush=True)


def fine(a):
    W, cl = Path(a.work), client()
    done = jload(W / "fine.json", {})
    for n, rec in jload(W / "coarse.json", {}).items():
        c = rec.get("frame")
        if c is None or n in done:
            continue
        if spent(W) > COST_CAP:
            sys.exit("cost cap reached")
        lo, hi = max(0, c - 36), min(rec["nframes"] - 1, c + 35)
        got, _ = frames(W / n, range(lo, hi + 1))
        H, Wd = got[lo].shape[:2]
        z = np.load(W / "vp" / Path(n).stem / "raw_keypoints.npz")
        K, S = z["keypoints"], z["scores"]
        idx = int(z["first"]) + np.arange(len(K))
        sel = (idx >= lo) & (idx <= hi)
        P = K[sel][S[sel] >= 0.3]
        P = P[np.isfinite(P).all(1)]
        if len(P):
            x0, y0 = P.min(0)
            x1, y1 = P.max(0)
            mx, my = 0.25 * (x1 - x0), 0.25 * (y1 - y0)
            box = [int(max(0, x0 - mx)), int(max(0, y0 - my)), int(min(Wd, x1 + mx)), int(min(H, y1 + my))]
        else:
            box = [0, 0, Wd, H]
        content = [{"type": "text", "text": f"These are {hi - lo + 1} consecutive frames, numbered {lo} to {hi} (file "
                    f"frame index), from a 240 Hz slow-motion video of one baseball pitch (one fixed camera; every frame "
                    f"is cropped the same way). {TASK} Answer with the frame number."}]
        for i in range(lo, hi + 1):
            content += [{"type": "text", "text": f"Frame {i}"}, img_block(got[i][box[1]:box[3], box[0]:box[2]], 768)]
        r = ask(cl, content)
        r.update(window=[lo, hi], box=box, edge=r.get("frame") is not None and min(r["frame"] - lo, hi - r["frame"]) < 3)
        done[n] = r
        jsave(W / "fine.json", done)
        print(Path(n).name, r.get("frame"), r.get("confidence"), f"${r['cost_usd']:.3f} total ${spent(W):.2f}", flush=True)


def summarise(err_ms):
    e = np.array(err_ms, float)
    if not len(e):
        return {"n": 0}
    fr = np.abs(e) * REAL_FPS / 1000
    return {"n": int(len(e)), "median_ms": round(float(np.median(e)), 1),
            "p10_ms": round(float(np.percentile(e, 10)), 1), "p90_ms": round(float(np.percentile(e, 90)), 1),
            "within_1_frame": round(float(np.mean(fr <= 1 + 1e-9)), 3), "within_3_frames": round(float(np.mean(fr <= 3 + 1e-9)), 3),
            "within_10_frames": round(float(np.mean(fr <= 10 + 1e-9)), 3)}


def score(a):
    W = Path(a.work)
    co, fi = jload(W / "coarse.json", {}), jload(W / "fine.json", {})
    rows, err = [], {"pooled": [], "side lab pp02-04": [], "front three-quarter lab pp05-11": []}
    for n in jload(W / "sample.json", []):
        p = int(Path(n).name[2:4])
        row = {"file": Path(n).name, "coarse": co.get(n, {}).get("frame"), "label": fi.get(n, {}).get("frame"),
               "label_confidence": fi.get(n, {}).get("confidence"), "edge": fi.get(n, {}).get("edge")}
        sm = W / "vp" / Path(n).stem / "summary.json"
        if sm.exists():
            s = json.loads(sm.read_text())
            row["arm"] = s["active_arm"]
            row["estimate"] = s["at_events"]["release_or_contact"]["frame"]
            # post hoc (added after scoring, not pre-registered): did the tracked person jump between frames?
            K = np.load(sm.parent / "raw_keypoints.npz")["keypoints"]
            cx = np.nanmedian(K[:, :, 0], axis=1)
            row["posthoc_person_jumps_150px"] = int((np.abs(np.diff(cx)) > 150).sum())
        if row.get("label") is not None and row.get("estimate") is not None:
            row["error_ms"] = round((row["estimate"] - row["label"]) / REAL_FPS * 1000, 1)
            err["pooled"].append(row["error_ms"])
            err["side lab pp02-04" if p <= 4 else "front three-quarter lab pp05-11"].append(row["error_ms"])
        rows.append(row)
    clean = [r["error_ms"] for r in rows if "error_ms" in r and r.get("posthoc_person_jumps_150px") == 0]
    out = {"what": __doc__.split("\n")[0], "source": "TU Delft, DOI 10.4121/17021966, CC BY-NC 4.0",
           "labels": "Claude Opus 5.5 (effort high), not a person; see the docstring of tudelft_release_eval.py",
           "estimate": "video_pose.py --mode pitch --fps 240, no --view (release = wrist-speed peak)",
           "api_cost_usd": round(spent(W), 2), "excluded": [r["file"] for r in rows if "error_ms" not in r],
           "summary": {k: summarise(v) for k, v in err.items()},
           "posthoc_not_preregistered": {
               "note": "added after scoring: clips where the tracked person's median x jumped > 150 px between two "
                       "frames (video_pose switched to another person) vs the rest",
               "clips_with_a_jump": [r["file"] for r in rows if r.get("posthoc_person_jumps_150px")],
               "scored_clips_without_a_jump": summarise(clean)},
           "clips": rows}
    jsave(a.out, out)
    print(json.dumps(out["summary"], indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["sample", "coarse", "detect", "fine", "score"])
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", default="data/output/video_pose/tudelft_release_eval.json")
    a = ap.parse_args()
    globals()[a.step](a)


if __name__ == "__main__":
    main()
