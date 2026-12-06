"""Which person does video_pose follow when others are in the picture? Old rule (track="nearest": largest box first,
then the nearest box) vs new rule (track="motion": every box linked into tracks, the track that moves most, no jumps),
on TU Delft 240 Hz fastball clips not used before (DOI 10.4121/17021966, CC BY-NC 4.0).

Pre-registered (2026-12-03, written before any test clip was drawn, labelled or run):
  Development: the 19 clips of tudelft_release_eval.py (wrong person under the old rule in 6: 3 bystanders from the
    first frame, 3 jumps). The new rule and its constants (TRACK_GATE 0.5, TRACK_MAX_GAP 5, track_motion)
    were written and checked on those clips only. First motion score (per-frame wrist + ankle paths): fixed 5 of the 6
    and broke 1 (pp10 fb_09: a small far bystander's keypoint jitter outscored the pitcher; pp07 fb_15 also wrong).
    Final score = limb spread around the hips (video_pose.track_motion): on the development clips all 15 labelled
    clips follow the pitcher (release −33…−8 ms), the 3 bystander clips follow the pitcher, nothing broke.
  Test (`sample`): 20 clips drawn with numpy default_rng(20261208), 2 per pitcher pp02-pp11, from the *_fc.mp4 files
    not in the development sample and not looked at (pp04_video_fb_01). pp01 out (out of focus).
  Labels, Claude Opus 5.5 (effort high), never shown any video_pose output:
    `coarse`: 48 evenly spaced whole frames -> the shown frame closest to release AND the pitcher's box in that frame
      (fractions of width / height), or null.
    `fine`: 72 consecutive frames centred on the coarse frame, cropped to Claude's pitcher box +50 % (fixed for all 72;
      no video_pose keypoints used), long side 768 px -> release frame (same definition as before) or null.
    Cost cap $12.
  `detect`: video_pose.detect_candidates on file frames coarse-360 .. coarse+120 (as before), cached; both rules are
    run on the same candidates, then video_pose.analyse(view=None) at 240 fps.
  Scored (`score`), per rule:
    wrong person = the followed person's median keypoint at the fine label frame (nearest followed frame within 12 if
      not seen there; none -> wrong) lies outside Claude's coarse pitcher box +50 % (clips with a null label: the box at
      the coarse frame);
    release error (estimate - label, ms) for clips with a label, pooled, and for clips where both rules follow the
      pitcher.
  Decision, fixed now: the new rule becomes the default of video_pose.py if on the test clips it follows the wrong
    person in fewer clips than the old rule AND in no clip where the old rule was right. Otherwise the default stays
    "nearest" and the new rule stays an option. Either way both results are reported.
Images go to the API only; nothing with a person's pixels is committed. Output: data/output/video_pose/tudelft_tracking_eval.json.

usage: python video_pose/tudelft_tracking_eval.py sample|coarse|fine|detect|score --work <dir>
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

import tudelft_release_eval as tr
import video_pose as vp

SEED = 20261208
COST_CAP = 12.0
SCHEMA_COARSE = {"type": "object", "additionalProperties": False,
                 "required": ["frame", "pitcher_box", "confidence", "notes"],
                 "properties": {"frame": {"type": ["integer", "null"]},
                                "pitcher_box": {"type": ["array", "null"], "items": {"type": "number"},
                                                "description": "[x0, y0, x1, y1] of the pitcher in that frame, as "
                                                               "fractions (0-1) of the image width and height"},
                                "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
                                "notes": {"type": "string"}}}


def ask(client, content, schema):
    r = client.beta.messages.create(
        model=tr.MODEL, max_tokens=16000, betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        output_config={"effort": "high", "format": {"type": "json_schema", "schema": schema}},
        messages=[{"role": "user", "content": content}])
    u = r.usage
    rec = {"stop_reason": r.stop_reason, "model_served": r.model, "input_tokens": u.input_tokens,
           "output_tokens": u.output_tokens,
           "cost_usd": round(u.input_tokens * tr.PRICE_IN + u.output_tokens * tr.PRICE_OUT, 4)}
    text = next((b.text for b in r.content if b.type == "text"), None)
    if r.stop_reason == "end_turn" and text:
        rec.update(json.loads(text))
    return rec


def spent(W):
    return sum(v.get("cost_usd", 0) for f in ("coarse.json", "fine.json") for v in tr.jload(W / f, {}).values())


def sample(a):
    from remotezip import RemoteZip
    W = Path(a.work)
    z = RemoteZip(tr.URL)
    names = sorted(i.filename for i in z.infolist() if i.filename.endswith("_fc.mp4")
                   and not i.filename.split("/")[-1].startswith("._"))
    dev = set(json.loads(Path(a.dev_sample).read_text()))
    rng = np.random.default_rng(SEED)
    out = []
    for p in range(2, 12):
        c = [n for n in names if f"/pp{p:02d}/" in n and n not in dev and n.split("/")[-1] not in tr.LOOKED_AT]
        out += [c[i] for i in sorted(rng.choice(len(c), 2, replace=False))]
    for n in out:
        if not (W / n).exists():
            z.extract(n, W)
    tr.jsave(W / "sample.json", out)
    print("\n".join(out))


def coarse(a):
    W, cl = Path(a.work), tr.client()
    done = tr.jload(W / "coarse.json", {})
    for n in tr.jload(W / "sample.json", []):
        if n in done:
            continue
        if spent(W) > COST_CAP:
            sys.exit("cost cap reached")
        _, N = tr.frames(W / n, [])
        idx = np.linspace(0, N - 1, 48).round().astype(int).tolist()
        got, _ = tr.frames(W / n, idx)
        content = [{"type": "text", "text": "These are 48 frames, evenly spaced over a whole video of one baseball pitch "
                    "(one fixed camera, 240 Hz slow motion; the number is the frame index in the file). Other people may "
                    "be in the picture. Which of the shown frames is closest to the moment the ball leaves the pitcher's "
                    "hand? Answer with that frame number and the pitcher's box in that frame as fractions of the image "
                    "width and height [x0, y0, x1, y1]; null for both if the video contains no throw."}]
        for i in idx:
            content += [{"type": "text", "text": f"Frame {i}"}, tr.img_block(got[i], 480)]
        rec = ask(cl, content, SCHEMA_COARSE)
        rec.update(nframes=N, shown=idx)
        done[n] = rec
        tr.jsave(W / "coarse.json", done)
        print(Path(n).name, N, rec.get("frame"), rec.get("pitcher_box"), f"total ${spent(W):.2f}", flush=True)


def box_px(frac, Wd, H, grow):
    """Fractional box -> pixels, widened by `grow` of its width / height in total (0.5 = +50 %)."""
    x0, y0, x1, y1 = frac
    mx, my = grow * (x1 - x0) / 2, grow * (y1 - y0) / 2
    return [int(max(0, (x0 - mx) * Wd)), int(max(0, (y0 - my) * H)), int(min(Wd, (x1 + mx) * Wd)), int(min(H, (y1 + my) * H))]


def fine(a):
    W, cl = Path(a.work), tr.client()
    done = tr.jload(W / "fine.json", {})
    for n, rec in tr.jload(W / "coarse.json", {}).items():
        c = rec.get("frame")
        if c is None or not rec.get("pitcher_box") or n in done:
            continue
        if spent(W) > COST_CAP:
            sys.exit("cost cap reached")
        lo, hi = max(0, c - 36), min(rec["nframes"] - 1, c + 35)
        got, _ = tr.frames(W / n, range(lo, hi + 1))
        H, Wd = got[lo].shape[:2]
        box = box_px(rec["pitcher_box"], Wd, H, 0.5)  # +50 %: a quarter of the width / height added on each side
        content = [{"type": "text", "text": f"These are {hi - lo + 1} consecutive frames, numbered {lo} to {hi} (file "
                    f"frame index), from a 240 Hz slow-motion video of one baseball pitch (one fixed camera; every frame "
                    f"is cropped the same way). {tr.TASK} Answer with the frame number."}]
        for i in range(lo, hi + 1):
            content += [{"type": "text", "text": f"Frame {i}"}, tr.img_block(got[i][box[1]:box[3], box[0]:box[2]], 768)]
        r = ask(cl, content, tr.SCHEMA)
        r.update(window=[lo, hi], box=box)
        done[n] = r
        tr.jsave(W / "fine.json", done)
        print(Path(n).name, r.get("frame"), r.get("confidence"), f"total ${spent(W):.2f}", flush=True)


def detect(a):
    W = Path(a.work)
    (W / "cands").mkdir(exist_ok=True)
    for n, rec in tr.jload(W / "coarse.json", {}).items():
        c, f = rec.get("frame"), W / "cands" / (Path(n).stem + ".pkl")
        if c is None or f.exists():
            continue
        cands, fps, Wd, H, first, _ = vp.detect_candidates(W / n, max(0, c - 360) / tr.FILE_FPS, (c + 120) / tr.FILE_FPS)
        pickle.dump(dict(cands=cands, first=first, W=Wd, H=H), open(f, "wb"))
        print(Path(n).name, "done", flush=True)


def run_rule(d, rule):
    K, S, _ = vp.from_selection(d["cands"], vp.select_person(d["cands"], None, rule))
    try:
        _, _, info = vp.analyse(K, S, tr.REAL_FPS, "pitch", None)
        est = info["events"]["release_or_contact"]
    except Exception:  # noqa: BLE001 - no usable person at all
        est = None
    return K, (d["first"] + est) if est is not None else None


def followed_ok(K, first, frame, box):
    """Is the followed person inside `box` (pixels) at `frame` (or the nearest followed frame within 12)?"""
    seen = [i for i in range(len(K)) if np.isfinite(K[i]).any()]
    if not seen:
        return False
    i = min(seen, key=lambda j: abs(j - (frame - first)))
    if abs(i - (frame - first)) > 12:
        return False
    x, y = np.nanmedian(K[i], axis=0)
    return bool(box[0] <= x <= box[2] and box[1] <= y <= box[3])


def score_dir(W):
    co, fi = tr.jload(W / "coarse.json", {}), tr.jload(W / "fine.json", {})
    rows = []
    for n in tr.jload(W / "sample.json", []):
        row = {"file": Path(n).name, "coarse": co.get(n, {}).get("frame"), "label": fi.get(n, {}).get("frame"),
               "label_confidence": fi.get(n, {}).get("confidence")}
        f = W / "cands" / (Path(n).stem + ".pkl")
        if row["coarse"] is None or not co[n].get("pitcher_box") or not f.exists():
            rows.append(row); continue
        d = pickle.load(open(f, "rb"))
        box = box_px(co[n]["pitcher_box"], d["W"], d["H"], 0.5)
        at = row["label"] if row["label"] is not None else row["coarse"]
        for rule in ("nearest", "motion"):
            K, est = run_rule(d, rule)
            row[f"{rule}_right_person"] = followed_ok(K, d["first"], at, box)
            row[f"{rule}_estimate"] = est
            if est is not None and row["label"] is not None:
                row[f"{rule}_error_ms"] = round((est - row["label"]) / tr.REAL_FPS * 1000, 1)
        rows.append(row)
    return rows


def score(a):
    W = Path(a.work)
    rows = score_dir(W)
    judged = [r for r in rows if "nearest_right_person" in r]
    res = {}
    for rule in ("nearest", "motion"):
        res[rule] = {"wrong_person": [r["file"] for r in judged if not r[f"{rule}_right_person"]],
                     "release_all_labelled": tr.summarise([r[f"{rule}_error_ms"] for r in judged if f"{rule}_error_ms" in r])}
    both = [r for r in judged if r["nearest_right_person"] and r["motion_right_person"] and "motion_error_ms" in r]
    broke = [r["file"] for r in judged if r["nearest_right_person"] and not r["motion_right_person"]]
    adopt = len(res["motion"]["wrong_person"]) < len(res["nearest"]["wrong_person"]) and not broke
    out = {"what": __doc__.split("\n")[0], "source": "TU Delft, DOI 10.4121/17021966, CC BY-NC 4.0",
           "labels": "Claude Opus 5.5 (effort high), not a person; see the docstring of tudelft_tracking_eval.py",
           "api_cost_usd": round(spent(W), 2), "clips_judged": len(judged), "rules": res,
           "both_right_person_release": {"nearest": tr.summarise([r["nearest_error_ms"] for r in both]),
                                         "motion": tr.summarise([r["motion_error_ms"] for r in both])},
           "right_under_nearest_wrong_under_motion": broke, "decision_new_rule_default": adopt, "clips": rows}
    tr.jsave(a.out, out)
    print(json.dumps({k: out[k] for k in ("clips_judged", "rules", "right_under_nearest_wrong_under_motion",
                                          "decision_new_rule_default")}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["sample", "coarse", "fine", "detect", "score"])
    ap.add_argument("--work", required=True)
    ap.add_argument("--dev-sample", help="sample.json of tudelft_release_eval.py (for `sample`)")
    ap.add_argument("--out", default="data/output/video_pose/tudelft_tracking_eval.json")
    a = ap.parse_args()
    globals()[a.step](a)


if __name__ == "__main__":
    main()
