"""Pictures for the README's plain-language part (skeleton lines and charts only; no video pixel of anyone).

  video_pose_demo.gif        one TU Delft 240 Hz pitch (test clip pp04 fb_12, side view): the followed pitcher's
                             skeleton, the throwing wrist's speed under it, foot plant / release estimate / ball release
  video_pose_tracking.gif    test clip pp03 fb_06: every detected person in grey, the followed person in colour,
                             old rule (track="nearest") vs new rule (track="motion")
  video_pose_camera_views.png where to stand, from the README's tables (pitcher and batter)
  video_pose_real_accuracy.png release error per TU Delft test clip, old vs new person rule

TU Delft fastball dataset (DOI 10.4121/17021966, CC BY-NC 4.0): the skeleton positions come from video_pose's own
detector on those videos (candidates cached by tudelft_tracking_eval.py detect); release labels are Claude's.

usage: python video_pose/make_readme_visuals.py --work <tudelft_tracking_eval work dir>
"""
import argparse
import json
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from PIL import Image  # noqa: E402

import video_pose as vp  # noqa: E402

FPS = 240.0
OUT = Path("data/output/video_pose")
JP = next((f.name for f in font_manager.fontManager.ttflist if "IPAGothic" in f.name or "IPAexGothic" in f.name
           or "Noto Sans CJK JP" in f.name), None)
if JP:
    plt.rcParams["font.family"] = JP
DEMO_PLANT_LABEL = 1063  # file frame in which the demo clip's whole front sole is down (Claude subagent, 2026-12-25, +-3)
BG, FG, GREY = "#111418", "#e8e8e8", "#5b6470"
ARM, BODY, LEG = "#ff6b6b", "#4dabf7", "#ffd43b"
CREDIT = "TU Delft fastball dataset (CC BY-NC 4.0) · 線は検出した関節（元の映像は使っていません）"


def load(work, stem):
    return pickle.load(open(Path(work) / "cands" / f"{stem}.pkl", "rb"))


def skeleton(ax, k, s, colour, lw=3, alpha=1.0, arm=None):
    for a, b in vp.COCO_EDGES:
        if s[a] >= 0.3 and s[b] >= 0.3:
            c = colour
            if arm is not None and {a, b} <= ({5, 7, 9} if arm == "left" else {6, 8, 10}):
                c = ARM
            ax.plot([k[a, 0], k[b, 0]], [k[a, 1], k[b, 1]], color=c, lw=lw, alpha=alpha, solid_capstyle="round")
    if s[0] >= 0.3:
        ax.scatter([k[0, 0]], [k[0, 1]], s=lw * 30, color=colour, alpha=alpha, zorder=3)


def frames_to_gif(figs, path, ms):
    ims = [Image.open(f).convert("P", palette=Image.ADAPTIVE, colors=64) for f in figs]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=ms, loop=0, optimize=True)
    for f in figs:
        Path(f).unlink()


def demo(work, tmp):
    stem = "pp04_video_fb_12_fc"
    d, fine = load(work, stem), json.loads((Path(work) / "fine.json").read_text())
    label = next(v["frame"] for k, v in fine.items() if stem in k)
    K, S, _ = vp.from_selection(d["cands"], vp.select_person(d["cands"]))
    Kf, A, info = vp.analyse(K, S, FPS, "pitch", None)
    arm, first = info["active_arm"], d["first"]
    label -= first  # file frame -> index in this window
    down = DEMO_PLANT_LABEL - first
    fp, rel = info["events"]["foot_plant"], info["events"]["release_or_contact"]
    j = 9 if arm == "left" else 10
    sp = np.r_[np.nan, np.linalg.norm(np.diff(Kf[:, j], axis=0), axis=1) * FPS]
    h = np.nanmedian([np.nanmax(k[:, 1]) - np.nanmin(k[:, 1]) for k in K if np.isfinite(k).any()])
    sp = sp / h  # body heights per second
    lo, hi = max(0, fp - 150), min(len(K) - 1, rel + 60)
    xs, ys = Kf[lo:hi + 1, :, 0], Kf[lo:hi + 1, :, 1]
    x0, x1, y0, y1 = np.nanmin(xs) - 60, np.nanmax(xs) + 60, np.nanmin(ys) - 60, np.nanmax(ys) + 40
    t = (np.arange(len(K)) - rel) / FPS * 1000
    figs = []
    for n, i in enumerate(range(lo, hi + 1, 3)):
        fig = plt.figure(figsize=(6.4, 6.4), dpi=80, facecolor=BG)
        ax = fig.add_axes([0.03, 0.36, 0.94, 0.6]); ax.set_facecolor(BG)
        skeleton(ax, K[i], S[i], BODY, lw=4, arm=arm)
        ax.set_xlim(x0, x1); ax.set_ylim(y1, y0); ax.set_aspect("equal"); ax.axis("off")
        # the phase names follow the labels, not the estimates
        stage = "足を上げて踏み出す" if i < down - 12 else ("踏み出した足が着く" if i <= down + 10 else
                                             ("腕を振る" if i < label - 5 else ("ボールが離れる" if i <= label + 6 else "フォロースルー")))
        ax.text(0.02, 0.98, stage, transform=ax.transAxes, color=FG, fontsize=16, va="top")
        bx = fig.add_axes([0.1, 0.1, 0.86, 0.22]); bx.set_facecolor(BG)
        bx.plot(t[lo:hi + 1], sp[lo:hi + 1], color=GREY, lw=1.5)
        bx.plot(t[lo:i + 1], sp[lo:i + 1], color=ARM, lw=2.5)
        top = np.nanmax(sp[lo:hi + 1])
        for f, c, y, ls, txt, ha in ((fp, LEG, 0.68, "--", "着地の推定 ", "right"), (down, LEG, 0.68, "-", "実際 ", "right"),
                                     (rel, ARM, 1.04, "--", "リリースの推定 ", "right"), (label, FG, 1.04, "-", " 実際", "left")):
            bx.axvline(t[f], color=c, lw=1.4, ls=ls, ymax=1 if y > 1 else 0.79)  # not through the text above
            bx.text(t[f], top * y, txt, color=c, fontsize=10, ha=ha, va="bottom")
        bx.set_ylim(0, top * 1.25)
        bx.set_xlabel("推定したリリースからの時間 (ms)", color=FG, fontsize=9)
        bx.set_ylabel("手首の速さ\n(身長/秒)", color=FG, fontsize=8)
        bx.tick_params(colors=FG, labelsize=8)
        for sp_ in bx.spines.values():
            sp_.set_color(GREY)
        fig.text(0.5, 0.012, CREDIT, color="#a9b2bd", fontsize=8.5, ha="center")
        f = Path(tmp) / f"d{n:04d}.png"; fig.savefig(f, facecolor=BG); plt.close(fig); figs.append(f)
    frames_to_gif(figs, OUT / "video_pose_demo.gif", 70)
    return {"clip": stem, "foot_plant": first + fp, "release_estimate": first + rel, "release_label": first + label,
            "foot_plant_label": DEMO_PLANT_LABEL, "error_ms": round((rel - label) / FPS * 1000, 1)}


def tracking(work, tmp):
    stem = "pp03_video_fb_06_fc"
    d = load(work, stem)
    c = d["cands"]
    sel = {r: vp.select_person(c, None, r) for r in ("nearest", "motion")}
    allb = np.concatenate([b[0] for b in c if len(b[0])])
    x0, x1 = np.percentile(allb[:, 0], 2) - 40, np.percentile(allb[:, 2], 98) + 40
    y0, y1 = np.percentile(allb[:, 1], 2) - 30, np.percentile(allb[:, 3], 98) + 30
    figs = []
    for n, i in enumerate(range(0, len(c), 4)):
        fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.9), dpi=80, facecolor=BG)
        fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.08, wspace=0.04)
        for ax, (rule, title, col) in zip(axs, (("nearest", "これまで: 大きく映った人を追う", "#ff8787"),
                                                ("motion", "改良後: いちばん動いている人を追う", "#69db7c"))):
            ax.set_facecolor(BG)
            boxes, kk, ss = c[i]
            for b in range(len(boxes)):
                if b != sel[rule][i]:
                    skeleton(ax, kk[b], ss[b], GREY, lw=2.5, alpha=0.9)
            if sel[rule][i] is not None:
                skeleton(ax, kk[sel[rule][i]], ss[sel[rule][i]], col, lw=5)
            ax.set_xlim(x0, x1); ax.set_ylim(y1, y0); ax.set_aspect("equal"); ax.axis("off")
            ax.set_title(title, color=col, fontsize=14)
        fig.text(0.5, 0.02, "灰色 = 映っている他の人　色付き = 解析している人　" + CREDIT.split(" · ")[0], color=GREY,
                 fontsize=7, ha="center")
        f = Path(tmp) / f"t{n:04d}.png"; fig.savefig(f, facecolor=BG); plt.close(fig); figs.append(f)
    frames_to_gif(figs, OUT / "video_pose_tracking.gif", 60)
    return {"clip": stem}


def camera_views():
    """Ratings from the README tables (pitcher: 403 OBP pitches by view + the 8-camera real throw; batter: 645 swings)."""
    fig, axs = plt.subplots(1, 2, figsize=(10, 5.2), dpi=100, facecolor="white")
    good, ok, poor = "#2f9e44", "#f59f00", "#e03131"
    pitch = [(0, "ホーム側", ok), (45, "ホーム寄り斜め\n(利き腕側)", ok), (90, "真横\n(利き腕側)", good),
             (135, "後ろ寄り斜め\n(利き腕側)", poor), (180, "真後ろ\n(センター側)", poor),
             (-135, "後ろ寄り斜め\n(グラブ側)", poor), (-90, "真横\n(グラブ側)", good),
             (-45, "ホーム寄り斜め\n(グラブ側)", ok)]
    bat = [(0, "正面\n(投手側)", poor), (45, "斜め前", ok), (90, "真横", good), (135, "斜め後ろ", ok),
           (180, "真後ろ\n(捕手側)", poor), (-135, "斜め後ろ", ok), (-90, "真横", good), (-45, "斜め前", ok)]
    for ax, items, who, centre in ((axs[0], pitch, "投手を撮るとき", "投手"), (axs[1], bat, "打者を撮るとき", "打者")):
        ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-1.75, 1.75); ax.set_ylim(-1.75, 1.75)
        ax.add_patch(plt.Circle((0, 0), 0.32, color="#e9ecef"))
        ax.text(0, 0, centre, ha="center", va="center", fontsize=13)
        ax.annotate("", xy=(0, 1.0), xytext=(0, 0.38), arrowprops=dict(arrowstyle="->", color="#868e96", lw=1.5))
        ax.text(0.06, 0.72, "投げる方向" if centre == "投手" else "投手の方向", color="#868e96", fontsize=9)
        for ang, txt, colr in items:
            a = np.deg2rad(90 - ang)  # 0 deg = up (toward home / toward the pitcher), + = clockwise
            x, y = np.cos(a) * 1.2, np.sin(a) * 1.2
            ax.add_patch(plt.Rectangle((x - 0.13, y - 0.09), 0.26, 0.18, color=colr))
            ax.text(x, y, "◎" if colr == good else ("○" if colr == ok else "△"), color="white", ha="center",
                    va="center", fontsize=11, fontweight="bold")
            r = 1.27 if abs(x) < 0.9 else 1.42
            ax.text(x * r, y * 1.27 if abs(x) < 0.9 else y - 0.25, txt, ha="center", va="center", fontsize=8)
        ax.set_title(who, fontsize=14)
    fig.text(0.5, 0.04, "◎ おすすめ（タイミングがよく合う）   ○ 使える（--view で補正）   △ 利き腕・踏み出し足・タイミングを間違えやすい",
             ha="center", fontsize=9)
    fig.text(0.5, 0.005, "根拠: 投手 403 球・打者 645 スイングのモーションキャプチャを 8 方向から見た検証と、8 台カメラの実際の投球（README の表）",
             ha="center", fontsize=7, color="#868e96")
    fig.savefig(OUT / "video_pose_camera_views.png", facecolor="white", bbox_inches="tight")
    plt.close(fig)


def accuracy():
    d = json.loads((OUT / "tudelft_tracking_eval.json").read_text())
    rows = [r for r in d["clips"] if "nearest_error_ms" in r and "motion_error_ms" in r]
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=100)
    for y, rule, col, name in ((1, "nearest", "#e03131", "これまでのルール"), (0, "motion", "#2f9e44", "改良後のルール")):
        e = np.array([r[f"{rule}_error_ms"] for r in rows])
        jit = np.linspace(-0.18, 0.18, len(e))
        ax.scatter(np.clip(e, -400, 100), y + jit, color=col, s=40, alpha=0.85, zorder=3)
        far = e < -400
        if far.any():
            ax.text(-395, y + 0.3, f"{far.sum()} 本は 0.8〜1.4 秒ずれ\n（別の人を解析）", color=col, fontsize=9, va="center")
        ax.text(105, y, f"{name}\n中央値 {np.median(e):+.0f} ms", color=col, fontsize=10, va="center")
    ax.axvline(0, color="#495057", lw=1)
    ax.axvspan(-42, 42, color="#d3f9d8", alpha=0.6, zorder=0)
    ax.text(0, 1.62, "±42 ms（240 fps で 10 フレーム）", ha="center", fontsize=8, color="#2b8a3e")
    ax.set_xlim(-410, 220); ax.set_ylim(-0.6, 1.8); ax.set_yticks([])
    ax.set_xlabel("リリースの推定 − 実際（ms、マイナス = 早く出る）。0.8 秒以上のずれは左端に表示")
    ax.set_title(f"実際の投球動画 {len(rows)} 本（TU Delft、240 fps、まだ使っていなかった動画）", fontsize=11)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    fig.text(0.5, -0.04, "正解のリリースは Claude（AI）が画像から付けたもの。TU Delft fastball dataset (CC BY-NC 4.0)",
             ha="center", fontsize=7, color="#868e96")
    fig.savefig(OUT / "video_pose_real_accuracy.png", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--tmp", default="/tmp")
    a = ap.parse_args()
    print(demo(a.work, a.tmp))
    print(tracking(a.work, a.tmp))
    camera_views()
    accuracy()


if __name__ == "__main__":
    main()
