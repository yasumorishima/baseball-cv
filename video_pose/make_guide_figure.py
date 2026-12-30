"""Draws data/output/video_pose/phone_guide.png for docs/phone-guide.md: where to stand, how the picture should look, level camera.
The pitcher is drawn by hand (no data, no real person). Needs a Japanese font (Noto CJK or IPA)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "data/output/video_pose/phone_guide.png"
FONT = next((f.name for f in font_manager.fontManager.ttflist if any(n in f.name for n in ("Noto Sans CJK JP", "IPAexGothic", "IPAGothic", "Noto Sans CJK", "Noto Serif CJK JP"))), None)
if FONT:
    plt.rcParams["font.family"] = FONT
INK, GREY, GREEN, BLUE, RED = "#212529", "#868e96", "#2b8a3e", "#1971c2", "#e03131"


def person(ax, x, y, h, stride=False, colour=INK, lw=3):
    """A stick pitcher, h tall, feet at y, throwing to the right."""
    P = dict(head=(0, .93), neck=(0, .82), hip=(0, .5), lk=(.03, .27), lf=(.02, 0), rk=(-.03, .27), rf=(-.02, 0), le=(.1, .66), lh=(.03, .72), re=(-.1, .66), rh=(-.01, .7))
    if stride:
        P = dict(head=(.06, .82), neck=(.03, .71), hip=(-.04, .42), lk=(.2, .27), lf=(.24, 0), rk=(-.2, .22), rf=(-.36, .03), le=(.17, .62), lh=(.12, .5), re=(-.13, .74), rh=(-.09, .92))
    q = {k: (x + a * h, y + b * h) for k, (a, b) in P.items()}
    for a, b, c in (("neck", "hip", colour), ("hip", "lk", colour), ("lk", "lf", colour), ("hip", "rk", colour), ("rk", "rf", colour), ("neck", "le", colour), ("le", "lh", colour),
                    ("neck", "re", RED), ("re", "rh", RED)):
        ax.plot(*zip(q[a], q[b]), color=c, lw=lw, solid_capstyle="round")
    ax.add_patch(Circle(q["head"], .065 * h, color=colour))
    return q


def phone(ax, x, y, w, h, colour=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.12", fc="white", ec=colour, lw=3))


def main():
    fig, axs = plt.subplots(1, 3, figsize=(15, 5.6), dpi=110, facecolor="white")
    for ax, t in zip(axs, ("1  真横に置く（上から見た図）", "2  全身が入るように、横向きで", "3  腰の高さで、まっすぐ前に向ける")):
        ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(t, fontsize=16, color=INK, loc="left", pad=10)
    ax = axs[0]
    ax.add_patch(Circle((5, 5), 1.05, color="#f1c9a5"))
    ax.text(5, 5, "投手", ha="center", va="center", fontsize=14, color=INK)
    ax.annotate("", xy=(5, 8.7), xytext=(5, 6.2), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=2.5))
    ax.text(5, 9.0, "ホーム", ha="center", va="bottom", fontsize=13, color=GREY)
    for x, side, c, l1, l2 in ((8.9, -1, GREEN, "三塁側", "右投げは胸が見える"), (1.1, 1, BLUE, "一塁側", "右投げは背中が見える")):
        ax.add_patch(Rectangle((x - .35, 4.4), .7, 1.2, color=c))
        ax.plot([x + side * .6, 5 - side * 1.2], [5, 5], color=c, lw=1.8, ls=(0, (4, 3)))
        ax.text(x + side * .1, 3.9, l1, ha="center", va="top", fontsize=14, color=c)
        ax.text(x + side * .75, 3.15, l2, ha="center", va="top", fontsize=11, color=INK)
    ax.text(7.05, 5.25, "約5 m", ha="center", fontsize=12, color=GREEN)
    ax.text(5, 1.75, "迷ったら、胸が見える側から", ha="center", fontsize=14, color=GREEN)
    ax.text(5, .95, "左投げは、一塁側から胸が見えます", ha="center", fontsize=11, color=GREY)
    ax = axs[1]
    phone(ax, .3, 3.1, 9.4, 5.6)
    ax.plot([.9, 9.1], [3.9, 3.9], color="#d8b08c", lw=4)
    person(ax, 4.4, 3.95, 3.6, stride=True)
    ax.add_patch(Circle((8.2, 7.0), .13, fc="white", ec=INK, lw=1.8))
    ax.plot([4.5, 7.95], [7.3, 7.02], color=GREY, lw=1.3, ls=":")
    ax.text(8.2, 7.4, "ボール", ha="center", fontsize=11, color=GREY)
    ax.annotate("", xy=(1.5, 7.55), xytext=(1.5, 3.95), arrowprops=dict(arrowstyle="<->", color=GREEN, lw=1.8))
    ax.text(1.7, 5.75, "画面の\n半分以上", fontsize=11, color=GREEN, va="center")
    ax.text(5, 2.25, "頭から足の先まで。投げる方向は広めに空ける", ha="center", fontsize=12.5, color=INK)
    ax.text(5, 1.45, "「スロー」の 240 コマで。明るい場所で", ha="center", fontsize=14, color=GREEN)
    ax = axs[2]
    ax.plot([.3, 9.7], [3.3, 3.3], color="#d8b08c", lw=4)
    person(ax, 7.6, 3.35, 4.2)
    for d in (-.7, 0, .7):
        ax.plot([1.7, 1.7 + d], [5.0, 3.35], color=GREY, lw=2.5)
    ax.add_patch(Rectangle((1.58, 4.95), .24, 1.0, color=GREEN))
    ax.plot([1.95, 7.4], [5.45, 5.45], color=GREEN, lw=2, ls=(0, (4, 3)))
    ax.text(4.5, 5.65, "まっすぐ", ha="center", fontsize=12, color=GREEN)
    ax.text(5, 2.25, "ベルトが画面の上下の真ん中に写れば、ほぼ水平", ha="center", fontsize=12.5, color=INK)
    ax.text(5, 1.45, "三脚で固定。撮っている間は動かさない", ha="center", fontsize=14, color=GREEN)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(OUT, facecolor="white")
    print("written:", OUT)


if __name__ == "__main__":
    main()
