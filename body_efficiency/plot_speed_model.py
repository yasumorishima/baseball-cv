"""Figures for the README from speed_model.py's results (skeleton lines and charts only).

  speed_vs_ball.png    one dot per person: wrist speed vs pitch speed, bat speed vs exit velocity
  speed_effects.png    each body-movement variable with its 95 % interval, with and without arm / bat speed held equal
  lead_leg_force.png   pitch speed vs lead-leg force with arm speed, size and the other movements taken out
  lead_leg_pair.gif    two pitchers with the same arm speed and size but different lead-leg force
                       (chosen by the rule in example_pair(), which never looks at pitch speed)

Usage: python body_efficiency/plot_speed_model.py --cache <folder used by build_speed_features.py> [--lang en]
Output: data/output/body_efficiency/; --lang en: English versions of three of them (not lead_leg_force) as
data/output/published/*_en.*, linked from the DEV.to articles
Data: The OpenBiomechanics Project (Driveline Baseball), CC BY-NC-SA 4.0.
"""

import argparse
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import animation, font_manager  # noqa: E402

import build_speed_features as bf  # noqa: E402
from paths import output_path  # noqa: E402

matplotlib.rcdefaults()  # same picture whatever the machine's matplotlibrc says
matplotlib.use("Agg")
JP = next((f.name for f in font_manager.fontManager.ttflist
           if f.name in ("IPAGothic", "IPAexGothic", "Noto Sans CJK JP")), None)
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#c3c2b7", "axes.labelcolor": "#52514e", "xtick.color": "#52514e",
                     "ytick.color": "#52514e", "text.color": "#0b0b0b", "figure.facecolor": "#fcfcfb",
                     "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb", "axes.unicode_minus": False})
if JP:
    plt.rcParams["font.family"] = JP
EN = False


def tr(ja, en):
    return en if EN else ja


def out(name):
    stem, end = name.split(".")
    return output_path("published", f"{stem}_en.{end}") if EN else output_path("body_efficiency", name)


BLUE, ORANGE, MUTED, GRID = "#2a78d6", "#eb6834", "#898781", "#e1e0d9"
NAMES = {
    "lead_grf": ("踏み出し足が地面を押す力", "Lead-leg force"), "torso_velo": ("胸の回転の速さ", "Torso rotation speed"),
    "layback": ("腕のしなり（肩の外旋）", "Layback"), "cog_speed": ("体が前へ進む速さ", "Forward speed of the body"),
    "stride": ("踏み出し幅", "Stride length"), "pelvis_velo": ("腰の回転の速さ", "Pelvis rotation speed"),
    "separation": ("腰と胸のねじれ", "Hip-shoulder separation"), "knee_extension": ("踏み出し足のひざの伸び", "Lead-knee extension"),
}


def credit():
    return tr("データ: OpenBiomechanics Project / Driveline Baseball（CC BY-NC-SA 4.0）",
              "Data: OpenBiomechanics Project / Driveline Baseball (CC BY-NC-SA 4.0)")


def features(mode):
    return pd.read_csv(output_path("body_efficiency", f"speed_features_{mode}.csv"))


def scatter(result):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    for ax, mode, speed, title, xl, yl in (
            (axes[0], "pitching", "arm_speed", tr("投手 100 人", "100 pitchers"),
             tr("腕の速さ（手首の最高速度、m/s）", "Arm speed (peak wrist speed, m/s)"), tr("球速（mph）", "Pitch speed (mph)")),
            (axes[1], "hitting", "bat_speed", tr("打者 97 人", "97 hitters"),
             tr("バットの速さ（実測、mph）", "Bat speed (measured, mph)"), tr("打球の速さ（mph）", "Exit velocity (mph)"))):
        p = features(mode).dropna(subset=["ball_speed", speed]).groupby("user")[[speed, "ball_speed"]].mean()
        q = result[mode]["Q1_speed_alone"]
        b, a = np.polyfit(p[speed], p.ball_speed, 1)
        x = np.array([p[speed].min(), p[speed].max()])
        ax.fill_between(x, a + b * x - q["residual_sd"], a + b * x + q["residual_sd"], color=BLUE, alpha=0.10, lw=0)
        ax.plot(x, a + b * x, color=BLUE, lw=2)
        ax.scatter(p[speed], p.ball_speed, s=46, color=BLUE, alpha=0.75, edgecolor="#fcfcfb", lw=1)
        ax.set_title(title + tr(f"：球の速さの違いの {100 * q['r2']:.0f}% を説明", f": {speed.replace('_', ' ')} explains {100 * q['r2']:.0f} % of the spread"), loc="left", fontsize=15)
        ax.set(xlabel=xl, ylabel=yl)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.text(0.97, 0.05, tr(f"帯は ±{q['residual_sd']:.1f} mph\n（約 3 分の 2 の人が入る幅）",
                                     f"Band: ±{q['residual_sd']:.1f} mph\n(about two thirds of people)"), transform=ax.transAxes,
                ha="right", color="#52514e", fontsize=11)
    fig.text(0.01, 0.01, tr("点 1 つ = 1 人の平均。", "One dot = one person's average. ") + credit(), color=MUTED, fontsize=9.5)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(out("speed_vs_ball.png"), dpi=130)
    plt.close(fig)


def effects(result):
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), sharex=True)
    kinds = (("Q3_without_speed", BLUE, -0.16), ("Q2_beyond_speed", ORANGE, 0.16))
    for ax, mode, title, held in ((axes[0], "pitching", tr("投手：球速との関係", "Pitchers: pitch speed"), "腕の速さ"),
                                  (axes[1], "hitting", tr("打者：打球の速さとの関係", "Hitters: exit velocity"), "バットの速さ")):
        names = [k for k in NAMES if k in result[mode]["Q3_without_speed"]["effects"]]
        for q, colour, dy in kinds:
            for i, k in enumerate(names):
                e = result[mode][q]["effects"][k]
                sure = e["p_holm"] < 0.05
                ax.plot(e["ci95"], [i + dy] * 2, color=colour, lw=2, alpha=1 if sure else 0.45)
                ax.scatter(e["per_sd"], i + dy, s=80, zorder=3, color=colour if sure else "#fcfcfb",
                           edgecolor=colour, lw=2, alpha=1 if sure else 0.7)
        ax.axvline(0, color="#898781", lw=1)
        ax.set_yticks(range(len(names)), [tr(*NAMES[k]) for k in names], fontsize=12.5, color="#0b0b0b")
        ax.set_ylim(len(names) - 0.4, -0.6)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", fontsize=15)
        ax.set_xlabel(tr("その項目が 1 SD 大きい人の球の速さの差（mph）", "Ball speed difference for +1 SD (mph)"), fontsize=11)
    from matplotlib.lines import Line2D
    dot = dict(marker="o", ls="", ms=9, mew=2)
    fig.legend(handles=[Line2D([], [], color=BLUE, lw=2, label=tr("体格とほかの動きが同じ人どうし", "Same body size and other movements")),
                        Line2D([], [], color=ORANGE, lw=2, label=tr("さらに腕・バットの速さも同じ人どうし", "Also same arm / bat speed")),
                        Line2D([], [], color="#52514e", label=tr("関係を確認できた", "Relation confirmed"), **dot),
                        Line2D([], [], color="#52514e", mfc="#fcfcfb", label=tr("確認できなかった", "Not confirmed"), **dot)],
               loc="upper center", ncol=4, frameon=False, fontsize=11.5)
    fig.text(0.01, 0.01, tr("線は 95% 信頼区間。判定は多重比較を補正（Holm）。", "Lines: 95 % confidence intervals. Confirmed = p < 0.05 after Holm correction. ") + credit(), color=MUTED, fontsize=9.5)
    fig.tight_layout(rect=(0, 0.035, 1, 0.93))
    fig.savefig(out("speed_effects.png"), dpi=130)
    plt.close(fig)


def lead_force(result):
    """Pitch speed against lead-leg force, both with everything else in the Q2 model taken out."""
    import speed_model as sm
    d = features("pitching")
    q = result["pitching"]["Q2_beyond_speed"]
    p = sm.people(d, ["arm_speed"] + sm.SIZE + sm.MECHANICS["pitching"], "ball_speed")
    X = sm.design(p, [c for c in q["base"] + q["added"] if c != "lead_grf"])
    x, y = (p[c].to_numpy() - X @ sm.fit(X, p[c].to_numpy()) for c in ("lead_grf", "ball_speed"))
    slope = (x @ y) / (x @ x)
    assert abs(slope * p.lead_grf.std() - q["effects"]["lead_grf"]["per_sd"]) < 0.01
    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    ax.scatter(x, y, s=46, color=BLUE, alpha=0.75, edgecolor="#fcfcfb", lw=1)
    line = np.array([x.min(), x.max()])
    ax.plot(line, slope * line, color=BLUE, lw=2)
    ax.axhline(0, color="#c3c2b7", lw=1)
    ax.axvline(0, color="#c3c2b7", lw=1)
    _, pair = example_pair(d)
    where = [p.index.get_loc(u) for u in pair.index]
    ax.scatter(x[where], y[where], s=95, color=ORANGE, edgecolor="#0b0b0b", lw=1.2, zorder=4, label="GIF の 2 人")
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("投手 100 人：踏み出し足の力が強い人ほど速い傾向", loc="left", fontsize=14)
    ax.set(xlabel="踏み出し足の力（同じ条件の人との差、体重比）", ylabel="球速（同じ条件の人との差、mph）")
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    fig.text(0.01, 0.01, f"条件 = 腕の速さ・体格・ほかの動き。{credit()}", color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(output_path("body_efficiency", "lead_leg_force.png"), dpi=130)
    plt.close(fig)


def example_pair(d):
    """The two pitchers whose lead-leg force differs most among pairs of the same handedness with arm speed
    within 0.2 m/s, height within 3 cm and mass within 5 kg. Each is shown by the pitch nearest their mean force."""
    p = d.dropna(subset=["lead_grf"]).groupby("user").agg(
        side=("side", "first"), height=("height", "mean"), mass=("mass", "mean"),
        arm=("arm_speed", "mean"), grf=("lead_grf", "mean"), ball=("ball_speed", "mean"))  # ball: shown, not used to choose
    pairs = [(abs(a.grf - b.grf), i, j) for (i, a), (j, b) in itertools.combinations(p.iterrows(), 2)
             if a.side == b.side and abs(a.arm - b.arm) <= 0.2 and abs(a.height - b.height) <= 0.03
             and abs(a.mass - b.mass) <= 5]
    users = sorted(max(pairs)[1:], key=lambda u: p.grf[u])
    return [d.loc[(d[d.user == u].lead_grf - p.grf[u]).abs().idxmin()] for u in users], p.loc[users]


BONES = [("rear_ankle_jc", "rear_knee_jc"), ("rear_knee_jc", "rear_hip"), ("rear_hip", "lead_hip"),
         ("thorax_prox", "rear_mid"), ("shoulder_jc", "glove_shoulder_jc"),
         ("glove_shoulder_jc", "glove_elbow_jc"), ("glove_elbow_jc", "glove_wrist_jc"),
         ("shoulder_jc", "elbow_jc"), ("elbow_jc", "wrist_jc"), ("wrist_jc", "hand_jc"),
         ("lead_hip", "lead_knee_jc"), ("lead_knee_jc", "lead_ankle_jc")]
LEAD = {"lead_knee_jc", "lead_ankle_jc"}


def pair_gif(cache):
    d = features("pitching")
    shown, means = example_pair(d)
    joints = sorted({j for b in BONES for j in b} - {"rear_mid"})
    lm = bf.release_csv("pitching_landmarks", cache, ["session_pitch", "time", "BR_time"] + sum(map(bf.xyz, joints), []))
    fo = bf.release_csv("pitching_force_plate", cache, ["session_pitch", "time", "BR_time"] + bf.xyz("lead_force"))
    t = np.arange(-0.60, 0.1501, 1 / 90)
    clips = []
    for r in shown:
        g, f = lm[lm.session_pitch == r.trial], fo[fo.session_pitch == r.trial]
        s = g.time.values - g.BR_time.iloc[0]
        pos = {j: np.column_stack([np.interp(t, s, g[c]) for c in bf.xyz(j)]) for j in joints}
        pos["rear_mid"] = (pos["rear_hip"] + pos["lead_hip"]) / 2
        force = np.linalg.norm(f[bf.xyz("lead_force")].values, axis=1) / (r.mass * bf.G)
        clips.append((pos, np.interp(t, f.time.values - f.BR_time.iloc[0], force)))
    fig = plt.figure(figsize=(9, 7.4))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.45, 1], hspace=0.16, wspace=0.04,
                            left=0.08, right=0.98, top=0.85, bottom=0.13)
    axes = [fig.add_subplot(grid[0, i]) for i in (0, 1)]
    low = fig.add_subplot(grid[1, :])
    fig.text(0.02, 0.955, tr("腕の速さも体格もほぼ同じ 2 人でも、力が強いほうが速いとは限らない",
                               "Nearly the same arm speed and size: more force is not always a faster pitch"), fontsize=15)
    colours = (ORANGE, BLUE)
    curves = []
    for (pos, force), colour, r in zip(clips, colours, shown):
        low.plot(t * 1000, force, color=colour, lw=2, alpha=0.25)
        curves.append(low.plot([], [], color=colour, lw=2.5)[0])
    cursor = low.axvline(t[0] * 1000, color=MUTED, lw=1)
    low.axvline(0, color="#52514e", lw=1, ls=(0, (4, 3)))
    low.text(6, 0.05, tr("リリース", "release"), color="#52514e", fontsize=11, transform=low.get_xaxis_transform())
    low.set(xlim=(t[0] * 1000, t[-1] * 1000), ylim=(0, None), xlabel=tr("リリースまでの時間（ミリ秒）", "Time from release (ms)"))
    low.set_ylabel(tr("踏み出し足の力（体重比）", "Lead-leg force (body weights)"), fontsize=11)
    low.grid(color=GRID, lw=0.8)
    fig.text(0.02, 0.02, tr("1 組の例（球速を見ずに選択）。全体の傾向とは逆の組。",
                                "One pair, chosen without looking at pitch speed; it goes against the overall trend.\n") + credit(), color=MUTED, fontsize=9.5)

    def update(i):
        for ax, (pos, force), colour, r, m in zip(axes, clips, colours, shown, means.itertuples()):
            ax.cla()
            ax.axis("off")
            for a, b in BONES:
                lead = b in LEAD
                ax.plot(*zip(pos[a][i, [0, 2]], pos[b][i, [0, 2]]), color=colour if lead else "#52514e",
                        lw=5 if lead else 2.5, solid_capstyle="round")
            head = pos["thorax_prox"][i] + [0, 0, 0.17]
            ax.scatter(head[0], head[2], s=330, color="#52514e", zorder=3)
            x0 = pos["rear_ankle_jc"][0, 0]
            ax.plot([x0 - 0.7, x0 + 2.4], [0, 0], color="#c3c2b7", lw=1.5, zorder=0)
            foot = pos["lead_ankle_jc"][i]
            if force[i] > 0.05:
                ax.annotate("", (foot[0], 0.02 + 0.32 * force[i]), (foot[0], 0.02),
                            arrowprops=dict(arrowstyle="-|>", color=colour, lw=3, alpha=0.75))
            ax.set(xlim=(x0 - 0.7, x0 + 2.4), ylim=(-0.08, 1.95), aspect="equal")
            ax.set_title(tr(f"力 {m.grf:.1f} 倍 ・ 腕 {m.arm:.1f} m/s ・ {m.height * 100:.0f} cm {m.mass:.0f} kg\n球速 {m.ball:.0f} mph",
                            f"Force {m.grf:.1f} BW, arm {m.arm:.1f} m/s, {m.height * 100:.0f} cm {m.mass:.0f} kg\nPitch speed {m.ball:.0f} mph"),
                         fontsize=12, color="#0b0b0b")
        for line, (_, force) in zip(curves, clips):
            line.set_data(t[:i + 1] * 1000, force[:i + 1])
        cursor.set_xdata([t[i] * 1000] * 2)

    frames = list(range(len(t))) + [len(t) - 1] * 12
    animation.FuncAnimation(fig, update, frames=frames).save(
        out("lead_leg_pair.gif"), writer="pillow", fps=15, dpi=75)
    plt.close(fig)
    print("pair:", [(int(r.user), r.trial) for r in shown])
    print(d[d.user.isin(means.index)].groupby("user")[["ball_speed", "arm_speed", "lead_grf"]].mean())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--lang", choices=["ja", "en"], default="ja")
    args = parser.parse_args()
    cache, EN = args.cache, args.lang == "en"
    if EN:
        plt.rcParams["font.family"] = "DejaVu Sans"
    result = json.loads(output_path("body_efficiency", "speed_model.json").read_text())
    scatter(result)
    effects(result)
    if not EN:
        lead_force(result)
    pair_gif(cache)
