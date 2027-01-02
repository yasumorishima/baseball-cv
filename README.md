# baseball-cv: Baseball Skeleton Analysis with Computer Vision

## ひと目でわかる（野球ファン向けの説明）

**問い:** 球の速い投手、打球の速い打者は、体の動きの何が違うのか？

**やったこと:** 研究用に公開されているモーションキャプチャ（体に付けた印の動きをカメラで 3D に記録したデータ、OpenBiomechanics Project）の**投手 100 人・打者 98 人**（投球 411 球・スイング 677 本。測定に欠けのある打者 2 人は動きの比較から除外）を使い、どの動きが球の速さと関係するかを調べました。調べ方と判定の決まりは、結果を見る前に[文書で固定](body_efficiency/SPEED_MODEL_PLAN.md)しています。

<p align="center"><img src="data/output/skeleton_pitching_anim.gif" alt="投球動作を 3D の棒人間で再現したアニメーション" width="420"></p>

**わかったこと:**

1. **球の速さの違いの約 7 割は、腕やバットの速さの違いで説明できる。** 投手は腕の速さだけで 68%、打者はバットの速さだけで 70%。バットが 1 mph 速い打者は、打球が平均 1.2 mph 速い。腕もバットも球を直接動かすので、これは当然に近い結果です。知りたいのは、その先の体の動きです。

<p align="center"><img src="data/output/body_efficiency/speed_vs_ball.png" alt="腕の速さと球速、バットの速さと打球の速さの散布図" width="820"></p>

2. **投手で関係を確認できた動きは 3 つ。** 胸の回転が速い人、腕が大きくしなる人、踏み出し足が地面を押す力の強い人ほど、球が速い（ほかの動きと体格をそろえて、標準的な幅でそれぞれ 1.7・1.6・1.3 mph の差）。
3. **踏み出し足の力は、腕の速さが同じ人どうしで比べても差が残る（約 1 mph）。** 着地の瞬間の衝撃を除いて比べ直しても残りました。胸の回転と腕のしなりは、腕の速さをそろえると差を確認できなくなるので、腕を速くすることを通じて関係していると考えられます。
4. **踏み出し幅は、投手でも打者でも、球の速さとの関係を確認できませんでした。**
5. **打者は、どの動きが効いているのかを絞り込めませんでした。** 胸や腰の回転が速い打者ほど打球も速いのですが、これらの動きは互いに連動していて、1 つずつの分は分けられません。バットの速さがわかっていれば、体の動きを足しても打球の速さの予測は良くなりません。

<p align="center"><img src="data/output/body_efficiency/speed_effects.png" alt="体の動きごとの、球の速さとの関係の大きさと確かさ" width="900"></p>

**2 人を見比べても、理由はわからない。** 下の 2 人は腕の速さも体格もほぼ同じですが、踏み出し足の力が弱い左の投手のほうが 2.5 mph 速い。100 人の傾向とは逆です。同じ条件で選べる 30 組のうち、力の強いほうが速いのは 20 組でした。

<p align="center"><img src="data/output/body_efficiency/lead_leg_pair.gif" alt="腕の速さと体格がほぼ同じ 2 人の投手の動きと、踏み出し足が地面を押す力" width="640"></p>

**注意:** 一つの施設で一度ずつ測ったデータです。「関係がある」であって「その動きを変えれば速くなる」という意味ではありません。「確認できなかった」も「関係がない」という証明ではありません。

> **訂正（2026-12-22）:** 以前ここにあった「腕の速さが同じでも体の使い方で 10 mph 違う」「バットの速さより体重移動が大事」という結論は、計算の誤りがあったため取り下げました。[何が間違っていたか](#what-was-withdrawn-2026-12-22)。Zenn と DEV.to（英語版）の投球・打撃の記事は、2026-12-24 に今の結果へ書き換えました。

**自分の動画でも:** スマホで撮った投球の動画 1 本から、好きな向きに回せる 3D リプレイを作れます（元の映像は保存しません）。
**→ [スマホでの撮り方と使い方（見本の3Dも触れます）](https://yasumorishima.github.io/baseball-cv/)**（ブラウザだけでも試せます。[文章だけの版](docs/phone-guide.md)）。どこまで信頼できるかは下の [Your own video](#your-own-video-pitcher-or-batter) にあります。

<p align="center"><img src="data/output/video_pose/video_pose_demo.gif" alt="投球動画から作った棒人間と、手首の速さのグラフ。着地とリリースは、推定を点線、実際を実線で示す" width="420"></p>
<p align="center"><sub>点線＝プログラムの推定、実線＝実際（AI が画像を見て付けた正解）。この動画は、着地の推定が約 0.12 秒早く外れた例です。</sub></p>

```mermaid
flowchart LR
  A[モーションキャプチャ<br>または自分の動画] --> B[棒人間<br>関節の角度・速さ]
  B --> C[投手 100 人 / 打者 98 人の<br>動きを表に]
  C --> D[球の速さとの関係<br>グラフ・アニメ]
```

データの利用条件: OpenBiomechanics のデータと、それから作ったもの（`data/` 以下すべて）は CC BY-NC-SA 4.0（出典表示・非営利・同じ条件で共有）。詳しくは下の License Disclaimer を参照してください。

---

Biomechanical skeleton analysis pipeline for baseball pitching and hitting motions. Combines motion capture data (C3D) with computer vision (MediaPipe) to extract joint angles, angular velocities, and correlate body mechanics with performance metrics.

## Pipeline Overview

| Section | Script | Description |
|---------|--------|-------------|
| **Getting Started** | `core/skeleton_c3d.py` | Load Driveline OBP C3D files with [ezc3d](https://github.com/pyomeca/ezc3d) → 3D skeleton visualization & animation |
| | `video_pose/skeleton_video.py` | MediaPipe Pose detection on video → skeleton overlay & keypoint CSV |
| | `core/skeleton_analysis.py` | Joint angle & angular velocity extraction from C3D data |
| **Your own video** | `video_pose/video_pose.py` | Pitcher or batter clip (e.g. a phone) → **skeleton-lines-only** video + 2D joint angles, sides and rough events ([below](#your-own-video-pitcher-or-batter)) |
| **Ball speed analysis** | `body_efficiency/build_speed_features.py` | One row per trial for all 100 pitchers / 98 hitters, from OBP's own measurements |
| | `body_efficiency/speed_model.py` | What goes with pitch speed / exit velocity: pre-registered, cross-validated, between people and inside the same person ([below](#what-goes-with-ball-speed)) |
| | `body_efficiency/plot_speed_model.py` | The figures and the GIF |
| **Earlier exploration** | `core/statcast_correlation.py`, `lead_leg_block/`, `head_stability/`, `body_efficiency/movement_quality_chain.py` | First pass on 60 pitchers / 40 hitters. Uses our own foot strike detector, which is inaccurate for pitchers ([details](#what-was-withdrawn-2026-12-22)): do not quote its numbers |

### Folders

| Folder | What is in it |
|--------|---------------|
| `core/` | Shared C3D code: loading, skeleton, joint angles, features (`statcast_correlation.py`), `paths.py` |
| `body_efficiency/` | Ball speed analysis (`speed_model.py`, plan, figures); the withdrawn efficient throwing / hitting scripts |
| `lead_leg_block/` | Lead-leg block (front-leg brace) analyses and GIFs (earlier exploration) |
| `head_stability/` | Head stability analyses (earlier exploration) |
| `bat_path/` | 3D bat path of a motion-capture swing (`bat_path.py`, web page) |
| `video_pose/` | Your own video (`video_pose.py`) and every check of it (validation, Penn Action, TU Delft, Claude labels) |
| `data/output/<folder>/` | What each folder's scripts write |
| `data/output/` (top level) | Only the images that articles and the profile page link to by URL; they stay here so those links keep working |
| `data/output/published/` | Images for articles and other outside pages from now on (copies; never moved or renamed) |

Run scripts from the repository root, e.g. `python body_efficiency/efficient_thrower_gif.py`.

## バットの軌道 3D / 3D bat path (`bat_path/`, 2026-12-24)
<p align="center"><img src="data/output/bat_path/bat_path.gif" alt="プロの打者1人のスイング。バットの通り道が速さで色分けされた面になり、スイング速度、軌道の角度、バットの傾きが表示される" width="820"></p>

公開データのモーションキャプチャ（動画からの推定ではありません）から、バットの通り道を回せる 3D の画面で描きます。

```bash
python bat_path/bat_path.py --cache data/cache --swing 478_1     # -> data/output/bat_path/bat_478_1.html (one self-contained file, git-ignored)
python bat_path/bat_path.py --cache data/cache --check           # the calculation against OBP's own values
```

| 310 swings of 46 hitters not used to set up the calculation | median difference | 90 % within | largest |
|---|---|---|---|
| bat speed | +0.4 mph | 1.7 mph (2.8 km/h) | 2.3 mph |
| attack angle | +0.15° | 0.44° | 0.95° |

- This checks the calculation, not the measuring system: both come from the same recordings ([numbers](data/output/bat_path/bat_check.json)). Bat tilt has no official value to compare.
- OBP's "at contact" values fit the frame 2 frames (0.006 s) before its contact time, so the page says インパクト直前 (just before contact). The angle rises about 3° per frame there.
- The angle keeps rising until the hit: from the 8 frames before it only, about +10° for the swing shown (9 to 12° with other settings; +2.6° in the table's definition), and 11° as the median of 675 swings. An estimate, with nothing official to compare.
- The published frames are not evenly 1/360 s apart: their times are whole milliseconds (3, 3, 3, 2 ms ...), so in every 4th or 5th frame all markers move only 2/3 of a step. The script finds the pattern from the bat and draws at even times; unevenness of the drawn steps, median of 675 swings: 22 % raw, 1.8 % smoothed only, 0.7 % with the times. In 19 of the swings no pattern was found and 1/360 s is used.
- Home plate is placed from the force plates and OBP's photo. The ball tracker's contact points (515 swings) put it at the same place sideways and 5 to 9 cm further back. In OBP's hitting tables `lhjc` / `rhjc` are the hands; the hips are `left_hip` / `right_hip`.

## Articles

The pitching and hitting articles, on Zenn (Japanese) and DEV.to (English), were rewritten on 2026-12-24 with the current results; the first versions contained the conclusions withdrawn on 2026-12-22.

| Section | Title | Links |
|---------|-------|-------|
| Getting Started | 3D Skeleton Detection from Baseball Motion Capture Data | [Zenn](https://zenn.dev/shogaku/articles/baseball-cv-skeleton-biomechanics) · [DEV.to](https://dev.to/yasumorishima/3d-skeleton-detection-from-baseball-motion-capture-data-with-driveline-c3d-29ja) |
| Pitching Analysis | What Do Hard-Throwing Pitchers Do Differently? | [Zenn](https://zenn.dev/shogaku/articles/baseball-cv-efficient-throwing) · [DEV.to](https://dev.to/yasumorishima/why-two-pitchers-with-the-same-arm-speed-differ-by-10-mph-a-motion-capture-analysis-ljk) |
| Hitting Analysis | What Do Hitters with High Exit Velocity Do Differently? | [Zenn](https://zenn.dev/shogaku/articles/baseball-cv-hitting-frontleg) · [DEV.to](https://dev.to/yasumorishima/does-exit-velocity-come-from-the-front-foot-exploring-driveline-motion-capture-data-4d40) |

## Results

### Getting Started: Skeleton Visualization & Joint Angles

C3D files store 3D marker coordinates captured by optical motion capture. Each frame records the XYZ position of every marker attached to the athlete's body.

- **Pitching data**: 45 markers, 360 Hz, ~726 frames per trial
- **Hitting data**: 55 markers (45 body + 10 bat), 360 Hz, ~804 frames per trial

ezc3d loads the binary C3D format and returns arrays ready for NumPy/matplotlib:

```python
import ezc3d

c3d = ezc3d.c3d("data/raw/000870_003252_74_195_002_FF_808.c3d")
points = c3d["data"]["points"]  # shape: (4, n_markers, n_frames)
labels = c3d["parameters"]["POINT"]["LABELS"]["value"]
```

**Pitching motion** (45 body markers, 360 Hz):

![Pitching Skeleton](data/output/skeleton_pitching_anim.gif)

Wind-up → stride → arm acceleration → ball release, rendered as a 3D stick figure.

**Hitting motion** (45 body + 10 bat markers, 360 Hz):

![Hitting Skeleton](data/output/skeleton_hitting_anim.gif)

The 10 bat markers (red) are rendered separately from the body skeleton, making bat path visible alongside the hitter's kinematics.

> I contributed a bug fix to ezc3d ([PR #384](https://github.com/pyomeca/ezc3d/pull/384)) — fixing an `__eq__` early return bug — and then used the library for this analysis.

---

For setups without C3D equipment, Google's MediaPipe Pose detects 33 skeletal landmarks from standard video in real time.

```python
import mediapipe as mp

mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    static_image_mode=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
```

Outputs a keypoint CSV and an annotated video overlay. The pitching and hitting analyses below use C3D data, but MediaPipe is a practical entry point when professional equipment isn't available.

---

Joint angles (how much each joint opens/closes) and angular velocities (how fast each joint rotates, in degrees/sec) are computed frame-by-frame from the C3D marker positions.

**Pitching — Joint Angles across full motion:**

![Kinematic Sequence](data/output/kinematic_sequence_pitching.png)

| Joint | Min | Max | Range |
|-------|-----|-----|-------|
| Elbow Flexion (R) | 50.5° | 156.7° | 106.3° |
| Shoulder Abduction (R) | 4.6° | 117.7° | 113.1° |
| Trunk Rotation | 0.0° | 58.0° | 57.9° |
| Knee Flexion (R) | 99.1° | 163.8° | 64.7° |

Elbow flexion spans ~106° — the arm goes from nearly straight at extension to sharply bent near max external rotation, then extends again at release.

**Angular Velocities — when does each joint move fastest?**

![Angular Velocity](data/output/core/angular_velocity_pitching.png)

The time-series shows each joint's rotational speed per frame. This reveals the proximal-to-distal kinematic sequence: hips and trunk rotate first, followed by the shoulder, then elbow and wrist.

> 📝 [3D Skeleton Detection from Baseball Motion Capture Data](https://zenn.dev/shogaku/articles/baseball-cv-skeleton-biomechanics) (Zenn · [DEV.to](https://dev.to/yasumorishima/3d-skeleton-detection-from-baseball-motion-capture-data-with-driveline-c3d-29ja))

---

### What goes with ball speed

All 411 pitches of 100 pitchers and 677 swings of 98 hitters. Questions, variables, statistics and decision rules were fixed in
[`SPEED_MODEL_PLAN.md`](body_efficiency/SPEED_MODEL_PLAN.md) before the model was run; it was run once; later corrections and additions are listed there and marked "post hoc" here. One row per person (mean of their
trials); models that are compared use the same people. "Predicted" = 10-fold cross-validated R², i.e. for people not used in the fit.

| | Pitchers (pitch speed) | Hitters (exit velocity) |
|---|---|---|
| People | 100 | 97 (first three rows), 96 (rest) |
| Arm / bat speed alone, R² [95 % CI] | **0.68** [0.56, 0.78] | **0.70** [0.59, 0.82] |
| Predicted | 0.67 | 0.68 |
| Spread between people with the same arm / bat speed (SD) | 2.7 mph | 3.7 mph |
| + body size | predicted 0.65 | predicted 0.68 |
| + body size + all movements | predicted **0.69** (block p = 0.0006) | predicted 0.67 (p = 0.28) |
| Body size only → + all movements, without arm / bat speed | predicted 0.02 → **0.35** (p = 0.0001) | predicted 0.15 → **0.23** (p = 0.001) |

**Pitchers: difference in pitch speed for +1 SD of each movement** (mph, 95 % CI; bold = Holm-adjusted p < 0.05)

| Movement (1 SD) | Same body size and other movements | Also same arm speed |
|---|---|---|
| Peak lead-leg ground force (0.30 body weights) | **+1.3** [0.6, 2.2] | **+1.0** [0.5, 1.6] |
| Torso rotation speed (85 °/s) | **+1.7** [0.8, 2.6] | +0.7 [0.0, 1.3] |
| Layback, shoulder external rotation (9.9°) | **+1.6** [0.8, 2.3] | +0.3 [−0.3, 0.9] |
| Centre-of-mass speed (0.24 m/s) | +0.6 [−0.6, 1.7] | +0.3 [−0.5, 1.0] |
| Hip-shoulder separation (6.5°) | +0.2 [−0.8, 1.1] | +0.2 [−0.5, 0.8] |
| Lead-knee extension (11°) | +0.1 [−0.8, 1.1] | 0.0 [−0.6, 0.6] |
| Stride length (5.6 % of height) | −0.1 [−1.3, 1.2] | −0.3 [−1.0, 0.5] |
| Pelvis rotation speed (91 °/s) | −0.2 [−1.1, 0.6] | +0.2 [−0.3, 0.8] |

- **Lead-leg force** goes with pitch speed beyond arm speed. Post hoc: without the landing impact (peak from 50 ms after foot plant to
  release) it is +1.1 [0.5, 1.7] mph at the same arm speed, Holm p = 0.002; with the mean of the last 80 ms, +0.8 [0.3, 1.4], Holm p = 0.03
  (98 pitchers: in two sessions the force plate clock is out of step with the markers; with those two included it was not shown).
- **Torso rotation and layback** stop showing once arm speed is held equal, consistent with working through the arm. Both go with arm speed
  itself (Holm p = 0.02 and 0.0008); with age and playing level added, only layback does (torso rotation Holm p = 0.10, post hoc).
- **Hitters:** the movements together go with exit velocity (p = 0.001) and with bat speed (p = 0.001), but no single one passes when the others are
  held equal. One at a time (post hoc, same body size only): torso rotation +2.2, pelvis rotation +1.7, centre-of-mass speed +1.6,
  lead-leg force +1.6 mph pass (Holm p < 0.05); stride +0.5 and separation +0.7 do not.
- **Pitchers one at a time** (post hoc): torso rotation +2.0, layback +1.9, lead-leg force +1.8, hip-shoulder separation +1.3 pass; stride +1.0,
  centre-of-mass speed +1.0, knee extension +1.1 and pelvis rotation +0.3 do not.
- The three confirmed relations with pitch speed stay when age and playing level are added. With each hitter's best swing instead of the mean, the
  hitters' movement block beyond bat speed reaches p = 0.03 (predicted 0.72 → 0.73); the planned result stays "not shown".

**Inside the same person** (402 pitches of 99 pitchers, 626 swings of 95 hitters): the only variable that goes with a faster ball is arm speed (+0.2 mph per
SD) and bat speed (+0.9 mph per SD). Everything measured explains only 14 % / 7 % of the trial-to-trial differences. Attack angle, impact
position and incoming pitch speed were not shown to matter for hitters either (513 swings).

![Lead-leg force and pitch speed](data/output/body_efficiency/lead_leg_force.png)

The two orange dots are the pitchers of the GIF at the top. They were chosen by a rule that does not use pitch speed (same handedness, arm
speed within 0.2 m/s, height within 3 cm, mass within 5 kg, largest difference in force). In 20 of the 30 pairs that match this way, the
pitcher with more force throws faster.

**Limits:** one lab, one session per person, mostly college players; observational, so no claim that changing a movement changes ball
speed. "Not shown" is not "no effect": see the intervals.
Movements that go together (stride and centre-of-mass speed; pelvis and torso rotation) are hard to separate. Arm speed is the wrist's peak
speed just before release, with the ball still in the hand, so its link with pitch speed is close to mechanical; it also flattens at
high arm speeds (post hoc, p = 0.007). The bat speed relation had been seen before the plan was written (stated there).
All numbers: [`speed_model.json`](data/output/body_efficiency/speed_model.json).

### What was withdrawn (2026-12-22)

The earlier "efficient throwing" (R² 0.49 → 0.67) and "efficient hitting" (R² 0.16 → 0.60) results, on 60 pitchers and 40 hitters:

- **"Bat speed" was wrist speed.** It correlates only 0.37 with OBP's measured bat speed (38 matched hitters). Measured bat speed explains
  63 % of exit velocity on those same hitters; the wrist speed, 10 %.
- **The steps compared different people.** Adding stride dropped the hitters from 40 to 27. On the same 27, stride moves R² from 0.49 to
  0.55, not 0.17 to 0.55 (5-fold cross-validated: 0.24 → 0.31).
- **The groups were split on the outcome.** "Top 20 % vs bottom 20 %" was sorted by how fast the ball was for the arm / bat speed, so a gap was
  guaranteed and says nothing about mechanics.
- **Foot strike was detected too early** in pitchers: median 125 ms before OBP's force-plate time, within 30 ms in only 24 of 58 pitches. Stride, braking
  and "lead leg" values depend on it (stride correlates 0.43 with OBP's).

The scripts and images stay in the repository because published articles link to the images.

---

## Your own video (pitcher or batter)

**はじめての方は [スマホでの撮り方と使い方](https://yasumorishima.github.io/baseball-cv/) へ。** 動画を入れるだけの手順です。ここから下は、詳しい説明と検証の結果です。

### かんたんに言うと
動画 1 本（スマホでも可）から、次の 3 つを作ります。元の映像は保存せず、線だけを残します。

- **棒人間の動画**（関節を線で結んだもの。投手は投げる腕、打者はバットが赤）
- **関節の角度**（ひざ・ひじ・体の傾きなど、フレームごと）
- **タイミング**: 踏み出した足が着いた瞬間と、ボールが手から離れた瞬間（打者はインパクト）

<p align="center"><img src="data/output/video_pose/video_pose_demo.gif" alt="棒人間と手首の速さのグラフ。手首がいちばん速い瞬間をリリースと推定する" width="460"></p>

下のグラフは投げる腕の手首の速さです。**いちばん速い瞬間を「リリース」と推定**します。実際にボールが離れる瞬間より
少し（この動画では 21 ms ＝ 約 50 分の 1 秒）早めに出ます。黄色は前の足の着地で、この動画では推定（点線）が実際（実線）より
約 0.12 秒早く、外れた例です（詳しくは下の「足が着いた瞬間はどれくらい合う？」）。「実際」は、AI（Claude）が画像を見て付けた正解です。

#### どこから撮ればいい？
<p align="center"><img src="data/output/video_pose/video_pose_camera_views.png" alt="カメラの位置ごとの向き不向き。投手も打者も真横がおすすめ" width="760"></p>

- **三脚で固定して、全身が入るように、真横から**。スローモーション（120〜240 fps）や 60 fps だとさらに良い。
- 後ろから（センター側・捕手側）は、投げる腕や踏み出し足、タイミングを間違えやすい。
- **投げる腕の左右を間違えることがあります**（別の 9 人の映像で 72 本中 3 本、中継のような映像で 141 本中 17 本）。間違えると、着地・リリース・ひじの角度もずれます。
  `summary.json` の `active_arm`（left = 左、right = 右）が実際の腕と合っているか確かめてください。判定が怪しいときは `warnings` に注意が出ますが、出ない間違いもあります。
- 30 fps で暗い場所（シャッターが遅く腕がブレる）だと、リリースを大きく外すことがある。
- 投手を真横から撮ると、ひざの角度は 2〜8°、体の傾きは 3〜10° の誤差でした（モーションキャプチャでの検証）。
  ひじの角度は、2D ではどの 1 方向からでも正確には測れませんでした（下の `--body3d` で改善）。打者はカメラの向きで測りやすい関節が違います（下の表）。

#### ひじと体の傾きは 3D で（`--body3d`、2026-12-22 追加）
2D の画像だけでは、ひじと体の傾きが大きくずれます。2026 年 11 月公開の「画像から直接 3D の体を推定するモデル」を使うオプションを
付けました。真横から見た 3D の棒人間の動画（`skeleton_3d.mp4`）もできます。実際の 1 球を 6 方向から撮った動画で確かめた誤差（平均）:

| | これまで（2D） | `--body3d` |
|---|---|---|
| 体の前後の傾き（`--tilt` あり） | 24° | **10〜11°** |
| ひじの角度 | 28〜31° | **15〜18°** |

- **`--tilt` にカメラの下向きの角度を入れてください**（水平なら 0。スマホの水準器アプリで測れます）。入れないと傾きの誤差は約 18° です。
- **30 fps の動画では、リリースの瞬間のひじの角度は使えません**（約 25° ずれ、2D より良くなりませんでした）。
- **ひざは 2D のまま**です。グラブ側の真横から撮れば 2D のほうが正確でした（4〜14°）。投げる腕の側からでは 2D が約 20° ずれたので、ひざを見るならグラブ側から撮ってください。
- 1 人・1 球での確認です。打者では確かめていません。

#### 3D リプレイ画面（`replay3d.py`、2026-12-22 追加）
<p align="center"><a href="https://yasumorishima.github.io/baseball-cv/replay.html"><img src="data/output/video_pose/replay3d.gif" alt="iPhone 1台の動画から作った投球の3Dリプレイ。網目の体が動き、ひじの曲がり、着地からの秒数、歩幅が画面に出る。区切りのボタンを押すと、着地からリリースまでだけをゆっくり見られる" width="820"></a></p>

**→ [この見本を、自分で回して見る](https://yasumorishima.github.io/baseball-cv/replay.html)**（約 7 MB。ブラウザで開きます）

動画 1 本から、好きな向きに回せる 3D の画面を作ります。足が着いた瞬間とリリースで自動で止まり、ひじの曲がり、着地からの秒数、歩幅を表示します。
画面でできること（2026-12-30 追加）：

- **区切りごとに見る**：再生バーを「足を上げる・踏み出す・着地からリリース・振り終わり」で色分けしました。ボタンを押すと、その区間だけをゆっくり再生します。区切りの位置は推定なので、ずれの目安をしま模様で示します。「前の脚がいちばん高い」瞬間の目安は ±0.15 秒です。いまの方法はテストに**不合格**でしたが（4 つの基準のうち 1 つ：14 本中 2 本で時刻が出ず、「9 割が 0.2 秒以内」に届かず。この 2 本は投球ではない動画の選び間違い）、残り 12 本のずれが平均 0.028 秒と、前の方法の 0.068 秒より小さかったので使っています。真後ろからの動画では目安を出しません。
- **体の部位を押す**：ひじや足の丸い印を押すと、数値と誤差の目安が出ます。確かめていない数値は出さず、理由を書きます。
- **この数値の根拠**：それぞれの数値をどう確かめたかを、不合格のテストも含めて一覧で見られます。

上は、公開データの iPhone 動画（OpenBiomechanics Project）1 本だけから作ったものです。体の表面は平均的な体形で、本人の姿は出ません（骨の長さは動画からの推定）。

動作を確かめた環境: Chromium、Firefox、WebKit（Safari の土台）と、スマホ設定の Chromium（指の操作、縦と横）。本物のスマホと Safari では、まだ確かめていません。3D 表示（WebGL）が使えない環境では、その旨の文が出ます。

- 身長を入れると、**歩幅は正解との差が 15 cm 以内**でした（正解 1.03〜1.05 m、8 方向で 0.89〜1.08 m。1 人・1 球）。
- **ひじの曲がり**（まっすぐ伸ばすと 0°）は ±26° が目安です。これは平均的な誤差で、一瞬だけ見るともっとずれます。特にずれやすいリリース前後 0.05 秒と、真後ろから撮った動画では表示しません。
- **着地からリリースまでの秒数**は横から撮った投球だけに出します。目安は ±0.10 秒（投げる腕の側から撮った実際の動画 17 本で、
  着地の誤差の 9 割が入る幅）。グラブ側からの実際の映像は、別の 1 球を 2 台のカメラ（360 コマ/秒）で撮ったもので確かめ、
  着地は 0.01 秒未満早いだけでした（着地の基準を厳しく取ると約 0.04 秒早い）。ほかに一般の 5 人（野球の投げ方、50 コマ/秒、8 本）では、
  着地は 8 本中 7 本が 0.05 秒以内でした（真ん中の値は 0.015 秒早い）。残り 1 本は 0.13 秒早く、目安の外です。正解は人ではなく AI が付けたものです。目安は同じ ±0.10 秒にしています。着地が早めに出やすいため、長めに出ることがあります。
- **グラブ側から撮った 50 コマ/秒の動画では、リリースの時刻が当てになりません**。投げる手が頭や体に隠れる間に、手首を反対の手と取り違え、
  上の 8 本中 5 本で 0.06〜0.2 秒早く出ました（3D 計測の手首と比べて。ほかに 1 本は 0.1 秒遅い）。
  そのため、グラブ側・100 コマ/秒未満でボールが見つからない動画では、「着地からリリースまでの秒数」を出しません。「出来事と計測」の一覧の時刻は残るので、リリースの位置がずれることがあると画面に書いています。
  取り違えを直す計算も試しましたが、合格の基準に届かず、腕がぶれて写る動画ではかえって悪くなったため、使っていません。
- **前のひざ**の角度はグラブ側から撮ったときだけ、2D の骨格の横に出します。3D の体のひざは 20° 以上ずれることがあります。
- 体の傾きは、カメラの傾き（`--tilt`）を入れたときだけ表示します。目安は着地で ±24°、リリースで ±12° です（8 台 × 5 通りの 9 割が入る幅。最大では 33° と 35°）。上の動画は傾きが不明なので出していません。
- **ボール（`--ball`、スローモーション専用）:** 手を離れた後のボールを見つけ、リリースの瞬間をボールから決めます。
  試していない動画 20 本のうち 18 本で見つかり、ラベルとの差は中央値 0 ミリ秒、最大 12.5 ミリ秒でした（手の速さから決める方法は約 21 ミリ秒早い）。
  2027-01-02 に同じ 10 人の別の 55 本でも試し、合格しました。240 コマ/秒は 51 本で見つかり、差は最大 5 ミリ秒。120 コマ/秒は 53 本で見つかり、51 本が 20 ミリ秒以内、白い壁の前の 2 本は 50〜60 ミリ秒ほど早く出ました。
  そこを直し、まだ使っていない 50 本で試して合格しました。20 ミリ秒以内は 240 コマ/秒で 50 本中 49 本、120 コマ/秒で 50 本中 47 本です。
  さらに、後ろへ振れる体の一部をボールと取り違えないように直しました。同じ投球の別のコマ 97 本で試すと、120 コマ/秒で正しいものが 93 本から 95 本に増え、誤りは 2 本から 0 本になりました。新しい投手ではまだ確かめていません。
  ボールが 2 コマしか写らずに画面の外へ出る場合も、答えを出せるようにしました。動画の端を切って作った 110 場面（調整に使っていない 6 人の投手）で試して合格しました。
  体の一部をボールと取り違える誤りも直しました。端を切って作った 330 場面（ボールが 1 コマか 2 コマだけ写る）で試すと、誤りは 80 から 5 に減り、正しく拾えていた答えは 1 つも失っていません。ボールが 1 コマしか写らないときは、ほとんど「見つからない」と答えます。
  どれも投げる腕の側から撮った動画で、正解は AI 2 つが別々に付けたものです。スマホの動画とグラブ側では、まだ同じように確かめていません。
- **球速は表示しません。** 正解 28 m/s に対し、カメラの位置によって 22〜35 m/s とばらつき、先に決めた合格の基準を外れました。
- 腰や手の速さ、手の高さも正解と合わなかったので表示しません。
- ボールが手首から 30 cm ほど離れた時をリリースとしているため、その瞬間のボールは手より少し先にあります（上の動画で約 20 cm）。見やすさのため、離れてから 0.03 秒は、手から計算した軌道へつなげて描いています。この間の向きと速さは実際と違います。

#### 足が着いた瞬間はどれくらい合う？（投手、2026-12-25 変更）
以前は「前足が前へ進むのをやめた時」を着地としていて、まだ足が下りている途中でした。「足首が止まった時」に変えました。

| | 以前 | 今 | |
|---|---|---|---|
| 実際の動画 24 本（240 fps）: ずれの中央値 | 96 ミリ秒 | **19 ミリ秒** | |
| 同じ 24 本: ずれが 50 ミリ秒以内 | 1 本 | **19 本（79.2 %）** | 先に決めた合格の基準 80 % に**届かず不合格** |
| モーションキャプチャ 192 球、横と前からの 5 方向: ずれの 9 割が入る幅（30〜120 fps） | 75〜84 ミリ秒 | **33〜44 ミリ秒** | 合格 |

- **テストは不合格でした。** それでも 24 本すべてで以前より正解に近かったため、不合格と書いたうえで採用しました。
- かかとから着いてつま先がゆっくり下りる投げ方では、テストでは最大 0.10 秒早く出ました（足首だけを見ているため）。
- 境目にある動画では、切り出す範囲を変えるだけで着地が動きます（テストの 24 本に、方法を作るときに使った 8 本を足した 32 本で、範囲を 7 通り試すと、2 本が 3 コマより大きく変わりました。いちばん上の棒人間の動画も、範囲を変えると 0.04 秒早い → 0.12 秒早いと変わりました）。
- 関節の位置が毎コマ大きく揺れる粗い動画では、新しい方法は大きく外れます。その手前の揺れから、自動で以前の方法に戻します（`summary.json` に注意が出ます）。
- **動画の正解は AI が付けたものです。** 推定値を見せていない Claude が、画像を見て「足が触れた時」と「足の裏全体が着いた時」を分けて答え、後のほうを正解にしました。人の確認はありません。
  以前、別の聞き方をしたときは、いつも早めに答えて不合格でした。そこで今回の付け方を、別の方法（8 台のカメラの 3D 計測）で着地の時刻を求めてある 1 球（8 方向の映像、答えを知らせずに 16 回）で確かめました。
  判定できた 14 回は**すべて基準の時刻から 25 ミリ秒以内**で、先に決めた合格の基準を満たしました（真ん中の値は約 13 ミリ秒遅め。残り 2 回は足がよく見えず「判定できない」）。
  ただし 1 人・1 球での確認で、「足がどこまで下がれば着地か」の決め方を厳しくすると、真ん中の値は逆に約 24 ミリ秒早め、いちばん外れた回は 42 ミリ秒早めになります。正解にも最大 0.04 秒ほどの幅があると考えてください。
- スマホの動画は 6 本だけです。スローモーションの投球 1 本は約 10 ミリ秒早く、ボールを投げない 30 fps の動き 5 本は、4 本が 0〜3 コマ（0〜0.1 秒）早く、腕を振らない 1 本は 12 コマ（0.4 秒）早く外れました。
- 打者の判定は変えていません。

#### 他の人が映っていても大丈夫？
<p align="center"><img src="data/output/video_pose/video_pose_tracking.gif" alt="左: これまでのルールは立っているだけの人を解析してしまう。右: 改良後は投げている人を追う" width="760"></p>

以前は「いちばん大きく映った人」を解析していたため、手前に立っている人を投手と取り違えることがありました。
2026-12-03 に「**手足がいちばん動いている人**を追い、途中で別の人に乗り換えない」方式に改良しました。
まだ使っていなかった実際の投球動画 20 本で、取り違えは **4 本 → 0 本**（事前に決めた基準で採用）。

#### 実際の動画でどれくらい合う？
<p align="center"><img src="data/output/video_pose/video_pose_real_accuracy.png" alt="実際の投球動画20本で、リリース推定の誤差。改良後は全部±42ms以内" width="620"></p>

- 実験室の 240 fps 動画 20 本（投手 10 人）: リリースの推定は全部 **42 ms（10 フレーム）以内**、だいたい 13〜25 ms 早め。
- テレビ中継のような動画 167 本（30 fps 相当）: 横からなら半分以上が ±1 フレーム以内、後ろからは 2〜4 割。
- 「正解」の多くは Claude（AI）が画像を見て付けたもので、人の目での確認ではありません。詳しい表と注意点は下の
  「How far to trust it」（英語）にあります。

### 使い方（コマンド）

`video_pose.py` turns one clip into a skeleton drawn on a dark background (no pixel of the original video is saved),
a CSV of 2D keypoints and joint angles per frame, and `summary.json` (lead leg, throwing arm, foot plant and
release/contact frames, angles there, warnings). Outputs go to `data/private/<clip name>/`, which git ignores.

```bash
pip install -r video_pose/requirements.txt
python video_pose/easy.py my_pitch.mov --arm right --see chest --height 178   # everything in one go: finds the throw, 3D, replay page (docs/phone-guide.md)
python video_pose/video_pose.py --input my_pitch.mp4 --mode pitch --view side-glove     # pitcher views below
python video_pose/video_pose.py --input my_pitch.mp4 --mode pitch --view side-glove --pose-mode performance  # larger model, slower
python video_pose/video_pose.py --input my_swing.mp4 --mode bat --view side           # where the camera stands (see below)
python video_pose/video_pose.py --input game.mp4 --mode bat --view side --pick 640,360 --start 2.0 --end 4.5
python video_pose/video_pose.py --input slowmo.mov --mode pitch --view side-glove --fps 240   # slow motion saved at a lower rate
python video_pose/video_pose.py --input my_pitch.mp4 --mode pitch --view side-glove --body3d --tilt 5   # + 3D elbow and trunk; camera points 5 deg down
```
<details>
<summary><b>オプションの詳しい説明（--fps, --track, --view, バットの描画）</b></summary>

`--fps` is the real (capture) rate when the file plays slower; filters, offsets and times then use it, while frame
numbers and `--start` / `--end` stay the file's. Frames are counted by decoding from the start (no seeking), so they
match `label.html` and `claude_label.py` in video-pose-eval: on the OBP iPhone clip, seeking had landed one frame late
from frame 515 on (fixed 2026-12-03). Earlier results are unaffected: the blur check sought frame 700 of the OBP videos, which was exact on all 8 (checked), and the owner's clips gave the same events when re-run.
Which person is followed (`--track`, since 2026-12-03 `motion`): every person box is linked into tracks and the one
that moves its wrists and ankles most around its hips is kept; where it is not seen the frame stays empty instead of
switching to someone else. The old rule (`--track nearest`: largest box first, then the nearest box) followed a
bystander or jumped to one in 6 of 19 TU Delft clips; on 20 new clips (`tudelft_tracking_eval.py`, pre-registered
commit ab4c8da) the wrong person was followed in 4/20 by the old rule and 0/20 by the new one, with the same release
times where both followed the pitcher ([result](data/output/video_pose/tudelft_tracking_eval.json)). `--pick X,Y` still chooses
the person by hand.
`--view` (batter): `side` (square to the batter, either side), `pitcher45-chest` / `catcher45-chest` (45° toward the
pitcher / catcher on the side the batter faces), `pitcher45-back` / `catcher45-back` (the same behind the batter's
back), `pitcher` (straight in front), `catcher` (straight behind).
`--view` (pitcher, seen from the pitcher; the arm side is the side the chest faces at the set position): `side-glove`,
`side-arm` (square to the glove / throwing-arm side), `home45-glove`, `home45-arm`, `behind45-glove`, `behind45-arm`
(45° toward home plate / centre field), `home` (from home plate), `behind` (from centre field). It moves the release
estimate by the typical lag of the wrist-speed peak from that direction (table below); without it, release = the peak.

Batter clips also draw the **bat in red** (body in one colour, like the C3D hitting skeleton above): a COCO object
detector (official YOLOX-m, Apache-2.0, fetched once and sha256-checked) finds a "baseball bat" box near the hands,
and the bat is drawn as that box's diagonal (from the corner nearest the hands). At 30 fps the fast part of the swing blurs and the
bat is usually not found there, and such frames show no bat. An option, `--bat-estimate` (**off by default**), fills
frames from 0.5 s before foot plant to 0.3 s after contact with the bat **estimated from the body alone, drawn dashed**: k-nearest neighbours (k = 10) on 2D joint positions and velocities,
built from OBP hitting swings (bat = `blast_hand` → `sweet_spot`) seen by the same virtual cameras
(`estimate_bat_dev.py`, model `data/output/video_pose/bat_direction_knn.npz`, 20,000 rows). Split by hitter: settings chosen on
the 49 even-numbered sessions, then scored once on the other 49 (`data/output/video_pose/bat_direction_validation.json`).
Mid-swing (contact −250…+100 ms), bat angle error in the image, median / 90th percentile:

| | perfect keypoints | keypoint noise 2 % of body height | forearm direction (simple rule) |
|---|---|---|---|
| 30 fps | 8.2° / 26.2° | 9.5° / 29.9° | 61.8° |
| 60 fps | 8.2° / 26.6° | 10.2° / 34.6° | 61.7° |

(Re-fitted and re-scored once on 2026-12-03 with the real hip columns; before, with the hands read as hips: 7.3–9.3°.)

On the owner's real 30 fps dry swings, in frames where the detector did find the bat, the shipped model's
estimate (model before the 2026-12-03 hip fix) was 17° off (median; 90th percentile 49°; 115 frames, mostly the stance). **But mid-swing, where it is
meant to help, it failed on that clip**: compared by eye with the blurred bat in 9 frames (frames 134–148), it pointed
roughly the right way in 1 and was 90–180° off in most others. At 30 fps the wrists and elbows blur too, so the
body keypoints it relies on are wrong there; the motion-capture test, with clean keypoints, cannot show this.
Hence off by default.

</details>

- **Consent first.** Film and process only people who agreed (and their guardians for minors; school and tournament
  rules may also apply). Keep the clips on your own computer; share only the skeleton output.
- Pose weights (rtmlib: YOLOX-m, RTMPose-m) are trained on research-only datasets: non-commercial use.

- 3D weights (`--body3d`: InstantHMR medium, 96 MB, fetched once): SAM License, non-commercial use.

### 3D elbow and trunk (`--body3d`)
`body3d.py` runs [InstantHMR](https://github.com/Naturalpad-studio/InstantHMR) (2026-11) on every frame (about 0.4 s per frame per CPU
core) and adds to the CSV and `summary.json`: `elbow_flexion_3d_left/right`, `trunk_lean_3d` (against the vertical, any
direction) and, for pitchers, `trunk_forward_tilt_3d` (+ = toward the target). For pitchers its wrists also set the throwing arm and the release estimate (since
2026-12-26, although that failed its test by one view: see "Another pose model" under Foot plant). Without the option every output is unchanged.

Checked with the tool's own detection, events and smoothing on 30 / 60 fps clips made from one OBP throw
(`validate_body3d_obp.py`, reference Theia3D, RMSE over about 0.8 s around the throw, mean of 6 cameras, 2D → 3D;
[all numbers](data/output/video_pose/body3d_obp_validation.json)):

| clip | elbow | trunk forward tilt, `--tilt` given | without `--tilt` | lead knee |
|---|---|---|---|---|
| 30 fps, sharp | 27.5° → **14.6°** | 24.0° → **9.7°** | 24.0° → 17.7° | 17.7° → 14.4° |
| 30 fps, full 1/30 s blur | 30.6° → **18.4°** | 23.6° → **9.6°** | 23.6° → 18.0° | 18.1° → 13.9° |
| 60 fps, full 1/60 s blur | 29.7° → **17.1°** | 23.7° → **10.6°** | 23.7° → 18.0° | 17.9° → 14.4° |

- Rule fixed before the first run: offered if 3D is lower on at least 5 of 6 cameras in every setting. Elbow 6 / 5 / 6 and trunk 6 / 6 / 6
  pass; the knee fails (4 / 4 / 4: from the glove side 2D is 4–14°, 3D 18–24°) and is not reported in 3D. On the throwing-arm side (camera 21, a development camera
  looking down 34°) it was the other way round: 2D 20–21°, 3D 7–9°.
- The trunk numbers are from a third run. In the first (5 / 5 / 5 cameras, mean 16–18°) the target direction came from the 2D foot plant,
  which is late from behind; in the second (6 / 6 / 6, 8.5–9.2°) from the widest 3D stride. That can come after the back foot has swung round
  (25° off on the OBP iPhone clip), so it is now taken at the landing: slightly worse here on average, better at release. All on the same throw.
- **At the estimated release** the trunk is 3–6° off (median), the elbow 23–44° at 30 fps and 19° at 60 fps (24–26° and 13° in the third run, before the release came from the 3D model's wrists: worse, not used further): the
  elbow straightens so fast that a small timing error spoils it.
- Fourth run (2026-12-26), release from the 3D model's wrists: elbow and trunk over the whole throw as before; release more than 100 ms off in 6 of the 40 clips instead of 8 (all 8 cameras), but from camera 20 (diagonally behind, arm side) in 5 of 5 instead of 3.
  Looked into afterwards: seen from there, this submarine pitcher's true wrist (from the other 7 cameras) has two similar speed peaks in the picture, one 0.15–0.2 s before the release and one just after it; the 3D model picks the first in the blurred clips.
  It is not the view as such: on 13 views of 5 other people from there the switch cut far misses from 6 to 3, and their true wrist has the right peak in the picture (16 views, none more than 100 ms off). Tried and dropped: the
  speed of the 3D wrist (depth too shaky: at most 40 instead of 42 of the 60 clear test views within 50 ms) and taking the later of two similar peaks (better on this throw, worse on the other people). `video_pose.py` now warns for `behind45-arm`.
- These cameras look down 20–34°, more than a phone on a tripod usually does, so without `--tilt` a level phone should lose less.
- One throw, one left-handed pitcher, lab light; batters never checked.

### 3D replay (`replay3d.py`)

[Open the sample replay](https://yasumorishima.github.io/baseball-cv/replay.html) (runs in the browser, about 7 MB; page text in Japanese).
```bash
python video_pose/video_pose.py --input my_pitch.mp4 --mode pitch --view side-glove --body3d --tilt 5
python video_pose/replay3d.py data/private/my_pitch --height 178     # -> data/private/my_pitch/replay.html (one self-contained file)
```
Raw 3D joints from one camera float (planted foot 0.2–0.9 m) and are about 10 % small. `world3d.py` holds the standing foot still (back foot until
foot plant, front foot after) and sets the size from `--height`. Against Theia3D on the one OBP throw, 8 cameras, 30–360 fps, with the true events
and camera tilt (`validate_world3d_obp.py`, [numbers](data/output/video_pose/world3d_obp_validation.json)): stride 0.89–1.08 m (Theia 1.03–1.05), hip
position off by 0.08–0.23 m on average. Peak hip speed (1.3–6.1 m/s against 1.7) and hand height at release (0.4–0.9 m against 0.7) did not hold up and
are not shown. The foot lock was chosen on this same throw. The page assumes the back foot is on the rubber; its drag before the plant is not shown. Batters: works, not checked.
The iPhone example uses 183 cm, the height implied by the same pitcher's Theia leg length; its camera tilt is unknown.

Browsers: run in Chromium, Firefox 162 and WebKitGTK 2.52, and with touch in Chromium's phone settings (iPhone SE, iPhone 15 upright and sideways, Pixel 7). Not run on a real phone or in Safari itself; drawing speed was not measured.
The phone layout of 2027-01-01 (numbers in one row above the picture, controls beside it when the phone is held sideways) was run in Chromium, Firefox 162 and WebKitGTK 2.52; with touch in Chromium only.
Without WebGL the page says so.

The bar is cut into phases at the front leg's highest point, the foot plant and the release; pressing a phase plays it alone and slowly, and the hatching shows how far an edge
may be off. Pressing a body part shows its number with a rough error, or why there is none. 「この数値の根拠」 lists how every number was checked, failed tests included. The texts are in
`replay_facts.py`; `tests/test_replay3d.py` compares their numbers with the result files.
The leg-lift edge is within about 0.15 s. The rule in use FAILED its test and is used by the owner's decision (`leg_lift_slow.py`, [numbers](data/output/video_pose/leg_lift_slow.json), rules fixed beforehand, run once): it
takes the mean of three heights of the front knee and the centre of the time the knee is up, weighted by height. Three of four marks hold: on motion capture of 50 other pitchers with real estimate errors added, 90 % within
0.022 s (0.046 s with the rule before it), and with a leg made to sink slowly about half the error. The fourth, 90 % of 14 views within 0.2 s, does not: two views gave no moment at all. They show a person kicking a football,
a clip wrongly chosen from the 3D joints alone. In the other 12 views the mean error is 0.028 s instead of 0.068 s and the largest 0.06 s instead of 0.12 s; on the 8-camera throw, used to choose the rule, the largest rose from 0.02 to 0.07 s.
The rule before it had passed on 22 views of six people (`leg_lift_new_people.py`, 90 % within 0.12 s), after the first one had failed to reach 0.2 s (`leg_lift_eval.py`, 0.26 s). Not tested: real throws whose leg sinks slowly (one was
seen, and used to make the rule), less than 0.15 m of knee lift, and people filmed from straight behind.

The body is a wire mesh (`mesh3d.py`: 2,600 evenly spaced points of the body model's surface, average shape, the person's pose and bone lengths). For the picture only,
the height is adjusted so that the feet stay on the ground (with an unknown tilt the body jumped 11 cm at the plant). Numbers beside the body: elbow (3D, ±26° = the
largest RMSE of any camera; hidden within 0.05 s of the release, where the median was up to 44° off and single values up to 111°; not from behind, 30–55° off at the foot plant); front knee (2D, ±14°, glove side only); foot plant to release
(side views only; ±0.10 s: 90 % of the foot plants of 17 real clips from the arm side within 0.093 s, mostly early, so the time tends to read long; from the glove side one throw at 360 fps and five people at 50 fps, see "Glove side, five people" under Foot plant;
without the ball + the error of the release from the wrist: 0.04 s, below 100 fps 0.10 s). Trunk tilt: ±24° at the foot plant, ±12° at the release (90 % of the 40 runs of the 8 cameras; at most 33 / 35°).

### The ball (`--ball`, `ball.py`)
```bash
python video_pose/video_pose.py --input my_pitch_240fps.mp4 --mode pitch --view side-glove --body3d --ball --tilt 5
```
Fixed camera, 100+ real frames per second. No trained model: small moving blobs, and among them the fast, steady path that leaves the throwing hand;
the release is where that path is 0.17 body heights from the wrist, or 0.07 (less for a ball that is slow in the picture) beyond its closest point to the wrist, or 0.06 beyond its closest point to the estimated finger tips, whichever comes first (since 2027-01-02). A ball that comes towards the camera is followed back in perspective, and pictures with the ball still in the hand are left out. Without such a path nothing is reported and the release stays the wrist-speed estimate.

**いまの状態（2027-01-02）/ Where it stands.** ボールが見つかったとき、リリースの瞬間のずれは撮り方で変わります。Mean error of the release on real video when the right ball was found (development data: these clips were used to make the rules; the tests are below):

| 撮り方 / clips | ずれの平均 / mean error |
|---|---|
| 投げる腕の側の真横、240・120 コマ/秒 / throwing-arm side, 240 and 120 fps (TU Delft) | 2 ms |
| 8 台カメラの 1 球、120–360 コマ/秒 / one throw, 8 cameras (none found from straight behind) | 1–7 ms from five cameras; 14 and 21 ms from the two diagonally behind on the throwing-arm side |
| 50 コマ/秒、いろいろな向き / 50 fps, many directions (ASPset-510, 80 views) | 2 ms if the ball is seen within 20 ms after the release, 6 ms at 20–40 ms, 22 ms later than that |

一番効くのは、手を離れた直後のボールが写っていることです。The tool looks for the ball only from 100 fps on; the 50 fps row comes from tests of the calculation.

Rules and pass marks were committed (4581160) before the test was run once (`ball_eval.py`, [numbers](data/output/video_pose/ball_eval.json)):

| test | result | pass mark | |
|---|---|---|---|
| ball found, 20 unseen TU Delft clips (240 Hz) | 18 | 16 | pass |
| release against Claude's labels, those 18 | median 0 ms, largest error 12.5 ms (wrist speed: 21 ms early, largest 29) | better than wrist speed | pass |
| direction in 3D, OBP 8-camera throw, 4 of 6 unseen cameras with a stable solution | 3–8° off | 15° | pass |
| ball speed, same 4 cameras | 21.6–34.6 m/s against 28.0 | within 15 % | **fail, not shown** |

**Second test, 62 more clips of the same 10 pitchers, also at 120 fps** (`release_eval.py`, rules committed first, ba38eb5, run once; [numbers](data/output/video_pose/release_eval.json)).
Truth: first frame with a gap between ball and fingers, by two Claude labellers working alone without seeing any estimate; 55 clips judged by both (45 the same frame, 10 one frame apart).

| 55 clips | 240 fps | 120 fps (every second frame) | pass mark |
|---|---|---|---|
| ball found | 51 (93 %) | 53 (96 %) | 80 % / 70 % |
| within 20 ms | 51 of 51 | 51 of 53 | 90 % |
| more than 50 ms off | 0 | 1 (60 ms; another 48 ms) | at most 1 |
| median absolute error, ball / wrist peak | 1.0 / 20.8 ms | 0.8 / 20.8 ms | ball smaller |
| verdict | pass | pass | |

All misses at 240 fps and both early ones at 120 fps are one pitcher in front of white panels. Seven clips were left out: in six (one pitcher, bright ceiling) only one labeller could judge, in one the hand is hidden and the wrist peak
comes after the throw (counted as not found it would be 51 and 53 of 56, same verdicts). Limits: lab video from the throwing-arm side, people already used in earlier checks, labels by Claude, sharp pictures; a phone at 120 fps may blur more.
Corrected the same day: seven of the ten pitchers had been given the view `home45-arm`; measured, all clips are 75–103° from the throw, so `side-arm`. The table does not depend on it. Without a ball the release shown was a median 12.5 ms early (not 40, as first written here).

**A ball before a white wall, or out of the picture after 3–5 frames: third test, passed, in use.** That pitcher stands near the edge of the picture, so his ball was seen too briefly for the rules, and faintly. Now a short path counts if the ball
is leaving the picture, and only then a fainter ball is looked for. 50 clips never used for the ball (11 pitchers; rules committed first, 2cbdbc0, run once; `ball_wall_eval.py`, [numbers](data/output/video_pose/ball_wall_eval.json)):

| 50 clips, within 20 ms | before | now | pass mark | largest error now |
|---|---|---|---|---|
| 240 fps | 47 | 49 | 95 % | 16 ms |
| 120 fps | 45 | 47 | 85 % | 33 ms |

No clip that was right is wrong now (one moved from 1 to 5 ms, the others did not change). The gain itself rests on few: of the three test clips before the white panels one was wrong before (51 ms) and is right now. On the 55 clips above, used to make the rules, 240 fps goes from 51 to 55 right; at 120 fps three of that
pitcher's seven are still not found. If another thing moves like a ball and the ball is hidden, a wrong answer is still possible.

**At 120 fps a leg or the trunk was sometimes taken for the ball: fourth test, passed, in use.** The ball was among the spots, but a part of the body that swings back and down after the release travelled further in the picture. Now a path that goes the way
the hand goes comes first. Made on the 105 clips above at 240 fps and at 120 fps from the first picture on; tested once at 120 fps from the second picture on (97 clips, rules committed first, e809c9f; `ball_way_eval.py`, [numbers](data/output/video_pose/ball_way_eval.json)):
within 20 ms 93 → 95 of 97, wrong answers 2 → 0, largest error 77 → 10 ms, two clips without an answer before and after (white panels, the ball is seen in two pictures only). These are other pictures of the **same throws**, so it is not shown on new pitchers.

**A ball seen in two pictures only: fifth test, passed, in use.** At 120 fps the ball can be out of the picture after two pictures; three were needed before. Two are now enough if both blobs look like a fast ball (as thick as one, the streak along the path, ahead of the
hand, outside in the next picture). No unused clips are left, so the scenes were made: the side of the picture was cut off so that the ball is inside in two pictures (110 scenes, 55 clips of six pitchers not used for this rule; rules committed first, 89cdac7; `ball_two_eval.py`,
[numbers](data/output/video_pose/ball_two_eval.json)): within 20 ms 58 → 99, wrong 16 → 5 (4.5 %, mark 5 %), no answer 36 → 6; one left-handed pitcher (pp10) only 14 of 22. Whole pictures of the same clips: 110 of 110 before and after.
On the 49 clips used to make the rule (not a test), whole pictures at 120 fps go from 91 to 97 of 98; that is the white-panel pitcher. When the ball is seen in one picture only, a part of the body was still taken for it in 18 of 110 scenes (repaired below).
Correction: these counts look at the time only. Some answers, most of them before the change, were a part of the body that passed the hand at the right moment by luck, so "58" is too kind; counted strictly the present version has 96 of 110 (next test).

**A part of the body is not taken for the ball: sixth test, passed, in use.** All such paths end on the lines of the skeleton, a real ball ends away from them, so the last point must be 0.15 body heights from every line. An answer now counts as right only if it is within 20 ms **and** on the ball.
330 scenes with the ball in one or two pictures (120 and 240 fps, 55 clips of six pitchers not used for the rule, the same throws as in the test above with other cuts; rules committed first, b161e80; `ball_body_eval.py`, [numbers](data/output/video_pose/ball_body_eval.json)):
false answers 80 → 5, right 163 → 166, none lost, no answer 87 → 159. On the 8-camera throw with cut pictures 8 answers 28-101 ms off disappear, but also 21 within 20 ms, some of them the real ball close to the hand.

**60 fps (ordinary phone video): tried, failed, not used.** 240 fps clips thinned to every 4th picture, 220 scenes (55 clips of six pitchers, the same throws as above, never looked at with 60 fps before; rules committed first, f242aac;
`ball_60_eval.py`, [numbers](data/output/video_pose/ball_60_eval.json)). Sharp pictures: within 20 ms 212, wrong 1, none 7. Mean of four pictures (a rough stand-in for a long shutter): 47 right, 162 none, and 8 = 3.6 % not on the ball or more than
35 ms off (mark 3 %), so the test failed. Looked at afterwards: four of the eight are the swinging back leg, four are the ball itself counted as missed because the mean shows it four times. The gain would be small here: the release from the wrist speed was
within 20 ms in 217 of the 220 (90 % within 8 ms, from the ball 5 ms). So the ball is still looked for from 100 fps on.

**The swinging back leg: cause found; the repair failed its test and is in use all the same (owner's decision, 2027-01-02).** The five wrong answers left above (pitcher pp02) go along the back leg and end on the shoe, just beyond the skeleton, which ends at the ankle. Repair tried: from 0.06 s after the fastest hand the last
point must also be 0.25 body heights from both ankles. On the clips used to make it (not a test; 4761 scenes of 104 clips at 240-60 fps) wrong answers 43 → 0, none of 2509 right ones lost; 8-camera throw (292 scenes) and iPhone throw unchanged. Test on other people (ASPset-510, CC0,
50 fps; rules committed first, c19459b; `ball_foot_eval.py`, [numbers](data/output/video_pose/ball_foot_eval.json)): no ball lost in 13 whole and 26 cut views, but answers in 11 of 90 scenes meant to be without a flying ball (12 %, mark 5 %), with and without the repair.
Looked at afterwards, one throw was sorted wrongly: a ball does fly there and 7 of the 11 are that ball; 4 are wrong (a shadow on the grass, an out-of-focus camera). The result stays failed. It is used because it lost no right answer in any of these checks; that it helps is shown only on the clips it was made from.

**The shadow on the grass: repair failed its test, not used.** Two wrong answers in the test above went from the body down to the thrower's shadow. Repair tried: a path is refused if, within 0.15 s of the fastest hand, it falls steeper than 45 degrees and ends at the feet, well below the hand. On the clips used to make it
(not a test) both shadows went and no right answer changed (129 + 292 + 4761 scenes). Test on 103 other movements of 16 people (ASPset-510, CC0, 50 fps, 287 views in 10 cut versions each; rules committed first, efbd0db; only changed answers count, judged by two AI agents who did not know which was which;
`ball_shadow_eval.py`, [numbers](data/output/video_pose/ball_shadow_eval.json)): no ball lost, but wrong answers gone in 4 views only (mark 5) and one of them replaced by another wrong one (mark: a fifth at most).

**A first point on the body: the repair failed its test and is in use all the same (owner's decision, 2027-01-02).** Some paths start with a point of the shirt or a leg and then follow the real ball; the release, found by following the path back, moves. Repair tried: a path that does not start within 0.10 body heights of the skeleton (forearms left out) comes first. On TU Delft clips with known ball
(not a test; 120 fps) 20 of 586 answers changed and their release error fell from 8.5 to 1.5 ms on average. Test on the 287 views of the last paragraph (rules committed first, bd1d9fd; judged by AI agents who did not know which was which; `ball_first_point_eval.py`, [numbers](data/output/video_pose/ball_first_point_eval.json)):
first point put right in 6 views (mark 8), made worse in 1, no ball lost. Found on the way: from the glove side (8-camera throw, cameras 18 and 22, 120 fps) paths with the ball's points only still give the release 6-19 ms late; with the repair two of the starts on camera 22 therefore go from 8 and 5 ms early to 16 and 12 ms late (the earlier values were luck).

**Late release from the glove side: repair passed its test, in use (2027-01-02).** The distance of 0.17 body heights comes from cameras on the arm side; from the glove side the ball starts close to the wrist in the picture and reaches that distance late. Now the release is taken 0.07 body heights beyond the point where ball and wrist are closest, if that is earlier.
Development (not a test): on the 8-camera throw (120 fps) the glove-side cameras go from 6-12 to 2-3 ms late (18) and from 12-19 to 4-11 ms late (22); the two starts on camera 22 named above are now 8 and 4 ms late; on TU Delft (240 fps) the mean error goes from 1.6 to 2.0 ms.
Test on 28 judged movements of ASPset-510 (51 views, 50 fps; rules committed first, 139e3b9, run once; pictures judged by two AI agents; `ball_glove_eval.py`, [numbers](data/output/video_pose/ball_glove_eval.json)): nearer in 11 views, further in 1. The gain there is small: on the glove side the mean error goes from 13.4 to 12.9 ms,
and 5 of 29 views are still more than 20 ms late. Pictures 20 ms apart show the direction of the change, not its exact size. Camera 22 at 360 fps stayed 19 ms early: see the next paragraph.

**Pictures of the ball in the hand: repair passed its test, in use (2027-01-02).** A path can start with pictures in which the ball is still in the hand; it bends there, and the release came too early (camera 22 at 360 fps: 19 ms). Now the release is never before the last picture in which the ball is still at the wrist.
Of 726 real paths with a known release only 5 change, all of the one 8-camera throw: four come nearer (camera 22 from 19 to 3 ms early), one goes from 3 to 6 ms late.
Test on **made** paths, because no other real clip at 100+ fps shows this: real arm movements and ball speeds of 50 other motion-capture pitchers, the ball put in by calculation (rules committed first, d031087, run once; `ball_hand_eval.py`, [numbers](data/output/video_pose/ball_hand_eval.json)). With the ball seen 30 or 45 ms before the release
the mean error goes from 14.5 to 2.0 ms from the glove side and from 14.7 to 8.8 ms over all eight cameras; without such pictures it stays the same (6.8 and 6.9 ms). Still wrong: from home plate, from behind and from diagonally behind on the arm side, a path seen from 45 ms before the release still gave it about 20 ms early (repaired later the same day, see "Paths that start well before the release").

**Late release from behind: repair passed its test, in use (2027-01-02).** From behind the ball is slow in the picture, so the distance of 0.07 body heights was reached late. It now shrinks with the speed in the picture, down to 0.02.
Real video (development, not a test): on 84 judged views of ASPset-510 (50 fps) 21 come nearer and 3 go further, mean 9.9 to 7.9 ms; on the 8-camera throw no camera changes for the worse by more than 0.1 ms; on TU Delft the mean error grows by 0.05 ms or less.
Test on **made** ball paths over real motion-capture arms, 73 pitches not used before (rules committed first, a1ff3cd, run once; `ball_behind_eval.py`, [numbers](data/output/video_pose/ball_behind_eval.json)): from behind and diagonally behind on the glove side the mean error goes from 12.8 to 8.3 ms, from four camera angles in no earlier test from 9.2 to 6.0 ms, and no angle gets more than 0.1 ms worse.
It does not test whether the ball is found from behind, where the body often hides it. Left after it when the ball is first seen after the release: 12 ms late from diagonally behind on the glove side, 10-14 ms from in front on the throwing-arm side (the second repaired in part below).

**Late release from diagonally in front (throwing-arm side): repair passed its test, in use (2027-01-02).** Two causes: a ball that comes towards the camera gets faster in the picture, so following it back along a straight line leads to a wrong place; and the path back passes the wrist only after the release.
The path of such a ball is now followed back in perspective, and the release is also looked for at the finger tips (the line from elbow to wrist, made half as long again).
Test on **made** ball paths over real motion-capture arms (173 pitches of 50 pitchers who were also in the two tests before; rules committed first, f12a90e, run once; `ball_front_eval.py`, [numbers](data/output/video_pose/ball_front_eval.json)): mean error at 22.5 and 45 degrees from home plate 9.4 to 6.2 ms, at three angles in no earlier run 6.9 to 4.8, over 16 angles 5.6 to 4.6, no answer lost.
Real video (development, not a test): the one camera of the 8-camera throw that stands there goes from 8.1 to 6.7 ms; on ASPset-510 (50 fps) there is no gain (mean 7.9 ms before and now; 7 views nearer, 5 further); on TU Delft the mean error grows by 0.11 ms or less.
Left after it: about 20 ms early when the path starts 45 ms before the release, with the ball in the hand (repaired below); 10-11 ms late from behind on the glove side.

**Paths that start well before the release, with the ball in the hand: repair passed its test, in use (2027-01-02).** Such a path bends at the release, and a line through its start gave the release about 20 ms early. Pictures in which the ball moves with the estimated finger tips are now left out.
Test on **made** ball paths over real motion-capture arms (173 pitches of 50 pitchers who were also in the tests before; rules committed first, 23bba7c, run once; `ball_carry_eval.py`, [numbers](data/output/video_pose/ball_carry_eval.json)): first seen 35 and 50 ms before the release, the mean error over 16 angles goes from 11.2 to 4.4 ms; paths that start later stay about the same (4.2 to 4.4); no answer lost.
Worse on the glove side from behind: 3.2 ms more at the worst angle (the mark, 4 ms, was set after seeing 3.0 in the development). An early and a late error had cancelled each other there; the late one is left, 8-9 ms at 101 and 124 degrees from home plate. In front on the throwing-arm side 8 ms late are left at 34 degrees.
Real video (development, not a test): hardly any change. TU Delft 2.10 to 1.98 ms at 240 fps; ASPset-510 one view nearer, none further; on camera 20 of the 8-camera throw two of three paths get 4 and 7 ms worse. Paths that start so early are rare there (one of 726), so the gain itself is not shown on real video.

**A fixed correction for each camera direction does not help on real video, so there is none (2027-01-02, development data).** On the made paths a steady 7-8 ms late is left in some directions. Taking it off on 80 judged views of ASPset-510 (50 fps) brings 14 nearer and 24 further (with 3 ms kept for the difference below; 21 and 14 without it, but TU Delft, now about 1 ms early, would then be about 4 ms early).
Part of the lateness on made paths is not an error of the release on video: from the throwing-arm side they come out 3 ms late where TU Delft comes out 1 ms early. The motion-capture release and the first visible gap are not the same moment, and the wrist seen in a picture is not the joint centre; the two causes are not separated.
What counts on real video is when the ball is first seen: on those 80 views the mean error is 1.7 ms if it is seen within 20 ms after the release, 5.9 ms at 20-40 and 21.8 ms later than that.

The replay no longer draws a ball seen in fewer than four pictures or for less than 0.04 s: its direction is not usable (made-up throws: with two pictures 10 % are off by more than 22-29 deg). The release still uses it.

**Release without a ball, a larger correction for this direction: failed, not used.** On those 55 clips the release comes 20.8 ms after the wrist's fastest moment, on motion capture 8.4 ms, and the tool uses 8.4. Trying 20.8 on an eleventh pitcher
never tested before (pp01, 13 clips, 240 fps, filmed from the throwing-arm side; rules committed first, 78e2abc, run once; `release_offset_eval.py`, [numbers](data/output/video_pose/release_offset_eval.json)):

| median absolute error (largest) | 8.4 ms, in use | 20.8 ms | mark | |
|---|---|---|---|---|
| 240 fps | 8.3 ms (8.3) | 4.2 ms (8.3) | smaller | met |
| 120 fps | 4.2 ms (12.5) | 4.2 ms (8.3) | smaller | **not met** |

Either way every clip of this pitcher is within 12.5 ms, well inside the ±0.04 s stated on the replay page.

On that throw the ball was found by 5 of the 6 cameras and the release was 9–19 ms off on four of them and 48 ms on the one behind the pitcher, so film from the side (run again with the present rules: 5–19 and 48 ms, direction 3–10°).
At 60 and 30 fps other movements were taken for the ball (development clips), so it does not run there. A ball in front of lamps can be lost.

### Ball speed and movement (`pitch_flight.py`, `flight_ball.py`): not checked on real pitches yet
From the ball's picture positions over the whole flight, one fixed camera **behind home plate** (4-6 m, 240 fps; not the side view used for
the body). The equations of motion and the camera (home plate and pitcher's rubber clicked in the picture, position measured with a tape) are
fitted together for every pitch; nothing is trained. It gives speed and sideways / vertical movement with their uncertainty, or says why not.
Input is a JSON file with the positions (see the script), or a video through `flight_ball.py` (below).

Test on 300 unseen simulated pitches of 90-150 km/h (`pitch_flight_eval.py`; pass marks committed first, run once, passed;
[all numbers](data/output/video_pose/pitch_flight_eval.json)):

| 240 fps, a number given for 86 % | median error | 90 % within | largest | true value inside the stated 90 % interval |
|---|---|---|---|---|
| speed | 1.4 km/h | 3.4 km/h | 7.6 km/h | 94 % |
| movement, sideways | 2.1 cm | 5.3 cm | 12.0 cm | 92 % |
| movement, up / down | 1.8 cm | 4.8 cm | 14.6 cm | 95 % |

At 60 fps it gives a number for only 5 % of the pitches: too uncertain.

- **These are not real pitches.** The simulator has wind, noise, wrong points, lens and tape errors that the fit does not know, but real videos will
  have others. No number is shown to anyone as measured until real pitches have been compared with a radar gun.
- Side wind moves the ball like spin does; the two cannot be told apart (about 2 cm for 1 m/s, included in the uncertainty).
- Measure the camera's distance: 1 m wrong is not always noticed and costs about 4 km/h and 4 cm. A wrong frame rate (4 %) costs 5 km/h and 11 cm.
- Total spin, spin efficiency and gyro angle do not follow from the path; they need the seams in the picture and are not given.

**Finding the ball in the video (`flight_ball.py`).** `python video_pose/flight_ball.py pitch.mp4 pitch.json` looks for small round spots that
differ from the background, joins them to tracks and keeps the one that flies like a pitch from the mound to the plate; nothing is trained. A person
gives the first frame after the release (`"release"`): without it, a ball first seen late gave a speed 30 km/h wrong.
No public footage from behind the plate was found, so two checks were made (`flight_ball_eval.py`, marks committed first, each run once;
[all numbers](data/output/video_pose/flight_ball_eval.json)):

1. **Drawn balls in real footage, 60 unseen videos: passed.** A number was given for 50 % (the mark, lowered from 60 % after the development
   videos; 60 % would have failed), always on the right ball:

| 240 fps, 30 of 60 videos | median error | 90 % within | largest |
|---|---|---|---|
| speed | 1.4 km/h | 4.3 km/h | 8.1 km/h |
| movement, sideways | 2.8 cm | 5.8 cm | 7.1 cm |
| movement, up / down | 2.0 cm | 7.4 cm | 18.9 cm |

2. **Real ball, step 1 (spots) only, on the OBP 8-camera throw: failed.** A spot within 4 px of the ball was needed in 80 % of the frames of
   the two cameras nearest to the line of the throw; it was 48 % (camera 19) and 46 % (camera 16). Looked at afterwards: in camera 19 the spot is on the
   ball and the reference path drifts off it; in camera 16 the pitcher's leg hides the ball first. This is an explanation, not a pass.
   *Second look, a reference value and not a new pass* (`flight_ball_labels.py`; the results had been seen before): against the ball marked by eye
   (by Claude, rules and marks committed before comparing), a spot is within 4 px in 24 of 28 frames (camera 19) and 12 of 13 (camera 16) in which
   at least half of the ball is visible, and in all 18 frames looked at in cameras 18 and 21. In camera 16 the ball is hidden or cut off in 17 of 30
   frames. Lost where a shoe or a white line touches the ball and at the edge of the picture. There are 80 spots per frame; see 3 for choosing the right one
   ([numbers](data/output/video_pose/flight_ball_labels.json)).
3. **Real ball, choosing it among the 80 spots per frame (`flight_ball_choice.py`, same throw): failed, 4 of 6 cameras (mark 5).** Rules committed first, run once,
   after development on two other cameras. The cameras stand beside the pitcher and see about 0.1 s, so the choosing rules of `flight_ball.py` were rewritten for a camera in
   any place; `flight_ball.py` itself is not tested by this. Each camera was tried with three places of home plate, 18 tries: the right ball 15 times,
   nothing 3 times (cameras 15 and 22), a wrong thing never; nothing was chosen in 12 stretches without a pitch
   ([numbers](data/output/video_pose/flight_ball_choice.json)).

**Low releases (submarine, low sidearm): give `"release_height"`** (m above home plate, +-0.25 is enough; without it nothing changes). Tested on drawn balls in
120 new videos, marks as in 1, committed first, run once ([numbers](data/output/video_pose/flight_ball_eval_height.json)):

| 60 videos each | number given | right ball | speed, median / 90 % | sideways | up / down | result |
|---|---|---|---|---|---|---|
| low release (0.4-0.9 m), height given | 53 % | always | 1.2 / 4.1 km/h | 2.2 / 5.3 cm | 2.4 / 6.9 cm | **passed** |
| the same without the height | 32 % | always | 0.7 / 4.6 km/h | 2.0 / 4.3 cm | 2.2 / 6.0 cm | too few numbers |
| usual release (1.2-2.0 m), height given | 38 % | always | 1.9 / 3.8 km/h | 2.9 / 5.9 cm | 1.5 / 7.5 cm | **failed**: too few numbers (mark 50 %) |
| the same without the height | 38 % | always | 1.8 / 3.8 km/h | 2.9 / 5.4 cm | 1.4 / 6.8 cm | too few numbers |

So the 50 % of check 1 was on the lucky side: over both sets of usual releases (without the height) a number is given for 53 of 120 videos (44 %). The numbers that are given stay as
exact as before.

**More numbers, second version (now in the code).** Only the 80 strongest spots of a frame were kept, and against a restless background the ball was not among them. Now 500 are kept, 3 frames instead
of 6 are left out at the end, and movement is refused above 7 cm standard error (8 before); chosen on 48 development videos. New drawn balls on the same 20 test clips, marks as in 1, committed
first, run once ([numbers](data/output/video_pose/flight_ball_eval_more.json)):

| | number given | right ball | speed, median / 90 % | sideways | up / down | result |
|---|---|---|---|---|---|---|
| usual release, 120 videos | **64 %** (44 % before) | 99 % | 1.1 / 3.5 km/h | 2.1 / 7.7 cm | 3.3 / 9.7 cm | **passed** (up / down close to the mark of 10 cm) |
| low release, height given, 60 videos | 50 % | 97 % | 1.3 / 3.5 km/h | 4.04 / 7.6 cm | 2.1 / 6.7 cm | **failed**: sideways median, mark 4 cm |

Wrong numbers still get through: in one low release something else was taken for the ball (72 instead of 145 km/h), and one usual release was 11 km/h and 40 cm off although the ball was followed.
The stated uncertainty of the movement up / down is somewhat too small (the 90 % range holds the truth in 81 % of the cases).

**Refusing grossly wrong numbers (now in the code).** One sixth of the path is left out in turn; if the answer changes by more than 6 km/h or 15 cm (jackknife standard error), no number is given.
Marks committed first, run once on new drawn balls, same 20 test clips ([numbers](data/output/video_pose/flight_ball_eval_steady.json)). Grossly wrong = more than 10 km/h or 20 cm off, mark: at most 2 %:

| | number given | grossly wrong | speed, median / 90 % | sideways | up / down | result |
|---|---|---|---|---|---|---|
| usual release, 240 videos | 52 % | **3 of 124 (2.4 %)** | 1.2 / 3.9 km/h | 2.3 / 5.5 cm | 2.7 / 9.3 cm | **failed**: 2.4 % is above the mark |
| the same without the check | 64 % | 7 of 153 (4.6 %) | 1.3 / 4.6 km/h | 2.3 / 5.9 cm | 3.1 / 11.6 cm | |
| low release, height given, 100 videos | 53 % (mark 40 %, lowered from 50 before the test) | 0 of 53 | 1.5 / 3.8 km/h | 3.0 / 7.0 cm | 2.6 / 7.3 cm | **passed** |
| the same without the check | 66 % | 0 of 66 | 1.5 / 3.9 km/h | 3.0 / 6.9 cm | 3.2 / 8.3 cm | |

The check removes about half of the gross errors, not all, and also holds back right numbers (25 of the 29 held back at usual releases were not grossly wrong). The three left are 10.5 km/h, 20.3 cm and 20.4 cm off;
the largest without the check were 23 km/h and 28 cm. A check of the ball's size in the picture caught more on drawn balls but would have refused the real ball of the OBP throw, so it is not used.

Refused most often: ball hard to see (white wall, busy background) or something else that moves like it. One of the 30 was wrong by more than its
stated uncertainty allows (8 km/h, 19 cm). Speed and movement were never tested on a real ball.

### Compare with professional players (`compare_to_pros.py`)
MLB broadcast video cannot be used here (MLB's terms forbid automated collection and derivative works), but OBP has
motion capture of professional players: 18 pitchers (MiLB 6, independent 12; 65 pitches) and 12 hitters (MiLB 8,
independent 4; 77 swings). `compare_to_pros.py` puts their 3D joint centres in front of a virtual camera **from the
same direction and at the same frame rate as your clip** and runs the same `video_pose.analyse()` on both, so both
sides get the same 2D angles at the same estimated events (with the same estimation errors). Each player counts
once (median of their trials); the result is your value and its percentile among the pros, with the pro 10th–90th
range ([`data/output/video_pose/pro_reference_2d.json`](data/output/video_pose/pro_reference_2d.json), college players for context).
Limits: the pro side has perfect keypoints (the detector places hips differently from motion capture, a few
degrees on the knees), the reference is small and not MLB, and the throwing elbow is poor from any single view.

### Claude (API) as an event labeller
人の手でリリースや足が着いた瞬間に印を付けるのは大変なので、Claude（AI）に動画のコマ画像を見せて付けさせ、正解が分かっている投球で先に確かめてから使いました。リリースは合格、足が着く瞬間は不合格（いつも早め）でした。

<details>
<summary><b>詳細（英語）</b></summary>

Hand-labelling release and foot-plant frames is slow, and no public dataset has them. Can Claude (Opus 5.5, effort
high, via the API) label them from video frames? Checked first where the answer is known, then used.

**1. Check on a throw with known truth** (`label_events_claude.py`, pre-registered in its docstring before any call;
[result](data/output/video_pose/claude_labeller_obp.json)). The OBP 8-camera throw (release = source frame 975, foot plant = 861,
360 fps), each camera decimated to 30 / 60 / 120 fps; one request per case with a 0.5 s window of cropped, numbered
frames, starting at a random point 0.15–0.35 s before the event. Rule declared first: usable if, at 60 fps, the
median |error| over the 8 cameras is ≤ 1 frame and none is off by more than 3. Error = Claude − truth, in frames:

| event | fps | cameras 15, 16, 17, 18, 19, 20, 21, 22 | median \|error\| | largest | usable? |
|---|---|---|---|---|---|
| release | 30 | 0, +1, 0, 0, 0, 0, 0, 0 | 0 | 1 | |
| release | **60** | +1, +1, 0, −1, 0, 0, 0, 0 | 0 | 1 | **yes** |
| release | 120 | +3, +5, 0, 0, 0, 0, 0, +1 | 0 | 5 (behind) | |
| foot plant | 30 | 0, −1, −2, 0, −2, −2, −3, 0 | 1.5 | 3 | |
| foot plant | **60** | −2, 0, −5, 0, −2, −6, −3, −1 | 2 | 6 | **no** |
| foot plant | 120 | −5, −12, −11, −2, −6, −8, −8, −3 | 7 | 12 | |

Release: usable. Foot plant: not usable; Claude is always early (it picks the first touch, the truth is the
foot-flat frame). Asked for touch and whole-sole contact separately it did better on the same throw (`plant_label_check.py`, see "How good are the labels?" under Foot plant). 48 requests, $3.61. Limits: one throw, lab lighting, frames decimated from 360 fps (no motion blur).

**2. Used on real broadcast video**: release labels for the 167 Penn Action pitch clips ($18.55, 0 refusals),
against which `video_pose` was scored for the first time on real footage: table under
[How far to trust it](#how-far-to-trust-it) ("Real broadcast-style video"). Second look at **all 167** ([aggregates](data/output/video_pose/penn_release_second_look.json)):
11-frame strips shifted at random so the label's place was hidden, release judged by eye with the same rule by Claude
in the coding session (40 clips) and six Claude subagents (127), none told the API label. Within ±1 frame 153/167,
within ±2 165/167, median 0 (the second look slightly later on average, +0.4 frame); the ball was visible in 95 clips,
judged from the arm only in 72. The two label sets agree exactly in only
100 of 167 clips (the second look rated itself low confidence in 88), so a "within ±1 frame" share is about as fine as
these labels allow. Scoring `video_pose` against the second-look labels instead moves the pooled within-±1 shares by
2–4 points (detector 47 → 49 %, with `--view` 61 → 57 %) but single views by up to 16 points (detector: right 70 → 55 %,
front 44 → 60 %, left 71 → 67 %, back 26 → 31 %). What holds under both: behind is the worst view, the `behind` offset
moves the median the wrong way there, and the `home` offset helps from the front. Those strips were centred near the
API label, so a third look was made fully blind (pre-registered in video-pose-eval `penn_blind_look.py`): 40 clips (seeded,
10 per view), every frame of each clip shown, the checker (four Claude subagents) choosing its own strip, no window from
any label. Against the API label: exact 29/40, within ±1 39/40, ±2 40/40, none outside ±8; against the second look:
within ±1 40/40 ([aggregates](data/output/video_pose/penn_release_blind_look.json)). So the labels are stable to about one frame
across three Claude looks; whether Claude's release frame matches a person's is still untested. All looks are Claude,
so they are not independent; no person has checked these labels.

**3. Pre-labels for new clips**: the private video-pose-eval has `claude_label.py`, which asks Claude for the release
frame around `video_pose`'s estimate (about $0.1 per clip); a person checks and corrects it, and the person's label is
what is scored. On the OBP iPhone throw it gave the same frame as the by-eye label (655 at 199 fps; at ~28 fps the
first frame sent after 655).

All runs: the API key comes from the cloud environment, each run is pre-registered with a cost cap and its cost is
recorded. Images go to the API only; no frame with a person's pixels is saved or committed.

</details>

### How far to trust it
モーションキャプチャ（正解が分かっているデータ）を仮想のカメラで 8 方向から見た検証と、実際の動画での検証の全記録です。要点は上の「かんたんに言うと」にまとめています。

<details>
<summary><b>検証の表と注意点（英語）</b></summary>

**Batter** — checked without video: 645 OBP hitting swings (joint centres, 360 Hz, measured foot-plant and contact
times) were seen by a virtual camera (7 m away, 1.2 m high) from 8 directions and decimated to phone frame rates
(`validate_video_pose_hitting.py`). The halves are split **by hitter** (98 hitters, one session each, sorted by user
id: even-numbered = development, odd-numbered = test), so the numbers below come from 49 hitters the offsets never saw
(326 swings). The contact offsets were chosen on the 49 development hitters (`dev_offsets_by_person.py`). The rules
themselves (4 Hz ankle path, 5 % plant threshold) were re-checked on the 49 development hitters with criteria fixed
beforehand and stayed (4 Hz path right in 5061 of 5104 view × noise cases vs 4731 unsmoothed; 10 % threshold 3.8 ms
better on average, under the 5 ms required, and −36 ms early from the side without noise).
Until 2026-12-02 the halves were split by swing (every hitter in both halves); those results are kept as
`..._validation_{60fps,...}.json` and are within a few ms of these, except straight in front / behind (contact
+31…+47 then, +36…+58 now). Keypoints are perfect here (or with added jitter), so the image detector is **not**
tested: real clips will be worse. At 60 fps: event times = estimate − truth, median and (10th–90th percentile) in ms;
angles = median absolute error. A range covers the views in that row ([full tables](data/output/)):

| camera | lead leg found | foot plant (ms) | contact (ms) | lead knee at plant | lead knee at contact | back knee at contact | trunk tilt at contact | lead elbow at contact |
|---|---|---|---|---|---|---|---|---|
| side (chest or back) | 326/326 | −11 to −3 (−53…+32) | −6 to −3 (−14…+6) | 28–29° | 1.4–2.0° | 0.8–2.4° | 14° | 22–28° |
| 45° (4 directions) | 326/326 | −20 to +11 (−76…+61) | −8 to +3 (−19…+14) | 3.5–23° | 0.8–7.8° | 2.0–23° | 1.1–19° | 30–47° |
| straight in front / behind | 326/326 | +25 to +42 (−28…+192) | +36 to +58 (−19…+186) | 1.5–3.8° | 3.6–5.6° | 27–47° | 2.2–2.9° | 19–23° |

**Corrected 2026-12-03:** until then this check read OBP's `lhjc` / `rhjc` columns as the hips; they are the
**hand** joint centres (`left_hip` / `right_hip` are the hips). Events (lead leg, foot plant, contact) were almost
unchanged (≤ 1.4 ms in the medians), but every angle that uses a hip was wrong: the old table said the side view
measured the lead knee at plant to 1.3° and the trunk to 0.6–1.3°. With the real hips the side view is the
**worst** view for the knee at plant and for trunk tilt (both bend toward the plate, i.e. toward the camera), and
straight in front / behind is the best for them. `load()` now stops if the "hips" are not between the knees and the
shoulders.

With keypoint jitter of 2 % of body height the side view still found the lead leg in 325–326/326 swings and contact
within −6 ms (median). At 30 fps contact comes about 20 ms late from the side. **Film batters square from the
side** for the events and the knees at contact; the knee at foot plant and the trunk tilt are seen well only from
straight in front / behind, where the event times are poor. The elbow is not measurable from any single 2D view here.

**Pitcher** — one throw from the 8-camera study in
[pitching-pose-one-camera](https://github.com/yasumorishima/pitching-pose-one-camera), run through this tool after
dropping frames to 120, 60 and 30 fps: lead-knee RMSE vs Theia3D about 4° at every rate from the front-quarter,
glove-side camera (camera 18 only; that run's output was not kept); elbow 29–39° off. Frame dropping does not reproduce a phone's motion blur or rolling shutter, so
phone accuracy itself is not measured.

**Pitcher, many pitchers (no video)** — the same check as for batters: 403 OBP pitches with measured ball release
(`BR_time`) and foot plant (`fp_100_time`, force plate) seen by a virtual camera (7 m, 1.2 m high) from 8 directions
(`validate_video_pose_pitching.py`). The release offset per `--view` (one table for 30 fps clips, one for 60 fps) is
the median error of the raw wrist-speed peak on the development pitchers. The halves are split **by pitcher** (100
pitchers, one session each, sorted by user id: even-numbered = development, 192 pitches; odd-numbered = test, 211
pitches), so the numbers below come from 50 pitchers the offsets never saw, scored once. Until 2026-12-02 the halves
were split by pitch (every pitcher in both halves; 200 test pitches, files without `_byperson`); the medians moved by at
most one frame. Perfect keypoints: the image detector is **not** tested. Error = estimate −
truth, median (90th percentile of the absolute error) in ms ([full tables](data/output/)):

| camera (0° = toward home, + = throwing-arm side) | `--view` | throwing arm found (30 fps) | release, no view, 30 fps | release, 30 fps | release, 60 fps | foot plant, 30 fps (other 192 pitches) |
|---|---|---|---|---|---|---|
| 0° (from home plate) | `home` | 207/211 | +64 (81) | −3 (20) | −8 (17) | +8 (42) |
| +45° | `home45-arm` | 205/211 | +33 (50) | +0 (19) | +3 (11) | +14 (41) |
| +90° (arm side) | `side-arm` | 211/211 | −6 (20) | −6 (20) | +8 (17) | +3 (61) |
| +135° | `behind45-arm` | 211/211 | −33 (75) | +0 (106) | +6 (14) | −19 (141) |
| 180° (from centre field) | `behind` | 193/211 | +61 (89) | −6 (25) | +3 (11) | −8 (66) |
| −135° | `behind45-glove` | 191/211 | +42 (70) | +8 (36) | −11 (19) | +1 (39) |
| −90° (glove side) | `side-glove` | 211/211 | +11 (25) | +11 (25) | +3 (11) | +14 (41) |
| −45° | `home45-glove` | 211/211 | −14 (33) | −14 (33) | +0 (8) | +8 (42) |

Pitchers' lead leg is the leg opposite the throwing arm, so it is right exactly when the arm is (the column above;
the old ankle-path rule had 200/200 here). Without `--view` the wrist peak is about 35–70 ms late from
the front or behind (the hand moves toward the camera); with it the median is within ±17 ms at 30 fps and ±11 ms at 60 fps
from every direction (at 30 fps an offset under half a frame changes nothing; at 60 fps `side-arm` −8.4 ms rounds to
one frame, the old −8.3 ms to none, hence −8 then and +8 now). 2 % keypoint jitter gives similar release numbers
except from `behind45-glove` at 30 fps (90 % within 178 instead of 36 ms), but much worse foot plants (30 fps, 90 % within: `side-arm` 61 → 106, `home` 36 → 75, `behind45-arm` 125 → 275 ms; `..._noise2_byperson.json`); 120 fps was checked on the old split only. Camera height 0.5 / 1.2 / 3 m at 7 m, and 4 / 15 m away (15 m also 5 m high), 30 fps: from the
sides the release stays within −8…+17 ms (median) and the lead knee at plant within 2–5°; from the front, behind and
the arm-side diagonal a high camera makes the knees worse (up to 30°) (`..._30fps_d*_h*.json`, old split).

**Foot plant (changed 2026-12-25).** The old rule (95 % of the
way to the planted position) fired while the foot was still coming down; a pitcher's plant is now where the lead ankle comes to rest (`pitch_plant`). Its column above is from the *other* 50 pitchers
(192 pitches, keypoint jitter 0.4 % of body height), because the threshold was chosen on the 211 test pitches of this table ([numbers](data/output/video_pose/plant_eval.json)); there the old rule
had 58 / 69 / 106 / 258 / 69 / 69 / 70 / 70 ms (90th percentile, rows in order). Tests with marks committed first (`plant_eval.py`, d3b6c14), each run once:

| test | old rule | new rule | mark | |
|---|---|---|---|---|
| motion capture, side and front cameras, 90 % within, 30 / 60 / 120 fps | 75 / 83 / 84 ms | 44 / 33 / 33 ms | smaller at every rate, no camera over 5 ms worse, median within 20 ms | pass |
| 24 unused TU Delft clips, 240 fps, median absolute error | 96 ms | 19 ms | smaller, at most 25 ms | pass |
| same clips, within 50 ms | 1 (4 %) | 19 (79.2 %) | 80 % | **fail** |

Both tests had to pass, so **the rule failed its test**; it was adopted all the same because it was nearer than the old one on all 24 clips. Four of the five misses are 58–104 ms early, three of them with
the heel down first and the forefoot lowering while the ankle is already still. One clip was left out (window cut before the landing).

**Toe and heel instead of the ankle (2026-12-26, failed, not used).** `foot_plant.py` reads the big toe and the heel with a second keypoint model and aims at the first frame with the whole sole on the ground. Test on 62 TU Delft
clips not used before, same 10 pitchers, truth = two Claude labellers per clip, marks committed first (`foot_plant_eval.py`, 7a48bf2), run once ([numbers](data/output/video_pose/foot_plant_eval.json)):

| within 50 ms of | frames per second | ankle rule (in use) | toe and heel | mark | |
|---|---|---|---|---|---|
| whole sole down | 240 | 56.5 % | 90.3 % (median error 11 ms) | 80 % | pass |
| whole sole down, each lab (both side-on*) | 240 | 83 % / 50 % | 100 % / 88 % | 75 % | pass |
| whole sole down | 60 | 50.0 % | 77.4 % | 80 % | **fail** |
| sole down **and foot stopped** (59 clips) | 240 | 89.8 % | 62.7 % | none | |

\* The second lab (pp05–11) was called "front three-quarter" until 2027-01-02; measured, it is 76–103° from the throw, so side-on as well. Nothing here was tested from diagonally in front.

The last row matters: on these indoor mats the foot slides on for a median of 25 ms after the sole is down, for four in ten at least 40 ms. The ankle rule finds the end of that slide, the new one its start, so neither is simply better.
Seen afterwards: at 60 fps the tool took the wrong throwing arm, and so the wrong foot, in 5 of the 62 clips (120 fps: 2; 240 and 30 fps: none). With the right arm given the new rule has 85.5 % there.

**The wrong throwing arm (2026-12-26, two tries, both failed their tests; the second is in use all the same).** Cause: the glove hand, hidden behind the body, is put on the throwing hand for a few frames and back, and those jumps are faster than the throw. Marks committed
first, each run once (`arm_eval.py`; [first](data/output/video_pose/arm_eval_4hz.json), [second](data/output/video_pose/arm_eval.json)). Wrong arms:

| | before | wrists smoothed at 4 Hz (not used) | wrist on the other hand not believed (in use) | |
|---|---|---|---|---|
| TU Delft, 60 fps (used for choosing, not a test) | 12 of 220 | 0 | 0 | |
| 9 other people, 50 fps (ASPset-510) | 7 of 72 | 1 | **3** (mark: 2) | second try fails |
| broadcast-like clips, 30 fps (Penn Action) | 20 of 141 | 13 | 17 | |
| motion capture, 6 settings of 1744 runs | 20–37 | **85–117** | 0–8 more than before, with random scores | first try fails |

The owner decided to use the second one although it **failed its test by one view**, because it makes fewer mistakes on all three kinds of real footage. It does not only help: of the 72 views 5 were put right and 1 made wrong, of the 141
clips 6 and 3; the release of the broadcast-like clips stays as it was (within one frame 47.3 → 46.7 %: better from the side, worse from the front and from behind). Of the 6 stored throws of our own, one changed to the wrong arm: a stride
without an arm throw. No arm changed in the blurred 8-camera clips, the TU Delft clips at 240 fps, or the clips behind the pictures above. With `--body3d` the arm still comes from the 3D model.

So check `active_arm` in `summary.json`: if it is wrong, the front foot, the landing, the release and the elbow of that clip are wrong too. Where the new choice differs from the old one the summary says `arm_doubtful` and warns.
Other tables on this page made before with 2D wrists on ASPset-510, Penn Action or TU Delft below 240 fps keep the old choice.

**How good are the labels?** They come from a Claude subagent that saw no estimate; no person checked them. In the API check below Claude was always early on the foot plant (median 7 frames at 120 fps, not usable), because it picked the first touch.
Here touch and whole-sole contact were labelled separately (touch 25–125 ms earlier, median 58) and the later one is the truth.
This way of labelling was then checked on the OBP 8-camera throw, whose landing was measured separately (Theia; `plant_label_check.py`, rules committed first, b124fe2, labelled once by subagents who did not know the truth, 2 windows per camera;
[numbers](data/output/video_pose/plant_label_check.json)): median +12.5 ms (late), side cameras +11.1 ms, all 14 judged cases (7 camera views, two overlapping windows each) between −6 and +25 ms, touch −56 ms; both cases of camera 16 could not be judged. Both registered marks were met.
**But the truth moves too**: 861 is the frame in which the ankle comes within 20 mm of its lowest height (Theia, itself from video). With 15 / 10 mm (frame 865 / 874) the median is +1 / −24 ms, so read it as "median within about 25 ms, single labels up to about 40 ms off", not as proof that no early habit exists.
If the 24 labels are off like these, 67–83 % instead of 79.2 % would be within 50 ms, depending on that choice; the registered test stays failed. Limits: one throw, one pitcher, who lands toe first, while several of the 24 clips land heel first.
Phone clips: one slow-motion throw −10 ms; five 30 fps shadow throws (no ball) −1, 0, −12, −3, −2 frames, the −12 being a stride without an arm throw.

**Glove side, five people** (`glove_side_eval.py`, rules committed first, dad54bd, run once; [numbers](data/output/video_pose/glove_side_eval.json)): baseball throws of 5 amateurs in ASPset-510
(CC0, 50 fps, 8 views, cut to a normal framing), landing labelled by two subagents on their own, who agreed within one frame on all 8. Landing: **passed**, median −15 ms, 7 of 8 within 50 ms, the miss −130 ms; 4 of the 5 people have every view within 50 ms
(the old rule: median −50 ms). In 2 of the 7 the tool itself flagged the plant as unreliable, because the false wrist peak (below) came at the landing; with the right peak both are −10 ms. Two views of one throw are not independent, and one frame is 20 ms. Release: **not tested**, because nobody is seen to let go of the ball (three views show a mimed throw, the rest
hide it). Found afterwards: the wrist-speed peak, on which the release rests without a ball, is **wrong from this side at 50 fps**. While the throwing hand is behind the head or body the detector puts it on the other hand for
a few frames, and that jump counts as the fastest moment: 60–200 ms early in 5 of 8 views against the data set's 3D wrist (one more is 100 ms late, two are within 20 ms). The landing does not hang on it (one frame at most). So the 3D replay
does not show the landing-to-release time beside the body for a glove-side clip below 100 fps in which no ball was found; the times in its event list stay, with a warning that the release can be off by about 0.2 s.

**A repair that is not in use** (`hidden_wrist_eval.py`, rules committed first, f9cf5b6, run once; [numbers](data/output/video_pose/hidden_wrist_eval.json)): wrist positions of low score that lie far off the path
between the trusted frames are replaced by that path. On 26 throws of 9 other people in ASPset-510 (78 views, against the fastest moment of the 3D wrist, not a seen release) it **failed** one of its
four marks: more than 100 ms off in 10 views (12.8 %, mark 10 %), 26 without it; within 50 ms 54 views, 39 without it. Checked afterwards on motion-blurred clips it does harm
([numbers](data/output/video_pose/hidden_wrist_effects.json)), because a fast blurred hand has a low score too: on the 167 Penn Action clips the release is within one frame in 39 % instead of 47 %
(with `--view` 52 instead of 60 %). So the code stays switched off (`HIDDEN_HAND`), and without `--body3d` the wrong wrist from the glove side is not fixed.

**Another pose model: failed its test by one view, in use with `--body3d` all the same** (`model_wrist_eval.py`, rules committed first, d02d7c2, run once; [numbers](data/output/video_pose/model_wrist_eval.json)): five models were compared on the 51 development views.
RTMW-x was best there but worse than the present one on blurred clips, so the 3D body model of `--body3d` (InstantHMR) was taken: its wrists, without jumps of a few frames, only to find the throwing arm and its fastest moment.
The test used the same 26 throws and the same four marks as above; 6 throws whose 3D joints do not say clearly which moment is the fastest were set aside by a rule fixed before the run. It **failed** one mark, by one view:

| 60 views of clear throws | 2D detector (in use) | 3D model | mark | |
|---|---|---|---|---|
| more than 100 ms off | 17 | 4 (6.7 %) | at most 10 %, at most half | pass |
| within 50 ms | 33 | 42 (70 %) | 60 % | pass |
| glove side (16 views), within 50 ms | 7 | 9 (56 %) | 60 % | **fail** |
| arm side (38 views), within 50 ms / more than 100 ms off | 25 / 8 | 30 / 2 | not worse | pass |

On all 78 views two marks fail (more than 100 ms off 26 → 10 = 12.8 %; glove side 11 of 20 within 50 ms). Unlike the repair above it does no clear harm on blurred clips
([numbers](data/output/video_pose/model_wrist_effects.json); clips also used to choose it): Penn Action release within one frame 47 → 58 % (with `--view` 60 → 81 %); OBP throw with a full 1/30 s shutter more than 100 ms off in 13 → 9 of 32 runs,
1/60 s 7 → 6 of 48, sharp 2 → 3 of 48. The rules said that the option stays off after a failed test; the owner
decided on 2026-12-26 to use it although it failed, because far misses fell from 17 to 4 of 60 and blurred clips do not get worse. So with `--body3d` a pitcher's throwing arm and wrist-speed peak come from the 3D model (`peak_from` in the summary;
`MODEL_WRISTS`); without it nothing changes. From the glove side 7 of the 16 views were still more than 50 ms off, so the replay keeps hiding the landing-to-release time there. Checked before the switch: the ball is found in the same 18 of
20 TU Delft clips with the same release; the 3D angles on the 8-camera throw are in the table under `--body3d`.

**Depends a little on the cut**: the ankle speed is divided by the 90th percentile of the leg length, which changes with the frames included. Trimming the clips in 7 ways moved the landing by more than 3 frames
in 2 of 32; the demo clip, near the threshold (not one of the 24), gave 1054 in a window cut like the test's and 1034 in the longer one of the GIF (label 1063).

**Shaky keypoints**: at a jitter of 2 % of body height the new rule is clearly worse than the old one, so above about 0.7 % `video_pose.py` goes back to the old rule and says so in the
summary. At 0.8 % that is cautious: the new rule is worse only in the 90 % value at 60 fps and better otherwise.

| 90 % within, old / new / as used | 30 fps | 60 fps | 120 fps |
|---|---|---|---|
| jitter 0.4 % | 75 / 44 / 44 ms | 83 / 33 / 33 ms | 84 / 33 / 33 ms |
| jitter 0.8 % | 75 / 47 / 75 ms | 83 / 94 / 83 ms | 83 / 72 / 83 ms |
| jitter 2 % | 86 / 147 / 86 ms | 86 / 167 / 86 ms | 86 / 153 / 86 ms |

Real clips here had 0.1–0.5 %; one OBP camera behind the pitcher (16) had 0.7 %: 11 of its 12 runs at 30 fps use the old rule, none at 60 fps or above. The older result files (without `_byperson`, and those of 2026-12-03) still hold the old rule's plants. Batters keep the old rule. Here the lead leg is scored against handedness; on the real throw below, the ankle-path rule then in use
picked the wrong leg from behind even on a projected 7-camera skeleton (no detector error), so pitchers now get the
leg opposite the throwing arm (see below). **Film pitchers from the side (glove side or arm side).** If the lead foot is
still moving at the wrist-speed peak, the summary warns that foot plant and release are unreliable (a stride without
a throw, or the wrong throwing arm: on the development pitchers every such case at 30 fps without jitter had the arm
wrong). Searching on for the plant after the peak fixed one real shadow rep but made the motion-capture pitches and
swings worse, so it is not done.

Joint angles on the 200 test pitches of the old split by pitch (the angles do not depend on the offsets): the 2D image angle at the phone frame nearest the true foot plant / release
against the 3D angle (knee and elbow flexion, trunk tilt from vertical), 30 fps, median absolute error, perfect
keypoints (with 2 % jitter in brackets). This is what the camera direction alone costs; the detector adds its own error:

| camera | lead knee at plant | back knee at plant | trunk tilt at plant | throwing elbow at release | glove elbow at release | lead knee at release | trunk tilt at release |
|---|---|---|---|---|---|---|---|
| 0° `home` | 15° (17°) | 24° (27°) | 1° (2°) | 10° (15°) | 51° (45°) | 30° (28°) | 11° (11°) |
| +45° `home45-arm` | 21° (19°) | 8° (9°) | 4° (4°) | 15° (21°) | 7° (8°) | 5° (7°) | 0° (2°) |
| +90° `side-arm` | 2° (6°) | 2° (5°) | 4° (4°) | 16° (18°) | 2° (5°) | 2° (4°) | 10° (10°) |
| +135° `behind45-arm` | 6° (8°) | 3° (5°) | 2° (2°) | 11° (19°) | 10° (13°) | 7° (8°) | 32° (30°) |
| 180° `behind` | 11° (13°) | 9° (11°) | 1° (2°) | 11° (17°) | 44° (41°) | 26° (24°) | 11° (12°) |
| −135° `behind45-glove` | 19° (19°) | 19° (18°) | 3° (3°) | 18° (23°) | 10° (11°) | 6° (8°) | 1° (2°) |
| −90° `side-glove` | 4° (7°) | 7° (8°) | 4° (5°) | 21° (18°) | 2° (5°) | 2° (4°) | 3° (3°) |
| −45° `home45-glove` | 2° (5°) | 6° (7°) | 2° (3°) | 18° (20°) | 8° (10°) | 8° (7°) | 26° (25°) |

From the sides the knees are within about 2–7° (up to 8° with jitter) and the trunk within about 3–10°; **the throwing elbow at release is
10–23° off from every direction** (the forearm points toward or away from the camera), as in the 8-camera study.
From the front or behind the glove elbow and the knees are far off (foreshortening).

Events on that throw (with a ball) from all 8 cameras (`validate_video_pose_obp_pitch.py`, the study's own 2D
keypoints, every starting frame of the decimation; nothing tuned on this throw; lead leg = opposite the throwing arm). Reference: release 975 (ball leaves the fingertips,
seen in the video), foot plant 861 (Theia3D, foot flat). Left-handed pitcher; direction 0° = toward home plate,
+ = throwing-arm side. Error = estimate − reference, median [min, max] in ms
([full table](data/output/video_pose/video_pose_obp_pitch_validation.json)):

| camera (direction) | lead leg right, 30 fps | release, 60 fps | release, 30 fps | foot plant, 60 fps | foot plant, 30 fps | release, 30 fps, `--view` |
|---|---|---|---|---|---|---|
| 19 (+29°, catcher side) | 12/12 | +43 [+36, +50] | +63 [+47, +78] | +12 [+3, +25] | +12 [−3, +28] | +29 [+14, +44] (`home45-arm`) |
| 21 (+68°, arm side) | 12/12 | −7 [−14, +17] | +1 [−14, +50] | −57 [−64, −50] | −43 [−58, −28] | +1 [−14, +50] (`side-arm`) |
| 18 (−70°, glove side) | 12/12 | −10 [−17, −3] | −14 [−78, +19] | −7 [−14, 0] | −7 [−25, +11] | −14 [−78, +19] (`side-glove`) |
| 22 (−107°, glove side) | 12/12 | −24 [−33, −14] | −4 [−25, +25] | −7 [−14, 0] | −15 [−31, 0] | −4 [−25, +25] (`side-glove`) |
| 17 (+115°, arm side, behind) | 12/12 | −10 [−25, +14] | −54 [−81, −36] | −12 [−22, +247] | −90 [−106, −75] | −21 [−47, −3] (`behind45-arm`) |
| 20 (+133°, arm side, behind) | 12/12 | +21 [+14, +28] | +68 [+53, +83] | −15 [−22, −8] | −90 [−106, −75] | +101 [+86, +117] (`behind45-arm`) |
| 15 (−146°, behind) | 12/12 | −7 [−17, +3] | +7 [−28, +67] | +292 [−25, +314] | −26 [−42, −11] | −26 [−61, +33] (`behind45-glove`) |
| 16 (−177°, straight behind) | 11/12 | −225 [−475, +19] | +25 [−475, +42] | +58 [−158, +269] | +256 [−192, +294] | −42 [−542, −25] (`behind`) |

From the sides (cameras 21, 18, 22) release and foot plant were within about ±80 ms at 30 fps (one frame = 33 ms).
With the nearest `--view` (offsets chosen on motion capture, not on this throw) release moved closer from the catcher
side and from camera 17, and further off from cameras 20, 15 and 16 (behind); the side views are unchanged (offset under half a frame).
Until 2026-12-02 the lead leg was the ankle with the longer image path; from behind it was wrong in 0/12 (camera 20),
2/12 (15) and 5/12 (16) runs at 30 fps, with the foot plant +0.3 s off. The same failure (0/12 at cameras 15, 16, 20)
happened on the study's leave-one-out 7-camera skeleton projected into each camera (`--r2`, no detector error;
[table](data/output/video_pose/video_pose_obp_pitch_validation_r2.json)): this clip starts after the leg lift, and from there
to release the two ankles move about the same distance in 3D (1.86 vs 1.90 m), so the back foot's drag wins in the
image. Now the lead leg follows the throwing arm (right in every run where the arm is right). The foot plant from
behind (new rule, re-run 2026-12-25) is still up to 0.3 s off at cameras 15 and 16 (16 at 30 fps: keypoints too shaky, so almost all runs there still use the old rule) and 0.09 s early at 17 and 20 (30 fps); on the projected skeleton 15 and 16 are now
within 0.03 s, 17 and 20 not: the stride goes away from the camera. Against the old rule it got worse at camera 15 (60 fps, median +178 → +292 ms) and, by less than a frame, at camera 21 (−54 → −57 ms at 60 fps, −32 → −43 at 30) and
camera 22 (30 fps, +1 → −15 ms); elsewhere better or the same. Straight behind, the throwing arm itself was sometimes wrong (−475 ms).
Release on real keypoints tends to be early from the sides at 120 fps (−11…−31 ms at cameras 21, 18, 22; the iPhone
clip below −15 ms), which motion capture (−8…+11 ms) does not show. **Film pitchers from the side.**
One throw, one pitcher, no extra blur: a guide to camera placement, not an accuracy claim for phone clips.

**A real phone clip of the same pitcher**: OBP's public `cv_media.zip` holds an iPhone 13 Pro slow-motion clip of a
throw (about 200 fps, roughly from the throwing-arm side, `--view side-arm`). Labelled frame by frame at full
resolution (release = first frame with a gap between ball and fingertips; foot plant = the lead foot stops and is flat):
release estimate −15 ms (3 frames early), foot plant −10 ms (2 frames early; −30 ms with the old rule). Labelled by Claude by eye, one
labeller, no second check (the owner asked for it). One clip; the clip is kept privately for
evaluation, not here.

**Free stock slow-motion clips** (Mixkit, free licence; videos not kept, URLs in the
[result](data/output/video_pose/video_pose_mixkit_check.json)): 2 throws and 2 swings with a ball, cinematic (low camera, legs cut at
the thighs, moving camera, capture rate unknown, so errors are in file frames). Event labelled by a Claude subagent blind to
`video_pose`. Release −5 and −1 frames (the second judged from the arm only), contact −4 and −3: `video_pose` was early
in all four. The bat was found in 175/266 and 273/511 frames, with gaps right around contact even in slow motion. Four
clips, Claude labels, foot plant not scorable: a smoke test, not an accuracy figure.

**Real 240 Hz lab video with a ball, 10 pitchers** (`tudelft_release_eval.py`, pre-registered in its docstring, commit
01d298f): TU Delft fastball dataset (DOI 10.4121/17021966, CC BY-NC 4.0; fixed camera, whole body; pp02-04 side-on,
pp05-11 in another lab, also about side-on (76–103°, measured 2027-01-02; called "front three-quarter" before), with other people in the room). 20 clips drawn with a seed (2 per pitcher); release labelled
by Claude (Opus 5.5) without seeing `video_pose`; `video_pose --fps 240`, no `--view`, on 2 s around the throw
([result](data/output/video_pose/tudelft_release_eval.json), API $4.36).
| | clips |
|---|---|
| drawn | 20 |
| no throw found / clip ends before release | 1 / 1 |
| `video_pose` followed a person standing still in the background (label: no throw in its crop) | 3 |
| scored | 15: median −16.7 ms (4 frames early), p10–p90 −406…−8 ms |
| of these, the tracked person jumped to someone else (> 150 px between frames; checked after scoring) | 3: −1150, −654, +279 ms |
| scored, no jump | 12: median −16.7 ms, p10–p90 −29…−9 ms, all within 10 frames (42 ms), none within 1 frame |

So on sharp 240 Hz video the wrist-speed peak comes a steady ~17 ms before the ball leaves the hand (as the OBP real
keypoints from the sides at 120 fps, −11…−31 ms), but **6 of 19 clips failed because the wrong person was tracked**
when someone else was in the picture (rule changed afterwards, see `--track` above: on 20 new clips 0/20 wrong, release
median −20.8 ms, p10–p90 −25…−13 ms, all within 10 frames). Labels are Claude's (low confidence in 9 of 15: the ball is a blur); 10 amateur
pitchers, two labs.

**Real broadcast-style video, many pitchers** (`penn_release_eval.py`, pre-registered in its docstring): the 167
baseball-pitch clips of Penn Action (YouTube footage, frames ≤ 480 px, motion blur). The release frame was labelled by
Claude (Opus 5.5) from every frame of each clip; Claude was first checked on the OBP 8-camera throw, where release was
within 1 frame at 30 and 60 fps (`label_events_claude.py`, [result](data/output/video_pose/claude_labeller_obp.json); its foot-plant
labels failed, so only release is used). 30 fps is assumed (Penn states none); error = estimate − label, in frames
([full table](data/output/video_pose/penn_release_eval.json)):

| Penn view (clips) | detector, no `--view`: median [share within ±1 / ±2] | detector + `--view` (back→`behind`, front→`home`) | Penn's human keypoints, no `--view` | middle frame (do-nothing) |
|---|---|---|---|---|
| all (167) | 0 [47 % / 73 %] | −1 [60 % / 68 %] | −1 [37 % / 60 %] | −17 [2 % / 2 %] |
| back (61) | −2 [25 % / 56 %] | −4 [36 % / 39 %] | −3 [13 % / 31 %] | −20 |
| front (45) | +1 [40 % / 78 %] | −1 [73 % / 82 %] | +2 [38 % / 80 %] | −17 |
| left (21) | −1 [71 % / 90 %] | (no offset) | 0 [52 % / 67 %] | −15 |
| right (40) | −1 [75 % / 83 %] | (no offset) | 0 [65 % / 78 %] | −17 |

(Detector columns re-run 2026-12-26 with the new choice of the throwing arm.) From the sides 60–75 % of estimates are within one frame of a Claude label (75 / 71 % against the first labels,
60 / 67 % against the blind second look; the two label sets differ by a frame or more in 67 of 167 clips, so these
shares are as uncertain as the labels); from the front the `home` offset helps;
from behind (centre-field camera) it is worst, and the `behind` offset moves the median the wrong way there. Penn's
human keypoints did not do better than the detector (not investigated why). Limits: the "truth" is
Claude's label (33 low / 124 medium / 10 high confidence by its own account; a blind second look by Claude at all 167 agreed
within ±1 frame in 153, see [Claude as an event labeller](#claude-api-as-an-event-labeller); no person checked them), the frame
rate is assumed, and nothing in `video_pose` was changed on this result. Per-clip labels are kept privately (Penn
Action states no licence).

**Motion blur on that throw** (`validate_video_pose_obp_blur.py`): the 360 fps videos were turned into 30 / 60 fps
clips by averaging consecutive frames (the light a slower camera collects while its shutter is open; written
losslessly, so no compression or rolling shutter), and the detector and rules were run on them, 4 (30 fps) or 2 (60 fps)
starting frames each. "Sharp" = single frames at the same rate. Release error (no `--view`) and foot plant, median
[min, max] in ms ([full table](data/output/video_pose/video_pose_obp_blur_validation.json)):

| camera | lead leg right (30 fps: sharp / full blur) | release, 30 fps sharp | 30 fps, 1/60 s blur | 30 fps, full 1/30 s blur | 60 fps, full 1/60 s blur | foot plant, 30 fps full blur |
|---|---|---|---|---|---|---|
| 21 (+68°, arm side) | 4/4 / 4/4 | −1 [−14, +11] | −7 [−40, +10] | −119 [−132, −107] | −36 [−57, −15] | −44 [−57, −32] |
| 18 (−70°, glove side) | 4/4 / 4/4 | −10 [−72, +19] | −11 [−107, +18] | +22 [−24, +335] | −3 [−7, +1] | −3 [−15, +10] |
| 22 (−107°, glove side) | 4/4 / 4/4 | −10 [−22, +3] | −3 [−74, +35] | +31 [−74, +68] | −3 [−7, +1] | −20 [−32, −7] |
| 19 (+29°, catcher side) | 4/4 / 4/4 | +65 [+53, +78] | +72 [+60, +85] | +60 [−107, +110] | +64 [+60, +68] | +6 [−7, +18] |
| 17 (+115°, arm side, behind) | 4/4 / 4/4 | −60 [−81, −39] | +81 [−99, +93] | −153 [−174, +68] | −3 [−15, +10] | −86 [−99, −74] |
| 20 (+133°, arm side, behind) | 4/4 / 4/4 | +65 [+53, +78] | +64 [+51, +76] | −44 [−157, +68] | +22 [+18, +26] | −94 [−107, −82] |
| 15 (−146°, behind) | 4/4 / 4/4 | +7 [−6, +19] | +72 [−15, +93] | +31 [−40, +101] | +56 [+51, +60] | −20 [−32, +293] |
| 16 (−177°, straight behind) | 4/4 / 4/4 | +24 [+11, +36] | +31 [+18, +43] | +39 [+26, +51] | −94 [−215, +26] | +239 [+218, +326] |

From the sides, a 1/60 s shutter costs little, but **a full 1/30 s shutter at 30 fps breaks the release estimate**
(camera 21: −119 ms in all 4 runs; camera 18: one run +335 ms). The foot plant (new rule, re-run 2026-12-25) stays
within −57…+10 ms from the sides also with the full blur
(camera 16 at 30 fps falls back to the old rule in every run, camera 15 in one).
Lead leg (opposite the throwing arm, re-run 2026-12-02) right in every run. At 60 fps with its full
1/60 s shutter the side views had medians of −36…−3 ms. **Film at 60 fps, or in bright light (short shutter)**.

**The detector on real baseball footage** (`validate_video_pose_penn.py`): Penn Action (Zhang, Zhu & Derpanis,
ICCV 2013) has human-labelled 2D joints on every frame of 167 pitching and 173 swing YouTube clips (≤ 640×480). The
same detector, every 10th frame (1,524 + 835 frames), against those labels (not 3D truth):

| | joints within 20 % of torso length | median joint error / torso | a left-right pair swapped | knee angle, median (p90) | elbow angle, median (p90) |
|---|---|---|---|---|---|
| pitching | 90 % | 0.07 | 2 % | 6° (16–17°) | 6° (21–22°) |
| swing | 94 % | 0.06 | 1 % | 6° (15°) | 7–8° (24–28°) |

A person was found in every frame. Per Penn viewpoint (front / back / left / right) the numbers are similar
([full table](data/output/video_pose/video_pose_penn_validation.json)). This is agreement with a human labeller on old,
small, compressed clips; it says the 2D keypoints are usable, while the single-view limits above (elbow) remain.
Penn Action states no licence: only these aggregate numbers are kept; no frame or label is committed. Its joint
pairs are listed as left, right on its page, but the first column matched the person's right side in 96–100 % of
frames in every viewpoint here, so it was read as right.

**A larger pose model, `--pose-mode performance`** (YOLOX-x + RTMPose-x instead of YOLOX-m + RTMPose-m; free, same
licence, about 3.6× slower on CPU). The rule was set before running it: it becomes the default only if the Penn pitching
share within 20 % rises by at least 2 points with no worse elbow error, **and** the full-blur 30 fps release from the
sides is no worse; the Penn swing clips were run once at the end as a check. Result: Penn pitching 90.2 → 91.5 %
(+1.3 points; pairs swapped 2.2 → 1.2 %; elbow 6.2–6.3 → 5.5–6.0°), swing 94.4 → 95.0 % (swapped 1.0 → 0.6 %), so the
first condition failed and **the default stays `balanced`**. On the blurred OBP throw (30 fps, full 1/30 s shutter, 4
runs each) the release median moved from −119 / +22 / +31 ms to −69 / +14 / −11 ms at cameras 21 / 18 / 22 and the
+335 ms outlier went away; at 60 fps (full 1/60 s) it was mixed (camera 21 −36 → −3, camera 22 −3 → −36 ms). One
throw: worth trying for a blurred 30 fps clip, not proven
([Penn](data/output/video_pose/video_pose_penn_validation_performance.json),
[blur](data/output/video_pose/video_pose_obp_blur_validation_performance.json)).

**Real-clip evaluation:** [video-pose-eval](https://github.com/yasumorishima/video-pose-eval) 🔒 *(private: real phone clips, hand labels, keypoints and the evaluation; nothing from it is published except numbers and skeleton lines)*

</details>

## Setup

```bash
pip install -r requirements.txt
```

### Requirements
- Python 3.9+
- ezc3d >= 1.5
- mediapipe >= 0.10
- opencv-python >= 4.8
- matplotlib, numpy, pandas, scipy

### Data

Two pitching C3D files are included in `data/raw/`. The scripts download the others they need by themselves: OpenBiomechanics
now ships its C3D files as zip files in its GitHub release `dataset-v1`, and `core/obp_c3d.py` takes single files out of
them (`python core/obp_c3d.py <file name>`). For the full dataset:
- [Driveline OpenBiomechanics Project](https://github.com/drivelineresearch/openbiomechanics) (CC BY-NC-SA 4.0)

For MediaPipe video demo, download a free baseball video from [Pexels](https://www.pexels.com/search/videos/baseball/) and save to `data/videos/`.

## Usage

```bash
# Getting Started: skeleton visualization
python core/skeleton_c3d.py                    # Both pitching & hitting
python core/skeleton_c3d.py --mode pitching    # Pitching only

# Getting Started: MediaPipe video skeleton detection
python video_pose/skeleton_video.py --input data/videos/batting.mp4

# Getting Started: joint angle analysis
python core/skeleton_analysis.py --mode pitching
python core/skeleton_analysis.py --mode hitting

# Ball speed analysis (all people; the zips are ~155 MB)
python body_efficiency/build_speed_features.py --cache data/cache
python body_efficiency/speed_model.py                       # ~20 s
python body_efficiency/plot_speed_model.py --cache data/cache

# Earlier exploration: feature extraction (downloads C3D files)
python core/statcast_correlation.py --mode pitching --download 60
python core/statcast_correlation.py --mode hitting --download 40
```

## Data Sources & Credits

- **Driveline OpenBiomechanics Project**: https://openbiomechanics.org/ (CC BY-NC-SA 4.0)
- **Pexels**: Free video clips (Pexels License)
- **Mixkit**: four free stock clips for the `video_pose` smoke test (Mixkit Free License; not stored, URLs only)
- **TU Delft fastball pitching dataset** (4TU.ResearchData, DOI 10.4121/17021966): 20 clips for the 240 Hz release check (CC BY-NC 4.0; not stored)
- **Penn Action** (Zhang, Zhu & Derpanis, ICCV 2013): 167 pitch clips for the detector and release checks (no licence stated; aggregates only)
- **Baseball Savant / Statcast**: Public leaderboard data

See [DATA_SOURCES.md](DATA_SOURCES.md) for full details and license restrictions.

License: code is MIT ([LICENSE](LICENSE)); everything under `data/` is CC BY-NC-SA 4.0 with the Driveline exclusion ([data/LICENSE.md](data/LICENSE.md)).

## License Disclaimer

> ⚠️ **Driveline OpenBiomechanics データは非営利・教育用途のみ（CC BY-NC-SA 4.0）。プロ球団の従業員・契約者は使用不可。** このプロジェクトはポートフォリオ・教育目的で作成しています。

The Driveline OBP data is licensed under CC BY-NC-SA 4.0 (non-commercial only). Employees or contractors of professional sports organizations are restricted from using this data. This project is for educational and portfolio purposes.
