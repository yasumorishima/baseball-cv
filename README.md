# baseball-cv: Baseball Skeleton Analysis with Computer Vision

## ひと目でわかる（野球ファン向けの説明）

**問い:** 腕の振りの速さが同じ投手でも、球速が 10 mph（約 16 km/h）も違うのはなぜか？ バットの速さが同じ打者でも、打球の速さが大きく違うのはなぜか？

**やったこと:** 研究用に公開されているモーションキャプチャ（体に付けた印の動きをカメラで 3D に記録したデータ、OpenBiomechanics Project）から、投手 60 人・打者 40 人の体の動きを棒人間として再現し、関節の角度や回る速さを数えました。

<p align="center"><img src="data/output/skeleton_pitching_anim.gif" alt="投球動作を 3D の棒人間で再現したアニメーション" width="420"></p>

> **訂正（2026-12-22）:** これまでここに書いていた結論（「腕の速さが同じでも 10 mph 違うのは体の使い方の差」「バットの速さでは打球速度をほとんど説明できず、体重移動が最大の要因」）は、計算に誤りがあり取り下げます。
> - 打者の「バットの速さ」は手首の速さでした。配布元が実測したバット速度を使うと、同じ人たち（照合できた 38 人）で打球速度の差の 63% を説明できます（手首の速さでは 10%）。
> - 「体重移動で説明力が 0.17 → 0.55 に上がる」は、途中で対象が 40 人から 27 人に減っていたための見かけの伸びでした。同じ 27 人で比べると 0.49 → 0.55 で、別の人に当てはめる計算では 0.24 → 0.31 です。
> - 「上位 20% と下位 20% の差」は、球の速さそのものを使って分けた組なので、差が出るのは当然で、体の使い方の証拠にはなりません。
> - 投手の踏み出し幅は、足が着いた瞬間の検出が不正確で、配布元の値とあまり一致しません（相関 0.43）。
>
> 投手 100 人・打者 98 人の全員と、配布元の実測値を使って分析をやり直しています。公開済みの記事にも同じ誤りがあります。

**自分の動画でも:** スマホで撮った投球・スイングの動画から、棒人間の線だけの動画と関節の角度を作れます（元の映像は保存しません。使い方と、どこまで信頼できるかは下の [Your own video](#your-own-video-pitcher-or-batter)）。

<p align="center"><img src="data/output/video_pose/video_pose_demo.gif" alt="投球動画から作った棒人間と、手首の速さのグラフ" width="420"></p>

```mermaid
flowchart LR
  A[モーションキャプチャ<br>または自分の動画] --> B[棒人間<br>関節の角度・速さ]
  B --> C[投手 60 人 / 打者 40 人の<br>特徴を表に]
  C --> D[球速・打球速度との関係<br>グラフ・アニメ]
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
| **Pitching Analysis** | `core/statcast_correlation.py --mode pitching` | Feature extraction: 100 biomechanical features across 60 pitchers |
| | `body_efficiency/body_efficiency_analysis.py` `body_efficiency/efficient_thrower_gif.py` | **Efficient throwing**: withdrawn 2026-12-22, being redone |
| **Hitting Analysis** | `core/statcast_correlation.py --mode hitting` | Feature extraction: biomechanical features across 40 hitters |
| | `body_efficiency/body_efficiency_hitting.py` `body_efficiency/efficient_hitter_gif.py` | **Efficient hitting**: withdrawn 2026-12-22, being redone |

### Folders

| Folder | What is in it |
|--------|---------------|
| `core/` | Shared C3D code: loading, skeleton, joint angles, features (`statcast_correlation.py`), `paths.py` |
| `body_efficiency/` | Efficient throwing / hitting models and their GIFs, movement-quality chain |
| `lead_leg_block/` | Lead-leg block (front-leg brace) analyses and GIFs |
| `head_stability/` | Head stability analyses |
| `video_pose/` | Your own video (`video_pose.py`) and every check of it (validation, Penn Action, TU Delft, Claude labels) |
| `data/output/<folder>/` | What each folder's scripts write |
| `data/output/` (top level) | Only the images that articles and the profile page link to by URL; they stay here so those links keep working |
| `data/output/published/` | Images for articles and other outside pages from now on (copies; never moved or renamed) |

Run scripts from the repository root, e.g. `python body_efficiency/efficient_thrower_gif.py`.

## Articles

| Section | Title | Links |
|---------|-------|-------|
| Getting Started | 3D Skeleton Detection from Baseball Motion Capture Data | [Zenn](https://zenn.dev/shogaku/articles/baseball-cv-skeleton-biomechanics) · [DEV.to](https://dev.to/yasumorishima/3d-skeleton-detection-from-baseball-motion-capture-data-with-driveline-c3d-29ja) |
| Pitching Analysis | Why Two Pitchers with the Same Arm Speed Differ by 10 mph | [Zenn](https://zenn.dev/shogaku/articles/baseball-cv-efficient-throwing) · [DEV.to](https://dev.to/yasumorishima/why-two-pitchers-with-the-same-arm-speed-differ-by-10-mph-a-motion-capture-analysis-ljk) |
| Hitting Analysis | Why Two Hitters with the Same Bat Speed Differ by 20 mph in Exit Velocity | [Zenn](https://zenn.dev/shogaku/articles/baseball-cv-hitting-frontleg) · [DEV.to](https://dev.to/yasumorishima/does-exit-velocity-come-from-the-front-foot-exploring-driveline-motion-capture-data-4d40) |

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

Elbow flexion spans ~106° — the arm goes from nearly straight at extension to sharply bent near max external rotation, then extends again at release. Trunk rotation (58°) appears modest by comparison, but emerges as the strongest correlate of pitch velocity in the pitching analysis.

**Angular Velocities — when does each joint move fastest?**

![Angular Velocity](data/output/core/angular_velocity_pitching.png)

The time-series shows each joint's rotational speed per frame. This reveals the proximal-to-distal kinematic sequence: hips and trunk rotate first, followed by the shoulder, then elbow and wrist.

**Pitch speed correlation (16 pitchers, pitching analysis preview):**

| Feature | r | p-value |
|---------|---|---------|
| Peak Trunk Angular Velocity | 0.119 | 0.673 |
| Peak Elbow Angular Velocity | 0.094 | 0.739 |
| Peak Shoulder Abduction | 0.180 | 0.520 |
| **Trunk Rotation Range** | **0.425** | **0.114** |

With 16 samples the p-values don't reach significance, but trunk rotation range shows the strongest correlation (r=0.425). The full pitching analysis expands this with 60 pitchers.

> 📝 [3D Skeleton Detection from Baseball Motion Capture Data](https://zenn.dev/shogaku/articles/baseball-cv-skeleton-biomechanics) (Zenn · [DEV.to](https://dev.to/yasumorishima/3d-skeleton-detection-from-baseball-motion-capture-data-with-driveline-c3d-29ja))

---

### Pitching Analysis: Efficient Throwing

> **Withdrawn (2026-12-22):** the conclusions of this section do not hold (see the correction at the top). The analysis is being redone on all 100 pitchers / 98 hitters with the measured bat speed. The text below is kept only until then.

60 Driveline OBP pitchers analyzed. **Finding**: Pitchers with identical arm speed (24–26 m/s) vary by 13 mph in pitch speed. Four independent body mechanics factors explain 17.8% additional variance beyond arm speed alone.

**5-Component Model (R² = 0.669 vs 0.491 arm-speed-only):**

| Component | R² Added | Physical Meaning |
|-----------|----------|-----------------|
| Arm speed + height | 0.491 | Baseline: wrist linear speed |
| + Stride (translational) | +0.038 | Forward momentum delivered to ball |
| + Leg lift (elastic) | +0.036 | Elastic loading in the back leg |
| + Arm chain pattern | +0.028 | Does body drive the elbow vs arm self-generating? |
| + Knee smoothness | **+0.077** | Smooth lead leg = body drives arm (pelvis/arm ratio) |

**Same arm speed → 10.3 mph gap (Q1=79 mph vs Q5=89 mph):**

![Efficient Throwing Story](data/output/efficient_throwing_story.png)

**Q1 vs Q5 body mechanics breakdown (arm speed 24.6 vs 24.7 m/s — virtually identical):**

![Body Efficiency Breakdown](data/output/body_efficiency_breakdown.png)

**Skeleton animation** — Q1 (arm=26.6 m/s, pitch=80.8 mph, stride=0.30 m) vs Q5 (arm=25.0 m/s, pitch=91.8 mph, stride=0.89 m):

![Efficient Thrower Comparison](data/output/efficient_thrower_comparison.gif)

> **Knee smoothness** (suppressor variable): 単純相関では r=+0.12（速い腕 = 膝も激しい）だが、腕速度を同じにして比較すると r=−0.45\*\*\* — 滑らかな膝の動きは「腕が自分で速度を作る」のではなく「体幹が腕を振り回している」状態を示す。骨盤/腕速度比が17%高い。

> **短いストライドの根本原因**: アンクルブレーキング（着地後の足の急減速）が低い（Q1: 0.06 vs Q5: 3.58 m/s²）→ 着地した足が安定した台座を作れない → ストライドが制限される（r=+0.55\*\*\*）。「足が地面に刺さる」感覚がないと前への勢いが腕に伝わらない。

> 📝 [Why Two Pitchers with the Same Arm Speed Differ by 10 mph](https://zenn.dev/shogaku/articles/baseball-cv-efficient-throwing) (Zenn · [DEV.to](https://dev.to/yasumorishima/why-two-pitchers-with-the-same-arm-speed-differ-by-10-mph-a-motion-capture-analysis-ljk))

---

### Hitting Analysis: Efficient Hitting

> **Withdrawn (2026-12-22):** the conclusions of this section do not hold (see the correction at the top). The analysis is being redone on all 100 pitchers / 98 hitters with the measured bat speed. The text below is kept only until then.

40 Driveline OBP hitters analyzed. **Finding**: Bat speed alone barely predicts exit velocity (R²=0.097). Adding weight transfer (stride) alone jumps R² to 0.550 (+0.378) — the single largest factor. The top 20% of body efficiency hitters produce 20.9 mph more exit velocity despite having *lower* bat speed than the bottom 20%.

**4-Component Model (R² = 0.159 → 0.599):**

| Component | R² | Added | Physical Meaning |
|-----------|-----|-------|-----------------|
| Bat speed + height | 0.159 | baseline | Wrist linear speed at contact |
| + Hip rotation | 0.173 | +0.014 | Trunk rotational velocity driving the swing |
| **+ Weight transfer** | **0.550** | **+0.378** | **Stride length — forward momentum into the ball** |
| + Lead leg block | 0.599 | +0.048 | Ankle braking creates a stable base to rotate around |

> **Weight transfer dominates**: stride length adds 37.8% of explained variance in a single step. A longer, controlled stride channels the body's forward momentum into rotational power at contact.

**Q5 hitters produce 18.6 mph more — at similar bat speed and body size:**

| Group | Bat speed | Height | Weight | Exit velocity | Gap |
|-------|-----------|--------|--------|--------------|-----|
| Q1 (bottom 20%) | 9.42 m/s | 70.8 in | 196.0 lb | 79.8 mph | — |
| Q5 (top 20%) | 9.04 m/s | **69.9 in** | **191.9 lb** | **98.4 mph** | **+18.6 mph** |

The efficiency score controls for bat speed, height, and weight together — so Q1/Q5 groups are matched on physique. Q5 hitters are actually *shorter and lighter* yet produce 18.6 mph more exit velocity. The gap is mechanics, not size.

**Story plot** (scatter colored by hip rotation speed | R² staircase | Q1–Q5 bars):

![Efficient Hitting Story](data/output/efficient_hitting_story.png)

**Body mechanics breakdown** (Q1 vs Q5 z-scores at virtually identical bat speed):

![Body Efficiency Hitting Breakdown](data/output/body_efficiency_hitting_breakdown.png)

**Skeleton animation** — Q1 (bat=7.23 m/s, exit vel=74.6 mph, stride=0.72 m) vs Q5 (bat=7.80 m/s, exit vel=97.2 mph, stride=0.99 m):

![Efficient Hitter Comparison](data/output/efficient_hitter_comparison.gif)

Red = lead leg (front foot/stride leg). Orange star = foot strike landing point. Both clips are aligned to foot strike.

> **Body Efficiency Score**: Residual of exit velocity after controlling for bat speed, height, and weight together. A score of +9.70 mph means this hitter produces 9.7 mph *more* exit velocity than a hitter of the same size and bat speed — purely from body mechanics.

> **Root cause of short stride**: low ankle braking deceleration → foot fails to create a stable braking base → stride is curtailed → less forward momentum transfers into rotation at contact.

> 📝 [Why Two Hitters with the Same Bat Speed Differ by 20 mph in Exit Velocity](https://zenn.dev/shogaku/articles/baseball-cv-hitting-frontleg) (Zenn · [DEV.to](https://dev.to/yasumorishima/does-exit-velocity-come-from-the-front-foot-exploring-driveline-motion-capture-data-4d40))

## Your own video (pitcher or batter)

### かんたんに言うと
動画 1 本（スマホでも可）から、次の 3 つを作ります。元の映像は保存せず、線だけを残します。

- **棒人間の動画**（関節を線で結んだもの。投手は投げる腕、打者はバットが赤）
- **関節の角度**（ひざ・ひじ・体の傾きなど、フレームごと）
- **タイミング**: 踏み出した足が着いた瞬間と、ボールが手から離れた瞬間（打者はインパクト）

<p align="center"><img src="data/output/video_pose/video_pose_demo.gif" alt="棒人間と手首の速さのグラフ。手首がいちばん速い瞬間をリリースと推定する" width="460"></p>

下のグラフは投げる腕の手首の速さです。**いちばん速い瞬間を「リリース」と推定**します。実際にボールが離れる瞬間より
少し（この動画では 21 ms ＝ 約 50 分の 1 秒）早めに出ます。

#### どこから撮ればいい？
<p align="center"><img src="data/output/video_pose/video_pose_camera_views.png" alt="カメラの位置ごとの向き不向き。投手も打者も真横がおすすめ" width="760"></p>

- **三脚で固定して、全身が入るように、真横から**。スローモーション（120〜240 fps）や 60 fps だとさらに良い。
- 後ろから（センター側・捕手側）は、投げる腕や踏み出し足、タイミングを間違えやすい。
- 30 fps で暗い場所（シャッターが遅く腕がブレる）だと、リリースを大きく外すことがある。
- 投手を真横から撮ると、ひざの角度は 2〜8°、体の傾きは 3〜10° の誤差でした（モーションキャプチャでの検証）。
  ひじの角度は、どの 1 方向からでも正確には測れませんでした。打者はカメラの向きで測りやすい関節が違います（下の表）。

#### 他の人が映っていても大丈夫？
<p align="center"><img src="data/output/video_pose/video_pose_tracking.gif" alt="左: これまでのルールは立っているだけの人を解析してしまう。右: 改良後は投げている人を追う" width="760"></p>

以前は「いちばん大きく映った人」を解析していたため、手前に立っている人を投手と取り違えることがありました。
2026-12-03 に「**手足がいちばん動いている人**を追い、途中で別の人に乗り換えない」方式に改良しました。
まだ使っていなかった実際の投球動画 20 本で、取り違えは **4 本 → 0 本**（事前に決めた基準で採用）。

#### 実際の動画でどれくらい合う？
<p align="center"><img src="data/output/video_pose/video_pose_real_accuracy.png" alt="実際の投球動画20本で、リリース推定の誤差。改良後は全部±42ms以内" width="620"></p>

- 実験室の 240 fps 動画 20 本（投手 10 人）: リリースの推定は全部 **42 ms（10 フレーム）以内**、だいたい 13〜25 ms 早め。
- テレビ中継のような動画 167 本（30 fps 相当）: 横からなら半分以上が ±1 フレーム以内、後ろからは 3〜4 割。
- 「正解」の多くは Claude（AI）が画像を見て付けたもので、人の目での確認ではありません。詳しい表と注意点は下の
  「How far to trust it」（英語）にあります。

### 使い方（コマンド）

`video_pose.py` turns one clip into a skeleton drawn on a dark background (no pixel of the original video is saved),
a CSV of 2D keypoints and joint angles per frame, and `summary.json` (lead leg, throwing arm, foot plant and
release/contact frames, angles there, warnings). Outputs go to `data/private/<clip name>/`, which git ignores.

```bash
pip install rtmlib==0.0.16 onnxruntime==1.20.1 opencv-python numpy
python video_pose/video_pose.py --input my_pitch.mp4 --mode pitch --view side-glove     # pitcher views below
python video_pose/video_pose.py --input my_pitch.mp4 --mode pitch --view side-glove --pose-mode performance  # larger model, slower
python video_pose/video_pose.py --input my_swing.mp4 --mode bat --view side           # where the camera stands (see below)
python video_pose/video_pose.py --input game.mp4 --mode bat --view side --pick 640,360 --start 2.0 --end 4.5
python video_pose/video_pose.py --input slowmo.mov --mode pitch --view side-glove --fps 240   # slow motion saved at a lower rate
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
foot-flat frame). 48 requests, $3.61. Limits: one throw, lab lighting, frames decimated from 360 fps (no motion blur).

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

| camera (0° = toward home, + = throwing-arm side) | `--view` | throwing arm found (30 fps) | release, no view, 30 fps | release, 30 fps | release, 60 fps | foot plant, 30 fps |
|---|---|---|---|---|---|---|
| 0° (from home plate) | `home` | 207/211 | +64 (81) | −3 (20) | −8 (17) | −14 (39) |
| +45° | `home45-arm` | 205/211 | +33 (50) | +0 (19) | +3 (11) | −28 (61) |
| +90° (arm side) | `side-arm` | 211/211 | −6 (20) | −6 (20) | +8 (17) | −56 (111) |
| +135° | `behind45-arm` | 211/211 | −33 (75) | +0 (106) | +6 (14) | −86 (278) |
| 180° (from centre field) | `behind` | 193/211 | +61 (89) | −6 (25) | +3 (11) | −17 (53) |
| −135° | `behind45-glove` | 191/211 | +42 (70) | +8 (36) | −11 (19) | −28 (58) |
| −90° (glove side) | `side-glove` | 211/211 | +11 (25) | +11 (25) | +3 (11) | −33 (64) |
| −45° | `home45-glove` | 211/211 | −14 (33) | −14 (33) | +0 (8) | −30 (56) |

Pitchers' lead leg is the leg opposite the throwing arm, so it is right exactly when the arm is (the column above;
the old ankle-path rule had 200/200 here). Without `--view` the wrist peak is about 35–70 ms late from
the front or behind (the hand moves toward the camera); with it the median is within ±17 ms at 30 fps and ±11 ms at 60 fps
from every direction (at 30 fps an offset under half a frame changes nothing; at 60 fps `side-arm` −8.4 ms rounds to
one frame, the old −8.3 ms to none, hence −8 then and +8 now). 2 % keypoint jitter gives similar numbers
(`..._noise2_byperson.json`); 120 fps was checked on the old split only. Camera height 0.5 / 1.2 / 3 m at 7 m, and 4 / 15 m away (15 m also 5 m high), 30 fps: from the
sides the release stays within −8…+17 ms (median) and the lead knee at plant within 2–5°; from the front, behind and
the arm-side diagonal a high camera makes the knees worse (up to 30°) (`..._30fps_d*_h*.json`, old split). The foot plant comes early everywhere (the "5 % of the stride left" rule fires
before the force plate's full weight; against the 10 % weight moment it is −33…+6 ms at 30 fps except at +135°, −70 ms there; medians, test half); it is not
corrected. Here the lead leg is scored against handedness; on the real throw below, the ankle-path rule then in use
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
| 19 (+29°, catcher side) | 12/12 | +43 [+36, +50] | +63 [+47, +78] | +54 [+44, +183] | +72 [+39, +203] | +29 [+14, +44] (`home45-arm`) |
| 21 (+68°, arm side) | 12/12 | −7 [−14, +17] | +1 [−14, +50] | −54 [−61, −33] | −32 [−56, −14] | +1 [−14, +50] (`side-arm`) |
| 18 (−70°, glove side) | 12/12 | −10 [−17, −3] | −14 [−78, +19] | +15 [+3, +25] | +14 [−19, +67] | −14 [−78, +19] (`side-glove`) |
| 22 (−107°, glove side) | 12/12 | −24 [−33, −14] | −4 [−25, +25] | −17 [−28, 0] | +1 [−14, +42] | −4 [−25, +25] (`side-glove`) |
| 17 (+115°, arm side, behind) | 12/12 | −10 [−25, +14] | −54 [−81, −36] | −121 [−128, +300] | −110 [−125, −94] | −21 [−47, −3] (`behind45-arm`) |
| 20 (+133°, arm side, behind) | 12/12 | +21 [+14, +28] | +68 [+53, +83] | −118 [−128, −106] | −104 [−125, −28] | +101 [+86, +117] (`behind45-arm`) |
| 15 (−146°, behind) | 12/12 | −7 [−17, +3] | +7 [−28, +67] | +178 [+142, +203] | +64 [+3, +214] | −26 [−61, +33] (`behind45-glove`) |
| 16 (−177°, straight behind) | 11/12 | −225 [−475, +19] | +25 [−475, +42] | −79 [−158, +267] | +256 [−192, +294] | −42 [−542, −25] (`behind`) |

From the sides (cameras 21, 18, 22) release and foot plant were within about ±80 ms at 30 fps (one frame = 33 ms).
With the nearest `--view` (offsets chosen on motion capture, not on this throw) release moved closer from the catcher
side and from camera 17, and further off from cameras 20, 15 and 16 (behind); the side views are unchanged (offset under half a frame).
Until 2026-12-02 the lead leg was the ankle with the longer image path; from behind it was wrong in 0/12 (camera 20),
2/12 (15) and 5/12 (16) runs at 30 fps, with the foot plant +0.3 s off. The same failure (0/12 at cameras 15, 16, 20)
happened on the study's leave-one-out 7-camera skeleton projected into each camera (`--r2`, no detector error;
[table](data/output/video_pose/video_pose_obp_pitch_validation_r2.json)): this clip starts after the leg lift, and from there
to release the two ankles move about the same distance in 3D (1.86 vs 1.90 m), so the back foot's drag wins in the
image. Now the lead leg follows the throwing arm (right in every run where the arm is right). The foot plant from
behind is still 0.1–0.35 s off, also on the projected skeleton (camera 20 −110, 15 +40, 16 +211 ms median at 30 fps):
the stride goes away from the camera. Straight behind, the throwing arm itself was sometimes wrong (−475 ms).
Release on real keypoints tends to be early from the sides at 120 fps (−11…−31 ms at cameras 21, 18, 22; the iPhone
clip below −15 ms), which motion capture (−8…+11 ms) does not show. **Film pitchers from the side.**
One throw, one pitcher, no extra blur: a guide to camera placement, not an accuracy claim for phone clips.

**A real phone clip of the same pitcher**: OBP's public `cv_media.zip` holds an iPhone 13 Pro slow-motion clip of a
throw (about 200 fps, roughly from the throwing-arm side, `--view side-arm`). Labelled frame by frame at full
resolution (release = first frame with a gap between ball and fingertips; foot plant = the lead foot stops and is flat):
release estimate −15 ms (3 frames early), foot plant −30 ms (6 frames early). Labelled by Claude by eye, one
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
pp05-11 front three-quarter with other people in the room). 20 clips drawn with a seed (2 per pitcher); release labelled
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
| all (167) | 0 [47 % / 73 %] | −1 [61 % / 68 %] | −1 [37 % / 60 %] | −17 [2 % / 2 %] |
| back (61) | −1 [26 % / 56 %] | −3 [39 % / 41 %] | −3 [13 % / 31 %] | −20 |
| front (45) | +1 [44 % / 82 %] | −1 [76 % / 87 %] | +2 [38 % / 80 %] | −17 |
| left (21) | −1 [71 % / 90 %] | (no offset) | 0 [52 % / 67 %] | −15 |
| right (40) | −1 [70 % / 78 %] | (no offset) | 0 [65 % / 78 %] | −17 |

From the sides 55–71 % of estimates are within one frame of a Claude label (70 / 71 % against the first labels,
55 / 67 % against the blind second look; the two label sets differ by a frame or more in 67 of 167 clips, so these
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
| 22 (−107°, glove side) | 4/4 / 4/4 | −10 [−22, +3] | −3 [−74, +35] | +31 [−74, +68] | −3 [−7, +1] | +131 [−24, +185] |
| 19 (+29°, catcher side) | 4/4 / 4/4 | +65 [+53, +78] | +72 [+60, +85] | +60 [−107, +110] | +64 [+60, +68] | +114 [+10, +151] |
| 17 (+115°, arm side, behind) | 4/4 / 4/4 | −60 [−81, −39] | +81 [−99, +93] | −153 [−174, +68] | −3 [−15, +10] | −111 [−124, −99] |
| 20 (+133°, arm side, behind) | 4/4 / 4/4 | +65 [+53, +78] | +64 [+51, +76] | −44 [−157, +68] | +22 [+18, +26] | −111 [−140, −49] |
| 15 (−146°, behind) | 4/4 / 4/4 | +7 [−6, +19] | +72 [−15, +93] | +31 [−40, +101] | +56 [+51, +60] | +176 [−24, +293] |
| 16 (−177°, straight behind) | 4/4 / 4/4 | +24 [+11, +36] | +31 [+18, +43] | +39 [+26, +51] | −94 [−215, +26] | +239 [+218, +326] |

From the sides, a 1/60 s shutter costs little, but **a full 1/30 s shutter at 30 fps breaks the release estimate**
(camera 21: −119 ms in all 4 runs; camera 18: one run +335 ms) and sometimes the foot plant (camera 22 +131 ms).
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

# Pitching Analysis: feature extraction (downloads C3D files, builds features_pitching.csv)
python core/statcast_correlation.py --mode pitching --download 60

# Pitching Analysis: body efficiency (scatter plots + R2 breakdown + skeleton animation)
python body_efficiency/body_efficiency_analysis.py
python body_efficiency/efficient_thrower_gif.py

# Hitting Analysis: feature extraction
python core/statcast_correlation.py --mode hitting --download 40

# Hitting Analysis: body efficiency
python body_efficiency/body_efficiency_hitting.py
python body_efficiency/efficient_hitter_gif.py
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
