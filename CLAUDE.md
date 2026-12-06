# CLAUDE.md — baseball-cv

Biomechanics of pitching and hitting from OpenBiomechanics Project motion-capture files (C3D): 3D skeletons, joint angles, kinematic sequence, "body efficiency" models. **Dormant**: no work is scheduled.

## Session protocol (cloud)
1. Read this file first. There is nothing scheduled: act only on what the owner asks in this session.
2. Before ending, add a dated line to "Progress log" (and update "Next tasks" if anything changed), then open a PR to `master` from the session branch and merge it yourself; report the merged commit.
3. No `gh` CLI in cloud (use the GitHub MCP tools); `workflow_dispatch` returns 403 from cloud.
4. Reply to the owner in Japanese (です/ます). Do not claim anything you did not run in this session; say where each number was measured.

## Progress log
- 2026-02-24 – 2026-03-04: pipeline, pitching (60 pitchers) and hitting (40 hitters) analyses, three articles (links in README). Last workflow runs 2026-03-02 (success).
- 2026-10-08: licences added (PR #1, #2, merge `74dd2f8`): code MIT (`LICENSE`), everything under `data/` CC BY-NC-SA 4.0 with the source's exclusion (`data/LICENSE.md`).
- 2026-11-01: this file written for cloud. Nothing run.
- 2026-12-01 (cloud, owner's request): `video_pose.py` — own clip (pitcher or batter) → skeleton-lines-only video,
  2D angles CSV, summary (sides from motion: active arm = faster wrist, release/contact = its peak speed, lead leg =
  longer ankle path up to that point; the whole-clip path picked the wrong leg on the OBP clip). Outputs in
  `data/private/` (git-ignored). `tests/test_video_pose.py` 5 tests, 10 planted defects caught (2 survived at first,
  tests added). Checked on the OBP camera-18 clip (pitching-pose-one-camera, frames 700–1199) decimated to
  360/120/60/30 fps (cloud): lead knee RMSE vs Theia 3.9–4.2° at every rate, elbow 29–39°; foot plant 859–868
  (reference 861), release estimate 952–1018 (reference 975). Batter mode not tried on real footage.
- 2026-12-01 (cloud, owner: "batter first"): batter mode built and checked without video by
  `validate_video_pose_hitting.py`: OBP hitting full-signal `landmarks.csv` (release dataset-v1 hitting_landmarks.zip,
  sha256 9cc2bdc9… = OBP's committed checksum; 677 swings, 645 with all joints + events (324 dev + 321 test)) seen by a virtual camera from
  8 directions at 60/30 fps. Development half (even swings, sorted) used to choose: contact = wrist peak + offset per
  `--view` (30–75 ms), plant-to-contact 127.8 ms for front/behind, lead leg = 4 Hz-smoothed ankle path up to
  contact (raw path / reach / net compared: raw path failed with 2 % jitter, reach failed from behind), foot plant
  = within 5 % of the largest distance from the planted position (5/10/20 % compared). Test half (321 swings), 60 fps:
  side view lead leg 321/321, plant −8…0 ms, contact −3 ms, lead knee at plant 1.3–1.4°, back knee 0.9–1.7°, trunk
  0.6–1.4°, lead elbow 22–29°; front/behind poor (contact +31…+47 ms). Results `data/output/video_pose_hitting_
  validation_{60fps,60fps_noise2,30fps}.json`. Pitcher clip re-checked after the rule change: lead right, plant
  849–874 (861). `tests/test_video_pose.py` 6 tests; 13 planted defects caught (3 survived at first, tests added).
  Perfect keypoints: the image detector is not tested on batters; real batter clips still needed (with consent).
- 2026-12-01 (cloud): first real phone clips, uploaded by the owner (own clips; processed only in the session
  scratchpad, nothing committed; skeleton-only videos sent back). Both 720x1280, 30 fps. (1) Dry swings, right-handed,
  chest-side square view, 4 swings split by wrist-speed peaks: person found in every frame, lead leg left 4/4, foot
  plant matched the video; contact estimate looks 3-5 frames late by eye (no ball, so no firm truth). (2) Shadow
  pitching, right-handed, 5 reps (2 facing the camera, then side-on): lead leg left and arm right 5/5; foot plant
  matched the ankle coordinates in all 5 (67, 242, 440, 535, 645). (Wrong for rep 3: see the 2026-12-02 foot-plant labels line.) Rep 3 was a stride without an arm throw, so its
  "release" is meaningless. Release cannot be judged without a ball; smoothing the wrist speed (median 3 or 5)
  moved it by 0-2 frames only, so the code was not changed. Lesson: Claude misjudged events twice from thumbnails
  and once from coordinates; judge events from owner labels (video-pose-eval), not by eye.
- 2026-12-01 (cloud): the owner's two clips (the owner is the person filmed, consent_id self-2026-12-01) are saved in
  the private video-pose-eval: `videos/` (2 clips), clips.csv (9 reps), labels.csv (empty, owner to label), outputs/
  (summary, pose, skeleton-only mp4). Rule fixed: evaluation clips live in that private repo so the cloud can evaluate
  them; nothing with a face goes public. Visible 🔒 links to it from this README, the profile and pitching-pose-one-camera.
- 2026-12-02 (cloud, owner: "the bat should be red, like the C3D hitting skeleton"): batter clips draw the bat in
  red (body one colour): official YOLOX-m COCO "baseball bat" box near the wrists → box diagonal. Owner's 30 fps dry
  swings: bat found in 46/20/31/18 of 77 frames, lost in the blurred fast part; 19/20 checked frames on the bat.
  Body-only bat estimate for the gap (`estimate_bat_dev.py`, kNN k=10 on OBP hitting blast_hand→sweet_spot, split by
  hitter, test scored once): 7–9° median mid-swing on motion capture, but on the owner's clip it pointed roughly
  right in only 1 of 9 mid-swing frames (blurred wrists) → `--bat-estimate`, off by default. 10 tests; planted
  defects all caught after test additions.
- 2026-12-02 (cloud, owner: save context on video work): video-pose-eval gets `analyze.py` (clip → videos/, reps
  at wrist-speed peaks, video_pose per rep, csv rows, skeleton-only check sheet, ~1 line per rep) and `label.html`
  (local frame labeller, frame numbers checked against OpenCV on the owner's clip). Use them for every new clip.
- 2026-12-02 (cloud, owner: use free sample throws with a ball): `validate_video_pose_obp_pitch.py` runs the pitch
  events on all 8 OBP-CV cameras (the study's kp2d, frames 700-1199, decimated to 120/60/30 fps at every phase; reference
  release 975, plant 861; nothing tuned) → `data/output/video_pose_obp_pitch_validation.json`, README table. Side views
  (cams 21, 18, 22) within about ±80 ms at 30 fps; from behind (15, 20, 16) the lead leg is often wrong → plant +0.3 s;
  straight behind (16) the arm is sometimes wrong. Candidate (not done, one throw only): warn when the view is behind.
- 2026-12-02 (cloud, owner: keep evaluating with free samples): `validate_video_pose_pitching.py`: OBP pitching
  full-signal landmarks (pitching_landmarks.zip, sha256 efcc078d… = OBP's committed checksum; handedness from
  poi_metrics p_throws) seen by a virtual camera from 8 directions, rules unchanged. Dev = 203 even pitches (looked at),
  test = 200 odd pitches (scored once) at 30/60 fps, noise 0/2 % → `data/output/video_pose_pitching_validation_test_*.json`.
  Lead leg 200/200 every view; release from the sides −8…+11 ms median, front/behind +36…+67 ms; foot plant early
  (−14…−118 ms vs fp_100). Real-throw lead-leg failures from behind therefore come from the detector (wrong: see the audit line below). Candidates (not
  done): a `--view` release offset for pitchers as for batters (would need choosing on dev only).
- 2026-12-02 (cloud, owner: "build it"): pitcher `--view` (home, home45-arm, side-arm, behind45-arm, behind,
  behind45-glove, side-glove, home45-glove): release = wrist peak − offset; offsets = dev-half medians of the raw error,
  a 30 fps table (< 45 fps) and a 60 fps table (decided before scoring). Test half scored once: median within ±17 ms
  at 30 fps and ±11 ms at 60 fps in every view (raw: up to +67). Real 8-camera throw (nearest view): catcher side and cam17
  closer, cams 20/15/16 (behind) further off, sides unchanged. 13 tests; 7 planted defects caught (1 survived at first,
  test added). video-pose-eval analyze.py/eval.py accept the pitcher views (older pitch rows `side`/`catcher` = no offset).
- 2026-12-02 (cloud, owner: continue with free samples): pitching validation also scores the 2D angles at the true
  foot plant / release vs the 3D angles (test half, 30/60/120 fps, noise 0/2 %; no rule changed). From the sides knees
  2–8°, trunk 3–10°; throwing elbow at release 10–23° from every view; front/behind knees and glove elbow far off.
  Foot-plant offset not added: the truth is unclear (fp_10 vs fp_100 vs the foot-flat frame a person labels; on the real
  throw, foot flat 861: cams 18 and 22 within −28…+25 ms at 60 fps, cam 21 −54 ms median).
- 2026-12-02 (cloud, owner asked "really done?": no, four checks left; done): (1) blur: OBP 360 fps videos averaged into
  30/60 fps clips, detector + rules run (`validate_video_pose_obp_blur.py`): side views fine with 1/60 s blur, but a
  full 1/30 s shutter at 30 fps breaks release (cam21 −119 ms, cam18 one run +335 ms); 60 fps full blur medians −36…−3 ms.
  (2) camera height 0.5–5 m, distance 4–15 m on the pitching test half: side views unchanged. (3) OBP has no hitting
  video; its public cv_media.zip has an iPhone 13 Pro slow-motion throw by the same pitcher → video-pose-eval
  (original MOV + an even 200 fps copy with the same frames; analyze.py: arm left, lead right, plant 586, release
  652 — owner to label). (4) Penn Action (no licence stated; aggregates only): detector vs human labels PCK@0.2 90 %
  pitch / 94 % swing, knees 6°, elbows 6–8° median; its pair order is right-first (first run had 97–99 % "swaps").
  No public dataset with labelled release / contact frames was found (web search).
- 2026-12-02 (cloud, owner: "you can see it in the images"): Claude labelled the OBP iPhone throw by eye from
  full-resolution frame-by-frame crops: release 655 (654 ball on the fingertips, 655 gap), foot plant 592 (foot stops,
  flat). video_pose (side-arm): release −15 ms, plant −30 ms. README line added.
- 2026-12-02 (cloud, owner asked whether ML is needed; owner asked for one Fable audit, read-only): the audit found
  the pitcher lead-leg failure from behind is the rule, not the detector. Reproduced: the study's leave-one-out
  7-camera skeleton (results/r2) projected into each camera, 30 fps, 12 phases: cameras 15/16/20 lead leg 0/12 (3D
  ankle paths over 700-975: 1.86 vs 1.90 m; the clip starts after the leg lift, 609). Pitch mode now takes the leg
  opposite the throwing arm (bat mode keeps the ankle path). 8 real cameras: lead leg 12/12 except camera 16 11/12
  (arm wrong); foot plant from behind still 0.1-0.35 s off (also on the projected skeleton) → warning added.
  `validate_video_pose_obp_pitch.py --r2` (output `..._validation_r2.json`); blur validation can cache keypoints
  (`--kp-cache`, keep out of git) and was re-run with the new rule (128 runs, ~50 min on 4 processes): lead leg right in every run, release
  unchanged. README corrected per the audit: batter table
  (signed medians + p10-p90, lead knee at contact added), dev/test split is by pitch/swing (every pitcher/hitter in
  both halves; not tested on unseen people), fp_10 range −28…+8 at 30 fps, real keypoints release early from the
  sides at 120 fps (−11…−31 ms), iPhone labels by Claude by eye, the camera-18 4° knee run had no kept output.
  14 tests; 2 planted defects in the new rule caught.
- 2026-12-02 (cloud, owner: same order, step c): `--pose-mode performance` (rtmlib YOLOX-x + RTMPose-x, ~1.0 vs
  0.28 s/frame on Penn frames). Criterion declared before running: default only if Penn pitching PCK@0.2 +2 points
  (elbow not worse) and full-blur 30 fps side release not worse; swing run once at the end. Penn pitch 90.2 → 91.5 %
  (fails +2), swing 94.4 → 95.0 % → default stays balanced, option kept. Blur (cams 21/18/22, 30 fps full exposure,
  4 runs): release −119/+22/+31 → −69/+14/−11 ms, +335 outlier gone; 60 fps mixed. `data/output/video_pose_penn_
  validation_performance.json`, `..._obp_blur_validation_performance.json`. Penn Action is re-downloadable from
  cis.upenn.edu (3.2 GB tar; baseball = 340 sequences, ~0.5 GB extracted).

- 2026-12-02 (cloud, owner: option 1): Claude labelled the foot plant of the owner's 9 reps by eye (full-resolution crops,
  one frame at a time; rule: lead foot stops and is flat; video-pose-eval labels.csv, PR #20). video_pose vs label at 30 fps:
  swings −1/−1/+4/−1 frames, throws 0/0/−12/+4/−3. Throw 3 (stride, no arm throw): the plant search ends at the wrist-speed
  "release" (440), while the foot is still in the air until 451. No code changed.

- 2026-12-02 (cloud, owner: option 2): dev/test re-split **by person** (OBP: 100 pitchers / 98 hitters, one session
  each; sorted user id, even = dev, odd = test; `--split person`, `dev_offsets_by_person.py`). Declared before scoring:
  offsets = dev medians (same method; reproduced the old values exactly on the old split), put into video_pose.py, test
  scored once. Pitcher release offsets moved ≤ 2.8 ms; batter contact side 55.5 → 52.8, pitcher45-chest
  30.5 → 27.8 (others same), plant-to-contact 127.8 → 125.0. Test (unseen people, 211 pitches / 50 pitchers, 326 swings / 49 hitters): pitcher
  release medians within ±14 ms at 30 fps and ±11 ms at 60 fps; batter side contact −6…−3 ms; front/behind contact
  +36…+58 (was +31…+47). Pitcher lead leg = arm, so it now fails where the arm does (home / behind / behind45-glove:
  191–207/211; README said 200/200 from the old ankle rule). Only cam21 60 fps `--view` moved a whole frame (−8.3 vs
  −8.4 ms rounding); 8-camera and blur JSONs re-run (blur from cached keypoints), README tables unchanged there.
  Plant threshold / 4 Hz smoothing were not re-chosen. tests/test_split_by_person.py; 3 planted defects caught.

- 2026-12-02 (cloud, owner: 1 and 2): (1) batter lead-leg smoothing and plant threshold re-checked on the 49 dev
  hitters (criteria fixed first): unchanged (4 Hz 5061/5104 vs raw 4731; 10 % only 3.8 ms better, < 5 ms required).
  The "reach" candidate in the old comparison script is now the same as raw path (lead_leg changed). Not test-scored
  (nothing changed). (2) Plant search beyond the wrist peak when the foot is still moving there: fixed the owner's
  rep 3 (451 vs label 452) but on dev mocap made pitches with a wrong arm 0.3-0.5 s late and batters worse (fires in
  10-60 % of swings) → not adopted; events flag `plant_at_wrist_peak` + a pitcher-only warning (fires on rep 3 only of
  the owner's 9). `at_events()` factored out. 17 tests; 3 planted defects caught.

- 2026-12-03 (cloud, owner: "compare with pros; MLB video not allowed?"): MLB Terms of Use read (automated collection
  and derivative works forbidden) → not used. OBP pros instead (pitch: MiLB 6 + independent 12 = 18 pitchers / 65 pitches;
  hit: MiLB 8 + independent 4 = 12 hitters / 77 swings). `compare_to_pros.py`: pros' 3D seen from the clip's view and fps,
  same video_pose.analyse() on both, one value per player; owner's results only in video-pose-eval (results/owner_vs_pros.*).
  **Bug found and fixed:** validate_video_pose_hitting.py read OBP `lhjc`/`rhjc` (HAND joint centres) as hips since
  2026-12-01. Events unchanged (≤ 1.4 ms medians; dev contact offsets identical), but every batter angle using a hip was
  wrong: the side view is the worst view for the knee at plant (28–29°) and trunk (14–21°), front/behind the best (1.5–3.8°).
  README table corrected; hitting validation JSONs (6) re-run; bat kNN re-fitted / re-scored once (7.3 → 8.2° mid-swing,
  30 fps). `check_hips()` stops on swapped columns. 20 tests; 3 planted defects caught. Older log lines quoting batter
  knee / trunk angles (2026-12-01) are wrong for that reason.

- 2026-12-03 (cloud, owner: Claude API allowed for evaluation, $100/month): `label_events_claude.py`, pre-registered in
  its docstring before any call: Claude Opus 5.5 (effort high) labels release / foot plant from cropped, numbered frames
  of the OBP 8-camera throw (truth release 975, plant 861), 8 cameras x 30/60/120 fps, one 0.5 s window each (seeded
  random start and phase); usable if at 60 fps median |error| <= 1 frame and none > 3. Result
  (`data/output/claude_labeller_obp.json`, 48 requests, $3.61): **release passes** (60 fps errors 1,1,0,-1,0,0,0,0;
  30 fps 7/8 exact; 120 fps 6/8 within 1, behind cams 15/16 +3/+5); **plant fails** (always early: 60 fps median 2,
  max 6 frames; it picks first touch, the truth is foot-flat). Limits: one throw, lab light, frames decimated from 360
  fps (no motion blur, unlike real 30 fps video).

- 2026-12-03 (cloud, owner: step 2): `penn_release_eval.py` (pre-registered in its docstring, commit 7a29bfb, before
  any label or score): Claude Opus 5.5 labelled release on all 167 Penn Action pitch clips (0 null; $18.55, estimate
  was ~$10, cap $30); video_pose scored against it at an assumed 30 fps → `data/output/penn_release_eval.json`, README
  table. Detector, no view: median 0, within ±1 frame 47 % (sides ~70 %, behind 26 %); with `--view` (back→behind,
  front→home) 61 %, front 76 %, behind 39 % but median −3; Penn's human keypoints 37 %; middle frame 2 %. Nothing
  changed in video_pose. Per-clip labels in video-pose-eval (PR #22). Truth = Claude labels, not human-checked.
- 2026-12-03 (cloud, owner: yes to pre-labels): video-pose-eval `claude_label.py` (PR #23): Claude pre-labels release on
  a pitch clip around video_pose's estimate. OBP iPhone throw: 655 at 199 fps (= by-eye label), 659 at ~28 fps (= first
  sent frame at or after 655); $0.16. One clip.
- 2026-12-03 (cloud, owner: "results belong on GitHub, not in memory"): README section "Claude (API) as an event
  labeller" (OBP check table by camera/fps, Penn use, pre-labels, costs). Nothing re-run.
- 2026-12-03 (cloud, owner: "you check the labels"): blind second look at 40 of the 167 Penn release labels (seeded,
  10 per view, strips shifted at random, checker = Claude by eye, not told the label; video-pose-eval PR #24): within
  ±1 frame 37/40, ±2 40/40, median 0. Ball visible in 16; arm only in 24. Not independent (same model family). README.
- 2026-12-03 (cloud, owner: "check all of them"): second look extended to all 167 (six subagents for the other 127):
  within ±1 153/167, ±2 165/167, median 0. video_pose re-scored against these labels: pooled within ±1 detector 47 → 49 %,
  `--view` 61 → 57 %; conclusions unchanged. `data/output/penn_release_second_look.json` (aggregates); per clip in
  video-pose-eval (PR #25). Still Claude checking Claude.
- 2026-12-03 (cloud, owner: "one Fable audit, then fix"): read-only Fable audit (both repos), fixes: (1) `video_pose.py`
  counts frames by sequential decoding (`read_frames`), no seek: on the OBP iPhone 200 fps copy the seek landed one
  frame late from frame 515 on (checked by pixel diff), against label.html / claude_label.py; the blur check's seek
  to 700 was exact on all 8 OBP videos (checked) and now reads the same way. (2) `--fps` = real rate for slow motion
  (summary gets `file_fps`). (3) README: pitcher table delimiter (8 → 7 cells, it did not render), fp_10 range
  −33…+6 ms (by-person; was the old split's −28…+8), batter 45° p10 −76 (was −78), Penn per-view shares under both
  label sets (sides 55–71 %, not "about 70 %"; the two Claude label sets agree exactly in 100/167). (4)
  `penn_second_look_eval.py` reproduces `penn_release_second_look.json` (same content) from the private csv;
  `penn_release_eval.py score` refactored (`score_labels`), its JSON reproduced byte for byte. (5)
  `.github/workflows/tests.yml` runs pytest on every push / PR. 21 tests; 2 planted defects in `read_frames` caught.
- 2026-12-03 (cloud, owner: "label them yourself without seeing Claude's labels"): fully blind third look at 40 Penn
  release frames (video-pose-eval `penn_blind_look.py`, pre-registered 941d771; seeded 20261206, 10 per view; whole clip
  shown, checker picks its own strip; four Claude subagents, isolation checked in all 195 tool calls). vs API label exact
  29/40, ±1 39/40, ±2 40/40, none outside ±8; vs second look ±1 40/40. `data/output/penn_release_blind_look.json`.
  Still Claude, not a person.
- 2026-12-03 (cloud, owner: "evaluate with sample videos instead of waiting"): Pexels / Pixabay return 403 from cloud;
  Mixkit (free licence) works. 4 clips with a ball (throws 856, 881; swings 853, 871; cinematic slow motion, legs cut,
  moving camera; not stored, URLs only). Events labelled by one Claude subagent blind to video_pose; reps split as
  analyze.py. Error in file frames: release −5 / −1 (arm only), contact −4 / −3; bat found 175/266, 273/511 with gaps at
  contact. `data/output/video_pose_mixkit_check.json`, README paragraph. Smoke test only.
- 2026-12-03 (cloud, owner: "find samples like that" -> yes): TU Delft fastball videos (DOI 10.4121/17021966, CC BY-NC
  4.0, 240 Hz saved at 25 fps, single files via remotezip; pp01 out of focus). `tudelft_release_eval.py` pre-registered
  (01d298f): 20 clips seeded 20261207 (2 per pitcher pp02-11), Claude coarse + fine release labels blind to video_pose
  ($4.36), video_pose --fps 240 no --view on 2 s around the throw. 1 no throw, 1 ends before release, 3 tracked a
  bystander standing still; 15 scored: median −16.7 ms; 3 of them switched person mid-clip (post hoc: > 150 px jump;
  −1150/−654/+279 ms); 12 without a jump −29…−9 ms (p10-p90). Wrong person = 6/19: candidate (not done) person
  tracking / a warning on jumps. Nothing in video_pose changed.
- 2026-12-03 (cloud, owner: yes to the candidate): person tracking. `video_pose.select_person` / `link_tracks` /
  `track_motion` (every box linked into tracks; the track with the largest wrist + ankle spread around the hips; gaps
  left empty). Developed on the 19 clips above (first score = per-frame paths broke pp10 fb_09 on a far bystander's
  jitter → spread). `tudelft_tracking_eval.py` pre-registered (ab4c8da) with the decision rule; 20 new clips (seed
  20261208), Claude labels + pitcher box ($5.10): wrong person old 4/20 (pp03 x2, pp04 x2: −0.8…−1.4 s), new 0/20,
  none broken; release (new) median −20.8 ms, p10-p90 −25…−13, 20/20 within 10 frames → `--track motion` default,
  `--track nearest` kept; blur check pinned to nearest (its JSONs). 25 tests; 6 planted defects caught (1 after a test
  was added; it also found an off-by-one in the gap count). video-pose-eval clips re-run: see its log.
- 2026-12-03 (cloud, owner: "make the README easy for non-engineers with images / GIFs"): `make_readme_visuals.py`
  (skeleton lines and charts only) → `data/output/video_pose_{demo,tracking}.gif`, `video_pose_camera_views.png`
  (ratings from the README tables), `video_pose_real_accuracy.png` (TU Delft test, old vs new rule). README "Your own
  video" opens with a plain-Japanese part (what you get, where to film, other people in the picture, real-video
  accuracy); option details and the two long English subsections are folded in `<details>`; demo GIF also in the top
  overview. Rendered locally (python-markdown + Chromium) and looked at. Needs the TU Delft candidate cache to re-make.
- 2026-12-03 (cloud, owner: 「各レポジトリ、非エンジニアでも分かるように…」): README got a plain-Japanese 「ひと目でわかる」 section at the top (question, what was done, main results quoted from the existing Results section, own-video pointer, a Mermaid flow, the CC BY-NC-SA note); it reuses the existing `data/output/skeleton_pitching_anim.gif` and `efficient_thrower_comparison.gif` (no new image, no script or data changed, so `generate-gif.yml` is not triggered).
- 2026-12-06 (cloud, owner via another session: "files lie flat, split by category"): scripts moved from the root into
  `core/`, `body_efficiency/`, `lead_leg_block/`, `head_stability/`, `video_pose/`; outputs into `data/output/<folder>/`
  (git mv, nothing deleted). The 14 images that Zenn articles and the profile embed by URL (found by fetching the 3 Zenn
  + 3 dev.to articles and reading the profile README; dev.to embeds none) stay directly in `data/output/` (`core/paths.py`
  `PUBLISHED`). Paths fixed in scripts (C3D scripts now repository-relative via `core/paths.py`), README, workflows, tests,
  video-pose-eval `analyze.py`. Checked in cloud: pytest 25 passed; from /tmp, efficient_thrower_gif, body_efficiency_
  {analysis,hitting}, llb_brace_analysis, plot_head_stability_simple, head_stability_analysis, movement_quality_chain wrote
  to the expected places (regenerated images then reverted); video-pose-eval `analyze.py --redo 2026-12-01_swing01`
  through `video_pose/video_pose.py`: outputs byte-identical. Not run here: the 3 hitting GIF scripts (their C3Ds return
  403/404 from cloud; `generate-gif.yml` runs them on merge). Older log lines keep the old paths.
- 2026-12-06 (cloud, owner: yes): rule 6, images for outside pages go into `data/output/published/` (folder made, empty).

## What this is
Scripts are grouped by analysis (since 2026-12-06; README "Folders"): `core/` (shared C3D code; `statcast_correlation.py` downloads C3D trials and builds `data/output/core/features_*.csv`; `paths.py` holds the data paths), `body_efficiency/` (efficiency models + GIFs, movement-quality chain), `lead_leg_block/` (`llb_*.py`), `head_stability/`, `video_pose/` (`video_pose.py`, its validation and Claude-label checks, `skeleton_video.py` MediaPipe demo). Each writes into `data/output/<its folder>/`. Run from the repository root (`python video_pose/video_pose.py ...`); tests find `video_pose/` through `tests/conftest.py`; video-pose-eval `analyze.py` looks in `video_pose/` first.

## Non-negotiable discipline
0. **People in videos**: never commit video pixels of a person to this public repo or publish them anywhere; publish
   skeleton lines only. Clips for evaluation (the owner's own, or others' with consent that covers storage) are kept in
   the private repo video-pose-eval (`videos/`) so cloud sessions can evaluate them; when the owner uploads a clip,
   save it there at once (uploads vanish when the session ends) (owner, 2026-12-01).
1. **Data licence (carry it everywhere).** All OpenBiomechanics data and anything derived from it (everything under `data/`) is CC BY-NC-SA 4.0: attribution, non-commercial only, derivatives under the same licence. The source adds: *"Any employee or contractor employed by, associated with, or a significant shareholder of a professional sports organization or financial analysis firm is forbidden to use The OpenBiomechanics Project data for any use whatsoever."* Keep the README disclaimer and `data/LICENSE.md`; put new derived outputs under `data/` so the licence covers them; never use this data for commercial work or work for a professional sports organisation.
2. Only the two C3D files in `data/raw/` are committed (needed by the GIF workflow); downloaded trials stay git-ignored. Do not commit bulk raw data.
3. Keep the code licence MIT and the plain MIT text in `LICENSE` (GitHub's licence detection depends on it).
4. Never suggest paid plans, upgrades or paid services (e.g. GitHub Pro), not even as a side note. If a feature is not available for free, say so and work around it for free or leave it (owner, 2026-12-01).
5. **Where files go**: put a new script in its analysis folder and its outputs in `data/output/<that folder>/`, never
   directly in the repository root or `data/output/` (owner, 2026-12-06). Exception: the images in `core/paths.py`
   `PUBLISHED` stay directly in `data/output/` because Zenn articles (skeleton-biomechanics, efficient-throwing,
   hitting-frontleg) and the profile README embed them by raw.githubusercontent.com URL; do not move or rename them.
6. **Images linked from outside** (articles, profile README, Kaggle, slides): copy the image into
   `data/output/published/` and link to that copy; never move, rename or delete anything there. So a look at that folder
   (plus the 14 older ones in `PUBLISHED`) tells what outside pages use, without searching them (owner, 2026-12-06).

## Next tasks
Waiting for the owner: a pitching clip **with a ball** (owner, 2026-12-01: "next time"). When it comes, run video-pose-eval `analyze.py`
on it at once (saves it in `videos/` with clips.csv + labels.csv rows), then `claude_label.py <clip_id>`, commit, ask the owner to label it with
`label.html`, then evaluate the release estimate (peak wrist speed) against those labels. Recommended filming: one throw per clip, side-on, tripod,
whole body, slow motion if possible.
Profile README (owner, 2026-12-02): add no video_pose numbers yet (motion-capture numbers alone would read as phone
accuracy); once the ball clip is labelled and evaluated, add one line with the real-clip result next to the
video-pose-eval link, with its bad cases (30 fps long shutter, behind views).
Also waiting (owner, 2026-12-02: "no video now"): a swing clip shot at 60 fps (phone video setting, set once), to see
whether the bat detector keeps the bat through the swing and whether `--bat-estimate` works with less blur.
(2026-12-03, Mixkit smoke test: on two slow-motion stock swings the bat was still lost for a few frames around contact;
a tripod 60 fps clip of a whole swing is still needed.)
Claude API for evaluation (owner, 2026-12-03: "use it if evaluation needs it; up to $100/month"). The key is the
cloud environment variable `SCOREBOOK_API_KEY` (shared with baseball-scorebook-ocr; `ANTHROPIC_API_KEY` never reaches a
cloud session); check with `test -n "$SCOREBOOK_API_KEY"`, never print it. Rule (as in that repo): pre-register with a
cost cap before each run, record the cost. Steps (1) and (2) done (log lines 2026-12-03). Spent 2026-12-03:
$31.78 ($22.32 + TU Delft $4.36 + $5.10). Step (3) built (owner: yes): video-pose-eval `claude_label.py` pre-labels release on a new ball clip after
analyze.py; the owner checks it in label.html (owner's label = truth).
None scheduled; only act when the owner asks. Known problems, as candidates only:
- `test-llb.yml` and the no-argument defaults of `skeleton_c3d.py` / `skeleton_analysis.py` read `data/raw/pitching_sample.c3d` and `data/raw/hitting_sample.c3d` (`statcast_correlation.py` also globs for `<mode>_sample*.c3d`), which were deleted in `65f542b` (2026-02-28). `test-llb.yml` last passed on 2026-02-28 06:10 UTC, before that deletion, so it would now fail at its first step; README's "Sample C3D files are included in `data/raw/`" is out of date.
- (Fixed 2026-12-03: `tests.yml` runs pytest on every push / PR.)
- `generate-gif.yml` fails at its download step (checked 2026-12-06, run on the folder-move branch): the two hitting C3Ds
  it fetches (`baseball_hitting/data/c3d/000009/000009_000123_63_140_R_001_746.c3d`, `.../000004/000004_000103_75_236_R_003_972.c3d`)
  return 404 from the OBP repo (also 404 from cloud). It stops before any script runs, so no image is touched. It also runs
  on pushes to any branch (no branch filter). Candidate: find the files' new names in the OBP repo.

## How to run (cloud, not yet tried there)
```bash
pip install -r requirements.txt     # mediapipe/opencv are only needed for skeleton_video.py
python core/statcast_correlation.py --mode pitching --download 60   # downloads C3D into data/raw/
python body_efficiency/body_efficiency_analysis.py && python body_efficiency/efficient_thrower_gif.py
python core/statcast_correlation.py --mode hitting --download 40
python body_efficiency/body_efficiency_hitting.py && python body_efficiency/efficient_hitter_gif.py
```
- Downloads use `api.github.com` (directory listing) and `github.com/drivelineresearch/openbiomechanics/raw/main/...`. The script sends `GITHUB_TOKEN` if set; without it GitHub's unauthenticated API limit applies.
- **GitHub Actions:** `generate-gif.yml` also runs on any push to `master` that changes `body_efficiency/{efficient_*_gif,body_efficiency_*}.py` or `lead_leg_block/llb_{knee_detail_hitting,wall_hitting,brace_analysis}.py`, and commits regenerated images back to `master` as `github-actions[bot]`. Merging such a PR therefore produces a second commit; pull before the next change. The other two workflows are manual only (not triggerable from cloud).

## Credits (keep in README)
OpenBiomechanics Project (https://www.openbiomechanics.org/, CC BY-NC-SA 4.0); ezc3d; MediaPipe; Pexels (videos, not committed); Baseball Savant (MLB Advanced Media). Full details in `DATA_SOURCES.md`.
