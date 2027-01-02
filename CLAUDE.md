# CLAUDE.md — baseball-cv

Biomechanics of pitching and hitting from OpenBiomechanics Project motion-capture files (C3D): 3D skeletons, joint angles, kinematic sequence, "body efficiency" models. **Dormant**: no work is scheduled.

## Session protocol (cloud)
1. Read this file first. There is nothing scheduled: act only on what the owner asks in this session.
2. Before ending, add a dated line to "Progress log" (and update "Next tasks" if anything changed), then open a PR to `master` from the session branch and merge it yourself; report the merged commit.
3. No `gh` CLI in cloud (use the GitHub MCP tools); `workflow_dispatch` returns 403 from cloud.
4. Reply to the owner in Japanese (です/ます). Do not claim anything you did not run in this session; say where each number was measured.

## Progress log
- Entries 2026-02-24 to 2026-12-06 are in `docs/claude-md-history.md`「2026-12-17 に移動」 (older lines there keep the old pre-2026-12-06 paths, and its 2026-12-01 batter knee / trunk angles are wrong: hip columns were misread until 2026-12-03). What still applies from them:
  - Judge events from owner labels (video-pose-eval), not by eye (Claude misjudged events twice from thumbnails and once from coordinates, 2026-12-01). For every new clip use video-pose-eval `analyze.py` and `label.html`.
  - MLB video is not used (MLB Terms of Use: automated collection and derivative works forbidden); OBP pros are the comparison.
  - Penn Action (no licence stated): aggregates only here; per-clip labels stay in video-pose-eval. Re-downloadable from cis.upenn.edu (3.2 GB tar; baseball = 340 sequences, ~0.5 GB extracted).
  - TU Delft fastball videos (DOI 10.4121/17021966) are CC BY-NC 4.0. Mixkit sample clips: not stored, URLs only (Pexels / Pixabay return 403 from cloud). `make_readme_visuals.py` needs the TU Delft candidate cache to re-make.
  - Blur validation keypoint cache (`--kp-cache`): keep out of git. The blur check is pinned to `--track nearest` (its JSONs).
- 2026-12-22 (cloud, owner: fix generate-gif too): cause of the 404: OBP moved all C3D files to its release `dataset-v1`,
  so `statcast_correlation.py --download` was broken as well. New `core/obp_c3d.py` (range requests into the zips) used by
  every download; the deleted `*_sample.c3d` defaults now fetch their originals (same bytes). Checked in cloud: the 60
  pitching / 40 hitting trials picked and `features_*.csv` are identical to the committed ones; all commands of
  `generate-gif.yml` and `test-llb.yml` ran. No image was replaced. `.gitignore` now covers every downloaded C3D.
- 2026-12-22 (cloud, owner: "is this not low quality?" -> redo): the efficient throwing / hitting conclusions were wrong and are
  withdrawn (README "What was withdrawn"). Redone on all 100 pitchers / 98 hitters with OBP's measurements: plan committed first
  (c4e11ea), run once (9844da1), then audited by an independent subagent (recomputed from OBP's files): Q6 missing-value code fixed, two sessions with
  a wrong force plate clock found, post-hoc checks P1-P5 (plan, "Changes after the first run"). Arm speed R² 0.68, measured bat speed 0.70;
  pitchers: torso rotation, layback (through arm speed), lead-leg force (also at equal arm speed and without the landing impact);
  hitters: movements as a block only, not separable; stride: not shown in either.
  Never quote the old numbers, never split groups on the outcome, compare models on the same people, report cross-validated R².
- 2026-12-22 (cloud, owner: yes to the 3D model in video_pose): `--body3d [--tilt DEG]` (`video_pose/body3d.py`, InstantHMR, weights
  non-commercial, cached in ~/.cache/video_pose). Validation `validate_body3d_obp.py` (rule committed first, 972ecc9): 2D → 3D mean RMSE elbow
  28-31 → 15-18°, trunk 24 → 9° (second run, after the target direction was changed to the widest 3D stride, a8bf26b; first run kept in the
  JSON); knee stays 2D; elbow at release at 30 fps is not usable. Without the option outputs are byte-identical (one swing clip).
  video-pose-eval `analyze.py` passes `--body3d` for new clips since the same day (owner: yes); `--tilt` = camera tilt, ask the owner for it.
- 2026-12-22 (cloud, owner: "want to reach this level", an X post with an NFL broadcast clip turned into a 3D replay): `video_pose/replay3d.py` (+ `replay3d.html`,
  `world3d.py`) makes an interactive 3D replay page from a `--body3d` output folder; sample GIF from the OBP iPhone throw. `body3d.npz` now has 23 joints
  (head, feet). Validated: stride within 0.15 m with `--height`; hip speed and hand height are not usable, never show them. Missing against that post: several
  people, field position from the lines, ball. Broadcast video stays out (MLB terms).
- 2026-12-22 (cloud, owner: yes to the ball): `--ball` (`video_pose/ball.py`, fixed camera, 100+ fps) finds the ball and takes the release from it; pre-registered
  test 4581160, run once: 18 of 20 unseen TU Delft clips, median 0 ms, largest 12.5 (wrist speed 21 ms early). Ball SPEED FAILED (21.6-34.6 against 28.0 m/s): never show
  or quote it. The replay draws the ball as far as it was seen. The ball also exposed an error: `target_direction` took the stride after the back
  foot had swung round (25 deg off on the iPhone clip); now taken at the landing, both 8-camera validations rerun (trunk now 9.6-10.6 deg RMSE instead of 8.5-9.2, at release 3-5 instead of 6-7). The replay shows trunk tilt only with
  `--tilt` (the 47 deg first shown for the iPhone clip was wrong). This OBP pitcher strides 24 deg away from the ball's direction (Theia): stride is not the target line.
  Same day (owner: yes): video-pose-eval `analyze.py` passes `--ball` for new pitch clips at 100+ fps and makes `replay.html` (`--height CM`).
- 2026-12-23 (cloud, owner: speed and movement like SmartScout, without touching its patents): `video_pose/pitch_flight.py`, fit of the equations of motion +
  camera to the ball's positions (behind home plate, 240 fps). Test on simulated pitches, rules committed first (4c02cd4), run once: PASS (240 fps, 300 pitches, number given for 86 %:
  median error 1.4 km/h, 2.1 / 1.8 cm; 90 % within 3.4 km/h, 5.3 / 4.8 cm; 60 fps not usable).
  Next: real pitches against a radar gun with pass marks fixed first; until then never show these numbers as measured.
- 2026-12-23 (cloud, owner: yes): `video_pose/flight_ball.py` finds the ball from the release (frame chosen by a person, `"release"`) to the catcher and calls `pitch_flight.fit`. Rules committed
  first (f8376ef), each run once: drawn balls in 60 real clips PASS (given 50 %, the mark lowered from 60 % after development; median 1.4 km/h, 2.8 / 2.0 cm; one confident miss
  of 8 km/h / 19 cm); real ball in the OBP cameras, spots only, FAILED (48 / 46 %, mark 80 %; the reference path drifts and a leg hides the ball, seen afterwards). Do not call it checked on a real ball.
  Same day (owner: yes), second look with the ball marked by eye (`flight_ball_labels.py`, rules 8271952, marks e643e92, then compared): 24 / 28 frames (camera 19), 12 / 13 visible
  (camera 16; hidden or cut off in 17 of 30). Reference value only, the planned check stays FAILED; speed and movement are still untested on a real ball.
  Same day (owner: yes), choosing the ball among the 80 spots (`flight_ball_choice.py`, rules f1d8457, run once): FAILED, 4 of 6 cameras (mark 5); 18 tries: right 15, nothing 3 (cameras 15, 22), wrong 0.
  Own version of the choosing rules for side cameras, so flight_ball.py itself is untested by it. Found on the way: this pitcher releases at 0.5 m (submarine), which flight_ball.py often misses.
  Same day (owner: yes): input `release_height` (m, about) in flight_ball.py / pitch_flight.py; without it results are as before. Rules 3f9cc23, 120 new drawn videos, run once: low releases PASS
  (number for 53 %, 32 % without the height); usual releases FAILED (38 %, mark 50 %, same without the height; errors fine). Over both usual sets: 53 of 120 = 44 %, so do not quote the first
  test's 50 % alone.
  Same day (owner: yes), more numbers: `SPOTS` 500 (was 80: the ball was not among them), `LAST` 3 (6), movement refused above 7 cm (8). Rules 90c079a, run once: usual releases PASS (120 videos, number
  for 64 %, median 1.1 km/h, 2.1 / 3.3 cm; up / down 90 % within 9.7, mark 10); low releases, height given, FAILED (60 videos, sideways median 4.04 cm, mark 4; one wrong ball: 72 instead of 145 km/h).
  Grossly wrong numbers given: 2 of 107 (the other: 40 cm up / down). Tried without gain: weighting spots by strength, moving background, more rounds of the fit.
  Same day (owner: yes), refusing gross errors: `STEADY`, no number if leaving out a sixth of the path changes the answer by more than 6 km/h / 15 cm. Rules f13aacb, run once: usual releases FAILED
  (240 videos, number for 52 %, grossly wrong 3 of 124 = 2.4 %, mark 2 %; without the check 7 of 153); low releases, height given, PASS (100 videos, 53 %, mark lowered to 40 before; 0 gross).
  Do not use the ball's size against its expected size for refusing: ratio on drawn balls -0.24 (log), on the real OBP ball -0.13 to -0.36 by camera. Next useful step: a real clip, not more drawn ones.
  Free footage searched twice (Mixkit, Internet Archive, Hugging Face, Kaggle, Zenodo, Vecteezy): none from behind the plate at 240 fps. Hugging Face dyland222 (amateur games, no licence, maybe minors): do not use.
  Needed from the owner: clip from behind the plate, tripod, 240 fps, plate and rubber visible, camera place measured with a tape, radar-gun speeds.
  **Ball flight, patent limits** (claims read 2026-12-23, not legal advice; Knowhere = SmartScout): never train a model on generated trajectories to get speed / spin (JP7526542);
  never train a ball detector on rendered images with motion trails (JP7777360); no generative-AI advice from pitch data per pitch type (JP7741595); do not take
  the ball's 3D place from the rectangle around it + field of view (JP2024-152547, pending). Simulated pitches are for testing only. Not read: Knowhere's newest applications, Rapsodo's
  patents. Before any commercial use or release as an app: a patent attorney.
- 2026-12-24 (cloud, owner: yes): the two Zenn articles with the withdrawn conclusions (efficient-throwing, hitting-frontleg) were rewritten with the current
  results (zenn-content PR #3; numbers checked against `speed_model.json`; their three images are copies inside zenn-content). README notes updated. Still open, owner not asked to
  decide yet: the DEV.to versions keep the old conclusions; README's torso rotation intervals ([0.9, 2.7], [0.0, 1.4]) differ from the JSON ([0.8, 2.6], [0.0, 1.3]).
  Later the same day (owner: "all of it is yours"): README intervals fixed (they had been rounded twice, 0.847 -> 0.85 -> 0.9). `plot_speed_model.py --lang en` writes English figures to
  `published/`. Both DEV.to articles rewritten in English and published with the owner's OK (quarto-blog PR #4; same URLs, new titles; a push to its
  `main` publishes). They link images in `published/`.
- 2026-12-24 (cloud, owner: yes, after X posts with mesh bodies): 3D replay got a wire-mesh body (`video_pose/mesh3d.py`, average shape, never the person's 45 shape numbers; needs
  `pose` in body3d.npz, saved since today; older files show the mannequin), live elbow angle, seconds from landing and stride on the view. Reviewed by an independent subagent; fixed from
  it: 2D front knee is good only from the GLOVE side (4-14 deg); from the arm side (camera 21) 2D is 20-21 off and 3D 7-9, so no knee number there; elbow ±25, hidden within 0.05 s of release;
  the body jumped 11 cm at the plant (now `settle`, picture only). Batters with the mesh: not tried on a real clip.
- 2026-12-24 (cloud, owner: yes, after an X post with a bat sensor's 3D path): `bat_path/` draws the bat's path of one motion-capture swing (OBP bat markers, not video). Speed / attack angle
  against OBP's own values, 310 swings of 46 hitters not used for the setting: 90 % within 1.7 mph / 0.44 deg (same recordings: checks the calculation only). OBP's contact values are
  2 frames before `contact_time`. Traps found: `lhjc` / `rhjc` = hands; lab origin is not home plate (tip at about x -0.45, y -0.22); every 4th-5th frame all markers move 2/3 of a step.
  Same day (owner: "let's check that"), cause found: frame times are whole milliseconds (3, 3, 3, 2 ms), not 1/360 s; `frame_times` finds them from the bat, drawing uses them (unevenness 1.8 -> 0.7 %, 675 swings).
  This can matter for ANY frame-to-frame derivative on OBP hitting C3D (pitching C3D not checked). Attack angle at the hit itself is ~8 deg above OBP's "at contact" value (estimate). Plate confirmed with HitTrax within 9 cm.
  Same day (owner: yes): GIF and one line added to the profile README (image = copy in `published/bat_path.gif`).
- 2026-12-25 (cloud, owner: fix the landing, merge only if it passes): on real side-on TU Delft clips the pitcher's foot plant is 0.05-0.18 s EARLY (old rule fires when the foot
  stops going forward, still in the air; release is fine). New rule `pitch_plant` (ankle at rest), `plant_eval.py`, rules committed first (d3b6c14), run once: motion capture PASS (192 pitches,
  90 % within 33-44 instead of 75-84 ms), real clips FAILED (24 clips, 19 = 79.2 % within 50 ms, mark 80 %; median 96 -> 19 ms). Never call it passed, do not move the mark. A next try needs the toe / heel, not the ankle alone (forefoot lowers while the ankle is still), and clips not used here.
  Traps: rtmlib runs one thread per core per process; four at once took > 5 min a clip, one inference thread each about 1 s a frame. Check that the window holds the landing before labelling.
  Same day (owner: yes, adopt it with the failed test written in the README): in use for pitchers, batters unchanged. Found while adopting: with keypoint jitter from 0.8 % of body height it is WORSE than the old rule
  at 60+ fps (I had told the owner "nearer everywhere" before checking that: test robustness to jitter before recommending a rule). Guard: `PLANT_JITTER`, old rule for shaky ankles, `plant_rule` in summary.json
  (real clips 0.1-0.5 %, 0 of 33 trigger it). The `_byperson` test half (211 pitches) = the half the rule was tuned on; its held-out half is the 192 pitches in `plant_eval.json`. Replay margin
  now ±0.10 s on both sides (real arm-side clips; glove side: one real throw, see below). Rerun with it: `_byperson` files, both 8-camera files, blur, pro reference (landing rows moved: lead knee side-arm 31 -> 42 deg), demo and replay GIF.
  video-pose-eval outputs made before today still hold the old plants. Seen last: the plant depends a little on the cut (leg length = 90th percentile over the clip): 2 of 32 clips moved > 3 frames in 7 trims,
  the README demo clip 1054 -> 1034 (label 1063). Not tuned; for a next try use a leg length that does not depend on the cut.
  Same day (owner: yes), GIFs and README reviewed by a subagent that did not make them (2 rounds), only AFTER the merge: do it before. Fixed: demo GIF showed the estimated landing as fact (now estimate dashed, label solid);
  the README did not say that Claude's landing labels had failed an earlier check (always early), so the 24-clip result may look better than it is; "worse from 0.8 % jitter" (line above) is too broad: clearly worse at 2 %,
  at 0.8 % only the 90 % value at 60 fps; camera 16 at 30 fps is still the old rule (guard, 11 of 12 runs). `LANDING_ERR` rests on the same labels.
  Same day (owner: "why do you stop and leave the weak points?"): do not list a weak point as "left" when it can be checked here. Labels checked on the OBP 8-camera throw (`plant_label_check.py`, rules b124fe2, run once): PASS
  (median +12.5 ms, 14 of 16 judged, all within 25 ms), but the truth 861 rests on a 20 mm tolerance: with 10 mm it is 874 and the median -24 ms, so "median within ~25 ms, single labels up to ~40", never "no early habit"; ask for touch and whole-sole contact separately, the old single question was early. One toe-first throw only. Replay ball: release is defined as 0.17 body heights from the wrist (`RELEASE_GAP`), the held ball is drawn 0.13 m from it,
  so the path starts ~20 cm ahead (I first blamed the body estimate: wrong); now blended from the hand within 0.03 s (picture only, said in the page). Test result of the rule stays FAILED.
  Same day (owner: look for a free glove-side slow-motion clip): none found. TU Delft: all 11 pitchers from the arm side (pp01, pp06, pp10 left-handed, also arm side); Mixkit: legs cut off; Wikimedia Commons (category "Videos of baseball",
  no slow motion), Internet Archive, Zenodo, Figshare, Kaggle, Hugging Face: nothing usable; Pexels, Pixabay, Vecteezy: 403 from cloud, the owner could look there. But "glove side untested on real video" was WRONG: OBP cameras 18 and 22
  are the glove side of that left-hander (real video, 360 fps; plant -5.6 / -8.3 ms, release -25 / -31 ms from the wrist). Look at what the repo already holds before asking for material. One throw only.
  Same day (owner: "no, search"): FOUND, not slow motion: ASPset-510 (archive.org/details/aspset510, CC0, 50 fps, 3840x2160, 17 amateurs, 3 cameras, 3D joints given; person ~300 px high). Baseball pitches from the glove side,
  looked at: 4d9e-0083 (mid, right), 5ff4-0066 (right), b8e1-0053 (mid, right), c9f8-0065 (right), d26c-0054 (mid, right) = 5 right-handers, 8 views; the mid camera of b8e1 / d26c is out of focus. The rest are cricket bowling or rugby passes.
  Action numbers differ by person and the names are not published: found from the wrist speed in the 3D joints, then by eye. archive.org gives ~1 MB/s per connection: fetch in 12 ranges at once (23.7 GB in 9 min). Measured below.
  The first search missed it because it asked for "baseball" and slow motion: search general sports-pose datasets too. SportsPose (90 fps, has baseball pitch) needs an academic address: not usable.
  Same day (owner: yes, test on them): `glove_side_eval.py`, rules dad54bd, run once. LANDING PASS (8 views, median -15 ms, 7 of 8 within 50 ms, miss -130; 2 of the 7 flagged unreliable by the tool because of the false wrist peak, -10 with the right one). RELEASE NOT TESTED: the throws are mimed or the ball is hidden (check that the ball leaves the
  hand before promising a release test). Found afterwards: from the glove side at 50 fps the hidden throwing wrist is put on the other hand (score 0.3-0.5) and the jump is taken as the peak: 60-200 ms early in 5 of 8, 100 late in 1. The replay hides landing-to-release there (`WRIST_FPS`). The wrist itself is NOT fixed: a fix needs its own rules;
  the other throws of ASPset-510 (cricket, rugby; 3D wrist as truth) can serve for development, the 8 views here are used up. People at 15 % of the picture height get lost: cut the picture first.
  Same day (owner: yes, fix the wrist; merge only if the test passes): `hidden_hand` in video_pose.py + `hidden_wrist_eval.py`, rules f9cf5b6, run once on 9 other people (78 views, peak of the 3D wrist as truth, NOT a seen release): FAILED,
  more than 100 ms off 26 -> 10 views (12.8 %, mark 10 %); within 50 ms 39 -> 54; the other three marks hold. So it is switched OFF (`HIDDEN_HAND = False`) and never called passed. 8 of the 10 come from three throws with an unclear truth
  (both hands equally fast, or two equal peaks): look at both wrists' 3D speeds before choosing test throws. These 9 people are used up; ASPset-510 has no unused thrower left except 1e28, 8a59 (videos in another file) and 4448.
  First version (drop every low score) broke the view from behind at 360 fps (11 -> -233 ms): try a repair on the OBP 8 cameras before registering. Also fixed: a release after the last frame crashed video_pose.py.
  Same day (owner: yes to using it although failed): NOT adopted after all. I had recommended it as "almost no clip gets worse" before trying blurred clips: Penn Action release within one frame 47 -> 39 %, OBP full shutter
  > 100 ms off 13 -> 23 of 32 runs (`hidden_wrist_effects.json`). A blurred fast hand has a low score too. Limited to wrists near the other wrist: harm gone, gain too (39 -> 44 instead of 54). Before RECOMMENDING any change of wrist, arm or plant,
  run the stored blur and Penn keypoints with and without it (`hidden_wrist_eval.py effects`; same mistake as with the plant's jitter). A next try needs the image or another keypoint model, not the score alone.
- 2026-12-26 (cloud, owner: try another pose model): five compared on the 51 development views (within 50 ms / more than 100 off): now 25 / 12, RTMPose-x 29 / 9, RTMW-x 38 / 3, ViTPose+ base 33 / 9, InstantHMR 32 / 4. RTMW-x was worse on
  blurred clips (OBP full shutter 13 -> 16 of 32, Penn 60 -> 57 %), InstantHMR better. Its wrists (`analyse(wrists=)`, `drop_jumps`, `model_wrist_eval.py`, rules d02d7c2, run once): FAILED mark 3 by one view (glove side 9 of 16, needs 10);
  more than 100 ms off 17 -> 4 of 60, within 50 ms 33 -> 42. OFF (`MODEL_WRISTS = False`), never call it passed. Using it anyway is the owner's decision; if yes: rerun `validate_body3d_obp.py`, the README GIFs' clips and the replay notes first.
  RTMW raw scores run 0-10 (divide by 8). Check the 3D truth and its sync before blaming a model (`5ff4-0066`: truth right, model swapped the arms for one frame). Unused ASPset-510 throwers: 1e28, 8a59 (videos in another file), 4448.
  Same day (owner: yes, use it although failed; merge if the checks fixed beforehand hold): ON with `--body3d` (`MODEL_WRISTS = True`, `peak_from` in summary.json), registered test stays FAILED. Checks: 8-camera elbow / trunk unchanged (6 / 5 / 6 and 6 / 6 / 6 cameras),
  release > 100 ms off 8 -> 6 of 40 clips (camera 20, behind45-arm: 3 -> 5 of 5, worse); ball in the same 18 of 20 TU Delft clips, same release; stored iPhone throw: same plant, release from the ball, so the replay GIF stays.
  Worse: 3D elbow at the release (30 fps blurred 24 -> 44 deg, 60 fps 13 -> 19; the replay hides it, never quote it). The replay still hides landing-to-release from the glove side below 100 fps (7 of 16 views > 50 ms off).
  `body3d_obp_validation.json` before this was from 2026-12-22, so its plant rows also change because of the landing rule of 2026-12-25. video-pose-eval outputs made before today keep the 2D wrists.
  Same day (owner: yes, look into camera 20): cause = this submarine pitcher from this camera: his TRUE wrist has two similar speed peaks in the picture (-0.17 s and just after the release). Not the view in general (5 other people, 13 views: far misses 6 -> 3 with the
  switch; true wrist 0 of 16 far off; I had first blamed the view: check other people before generalising from the one OBP throw). No fix kept: 3D wrist speed (depth shaky) and "later of two similar peaks" (r 0.8-0.9) are worse on the other people. Only a warning for
  `behind45-arm` was added. The 78 ASPset views were used for this too, so they are development data now.
  Same day (owner: look for free pitching clips WITH a ball): nothing new at 100+ fps. The best is what we already use: TU Delft (240 fps, real ball) has 159 `_fc` files, 65 used in our result files, 1 looked at; 93 unused, of which 14 are pp01 (out of focus)
  = 79 left: pp02-04 side-on 13, pp05-11 front three-quarter 66 (counted from the zip's file list, not opened; same 10 people, all from the arm side). Internet Archive: 12 public domain clips "me pitching" (Pitching10*, mpitching*, ExplosivePitching*, repitching1; one
  uploader, real ball) but 320x240 at 15 fps, some through a fence; age of the person not stated: not used. Nothing suitable in the lists of Mixkit, Coverr, Videezy, Hugging Face, Figshare, 4TU, DataCite. NOT checked: Flickr "A pitch in slow motion" (8533708206, CC BY-NC-SA;
  image server blocks the cloud), Wikimedia Commons (rate limit), Kaggle (429), DVIDS (needs a key), Pexels / Pixabay / Vecteezy (403).
  Same day (owner: yes, landing rule again with the 79 unused TU Delft clips): `foot_plant.py` (toe + heel, RTMPose halpe26) + `foot_plant_eval.py`, rules 7a48bf2, run once on 62 judged clips: FAILED one of four marks (60 fps 77.4 %, mark 80 %);
  240 fps 90.3 % within 50 ms of "whole sole down" (ankle rule 56.5 %). NOT used, never call it passed. Its target differs from the ankle rule's: against "sole down and stopped" the ankle rule has 89.8 %, the new one 62.7 % (mats: slide of 25 ms median);
  say which of the two moments is meant before comparing plants. Found: at 60 fps the throwing arm is picked wrong in 5 of 62 clips (120 fps 2, 240 / 30 none): a fault of its own (`fast_wrist`), not fixed.
  All TU Delft clips except pp01 are used up now. Traps: the largest movement in the picture can be a person walking past (2 of 14 development clips): find the throw from thumbnails; 4TU answers 429 after ~10 quick downloads, wait 25 s between files.
  From behind the toe / heel rule is wrong by 74-319 ms (views in `VIEWS` only).
  Same day (owner: yes, fix the wrong throwing arm): cause = the hidden glove hand is put on the throwing hand and back (jumps of 17000-23000 px/s against 7000 for the throw). Two tries (`arm_eval.py`), each registered and run once, both FAILED, never call
  them passed: 4 Hz smoothing (06b8284; motion capture 1-2 -> 5-7 % wrong), `apart_hands` (25f392c; ASPset-510 7 -> 3 of 72, mark 2; the rest holds; TU Delft 20 -> 0 of 1430 but that is development). Lessons: run the development half of the motion capture BEFORE registering any change of arm, wrist or plant; chain "commit && run" with `set -e` (a test once started before its rules were committed; stopped with nothing
  printed). A third try needs new people: ASPset test, Penn and the motion-capture test half have been looked at twice for this.
  Same day (owner: yes, use the second one although it failed): `HANDS_APART = True`, test stays FAILED. Checked on all stored 2D keypoints: arm unchanged in 128 blurred OBP runs, all TU Delft clips at 240 fps, the glove-side 8, the iPhone throw; changed in 11 of 167 Penn
  clips (release within one frame 47.3 -> 46.7 %; both Penn JSONs re-made) and in the owner's throw03 (right -> left: a stride without an arm throw, so nothing to find; still a wrong answer). I had recommended it BEFORE running the owner's clips with it (only the 4 Hz rule
  had been run on them): run every stored clip with the final rule before recommending. New: `arm_doubtful` + warning where old and new choice differ. video-pose-eval outputs not re-made.

- 2026-12-30 (cloud, owner: "add all three and merge", then two design rounds): the 3D replay got a bar coloured by phase (press = that part alone, slowly, bar enlarged), body parts to press, and 「この数値の根拠」
  (every check, failed ones included). Texts and rough errors live in `video_pose/replay_facts.py`; `tests/test_replay3d.py` compares their numbers with the result files: change them together.
  Found wrong by that and by an independent subagent, all fixed: elbow ±25 -> ±26 deg; trunk ±11 (a mean) -> ±24 at the landing, ±12 at the release; the 44 deg of the elbow at the release was a median (single runs up to 111);
  landing-to-release below 100 fps without the ball needs both ends' errors (0.20 s); elbow from straight behind (camera 16) 30-55 deg off at the landing: not shown. Lesson: before writing "up to X" look at ALL cameras and
  at the moment shown, not at `summary` (6 scored cameras, RMSE over the throw).
  Leg-lift moment (`leg_lift_eval.py`, rule c91864f, run once): 90 % of 15 views within 0.26 s, above the 0.2 s fixed beforehand, so the page gives no number there. Do not call it checked.
  Duet (another Claude app, the owner relays or it messages this session) reviewed the design too. Not checked: a real phone, Safari / Firefox, a real batter clip.
  The container was replaced mid-run and 24 GB + 18 finished clips were lost: material and results now go to video-pose-eval `materials/` (its README says how to resume); push each result as it comes.
  Traps: archive.org can leave one connection at 70 KB/s: fetch in small resumable pieces; stop the old `xargs` before restarting a download into the same file; check the official md5.
- 2026-12-30 (cloud, owner: yes, find out why the leg-lift moment was far off): two causes: `leg_lift` read the knee after `settle` (a step for the picture only), and a leg held high has no clear top. Now: before `settle`, middle of the
  time the knee is within 0.1 leg lengths of its top. `leg_lift_new_people.py` (rules c7ce32a, 22 views of 6 other people, run once): PASS (90 % within 0.12 s), page shows ±0.15 s, not from straight behind. Say with it: on those 22 views the
  first rule was at 0.06 s, so the test does not show that the repair is better (all 37 views: 0.20 -> 0.04 s, largest 0.26 -> 0.12, 15 of them used to make it). Lessons: never measure on data changed for the picture;
  the first rule's good and bad results depend on how long the leg is held, so look at the truth curves (not only the top row) before choosing test throws. ASPset-510's test part has ONE camera per clip. The throws are in video-pose-eval `materials/`.
- 2026-12-30 (cloud, owner: yes, a way that also fits legs that sink slowly): `leg_lift_slow.py` (rules d8bd2bf, run once): FAILED mark 3, never call it passed. IN USE since the same day (owner: yes, although failed; stated on the page and in the README). Rule = mean of three knee heights (3D on the ground, 3D as
  given, 2D) + centre weighted by height. 50 held-out pitchers 90 % 46 -> 22 ms, slowly sinking legs (made up) about half the error, 12 views 68 -> 28 ms mean; the two views without a row are 14ce-0020 = a person kicking a
  football, chosen by me from the 3D joints alone. Lesson: before registering, look at ONE picture of every test clip to see that it is the movement meant (that shows no estimate, so it spoils nothing). ASPset-510 throws with a
  clear leg lift are now all used up. Real pitchers (OBP, 50) never let the leg sink slowly.
- 2026-12-30 (cloud, owner: yes): replay page run in Firefox 162 and WebKitGTK 2.52 (not Safari itself, no real phone, software drawing, so speed says nothing): every press works; three faults fixed: no message without WebGL, ground
  showing through the mound (layers mm apart, now drawn in order), floor lines filled as triangles in WebKit (now 1 m pieces). Same day (owner: yes): `bat_path/bat_path.html` run there too (a right- and a left-handed swing): floor and presses fine,
  only the message without WebGL was missing, added. How: skill `verify`.
  Same day (owner: "you can look in phone mode yourself"): five phone settings with real touch events (still not a real phone). Fixed: the tap that opened a card also pressed its × when the card came up under the finger; bat page did not scroll
  from the picture; card over the title / numbers at 320 px; picture too low sideways. pytest does not run the page: a script error there passed all 131 tests. Lesson: before asking the owner to look at something, use every way to look at it here.
- 2026-12-30 (cloud, owner: "how to film and put the video in, make the start easy"): `docs/phone-guide.md` (picture: `make_guide_figure.py`), `video_pose/easy.py` (one command: finds the throw, 3D, replay page, notes in Japanese), `video_pose/phone_replay.ipynb`
  (Colab, form cells), `video_pose/requirements.txt`. Run as a first-time user (new Python 3.12 / 3.13, empty caches): the old install line lacked `scipy`, so replay3d.py stopped for everybody else. Clips tried: original iPhone MOV (same landing / release frames as the stored run), HEVC 10 bit with a rotation tag,
  240 fps saved as 30 (stops with a hint; needs `--fps`), several throws, a swing. The notebook ran with stand-ins for google.colab: NOT run in Colab itself, nor on Windows / a phone. Home plate up in a top view = third base on the RIGHT.
  Trap: four pose runs at once finish nothing in 10 min; run them one after another. Lesson: try the instructions in an empty environment, not in this container.
- 2026-12-31 (cloud, owner: "is the how-to easy to follow, as HTML?"): `video_pose/guide_page.html` = the phone guide as one page (choose arm / what to see: the picture of where to stand, the answers and the command change).
  Hosted as a private artifact of the owner with two files beside it: `hero.webp` (= `data/output/video_pose/guide_hero.webp`) and `replay.html` (output of `replay3d.py` for the OBP iPhone throw, 7 MB). Same facts as
  `docs/phone-guide.md`: change both together. Same day (owner: yes to GitHub Pages): public at https://yasumorishima.github.io/baseball-cv/, published by `.github/workflows/pages.yml` (only the page, the picture and
  `data/output/video_pose/guide_replay.html`, now in git). The Pages setting itself cannot be changed from cloud (API 403): the owner sets Source = "GitHub Actions" once. Looked at 320 / 393 / 720 / 1100 px, light and dark, reviewed by a subagent that did not make it. Not checked: a real phone, Colab itself.
- 2027-01-01 (cloud, owner: yes, seven design faults found by Claude Duet, merge and publish): replay on phones: elbow / time / stride in one row outside the picture (`#hud`, `row3`; PC keeps the tag beside the arm), "ひじの曲がり" + "まっすぐ伸ばすと0°" (`label`, `means` in `replay_facts.parts`),
  "リリースまで 0.33 秒" below, a phone held sideways has picture left and controls right on one screen. Guide page: the 4 answers before the button, the sample opens as its own page (`replay3d.py --back ./` puts 使い方に戻る). **After any change of `replay3d.html` make
  `data/output/video_pose/guide_replay.html` again** (`test_published_sample_has_the_current_page_around_its_data`): its clip folder is not stored, so take the data out of the old page (`const D=...`) and call `replay3d.page(D, D["credit"], back=D["back"])`.
  Traps: `display:flex` beats the `hidden` attribute; a link inside `#view` needs `a` in the pointerdown exception, else the picture takes its click.
  Same day (owner: yes): `replay3d.gif` taken again from the current page (data out of `guide_replay.html`, 1100x700, 83 frames at 12 fps, 820 px, 96 colours). After any change of words in the replay, take it again.
  Found while doing it: at that window size (two number boxes on the right) the elbow tag can still cover the hand 0.08-0.14 s after the landing from some directions (`R<x+12` turns it over too late); the GIF uses a direction without it.
  Same day (owner: yes), fixed: the tag takes, out of five places, the one that covers least of the arm, then of the body, and changes place at once (gliding crossed the arm). 24 directions, 3 heights, 1800 pictures per width: arm covered 148 -> 0 at 1100 px,
  399 -> 4 at 830 px (straight from above), 0 at 960-1600. Lesson: sweep directions, times and widths by script; one looked-at picture had passed.
  Same day (owner: yes): windows 821-1219 px wide (`mids`; 1099 at first) have time and stride in a row above the picture, the elbow keeps its tag. Boxes over the body: 247 of 864 pictures at 830 px -> 0, 0 at 960-1219; from 1220 px the boxes stay in the picture (0 there too, at 560-1000 px height).
  New layouts run in Firefox 162 and WebKitGTK 2.52 (393, 320, 375, 360, 780x360, 667x331, 900-1240 px): order, cards, play, pause and the way back work. Firefox draws buttons a little wider: the speed buttons fell below the screen at 320 px, fixed. GIF taken again. Not run: Safari itself, a real phone.
  The profile README has its own copy of these pictures (`assets/cards/cv.webp`, 540x400, left part of the same frames): make it again together with the GIF.
- 2027-01-01 (cloud, owner: bug hunt): 56 stored results + 23 made-up cases made into replay pages and every button pressed by script (1280 / 390 px). Fixed: a landing that video_pose.py itself calls unreliable (`plant_at_wrist_peak`) was shown with its
  usual error, 2 of 56 (now no error, said under the bar; `unsure`); a clip cut after the leg lift showed a "highest" leg; easy.py did not pass these warnings on, and took `--fps -5`, `--at 999`, `--tilt 120` or stopped with English text; a broken-off
  download stayed in the cache and blocked every later run; a title holding `/*THREE*/` broke the page; Windows output is read as UTF-8 (not run on Windows); pressing ① twice in the notebook cloned into itself (not run in Colab).
  Traps: run such sweeps with `nice -n 19` beside a pose run (a clip took 263 instead of 90 s); work in a git worktree while a registered test reads the scripts of the main folder.
- 2027-01-02 (cloud, owner: "go on with free samples"): release from the ball on 62 more TU Delft clips (`release_eval.py`, rules ba38eb5, run once): PASS at 240 fps (55 judged, found 51, largest 5 ms) and at 120 fps (found 53, two 48 / 60 ms
  early). Say with it: same 10 pitchers, arm side only, labels by two Claude subagents, not a phone. Weak spot: white panels behind the hand (pp08, 3 of 7 found at 240 fps). These clips are used up for ball and release.
  Same day (owner: yes, a new offset for the release without a ball; merge if it passes): first found that my "33-50 ms early from diagonally in front" was MY mistake: pp05-11 are filmed from the side too (76-103 deg, measured with InstantHMR at the landing), called
  "front three-quarter" in this repo since 2026-12-03. Corrected everywhere, `score` rerun (ball results identical). So no real video from diagonally in front has been tested, except OBP camera 19. Lesson: measure the camera angle before giving a `--view` to a data set.
  Then `release_offset_eval.py` (side-arm, 100+ fps, -20.8 instead of -8.4 ms; rules 78e2abc, run once on pp01, 13 clips, a new person): FAILED (240 fps 8.3 -> 4.2 ms, 120 fps 4.2 = 4.2). NOT used. pp01 is sharp except fb_01 (the old note "out of focus" held for
  that one only). All TU Delft people are used up for the release now.
  Same day (owner: yes, find the ball before the white wall; merge if it passes): cause = near the edge of the picture the ball is out after 3-5 frames, too short for the rules, and faint. `leaves_picture`, second difference 12 only for it, `FEW_EARLY_S`; `ball_wall_eval.py`
  (rules 2cbdbc0, 50 judged clips of 11 pitchers, run once): PASS (within 20 ms at 240 fps 47 -> 49, at 120 fps 45 -> 47), in use. Say with it: only three clips changed for the better, one of them before the white wall. iPhone throw unchanged; OBP direction 3-8 -> 3-10 deg.
  Lesson: my first version (fainter spots for every path) gave four wrong balls on OBP cameras 16 / 20, where the body hides the ball; TU Delft had shown nothing: try views where the ball is HIDDEN before committing rules. All TU Delft clips are used up for the ball.
  Same day (owner: yes, why 120 fps misses + look for free footage): the ball was among the spots, a leg / the trunk swinging back was taken because it travels further. `same_way` (a path the hand's way comes first, others second), `ball_way_eval.py` (rules e809c9f, 97 clips at 120 fps from the second
  picture on, run once): PASS (right 93 -> 95, wrong 2 -> 0), in use. Same throws as the development, so never say it is shown on new pitchers. Left: pp08 at 120 fps, the ball is in two pictures only. Forbidding the other paths lost right answers on OBP cameras 17 / 18.
  Footage, searched by API: Zenodo, DataCite, Figshare (data and media), Europe PMC articles with videos; the TU Delft zip holds only the one camera. Nothing usable (Harvard Dataverse's API gave no answer). All 105 judged clips are used up at 240 and 120 fps: the next real test needs the owner's clip.
  Same day (owner: yes, balls seen in two pictures only; merge if it passes): `two_pictures`, `ball_two_eval.py` (rules 89cdac7, run once): PASS, in use. Scenes MADE by cutting the picture's side (always say so): right 58 -> 99 of 110, wrong 16 -> 5 (4.5 %, mark 5 %, narrowly), whole pictures 110 of 110
  both; pp10 only 14 of 22. Real gain: pp08 at 120 fps (development: 91 -> 97 of 98). Lesson: the first version took things behind the hand on OBP camera 16 (170-190 ms early); cutting the OBP pictures too showed it before the rules were committed. Cutting the picture also gives new test scenes when clips are used up.
  Same day (owner: yes, body taken for the ball; merge if it passes): `on_body` (last point 0.15 body heights from every line of the skeleton; `search` / `find` get the keypoints), `ball_body_eval.py` (rules b161e80, run once): PASS, in use. 330 made scenes: false 80 -> 5, right 163 -> 166, lost 0. All five left: pp02.
  Lesson: "right" had been counted by the TIME only; 50 of the 80 false answers were within 20 ms by luck. Count an answer only if it is also on the ball, so never quote "58 -> 99" or the one-picture counts of `ball_two_eval.json` without that. Other tools that call `ball.track` without `body` do not check it.
  Same day (owner: yes, ball at 60 fps, merge if it passes): `ball_60_eval.py` (rules f242aac, run once): FAILED mark 3 (blurred pictures 8 of 220 bad, mark 3 %), ball.py back to 100 fps, never call it passed. Sharp: right 212 of 220, false 1. Four of the 8 are the
  ball itself (a mean of 4 pictures shows it 4 times, my width of 0.12 body heights was too narrow for that: check the counting on the FASTEST ball before committing), four the back leg. Gain is small: wrist speed already within 20 ms in 217 of 220.
  Cause of pp02's errors at 60 fps (looked at; probably also of the five left at 120 fps, not looked at): belly -> shin -> SHOE of the back leg swinging through; the toe is more than `OFF_BODY` from every line of the skeleton (it ends at the ankle). Next try: count the points on the body, or add the foot.
  Found on the way, in use: the replay drew a ball seen in two pictures in a useless direction (`speed_se` is 0 with two points); now `DRAW_FRAMES` / `DRAW_S`.
  Same day (owner: yes, the back leg taken for the ball; merge if it passes): all five left answers of pp02 at 120 fps are belly -> shin -> shoe (by the distances, not by pictures). Repair `FOOT` 0.25 / `FOOT_S` 0.06 (commit c19459b), `ball_foot_eval.py`, run once on ASPset-510 (new people): FAILED mark 4
  (11 of 90, same with the old rule), never call it passed; IN USE since the same day (owner: yes, although failed; stated in the README and on the page). My fault: b3c1-0046r sorted as "no ball flies" from five small pictures of one camera though I was not sure; a ball flies, 7 of the 11 are right. Look at EVERY picture after the release at full size before sorting, leave
  unclear throws out. The ball finder does work on other people at 50 fps in good light. Without `FOOT_S` a submarine pitcher's ball (passes the foot within 0.03 s) was lost on OBP camera 19. True weak spots seen: shadows on grass, out-of-focus pictures. ASPset-510 throws are used up for the ball.
  Same day (owner: yes, the shadow on the grass): `on_ground` (commit efbd0db), `ball_shadow_eval.py`, run once on 103 unsorted movements of ASPset-510 (287 views): FAILED (wrong answers gone in 4 views, mark 5; 1 replaced by another wrong one; no ball lost). Not used, ball.py as before, never call it passed.
  Lessons: height alone lost the real ball of the submarine pitcher on OBP camera 19 (run that camera first for every ball rule); an error that is rare in the data cannot pass a test that counts it: count first how often each kind of error occurs, then repair the most frequent. Judging only the answers that differ, mixed with
  equal ones and without saying which, needs no sorting beforehand and 16 pictures for 2870 versions: use it again. The 287 views have now been searched (651 versions with an answer, most not looked at): development data from now on. Keypoints, answers and labels: video-pose-eval `materials/aspset-510/results/ball_shadow/`.
  Same day (owner: yes, paths whose first point is on the body): `from_body` (commit bd1d9fd), `ball_first_point_eval.py`, run once on the same 287 views: FAILED mark 2 (right in 6 views, mark 8; worse 1, lost 0), never call it passed; IN USE since the same day (owner: yes, although failed; stated in the README and on the page). TU Delft at 120 fps (development): release error of the 20 changed answers 8.5 -> 1.5 ms.
  Lesson: I counted how often the ERROR occurs (38 views) but not how often the repair CAN act (11 views have another path): count that too before fixing a mark. For the other 27: take the body point out and fit the rest. Found: on OBP cameras 18 / 22 (glove side) clean paths give the release 6-19 ms late (`RELEASE_GAP`, the hand follows the ball there);
  earlier better values on camera 22 were luck (limit of the calculation). The 287 views are used up for this rule.
  Same day (owner: yes, the late release from the glove side; merge if it passes): `release` (0.07 body heights beyond the closest point of ball and wrist if earlier; `release_time` still chooses the path), `ball_glove_eval.py` (rules 139e3b9, run once): PASS, in use. Nearer 11, further 1 of 51 views, but the gain is small: glove side 13.4 -> 12.9 ms, 5 of 29 still > 20 ms late.
  Real gain on the OBP throw at 120 fps: camera 18 6-12 -> 2-3 ms, camera 22 12-19 -> 4-11. Left: camera 22 at 360 fps 19 ms EARLY (the path starts 39 ms before the release, so points in the hand are in it). Tried without use: a delay for slow balls (camera 15 worse). Stored iPhone results and the sample page keep the release of before (1.5 ms later).
  Lesson: a 50 fps truth is a pair of pictures (last held, first gap; three synchronized cameras), so score the distance outside that pair, not against one number. ASPset-510 is used up for the release.
  Same day (owner: yes, pictures of the ball in the hand in the path; merge if it passes): `last_held` (release never before the last picture with the ball at the wrist), `ball_hand_eval.py` (rules d031087, run once): PASS, in use. MADE ball paths on real motion-capture arms (always say so): glove side 14.5 -> 2.0 ms, all cameras 14.7 -> 8.8.
  Real evidence is one throw only (OBP camera 22 at 360 fps -19 -> -3 ms; 5 of 726 real paths change, none of TU Delft). Such pictures are common (30 of 104 TU Delft paths at 240 fps) but harm there is nil. Left: home, behind, behind45-arm about 20 ms early when the path starts 45 ms before the release. Tried without use: taking those points
  out (OBP cameras 15, 19, 20 up to 30 ms later), a bound from the bend of the path (good on made paths, TU Delft up to 8 ms worse: always run the real paths too). Lesson: when real clips are used up, OBP motion capture + a calculated ball gives known truth from any camera for anything AFTER the ball is found; the `test` half is now used for this rule.
  Same day (owner: yes, late release from behind; merge if it passes): `NEAR_V` / `NEAR_MIN` (the 0.07 shrinks with the ball's speed in the picture), `ball_behind_eval.py` (rules a1ff3cd, run once): PASS, in use. MADE ball paths, pitches 3 and 4 of the `test` half: behind and behind45-glove 12.8 -> 8.3 ms, four new angles 9.2 -> 6.0, no angle worse.
  Real video (development): ASPset-510 84 views nearer 21, further 3 (9.9 -> 7.9 ms), OBP cameras 17, 18, 20, 22 nearer, TU Delft +0.05 ms at most. Left: first seen after the release, 12 ms late at -135 / -157.5 degrees, 10-14 ms at 22.5 / 45 (front, arm side). Lesson: run the WHOLE test_ball.py and read it before committing rules (one old unit test failed in that commit).
  Same day (owner: yes, late release from diagonally in front, arm side; merge if it passes): `way_back` (path in perspective for a ball coming towards the camera) + `TIP` / `TIP_GAP` (finger tips from elbow and wrist; `release` gets the elbow), `ball_front_eval.py` (rules f12a90e, run once): PASS, in use. MADE ball paths,
  same people and pitches as the two tests before: 22.5 / 45 degrees 9.4 -> 6.2 ms, three new angles 6.9 -> 4.8. Real video (development): OBP camera 19 8.1 -> 6.7 ms, ASPset-510 no gain (7 nearer, 5 further), TU Delft up to 0.11 ms worse. Left: ~20 ms early when the path starts 45 ms before the release (home, behind, behind45-arm), 10-11 ms late at -157.5 / -135.
  Lesson: I had blamed the wrist point alone; the larger part at 5 ms was the straight line. Look at the distance at the TRUE release along the path followed back: if it is far from the hand there, the path is wrong, not the distance.
  Same day (owner: yes, pictures of the ball in the hand, ~20 ms early; merge if it passes): `without_hand` (`CARRY_*`: pictures in which the ball moves with the finger tips are left out while the release from the rest lies after them, not later than the ball is seen to get away), `ball_carry_eval.py` (rules 23bba7c, run once): PASS, in use.
  MADE ball paths, same people and pitches as before: first seen 35 / 50 ms before the release 11.2 -> 4.4 ms, others 4.2 -> 4.4, worst angle +3.2 (-101 degrees; mark 4 set after 3.0 on `dev`, say so). Real video: nothing much changes (one of 726 paths starts that early), OBP camera 20 two paths 4 and 7 ms worse.
  Left: a steady 8-9 ms late at -101 / -124 and 8 at 34 degrees. Lesson: without the upper limit (`away`) a slow ball loses one flying picture after the other and the release drifts up to 15 ms late (camera 20).
  Same day (owner: yes, the steady lateness by camera direction): NO rule made, no test registered, ball.py unchanged. A correction by direction fitted on made paths would pass a made-path test by construction, but on real video it does not help: ASPset-510, 80 views, 14 nearer / 24 further (3 ms kept for the offset below); at 30-60 degrees the real views are 4 ms EARLY where made ones are 7 late.
  Made paths run about 4 ms later than real labels (at 90 degrees +2.9 against -0.9 / -1.3 on TU Delft: BR_time is not the first visible gap, or wrist point against joint centre; not separated): do not quote the made lateness as the error on video. Lesson: check that an error seen on made paths exists on real ones BEFORE proposing its repair.
  Where the real error is: 18 of 80 ASPset-510 views carry 87 % of it; by the first picture of the ball after the release: within 20 ms 1.7 ms (25 views), 20-40 5.9 (38), later 21.8 (13). Next try: look for the ball again along the path followed back, in the pictures between the hand and the first point.
  Traps: `score` takes 12 min (it reads every clip twice); `guide_replay.html` also holds the texts of `replay_facts.py`: make its `proof` again, not only the template.

## What this is
Scripts are grouped by analysis (since 2026-12-06; README "Folders"): `core/` (shared C3D code; `statcast_correlation.py` downloads C3D trials and builds `data/output/core/features_*.csv`; `paths.py` holds the data paths), `body_efficiency/` (`speed_model.py` = the current ball speed analysis, its README lists the withdrawn scripts), `lead_leg_block/` (`llb_*.py`), `head_stability/`, `bat_path/` (`bat_path.py`), `video_pose/` (`video_pose.py`, its validation and Claude-label checks, `skeleton_video.py` MediaPipe demo). Each writes into `data/output/<its folder>/`. Run from the repository root (`python video_pose/video_pose.py ...`); tests find `video_pose/` through `tests/conftest.py`; video-pose-eval `analyze.py` looks in `video_pose/` first.

## Non-negotiable discipline
0. **People in videos**: never commit video pixels of a person to this public repo or publish them anywhere; publish
   skeleton lines only. Clips for evaluation (the owner's own, or others' with consent that covers storage) are kept in
   the private repo video-pose-eval (`videos/`) so cloud sessions can evaluate them; when the owner uploads a clip,
   save it there at once (uploads vanish when the session ends) (owner, 2026-12-01).
1. **Data licence (carry it everywhere).** All OpenBiomechanics data and anything derived from it (everything under `data/`) is CC BY-NC-SA 4.0: attribution, non-commercial only, derivatives under the same licence. The source adds: *"Any employee or contractor employed by, associated with, or a significant shareholder of a professional sports organization or financial analysis firm is forbidden to use The OpenBiomechanics Project data for any use whatsoever."* Keep the README disclaimer and `data/LICENSE.md`; put new derived outputs under `data/` so the licence covers them; never use this data for commercial work or work for a professional sports organisation.
2. Only the two pitching C3D files in `data/raw/` (`000870_…`, `000874_…`) are committed (needed by the GIF workflow); downloaded trials stay git-ignored. Do not commit bulk raw data.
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
`label.html`, then evaluate the release estimate (peak wrist speed) against those labels. Recommended filming: one throw per clip, side-on from the glove side, tripod,
whole body, slow motion (100+ fps, best 240; below that the ball is not looked for), and the camera's tilt noted (phone level app; for `--tilt`) and the pitcher's height (`--height`).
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
- (Fixed 2026-12-03: `tests.yml` runs pytest on every push / PR.)
- (Fixed 2026-12-22: `generate-gif.yml`, `test-llb.yml` and every C3D download. OBP moved its C3D files from the git tree
  to the zips of its release `dataset-v1`; `core/obp_c3d.py` takes single files out of them.)

## How to run (cloud, run there 2026-12-22)
```bash
pip install -r requirements.txt     # mediapipe/opencv are only needed for skeleton_video.py
python body_efficiency/build_speed_features.py --cache data/cache    # current ball speed analysis (~155 MB, git-ignored)
python body_efficiency/speed_model.py && python body_efficiency/plot_speed_model.py --cache data/cache
# earlier exploration / withdrawn (only to re-make the articles' images):
python core/statcast_correlation.py --mode pitching --download 60   # downloads C3D into data/raw/
python body_efficiency/body_efficiency_analysis.py && python body_efficiency/efficient_thrower_gif.py
python core/statcast_correlation.py --mode hitting --download 40
python body_efficiency/body_efficiency_hitting.py && python body_efficiency/efficient_hitter_gif.py
```
- Downloads go through `core/obp_c3d.py`: HTTP range requests into `{pitching,hitting}_c3d.zip` of the OBP release `dataset-v1` (185 / 432 MB; only the wanted files are transferred). No token needed; works from cloud.
- **GitHub Actions:** `generate-gif.yml` also runs on any push to `master` that changes `body_efficiency/{efficient_*_gif,body_efficiency_*}.py` or `lead_leg_block/llb_{knee_detail_hitting,wall_hitting,brace_analysis}.py`, and commits regenerated images back to `master` as `github-actions[bot]`. Merging such a PR therefore produces a second commit; pull before the next change. On a pull request that touches its files, `generate-gif.yml` makes the images as a check and commits nothing; `test-llb.yml` also runs on such pull requests. `generate-features.yml` is manual only (not triggerable from cloud).

## Credits (keep in README)
OpenBiomechanics Project (https://www.openbiomechanics.org/, CC BY-NC-SA 4.0); ezc3d; MediaPipe; Pexels (videos, not committed); Baseball Savant (MLB Advanced Media). Full details in `DATA_SOURCES.md`.

## 一時ファイルの置き方（2026-12-20）

- 一時ファイル（確認用スクリプト・画面写真・ログ・PR の本文の下書き）はリポジトリに置かず、セッションの一時フォルダ（クラウドは scratchpad、ローカルは決めた作業用フォルダ）に置く。
- 一時フォルダの直下にはファイルを置かない。`tasks/<作業名>/` を作り、その中だけに置く。何度も使う道具は `bin/`、終わった作業は `archive/` に移す。
- 一時フォルダの `README.md` にこの決まりを書いておき、作業の前に読む。

## 確認の量とレビュー（2026-12-23）

- このリポジトリに別の決まりがあるときは、そちらを優先する。
- 変えた所のテストを 1 回、最後に全体を 1 回。通ったテストの走らせ直しや、頼まれていない新旧の速度比較はしない。再現しにくいバグ、DB の移行、本番・認証が絡む変更、研究の測定は、必要なだけ確かめる。
- レビュー（サブエージェント・ほかのセッション・CodeRabbit）の意見は、実コード・実データで確かめてから採るか決める。反対されただけで止まらない。
- 人に見せる図・ページ・動画は、作っていないサブエージェントに厳しく見てもらって直す（最大 2 回）。渡すときに、弱い所と確かめられなかった所を書く。

## 頼み方と確かめ方（2026-12-24）

- このリポジトリに別の決まりがあるときは、そちらを優先する。凍結した研究のコードや事前登録の手順は変えない。
- サブエージェントや定期実行に頼むときは、結果・範囲・根拠にするデータ・終わりの条件を書く。細かい手順は、外すと壊れるものだけ書く。
- 画面やアプリを変えたら、テストだけで済ませず、実際に動かして結果を見る。起動や確認に手間がかかるなら、動かして確かめた手順・操作の流れ・合格の条件・証拠の出し方を `.claude/skills/verify/SKILL.md` に残す（鍵や個人情報は書かない）。
- 速さや大きさを直すときは、先に数値の目標を決め、測って直すのを繰り返す。
- 判断を誤ったら、何を知っていれば正しくできたかを考え、このリポジトリの文書に足す。
