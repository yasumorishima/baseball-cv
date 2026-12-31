# Data Sources

## Driveline OpenBiomechanics Project (OBP)

- **URL**: https://github.com/drivelineresearch/openbiomechanics
- **Website**: https://www.openbiomechanics.org/
- **License**: CC BY-NC-SA 4.0
- **Data used**: C3D motion capture files from `pitching_c3d.zip` and `hitting_c3d.zip` in the GitHub release `dataset-v1` (until 2026 they were in the repository under `baseball_pitching/data/c3d/` and `baseball_hitting/data/c3d/`)
- **Content**: 3D marker positions (47 body markers + 10 bat markers) captured at 360 Hz
- **Metadata**: Pitch speed, exit velocity, height, weight embedded in filenames

### C3D File Naming Convention

**Pitching**: `USERid_SESSIONid_HEIGHT_WEIGHT_PITCHNUMBER_PITCHTYPE_PITCHSPEED.c3d`
- Example: `000002_003034_73_207_002_FF_809.c3d` → Fastball at 80.9 mph

**Hitting**: `USERid_SESSIONid_HEIGHT_WEIGHT_SIDE_SWINGNUMBER_EXITVELOCITY.c3d`
- Exit velocity: last 3 digits with implied decimal (905 = 90.5 mph)

### License Restrictions

> CC BY-NC-SA 4.0: Non-commercial use only. Employees or contractors of professional
> sports organizations or financial analysis firms are prohibited from using this data.
> This project uses the data for educational/portfolio purposes only.

## Free Baseball Videos (MediaPipe Demo)

- **Source**: Pexels (https://www.pexels.com/)
- **License**: Pexels License (free for personal and commercial use, no attribution required)
- **Usage**: Short clips (5-10 seconds) for MediaPipe pose detection demonstration
- **Note**: Video files are not included in the repository (.gitignore). Download URLs below.

### Download Instructions

1. Visit https://www.pexels.com/search/videos/baseball/
2. Download a short batting or pitching clip (720p recommended for RAM-constrained environments)
3. Save to `data/videos/` folder

## Mixkit (video_pose smoke test, 2026-12-03)

- **Source**: https://mixkit.co/free-stock-video/baseball/ (clips 853, 856, 871, 881)
- **License**: Mixkit Free License (free use; no redistribution of the clips themselves)
- **Usage**: `video_pose.py` run on them in a cloud session; only event frames and counts are kept
  (`data/output/video_pose/video_pose_mixkit_check.json`, which lists the download URLs). No video file is in the repository.

## TU Delft fastball pitching dataset (release check, 2026-12-03)

- **Source**: 4TU.ResearchData, DOI 10.4121/17021966 (https://data.4tu.nl/articles/_/17021966), Kinematics.zip
  (videos of fastball pitches of 11 pitchers at 240 Hz)
- **License**: CC BY-NC 4.0 (attribution, non-commercial)
- **Usage**: 20 clips read in a cloud session by `tudelft_release_eval.py` (single files fetched from the zip); frames sent
  to the Claude API for release labels; only frame numbers and errors are kept (`data/output/video_pose/tudelft_release_eval.json`).
  No video or image is in the repository.

## ASPset-510 (glove-side check, 2026-12-25)

- **Source**: https://archive.org/details/aspset510 (Nibali et al., "ASPset: An outdoor sports pose video dataset with 3D keypoint annotations", Image and Vision Computing, 2021)
- **License**: CC0 1.0
- **Usage**: 8 views of 5 baseball throws read in a cloud session by `glove_side_eval.py`; only frame numbers and errors are kept
  (`data/output/video_pose/glove_side_eval.json`). No video or image is in the repository.

## Penn Action (detector and release checks, 2026-12-02/03)

- **Source**: Zhang, Zhu & Derpanis, "From Actemes to Action", ICCV 2013 (cis.upenn.edu)
- **License**: none stated, so only aggregate numbers are committed here; per-clip labels stay private.

## Baseball Savant / Statcast

- **URL**: https://baseballsavant.mlb.com/
- **Usage**: Public leaderboard metrics (exit velocity, pitch velocity) for correlation analysis
- **Credit**: MLB Advanced Media, Baseball Savant

## 3D body model (`video_pose.py --body3d`)
InstantHMR medium (arXiv 2611.09195), code Apache-2.0 (https://github.com/Naturalpad-studio/InstantHMR; `video_pose/body3d.py` follows its
pre- and post-processing), weights under the SAM License, medium model non-commercial only. Weights are downloaded at run time and never committed.

`video_pose/replay3d.py` builds three.js r128 (MIT, https://threejs.org) into the pages it writes. The wire-mesh body in those pages is
computed at run time from `mhr-body.onnx` (InstantHMR download, SAM License), which holds Meta's Momentum Human Rig body model (MHR, Apache-2.0,
https://github.com/facebookresearch/MHR); no model file is committed; the only committed mesh is the average-shape body moving in the sample replay `data/output/video_pose/guide_replay.html` (same source and licence as the GIF below; body surface: MHR, Apache-2.0). `data/output/video_pose/replay3d.gif`: made from the OpenBiomechanics Project iPhone video (computer_vision media), CC BY-NC-SA 4.0.
