---
name: verify
description: Check the 3D replay pages (video_pose/replay3d.html, bat_path/bat_path.html) by running them in a browser after a change.
---
1. Build a page: `python bat_path/bat_path.py --cache data/cache --swing 478_1` (right-handed) and `--swing 358_7` (left-handed); for `replay3d.py` a `--body3d` folder of video_pose.py is needed.
2. Open the file with Playwright (chromium args `--use-gl=swiftshader --enable-webgl --ignore-gpu-blocklist`). `#still` in the URL stops autoplay; `window.replay.set(row, azimuth, elevation)` sets the picture. With `#still` nothing is redrawn after a drag: test dragging without it.
3. Look at 1100x640 and 390x844: start, contact / release, last row; the four view buttons; then press 再生 and see that it stops at the event and goes on.
   For replay3d also, at 390x664 too: press a phase (plays that part alone, stops at its end; 再生 repeats it; 全体 goes back), tap a ring (card opens, play button still on the screen),
   open every card's 根拠を見る (a row is highlighted), swipe up on the picture (the page scrolls, the body does not turn). Without a real clip, build synthetic pages from `throw()` in `tests/test_replay3d.py`.
   Firefox and WebKit (nearest to Safari in the cloud; never `playwright install`): `apt-get install webkit2gtk-driver` (WebKitWebDriver + MiniBrowser with `--automation`), Firefox from download.mozilla.org + `cargo install geckodriver`,
   both driven with selenium under `xvfb-run` (Firefox `-headless` without a display has no WebGL), `LIBGL_ALWAYS_SOFTWARE=1`, `WEBKIT_DISABLE_SANDBOX_THIS_IS_DANGEROUS=1`. Phone width: the page in an iframe of 390 px. Page variables: `window.eval("row")`.
   Look at the pictures too: the floor was patchy in WebKit while every press passed. Also chromium with `--disable-3d-apis`: a sentence instead of an empty page.
   Phone (Playwright `devices`: iPhone SE, iPhone 15 upright and sideways, Pixel 7, 852x393) with REAL touches: CDP `Input.dispatchTouchEvent` (it scrolls the page; mouse clicks do not show touch faults). Swipe sideways = turns, up = page scrolls, two fingers = zoom,
   `touchscreen.tap` on EVERY ring opens its own card and leaves it open, play button on the first screen when upright. Wait until `lifted` / `aside` rest before reading a ring's place; one phone at a time per browser.
   Sideways (667x331, 734x343, 863x360): the numbers, 再生, the bar and the speed buttons are all on the first screen; turn the phone (setViewportSize) with the page open and with a card open. Labels in the number row are not cut off (scrollWidth <= clientWidth), at 320 px too.
   The public sample: make `guide_replay.html` again after a change (CLAUDE.md, 2027-01-01), open it from `guide_page.html` and come back with 使い方に戻る, upright, sideways and on a PC.
4. Pass: no page error; no label over another or over the numbers; feet on the ground; hands on the bat; batter in the box; no jump between neighbouring rows.
5. Screenshots stay in the session's temporary folder. Never commit video pixels of a person.
