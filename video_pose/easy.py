"""One command from a phone clip to the 3D replay page: finds the throw, runs video_pose.py and replay3d.py, and says in
plain Japanese what came out and what to check. How to film: docs/phone-guide.md.

    python video_pose/easy.py my_pitch.mov --arm right --see chest --height 178
    python video_pose/easy.py my_swing.mov --swing --height 178
"""
import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
import webbrowser
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ball  # noqa: E402
import video_pose as vp  # noqa: E402

PRE_S, POST_S = 2.0, 0.8     # real seconds kept before / after the fastest wrist moment (as video-pose-eval analyze.py)
LOOK_FPS = 15                # the first look at the whole clip uses about this many real frames per second
PEAK_FRACTION, GAP_S = 0.6, 1.5
SLOW_LANDING_S = 0.8         # landing to release takes about 0.1-0.35 s (a slow shadow throw at 30 fps gave 0.63); longer = probably slow motion saved as a normal video
MAX_S = 60


def wrist_speed(K, S, fps):
    """Faster wrist per frame, px/s, about 0.1 s average; unsure wrists count as still."""
    W = np.asarray(K, float)[:, [9, 10]].copy()
    W[np.asarray(S)[:, [9, 10]] < vp.SCORE_MIN] = np.nan
    v = np.nan_to_num(np.linalg.norm(np.diff(W, axis=0), axis=-1) * fps).max(1)
    k = max(1, int(round(fps / 10)))
    return np.convolve(np.r_[v[:1], v], np.ones(k) / k, mode="same")


def moves(speed, fps):
    """Times (s) of the fast wrist moments, the fastest first."""
    out = []
    for i in np.argsort(-speed):
        if speed[i] <= 0 or speed[i] < PEAK_FRACTION * speed.max():
            break
        if all(abs(i / fps - t) >= GAP_S for t in out):
            out.append(i / fps)
    return out


def window(t, length_s, slow=1.0):
    """--start / --end in file seconds around the moment t (real seconds); slow = file seconds per real second."""
    return round(max(0.0, t - PRE_S) * slow, 2), round(min(length_s, t + POST_S) * slow, 2)


def first_look(video, real_fps):
    """The person who moves most, on about LOOK_FPS frames per second of the whole clip -> times of the fast moments."""
    import cv2
    from rtmlib import Body
    with contextlib.redirect_stdout(io.StringIO()):  # its file names mean nothing to the user
        body = Body(mode="balanced", backend="onnxruntime", device="cpu")
    step = max(1, int(round(real_fps / LOOK_FPS)))
    cap, cands, n = cv2.VideoCapture(str(video)), [], 0
    while cap.grab():
        if n % step == 0:
            ok, img = cap.retrieve()
            if not ok:
                break
            boxes = np.asarray(body.det_model(img), float).reshape(-1, 4)
            if len(boxes):
                kk, ss = (np.asarray(x).reshape(len(boxes), 17, -1) for x in body.pose_model(img, bboxes=boxes.tolist()))
                keep = vp.person_boxes(ss[..., 0]) if len(boxes) > 1 else np.arange(len(boxes))
                cands.append((boxes[keep], kk[keep], ss[keep][..., 0]))
            else:
                cands.append((np.zeros((0, 4)), np.zeros((0, 17, 2)), np.zeros((0, 17))))
        n += 1
    cap.release()
    K, S, seen = vp.from_selection(cands, vp.select_person(cands))
    fps = real_fps / step
    return (moves(wrist_speed(K, S, fps), fps) if (seen > 0).any() else []), n / real_fps


def notes(summary, arm=None):
    """What the user should know about this result, in plain Japanese, the important first."""
    out, jp = [], {"left": "左", "right": "右"}
    pitch = summary["mode"] == "pitch"
    ev = summary["events"]
    if pitch and arm and summary["active_arm"] != arm:
        out.append(f"投げる腕を{jp[summary['active_arm']]}と間違えました。この結果の着地・リリース・ひじの数値は使えません。まず、入力した腕が正しいかを確かめ、正しければ真横から撮った別の動画で試してください。")
    a, b = ev.get("foot_plant"), ev.get("release_or_contact")
    if pitch and a is not None and b is not None and (b - a) / summary["fps"] > SLOW_LANDING_S:
        out.append("着地からリリースまでが長すぎます。スローの動画が普通の動画として保存された可能性があります。撮ったときの設定が 240 コマなら、「撮ったときのコマ数」に 240 を入れて（コマンドでは --fps 240）やり直してください。")
    if pitch and ev.get("plant_at_wrist_peak"):
        out.append("手がいちばん速い瞬間にも前の足が動いていたので、着地の時刻と歩幅は当てになりません。投げる動きの途中で切れていないか、1 球だけが写っているかを確かめてください。")
    if pitch and not arm and summary.get("arm_doubtful"):
        out.append(f"投げる腕を{jp[summary['active_arm']]}としましたが、はっきりしません。違うときは、この結果の着地・リリース・ひじの数値は使えません。")
    if summary["frames_without_person"] > 0.1 * summary["frames"]:
        out.append("人が見つからないコマが 1 割を超えました。全身が入っているか、暗すぎないかを確かめてください。")
    if pitch and summary["fps"] < ball.MIN_FPS:
        out.append(f"1 秒 {summary['fps']:.0f} コマの動画なので、ボールは探していません。リリースの瞬間は大まかな推定です。スローモーションで撮ると良くなります。")
    elif pitch and not summary.get("ball", {}).get("found"):
        out.append("ボールが見つからなかったので、リリースは手の速さからの推定です。")
    if pitch and summary.get("view") is None:
        out.append("真横から撮った動画ではない（コマンドでは --see が無い）ので、着地からリリースまでの秒数と、ひざの角度は出ません。リリースも 0.05 秒ほどずれることがあります。")
    if not pitch:
        out.append("スイングは動きの形だけを見てください。ひじとひざの角度は出ません（正解と比べた確認をしていないため）。")
    if summary.get("body3d", {}).get("camera_tilt_deg") is None:
        out.append("カメラの傾きが分からないので、体の傾きは表示しません（ほぼ水平なら「カメラは水平」にチェック、コマンドでは --tilt 0）。")
    return out


def run(*cmd, hint=""):
    r = subprocess.run([sys.executable, *map(str, cmd)], capture_output=True, text=True, encoding="utf-8", errors="replace", env={**os.environ, "PYTHONUTF8": "1"})  # Windows: not its own code page
    if "needs a foot plant" in r.stderr or "the feet were not seen" in r.stderr:
        raise SystemExit("足の着地が読み取れませんでした。足の先まで写っている、1 球だけの動画で試してください。" + hint)
    if r.returncode:
        raise SystemExit("途中で止まりました。下の文をそのまま控えてください。\n" + (r.stderr or r.stdout)[-1500:])


def main():
    ap = argparse.ArgumentParser(description="スマホの動画 1 本から 3D リプレイを作ります。撮り方: docs/phone-guide.md")
    ap.add_argument("video", type=Path, help="動画ファイル（.mov / .mp4）")
    ap.add_argument("--swing", action="store_true", help="スイングの動画（付けなければ投球）")
    ap.add_argument("--arm", choices=["right", "left"], help="投げる腕: right = 右投げ、left = 左投げ（結果の腕が合っているかを確かめるために使う）")
    ap.add_argument("--see", choices=["chest", "back"], help="セットで構えたとき、カメラから見えるのは chest = 胸、back = 背中（真横から撮ったとき）")
    ap.add_argument("--height", type=float, help="身長 cm（歩幅を m で出すのに使う）")
    ap.add_argument("--tilt", type=float, help="カメラが下を向いている角度（度）。水平なら 0。分からなければ付けない")
    ap.add_argument("--fps", type=float, help="撮ったときの 1 秒のコマ数。スローが普通の動画として保存されたときだけ")
    ap.add_argument("--at", type=float, help="見たい投球の時刻（動画の秒）。何球も写っているとき")
    ap.add_argument("--out", type=Path, help="保存先（付けなければ data/private/<動画の名前>）")
    ap.add_argument("--no-open", action="store_true", help="できたページを自動で開かない")
    a = ap.parse_args()
    if not a.video.is_file():
        ap.error(f"動画が見つかりません: {a.video}")
    if a.height is not None and not 100 <= a.height <= 230:
        ap.error("--height は cm で入れてください（例 178）")
    if a.fps is not None and not 1 <= a.fps <= 2000:
        ap.error("--fps は撮ったときの 1 秒のコマ数です（例 240）")
    if a.tilt is not None and not -90 < a.tilt < 90:
        ap.error("--tilt は -90 から 90 の間の角度で入れてください（水平なら 0）")
    import cv2
    cap = cv2.VideoCapture(str(a.video))
    file_fps, count, ok = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.read()[0]
    cap.release()
    if not ok or not file_fps:
        raise SystemExit("この動画は開けませんでした。.mov か .mp4 で保存し直してください。")
    if a.at is not None and not 0 <= a.at <= (count / file_fps if count > 0 else 1e9):
        raise SystemExit(f"--at（見たい球の時刻）が動画の外です。この動画は {count / file_fps:.1f} 秒です。")
    fps = a.fps or file_fps
    slow = fps / file_fps
    print(f"動画: 1 秒 {fps:.0f} コマ", flush=True)
    print("1/3 投げる（振る）瞬間を探しています。初回は部品のダウンロードも入ります…", flush=True)
    if a.at is None:
        times, length = first_look(a.video, fps)
        if not times:
            raise SystemExit("動いている人が見つかりませんでした。全身が大きく写っている動画で試してください。")
        if len(times) > 1:
            print("  速い動きが何回かあります（動画の秒）: " + ", ".join(f"{t * slow:.1f}" for t in sorted(times))
                  + f"\n  いちばん速い {times[0] * slow:.1f} 秒を使います。違うときは「見たい球の時刻」（コマンドでは --at）に秒を入れてください。")
        t = times[0]
        if length > MAX_S:
            print("  長い動画です。次からは 1 球ずつに切ると早く終わります。")
    else:
        t, length = a.at / slow, 1e9
    start, end = window(t, length, slow)
    print(f"  {start:.1f}〜{end:.1f} 秒を使います。", flush=True)
    out = a.out or Path("data/private") / a.video.stem
    print("2/3 骨格を読み取っています（いちばん長くかかる所です。普通の動画で 1〜2 分、スローで 5 分ほど）…", flush=True)
    cmd = [HERE / "video_pose.py", "--input", a.video, "--mode", "bat" if a.swing else "pitch", "--start", start, "--end", end, "--body3d", "--out", out]
    view = "side" if a.swing else {"chest": "side-arm", "back": "side-glove"}.get(a.see)
    cmd += (["--view", view] if view else []) + ([f"--tilt={a.tilt}"] if a.tilt is not None else []) + (["--fps", a.fps] if a.fps else [])
    (out / "replay.html").unlink(missing_ok=True)  # of an earlier run
    run(*cmd, *(["--ball"] if not a.swing and fps >= ball.MIN_FPS else []))
    print("3/3 3D リプレイを作っています…", flush=True)
    run(HERE / "replay3d.py", out, "--title", "スイングの3Dリプレイ" if a.swing else "投球の3Dリプレイ", *(["--height", a.height] if a.height else []),
        hint="" if a.fps or fps >= ball.MIN_FPS else "\nスローで撮った動画なら、送る途中で普通の動画に変わっています。「撮ったときのコマ数」に 240 など（コマンドでは --fps 240）を入れてやり直してください。")
    page = (out / "replay.html").resolve()
    print(f"\nできました: {page}")
    for n in notes(json.loads((out / "summary.json").read_text(encoding="utf-8")), a.arm):
        print("・" + n)
    print("保存したのは骨格の線と数値だけです。元の動画はコピーしていません。")
    if not a.no_open:
        webbrowser.open(page.as_uri())


if __name__ == "__main__":
    main()
