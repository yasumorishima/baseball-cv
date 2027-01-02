"""What the 3D replay page says about its own numbers: how far off the events and the measured parts can be, and how that was checked.

Used by replay3d.py. Every number in the texts comes from a result file in data/output/video_pose/ (tests/test_replay3d.py compares them), and
a test that failed is called failed, also when its method is in use.
"""
ELBOW_ERR = 26                  # deg, largest RMSE of the 3D elbow over cameras and settings (10-25.5, body3d_obp_validation.json)
KNEE_ERR = 14                   # deg, largest RMSE of the 2D front knee from the glove side (4-14)
TRUNK_ERR = {"plant": 24, "end": 12}  # deg, forward tilt with the camera tilt given: 90 % of the 40 runs (8 cameras x 5) at that moment; at most 33 / 35 (RMSE over the throw 3-20)
STRIDE_ERR = 0.15               # m, largest 0.142 (world3d_obp_validation.json)
LANDING_ERR = {"side-arm": 0.10, "side-glove": 0.10}  # s, 90 % of 17 real clips from the arm side within 0.093 (plant_eval.py, mostly early); motion capture 0.03-0.06; glove side: one real throw only (OBP cameras 18 / 22, 360 fps: -0.006 / -0.008 s, -0.04 with a stricter landing) and five people at 50 fps (7 of 8 views within 0.05 s, glove_side_eval.py), so the same
WRIST_FPS = 100                 # below this the release from the wrist is not usable from the glove side (hidden hand put on the other one, up to 0.2 s early: glove_side_eval.py)
WRIST_ERR = 0.04                # s, release from the wrist and not from the ball, 100+ fps (TU Delft at most 0.029, the OBP throw 0.031 from the side)
WRIST_ERR_SLOW = 0.10           # s, the same below 100 fps from the arm side (90 % of 38 views at 50 fps, model_wrist_eval.json)
WRIST_ERR_HIDDEN = 0.20         # s, the same from the glove side
BALL_ERR = 0.02                 # s, release from the ball (TU Delft at most 0.0125, the OBP throw 0.019 from the side; 0.048 from camera 20, diagonally behind; 50 more clips with the present rules: 240 fps at most 0.016, 120 fps 47 of 49 within 0.02, largest 0.033, ball_wall_eval.json; with the present choice of the path 95 of 97 within 0.01, two not found, ball_way_eval.json)
LIFT_ERR = 0.15                 # front leg highest: from leg_lift_new_people.json (90 % within 0.12 s, rounded up to 0.05); kept with the rule of leg_lift_slow.json, which missed by 0.06 s at most


def event_err(key, view, fps, ball, pitch=True):
    """Rough error of an event in s; None where nothing was checked (other views, batters)."""
    if not pitch:
        return None
    if key == "lift":
        return LIFT_ERR if view and view != "behind" else None  # no person was filmed from straight behind
    if view not in LANDING_ERR:
        return None
    if key == "plant":
        return LANDING_ERR[view]
    return BALL_ERR if ball else WRIST_ERR if fps >= WRIST_FPS else WRIST_ERR_HIDDEN if view == "side-glove" else WRIST_ERR_SLOW


def parts(pitch, arm, lead, view, tilt, height, events):
    """Body parts that can be pressed: COCO joints (the mark sits in their middle), what is shown, its rough error, where it comes from, or why there is no number."""
    ev = {e["key"]: e for e in events}
    a, k = 0 if arm == "left" else 1, 0 if lead == "left" else 1
    end = "リリース" if pitch else "インパクト"
    trunk = [[n, f"{round(ev[key]['trunk'])}°"] for key, n in (("plant", "着地"), ("end", end)) if ev[key].get("trunk") is not None]
    stride = [["着地", f"{ev['plant']['stride_m']:.2f} m" if height else f"脚の長さの {ev['plant']['stride_leg']} 倍"]]
    if not pitch:
        no = "打者の3Dの角度は、正解と比べた確認をしていないので出していません。"
        return [{"key": "elbow", "name": "ひじ", "joints": [7 + k], "off": [no]},
                {"key": "knee", "name": "前のひざ", "joints": [13 + k], "off": [no]},
                {"key": "trunk", "name": "体の傾き", "joints": [5, 6], "rows": trunk, "why": "打者では正解と比べていないので、誤差は分かりません。",
                 "off": ["カメラの傾きが未入力なので出していません。"]},
                {"key": "stride", "name": "歩幅", "joints": [15 + k], "rows": stride, "why": "打者では正解と比べていないので、誤差は分かりません。"}]
    bent = "まっすぐ伸ばすと0°、曲げるほど大きくなります。"
    elbow = {"live": "elbow", "label": "ひじの曲がり", "means": bent, "err": f"±{ELBOW_ERR}°", "why": "8台のカメラで撮った1球で、平均的な誤差が10〜26°でした（1人・1球）。一瞬だけ見ると、もっとずれることがあります。",
             "off": ["リリース前後の0.05秒は、真ん中の値で44°、最大で111°ずれた条件があるので出していません。", "リリースの約0.5秒前から0.3秒後まで出しています。その外は確かめていません。"]}
    if view == "behind":
        elbow = {"off": ["真後ろからでは、着地の瞬間に30〜55°ずれたので出していません。横から撮ると出ます。"]}
    if view == "side-glove":
        knee = {"live": "knee", "label": "前のひざの曲がり", "means": bent, "err": f"±{KNEE_ERR}°", "why": "2Dの骨格から出しています。グラブ側の2台のカメラで、平均的な誤差が4〜14°でした（1人・1球）。一瞬だけ見ると、もっとずれることがあります。",
                "off": ["リリースの約0.5秒前から0.3秒後まで出しています。その外は確かめていません。"]}
    elif view == "side-arm":
        knee = {"off": ["投げる腕の側からでは、1台のカメラで2Dが20°ほど、3Dが7〜9°ずれたので出していません。グラブ側から撮ると出ます。"]}
    elif view in ("home45-arm", "behind45-arm", "behind45-glove", "behind"):
        knee = {"off": ["斜めや後ろからでは、2Dの骨格で14〜28°ずれたので出していません。グラブ側から撮ると出ます。"]}
    else:
        knee = {"off": ["この向きからの誤差は確かめていないので出していません。グラブ側から撮ると出ます。"]}
    return [{"key": "elbow", "name": "ひじ（投げる腕）", "joints": [7 + a], **elbow},
            {"key": "knee", "name": "前のひざ", "joints": [13 + k], **knee},
            {"key": "trunk", "name": "体の前への傾き", "joints": [5, 6], "rows": trunk, "err": f"着地±{TRUNK_ERR['plant']}°、リリース±{TRUNK_ERR['end']}°",
             "why": "カメラの傾きが正しいときに、8台のカメラで5通りずつ試した40回の9割が入る幅です（1人・1球）。最大では、着地で33°、リリースで35°ずれました。",
             "off": ["撮影したときのカメラの傾きが未入力なので出していません。分からないまま計算すると、30°ほどずれた例があります。"]},
            {"key": "stride", "name": "歩幅", "joints": [15 + k], "rows": stride, "err": f"±{STRIDE_ERR} m" if height else None,
             "why": "身長が正しいとき、8台のカメラで正解との差は最大0.14 m でした（1人・1球）。" if height else "身長が未入力なので、脚の長さとの比で出しています。比の誤差は確かめていません。"},
            {"key": "hand", "name": "投げる手", "joints": [9 + a], "off": ["手の速さと高さは出していません。高さは、正解0.7 m に対し、カメラによって0.4〜0.9 m とばらつきました。"]},
            {"key": "hip", "name": "腰", "joints": [11, 12], "off": ["腰の速さは出していません。正解1.7 m/s に対し、カメラによって1.3〜6.1 m/s とばらつきました。"]}]


USE = {  # by name, or by (name, wrists_3d): what the number can be used for, before the verdict, because "pass" is not "exact"
    "インパクトの瞬間": "真横から撮ったときの目安は1コマほどです。投手側や捕手側から撮ると、大きく遅れることがあります。",
    "3Dの体・歩幅・体の傾き": "動きの形を見るためのものです。数値の比較には使えません。",
    "歩幅": f"{STRIDE_ERR:.2f} m ほどずれることがあります。大きな違いを見る目安です。",
    "ひじ": f"平均的な誤差が{ELBOW_ERR}°になることがあり、一瞬だけ見るともっとずれます。細かい比較には向きません。",
    "体の前への傾き": f"着地で{TRUNK_ERR['plant']}°、リリースで{TRUNK_ERR['end']}°ほどずれることがあります。カメラの傾きを正しく入れたときの値です。",
    "前のひざ": f"グラブ側から撮ったときだけ出します。平均的な誤差が{KNEE_ERR}°になることがあります。",
    "着地（実際の動画）": f"{LANDING_ERR['side-arm']:.1f}秒ほどずれることがあります。人や場所によって、早めにも遅めにも出ます。",
    "着地（グラブ側から）": f"{LANDING_ERR['side-glove']:.1f}秒ほどずれることがあります。",
    "リリース（ボールから）": f"横から撮ったときは{BALL_ERR:.2f}秒ほどのずれで、画面の時刻の中ではいちばん確かです。斜め後ろからは0.05秒ずれた例があります。",
    "ボールの向き": "飛び始めた向きの目安です。コースや変化量は分かりません。",
    "球速": "使えないので、出していません。",
    "リリース（手の速さから）": f"撮り方で変わります。100コマ/秒以上なら横からで{WRIST_ERR:.2f}秒、それより少ないと{WRIST_ERR_SLOW:.1f}〜{WRIST_ERR_HIDDEN:.1f}秒ほどずれることがあります。",
    "投げる腕の左右": "まれに間違えます。オレンジの腕が、実際に投げた腕か確かめてください。",
    "腰の速さ・手の高さ": "使えないので、出していません。",
}


def proof(pitch, ball, wrists_3d, view=None, without=()):
    """Rows of checks() with what the number is good for (use) and where it is: here, not (in this clip) or never. without: keys of the parts that have no number in this clip."""
    def where(r):
        if r["name"] in ("球速", "腰の速さ・手の高さ"):
            return "never"
        return "not" if pitch and r["key"] in without or r["name"] == "着地（グラブ側から）" and view != "side-glove" else "here"
    return [{**r, "use": r.get("use") or USE[r["name"]], "where": where(r)} for r in checks(pitch, ball, wrists_3d)]


def checks(pitch, ball, wrists_3d):
    """Rows of the "how was this checked" list: name, verdict (pass / fail / none), its label, how, result."""
    if not pitch:
        return [{"key": "contact", "name": "インパクトの瞬間", "kind": "none", "label": "参考",
                 "how": "モーションキャプチャの326スイング（49人）を、仮想のカメラで見た場合の誤差です。関節の位置は正解を使っています。",
                 "result": "真横から60コマ/秒で、8割が0.014秒早い〜0.006秒遅いの間でした。投手側の正面からは、真ん中の値で0.058秒遅れました。実際の動画では、もっとずれます。"},
                {"key": "plant", "name": "着地", "kind": "none", "label": "参考", "how": "インパクトと同じ326スイングでの誤差です。",
                 "result": "真横から60コマ/秒で、8割が0.053秒早い〜0.032秒遅いの間でした。投手側の正面からは、真ん中の値で0.042秒遅れました。", "use": "真横から撮ったときの目安は0.05秒ほどです。実際の動画では、もっとずれることがあります。"},
                {"key": "stride", "name": "3Dの体・歩幅・体の傾き", "kind": "none", "label": "未検証", "how": "打者では、3Dの正解と比べた確認をしていません。", "result": "動きの形を見るためのもので、数値は目安になりません。"}]
    one = "実際の投球1球（1人）を8台のカメラで撮り、1台ずつの結果を8台すべてから作った計測用の3Dと比べました。"
    rows = [
        {"key": "stride", "name": "歩幅", "kind": "none", "label": "参考", "how": one + "着地の時刻・カメラの傾き・身長は正解を使っています。",
         "result": "正解1.03〜1.05 m に対し0.89〜1.08 m（差は最大0.14 m）。合格の線は決めていませんでした。"},
        {"key": "elbow", "name": "ひじ", "kind": "pass", "label": "合格", "how": one + "基準は「2Dの骨格より誤差が小さいカメラが、6台中5台以上」。",
         "result": "コマ数とぶれを変えた3通りで、6台・5台・6台が2Dより良く、基準は満たしました。ただし平均的な誤差は10〜26°あります。リリースの瞬間は、真ん中の値で44°ずれた条件があり、最大は111°でした。真後ろからは着地の瞬間に30〜55°ずれたので、出していません。"},
        {"key": "trunk", "name": "体の前への傾き", "kind": "pass", "label": "合格（やり直し後）", "how": one + "基準はひじと同じ。カメラの傾きは正解を使っています。",
         "result": "コマ数とぶれを変えた3通りとも、6台で2Dより良くなりました。投球全体での平均的な誤差は、8台で3〜20°。着地の瞬間は最大33°、リリースは最大35°ずれました。最初の結果を見てから計算を直しているので、初見のテストではありません。"},
        {"key": "knee", "name": "前のひざ", "kind": "fail", "label": "3Dは不合格", "how": one + "基準はひじと同じ。",
         "result": "3Dが2Dより良かったのは6台中4台で、基準の5台に届きませんでした。そのため3Dは使わず、グラブ側からの2Dだけ出しています（誤差4〜14°）。"},
        {"key": "plant", "name": "着地（実際の動画）", "kind": "fail", "label": "不合格・使用中", "how": "投げる腕の側などから撮った24本で、AIが画像を見て付けた正解と比べました。基準は「80%以上が0.05秒以内」。",
         "result": "24本中19本（79.2%）で、わずかに届きませんでした。前の方法は24本すべてでこれより正解から遠かったため、使っています。別の62本で、靴底全体が着いた瞬間と比べると、0.05秒以内は240コマ/秒で56.5%、30コマ/秒で45.2%でした。真ん中の値は、3人では0.007秒早く、別の場所で撮った7人では0.028秒遅く出ました（どれも真横から）。"},
        {"key": "plant", "name": "着地（グラブ側から）", "kind": "pass", "label": "合格", "how": "一般の5人が投げる動きを50コマ/秒で撮った8本で、AIが付けた正解と比べました。基準は同じ80%。",
         "result": "8本中7本が0.05秒以内。残り1本は0.13秒早く出ました。"},
        LIFT_ROW]
    if ball:
        rows += [{"key": "end", "name": "リリース（ボールから）", "kind": "pass", "label": "合格", "how": "試していない動画で、AIが付けた正解と3回比べました。1回目は20本、2回目は同じ10人の別の55本、3回目は11人の別の50本です。3回目の基準は「240コマ/秒で95%以上が0.02秒以内」など4つ。",
                  "result": "1回目は18本で見つかり、ずれは最大0.0125秒。2回目は240コマ/秒で51本、ずれは最大0.005秒でした。120コマ/秒では53本で見つかり、2本が0.05〜0.06秒早く出ました（白い壁の前）。そこを直した3回目は、0.02秒以内は240コマ/秒で50本中49本（最大0.0163秒）、120コマ/秒で50本中47本（最大0.0325秒）でした。そのあとボールの道筋の選び方も直し、同じ投球の別のコマで確かめると、120コマ/秒で97本中95本が0.02秒以内（最大0.01秒）、残り2本は見つかりませんでした。ボールが2コマしか写らずに画面の外へ出る場面は、別に試しました。動画の端を切って作った110場面のうち96で0.02秒以内、1つは誤り、13は見つかりませんでした。ボールが1コマしか写らないときは、ほとんど「見つからない」になります。後ろ足をボールと間違えない直しも使っていますが、別の人での試験は不合格でした（ボールが飛ばないはずの90場面で11回答え、基準は5%。直す前も同じ11回）。体の上から始まる道筋を後回しにする直しも使っていますが、これも試験は不合格でした（直った映像は6つで、基準は8つ。悪くなった映像が1つ、ボールを失った映像は0）。グラブ側からの映像（1球を2台で撮影）では、リリースが120コマ/秒で2〜11ミリ秒遅く、360コマ/秒の1台では19ミリ秒早く出ました。別の1球を8台で撮ったときは7台で見つかり、6台は0.02秒以内、斜め後ろの1台は0.048秒ずれました。"},
                 {"key": "ball", "name": "ボールの向き", "kind": "pass", "label": "合格", "how": "8台のカメラで撮った1球。基準は15°以内。", "result": "6台中4台で答えが決まり、3〜8°のずれでした（今の方法で計算し直すと3〜10°）。決まらないときは、ボールを描きません。"},
                 {"key": "ball", "name": "球速", "kind": "fail", "label": "不合格・表示なし", "how": "同じ1球。基準は「正解との差が15%以内」。", "result": "正解28.0 m/s に対し21.6〜34.6 m/s でした。画面には出していません。"}]
    elif wrists_3d:
        rows += [{"key": "end", "name": "リリース（手の速さから）", "kind": "fail", "label": "不合格・使用中", "how": "9人が投げる動きを50コマ/秒で撮った60本で、手首がいちばん速い瞬間を3Dの計測と比べました（ボールが離れた瞬間ではありません）。基準は4つ。",
                  "result": "グラブ側で0.05秒以内が16本中9本で、基準の10本に1本届きませんでした。ほかの3つは満たしました。全体では42本が0.05秒以内、4本が0.1秒を超えました。前の方法では17本が0.1秒を超えたため、使っています。"}]
    else:
        rows += [{"key": "end", "name": "リリース（手の速さから）", "kind": "fail", "label": "不合格・使用中", "how": "手首を2Dの骨格から取っています。9人が投げる動きを50コマ/秒で撮った60本で、3Dの計測と比べました。",
                  "result": "0.05秒以内は33本、17本が0.1秒を超えました。直す計算も基準に届きませんでした。"}]
    rows += [{"key": "arm", "name": "投げる腕の左右", "kind": "none", "label": "参考", "how": "9人が投げる動きの78本で、3Dの計測と比べました。間違えると、着地・リリース・ひじがすべてずれます。",
              "result": "腕を間違えたか決められなかったのは3本でした。" if wrists_3d else "腕を間違えたか決められなかったのは10本でした。"},
             {"key": "hip", "name": "腰の速さ・手の高さ", "kind": "none", "label": "表示なし", "how": one, "result": "腰の速さは正解1.7 m/s に対し1.3〜6.1、手の高さは正解0.7 m に対し0.4〜0.9 とばらつき、出していません。"}]
    return rows


LIFT_ROW = {"key": "lift", "name": "前の脚がいちばん高い瞬間", "kind": "fail", "label": "不合格・使用中", "use": "0.15秒ほどずれることがあります。脚を高く上げない投げ方と、真後ろからの動画では確かめていません。",
            "how": "2回直しました。1回目の直しは、別の6人の22本で合格しました。いまの方法は2回目の直しで、新しい14本と、実際の投手50人の計測で、4つの基準で試しました。",
            "result": "基準の1つ「動画の9割が0.2秒以内」に届きませんでした。14本中2本で時刻が出なかったためで、この2本は投球ではなく、ボールを蹴る動きでした（AIの選び間違い）。残り12本のずれは平均0.028秒、最大0.06秒で、前の方法の0.068秒と0.12秒より小さかったので使っています。脚をゆっくり下げる実際の投球では、確かめられていません。"}
