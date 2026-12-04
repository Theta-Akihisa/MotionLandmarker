# MotionLandmarker（Python 単体版）

Swift 版と同じ機能を Python だけで実装したもので，**macOS・Windows・Linux（Ubuntu）** で動きます．
Windows と Ubuntu では NVIDIA の GPU があれば使います（[GPU の利用](#gpu-の利用)）．
Web カメラの映像から MediaPipe Holistic Landmarker で上半身のランドマークをリアルタイムに抽出し，
映像への重ね描き・動作の波形グラフ表示・録画（CSV / JSON / 動画3種）・録画の再生・動画ファイルの処理を行います．

出力の形式（CSV / JSON / metrics CSV / 動画3種 / people.json）は Swift 版と同じで，互いの録画を再生できます．

## 必要なもの

- Python 3.12（mediapipe 0.10 系の対応範囲）と [uv](https://docs.astral.sh/uv/)
- Web カメラ
- 初回起動時はネットワーク接続（MediaPipe のモデル約 14 MB を自動でダウンロードします）

mediapipe は Swift 版のサイドカーと同じ 0.10 系に固定しています（Mac と Windows で数値を揃えるため）．

## セットアップと起動

```bash
cd MotionLandmarker/python
uv sync
uv run motionlandmarker
```

Windows では PowerShell で同じコマンドを実行します．初回は `uv sync` が Python 3.12 と依存関係（PySide6，mediapipe，OpenCV など）を取得します．

### まず環境を確認する

```bash
uv run motionlandmarker doctor
```

OS，各ライブラリの版，モデルの置き場所，使える動画コーデック（avc1 / mp4v），認識しているカメラの一覧を表示します．
Windows で問題が起きたときは，最初にこの出力を確認してください．

### OpenCV（cv2）は 1 系統だけ入れる

cv2 は `opencv-contrib-python-headless`（4.x 系）だけを使います．mediapipe が要求する `opencv-contrib-python` と，
Ultralytics（`--extra multi`）が要求する `opencv-python` は `pyproject.toml` の `override-dependencies` で外しています
（非 headless の版は Qt を同梱して PySide6 と衝突し，別の cv2 と同時に入ると同じ `cv2/` のファイルを奪い合って，
版の違う cv2 が黙って読み込まれたり，Windows で DLL が競合したりします）．

以前の版（`opencv-python` を外す前）で `uv sync --extra multi` した環境には `opencv-python` も入っています．
更新後の `uv sync` が `opencv-python` を取り除く際に共有している `cv2/` のファイルまで消し，
`import cv2` が失敗する（`module 'cv2' has no attribute ...`）ことがあります．その場合は一度だけ次を実行してください
（`--extra` は普段使っているものに合わせます）．

```bash
uv sync --extra multi --extra depth --reinstall-package opencv-contrib-python-headless
uv run python -c "import cv2; print(cv2.__version__)"   # 4.x と表示されれば直っています
```

### 動画ファイルを GUI 無しで処理する

```bash
uv run motionlandmarker import <動画> [出力先]
```

カメラと同じパイプラインで全フレームを処理し，出力先（既定はカレントディレクトリの `results_data/`）に書き出します．

## 画面

| 場所 | 内容 |
|------|------|
| 上部バー | 人数（1人 / 複数人（分割）/ 複数人（重複）），表示（生映像 / skeleton / overlay / 非表示），顔 / 体 / 左手 / 右手のチェックボックス，ミラー（表示だけ左右反転），中央に Record / Play，右端に 選んで再生 / 動画を処理 / Reveal / 保存先 |
| 映像 | カメラ映像＋ランドマーク．下の境目を上下にドラッグして高さを変えられる |
| 再生バー（再生中のみ） | 1 フレーム戻る / 再生・一時停止（スペース）/ 1 フレーム進む，現在時刻と長さ，シークバー |
| ボタン列 | Record（Ctrl+R / ⌘R）/ Play（最新の録画を再生，もう一度押すと Live に戻る）/ 選んで再生… / Reveal（保存先を開く）/ 動画を処理… / 保存先… |
| 下段 | 波形グラフ．「上半身 / 手腕」の切り替え，グラフ単位・系列単位のチェックボックス．左の列との境目を左右にドラッグすると横幅を変えられる |

- 画面の拡大 / 縮小：Ctrl++ / Ctrl+-（macOS は ⌘），Ctrl+0 で既定に戻す
- 再生中はカメラの取り込みを止めます（推論は待機状態になります）．Live に戻すと再開します
- 再生中はグラフの横軸が録画全体になり，赤い線がシークバーと同じ位置を動きます．グラフ上でホイールを回すとカーソル位置を中心にズーム，ドラッグで移動，「全体」で戻ります
- 設定（表示，人数，保存先，ミラー，画面サイズ，分割位置）は次回起動時も保持されます

## 録画

既定の保存先は `~/Documents/MotionLandmarker/results_data/` で，「保存先…」で変えられます．

```
results_data/
├── csv/live_20260903_120000/live_20260903_120000_{face,hand,pose,metrics}.csv
├── json/live_20260903_120000/live_20260903_120000_{face,hand,pose}.json（複数人は _people.json，1 人で深度推定を使ったときは _depth.json も）
├── video_raw/live_20260903_120000_raw.mp4
├── video_overlay/live_20260903_120000_overlay.mp4
└── video_skeleton/live_20260903_120000_skeleton.mp4
```

形式の詳細（列の構成，描画規則，指標の意味）は上位フォルダの README を参照してください．Swift 版と同じです．
動画は avc1（H.264）が使えなければ mp4v で書きます（Windows では通常 mp4v）．

ライブ録画の mp4 は固定フレームレート（録画開始時の実測の推論レート）で書くため，再生時間はおおよその値です．
正確な時刻は CSV の `timestamp_ms` にあり，アプリ内の再生はこちらを使って動画と波形を同期します
（動画のフレーム番号と CSV の行番号は一致します）．

## 複数人モード（任意）

YOLO（Ultralytics）で人物の枠を検出・追跡し，人物ごとに切り出して Holistic を適用します．
Ultralytics と PyTorch が必要で（約 1 GB），**AGPL-3.0 ライセンス**です．

```bash
uv sync --extra multi
```

YOLO の重み（yolo11n.pt，約 5 MB）は初回に自動でダウンロードされます．
Windows と Linux（x86_64）では CUDA 版の PyTorch（数 GB）が入ります（[GPU の利用](#gpu-の利用)）．
画面は「複数人（分割）」（全体映像＋人物ごとのタイル）と「複数人（重複）」（全体映像＋正規化した全員の骨格の重ね合わせ）を
切り替えられます．人物ごとのグラフの指標は正規化した座標（両肩の中点が原点，肩幅 = 1）から計算します．
正規化の手順と参考文献，既知の制約（人同士の重なり，中央の人の入れ替わりなど）は上位フォルダの README を見てください．

## 深度推定（任意・研究用）

1 人・複数人のどちらのモードでも，Apple の深度推定モデル [Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2)
（画素ごとのカメラからの距離をメートルで推定する）を補助に使えます．既定はオフで，上部バーの「深度（研究用）」でオンにします．

```bash
uv sync --extra multi --extra depth
```

- **人物ごとの切り出し（複数人）**：Holistic に渡す切り出しのうち，他の人の枠に入る部分で，手前で重なっている別の人と，その人より奥（後ろの人）の
  画素を黒く塗りつぶします．人どうしが重なったときに別の人の顔や手を拾うのを減らします．
  重なりの多い録画（300 フレーム）で，他の人の顔を拾った数が 43 → 0 になりました．見つかる手の数はほぼ変わりません
  （背景全体を塗ると遠くの人の手が見つかりにくくなったため，塗るのは他の人の枠の中だけにしています）
- **距離と肩幅**：両肩とその下の胸の範囲に平面を当てはめ，カメラからの距離（m）と肩幅（m）を求めます．
  - 複数人：人物タイルと全体映像の枠に表示し，`people.json` の各人物に `"distance_m"` / `"shoulder_m"` として保存します
  - 1 人：映像の左上に「距離 2.3 m・肩幅 0.41 m」のように表示し（ライブと，`_depth.json` のある録画の再生），
    `json/{stem}/{stem}_depth.json` に保存します（深度推定を使ったときだけ．Swift 版と同じ形式）：
    `[{"frame": 0, "timestamp_ms": 40, "distance_m": 2.31, "shoulder_m": 0.41}, ...]`．録画の全フレームについて 1 行で，
    `frame` は `pose.json` と同じ番号です．値が無いフレームはそのキーを省きます（`null` も「値なし」として読みます）
  - 深度マップの無いフレーム（カメラ映像では間引くため）でも，約 5 秒（150 フレーム）は前回の値を使い続けます
- **深度の画像（1 人モード）**：深度推定をオンにすると，映像エリアを 2 マスにして，映像の右に深度の画像を出します
  （ライブと動画の処理中．録画の再生では深度マップが残っていないので出しません）．
  有効な画素の深度の 2〜98 パーセンタイルを近〜遠として色を付け（近いほど赤・黄，遠いほど青．深度の無い空などは暗い灰色），
  見出しに「深度（近 1.0 m・遠 2.2 m）」と範囲を出します．新しい深度マップ（0.5 秒ごと）が来るたびに更新し，ミラー表示では映像と一緒に左右反転します
- **1 人モードで後ろの人を塗る処理は使っていません**：本人（直前のフレームの姿勢）より明らかに奥の画素を，本人の手が届く範囲を
  除いて塗りつぶしてから検出する処理を試しましたが，録画（同じ深度マップで塗る / 塗らないを比較）では効果が無く，害がありました．
  検出の対象が別の人へ飛ぶこと（両肩の中点がフレーム間で高さの 10% 以上動く）は塗らなくても少なく（1311 / 947 / 2361 フレームで 2 / 1 / 1 回），
  塗っても減りませんでした（1 人の近距離で 1 回，複数人の 947 フレームで 0 回）．
  1 人の近距離（1311 フレーム）では手・顔の数はほぼ同じ（左手 833→829，右手 1080→1087，顔 1298→1298）．
  重なりの多い複数人（947 フレーム）では顔 908→923，右手 644→634 とほぼ同じ．
  7〜10 m 先の 5 人（2361 フレーム）では塗ると対象が別の（より奥の）人に変わり（89% のフレーム），左手 1493→757，右手 1750→1032 と減りました．
  コードは `SingleDetector.MASK_BEHIND`（既定 `False`）として残しています
- 胸の平面から体の向きも求められますが，ワールド座標の向きより揺れが大きかった（7〜8 m 先の 5 人で 4〜6 倍，1.1 m の近距離でも約 4 倍）
  ため，正規化には使っていません
- **速度**：最も小さいモデル（S，重み約 190 MB を初回にダウンロード）を 640 px 幅で使い，M5 の Mac で 1 枚 60〜250 ms でした．
  カメラ映像では別のスレッドで推定し，1 秒より古い結果は使いません．複数人モードは人どうしの切り出しが重なっているときは 0.5 秒ごと，
  それ以外は 3 秒ごと，1 人モードは 0.5 秒ごとです．
  動画の処理（「動画を処理…」，`motionlandmarker import [--multi] --depth`）では毎フレーム推定します
- 1 人モードは YOLO を使わないので GPU の取り合いはありません．録画を流した測定では 78 → 70 fps（1 人の近距離），
  66 → 62 fps（重なりの多い複数人の映像）で，カメラの 30 fps より十分速いです（1 秒ごとにすると 75 / 65 fps）
- Apple の GPU（MPS）は YOLO と深度推定を同時に使えないため，深度推定をオンにしたあとは交互に使います．
  手元の測定（録画した映像を流したもの）では，重なりのない 5 人の映像で 12.0 → 11.9 fps，重なりのある映像で 7.8 → 7.5 fps でした．
  深度推定をオフにしているときは何もしません
- 実際のカメラでの動作は未確認です（録画した映像でだけ確かめています）

**使う・使わないの切り替え**：ライセンスの都合で使えない場面に合わせて，次の段階で切り替えられます．

| 段階 | 方法 | 状態 |
|------|------|------|
| 入れない | `uv sync --extra multi`（`--extra depth` を付けない） | depth_pro_2 も重みも入らない．「深度（研究用）」は押せない |
| 入れて使わない（既定） | `uv sync --extra multi --extra depth` | 「深度（研究用）」をオンにしたとき，または `import [--multi] --depth` のときだけ使う |
| 環境全体で禁止 | 環境変数 `ML_DEPTH=off`（`0` / `false` / `no` も可） | 入っていても使えない．「深度（研究用）」は押せず，`--depth` はエラーで止まる |

`ML_DEPTH=off` は，商用の場面など研究目的に当たらない使い方をする環境で確実に止めるためのものです
（例：`ML_DEPTH=off uv run motionlandmarker`．Windows の PowerShell では `$env:ML_DEPTH="off"` を先に実行）．
使えるかどうかと，使えない理由は `uv run motionlandmarker doctor` で確認できます．
前回オンにしていても，`ML_DEPTH=off` の間はオフで起動します（設定自体は消さないので，外すと元に戻ります）．

**ライセンス**：Depth Pro 2 のコードは Apple のサンプルコードのライセンスです．学習済みの重みは
Apple Machine Learning Research Model License で，**非営利の研究目的に限って**使えます（商用の製品・サービスでは使えません）．
重みはこのリポジトリにも配布物にも含めず，使う人の環境で初回にダウンロードされます．
"Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model License Agreement."

## GPU の利用

| | Holistic（MediaPipe） | YOLO（PyTorch，複数人モード） |
|------|------|------|
| Linux（Ubuntu） | GPU（使えなければ自動で CPU） | CUDA |
| Windows | CPU（MediaPipe の Python 版は Linux でしか GPU に対応していない） | CUDA |
| macOS | CPU | MPS（Apple GPU） |

- CUDA は PyTorch の CUDA 13.0 版を使います（`uv sync --extra multi` で Windows と Linux x86_64 に自動で入ります）．
  CUDA Toolkit のインストールは不要ですが，**NVIDIA ドライバ 580 系以降**が必要です．
  CUDA 13.0 は GTX 10 系など古い世代（Maxwell / Pascal / Volta）には対応していません
- CUDA では YOLO を半精度（FP16）で推論します
- Holistic の GPU は作成時または最初の推論で失敗すると，その旨を表示して CPU に切り替えます（以後はそのセッション中 CPU）．
  環境変数 `ML_MP_DELEGATE` で `auto`（既定．Linux だけ GPU）/ `gpu` / `cpu` を指定できます
- 実際に使っている演算装置は，画面上部の状態表示（例：`MediaPipe 30.0 fps（MediaPipe GPU · YOLO CUDA）`）と
  `uv run motionlandmarker doctor`（GPU 名，CUDA の版，Holistic が GPU で動いたか）で確認できます
- Holistic を GPU で動かすには OpenGL ES / EGL が必要です．Ubuntu では NVIDIA ドライバに加えて
  `sudo apt install libegl1 libgles2` を入れておいてください（GUI の Qt には `libxcb-cursor0` も必要です）
- GPU での動作（CUDA，Holistic の GPU）は開発環境（macOS）では確認できておらず，未検証です．
  まず `doctor` の出力を確認してください

## Windows での注意

- Swift 版の録画（macOS）を Python 版で再生できることは確認済みです．Python 版の録画（mp4v）を Swift 版で再生することは未確認です
- 開発・検証は macOS で行っています．Windows ではカメラの取得（Qt Multimedia），コーデック（通常 mp4v），高 DPI 表示が未検証です．まず `doctor` と `import` を試してください
- カメラの許可は Windows の「設定 > プライバシーとセキュリティ > カメラ」で，デスクトップアプリに許可されている必要があります
- `uv sync` が失敗する場合は，Python 3.12 が取得できているか（`uv python list`）とネットワーク（プロキシ）を確認してください

## テスト

テストは `tests/` にあり，pytest（uv の dev 依存）で走らせます．`uv sync` は dev 依存も入れます．

```bash
cd MotionLandmarker/python
uv run pytest                                                   # 全部（M5 で約 1 分）
uv run pytest -m "not models and not depth and not recordings"  # 速いものだけ（約 10 秒）
uv run pytest -m models                                         # 印を付けたものだけ
```

既定では全部のテストを走らせます．モデルや録画が無い環境では，そのテストは skip になります
（複数人モードと深度推定のテストは `uv sync --extra multi --extra depth` で入れた環境で走ります．
`--extra` を付けずに `uv sync` すると multi / depth の依存は外れます）．

| 印 | 内容 | 必要なもの |
|------|------|------|
| （なし） | 正規化の不変性と照合データ（`fixtures/normalize_cases.json`）との一致，深度の計算（合成した深度マップ），タイルの並べ方，人物番号，録画の書き出しと読み込みの往復，`ML_DEPTH=off`，画面の部品 | なし（モデルを読まない） |
| `models` | MediaPipe / YOLO で ultralytics 同梱の `bus.jpg` を処理する．人数の切り替え（本物のワーカー） | `--extra multi`，モデル（初回にダウンロード） |
| `depth` | Depth Pro 2 で推定する（距離，1人モードの深度の画像，別スレッドの推定） | `--extra depth`，重み（初回にダウンロード）．`ML_DEPTH=off` のシェルでは skip |
| `recordings` | `~/Documents/MotionLandmarker/results_data/video_raw/` の録画（`live_20260905_214533_raw.mp4`，`LISTEN2_raw.mp4`）を短く切り出して処理する | その録画（無ければ skip） |

印は重ねて付けています（録画を YOLO で処理するテストは `recordings` と `models`）．テストは次のことを守ります．

- 画面は offscreen（`QT_QPA_PLATFORM=offscreen`）で出しません．カメラは開きません（一覧を空にし，作った直後に止める）
- 設定（QSettings）は一時的な INI に差し替え，ユーザーの設定を読み書きしません．保存先も一時フォルダです
- 録画は読むだけで，切り出した動画や処理の出力は pytest の一時フォルダに書きます．画像やスクリーンショットは保存しません
- 照合データ `fixtures/normalize_cases.json` は書き換えません（`scripts/make_normalize_fixture.py` と同じ計算で作り直せることを一時フォルダで確かめます）．
  正規化の仕様を変えたら照合データを作り直してください

## 構成

| ファイル | 内容 |
|------|------|
| `motionlandmarker/detectors.py` | MediaPipe（1人）/ YOLO＋Holistic（複数人）の検出．入力サイズ変更時の作り直し |
| `motionlandmarker/metrics.py` | グラフ用の指標（頭・体の向き，手首，前腕，手の向き・開き）とモード・グラフの定義 |
| `motionlandmarker/renderer.py` | ランドマークの描画（色，前腕の規則，複数人の半透明，人物ごとのタイル，重ね合わせ） |
| `motionlandmarker/normalize.py` | 複数人の姿勢の正規化（原点・向き・肩幅）と骨の長さの合わせ込み．手順はファイル冒頭 |
| `motionlandmarker/depth.py` | 深度推定（Depth Pro 2．任意・研究用）．推定のスレッド，切り出しの塗りつぶし，胸の平面からの距離と肩幅 |
| `motionlandmarker/recorder.py` | CSV / JSON / 動画3種の書き出し |
| `motionlandmarker/timeline.py` | 再生時に波形を出すための metrics CSV の読み込み（無ければ pose / face / hand から計算） |
| `motionlandmarker/pipeline.py` | 検出 → 指標 → 描画 → 録画の流れ |
| `motionlandmarker/importer.py` | 動画ファイルの処理 |
| `motionlandmarker/gui/` | PySide6 の GUI（カメラ，ワーカー，グラフ，映像表示，メインウィンドウ） |
| `tests/` | pytest のテスト（[テスト](#テスト)）．`conftest.py` に共通の fixture（offscreen の画面，一時的な設定，カメラを開かない） |
| `motionlandmarker/resources/` | アプリのアイコン（Swift 版と同じ図柄．macOS は `.png`，Windows は `.ico`．PyInstaller の `--icon` にも使える） |
