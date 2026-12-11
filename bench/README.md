# bench：内部挙動（速度・遅延・メモリ・起動時間）の測定ハーネス

出力（pose / people / depth の JSON，CSV，フレーム数）を変えずに内部の挙動を改善するための，数値の土台です．
コードはここ（`bench/`）に置き，クリップ・出力・環境などのデータはリポジトリの外（`$CLAUDE_JOB_DIR/bench/`，
または `ML_BENCH_DATA`）に置きます（ユーザーの録画から作るため，リポジトリには入れません）．

## 準備

```bash
cd <リポジトリ>
uv sync --project bench                      # ハーネスの環境（psutil だけ）
export CLAUDE_JOB_DIR=...                    # または ML_BENCH_DATA=<データの置き場所>
bench/make_clips.sh                          # クリップを作る（2 回目以降は sha256 を確かめるだけ）
uv run --project bench python bench/run.py prepare --label baseline
```

- `make_clips.sh`：録画（読むだけ．既定 `~/Documents/MotionLandmarker/results_data/video_raw/`，`ML_BENCH_VIDEO_RAW` で変更可）から，
  決定的な設定（libx264 1 スレッド，B フレームなし，メタデータなし，bitexact）で固定のクリップを作り，生成コマンド・ffmpeg の版・
  フレーム数・sha256 を `clips/manifest.txt` に残す．同じ ffmpeg なら作り直しても同じバイトになる．
  どの録画のどの区間を使うかは，録画のファイル名を含むのでリポジトリに入れない `bench/clips.local.conf`
  （`ML_BENCH_CLIPS` で変更可）に書く．書式と例は `bench/clips.example.conf`．

  | 名前 | 内容の目安 | フレーム |
  |---|---|---|
  | live | 1 人が中央（1920×1080） | 299 |
  | listen2 | 複数人（6 人程度，60 fps） | 299 |
  | far5 | 遠くの複数人（1280×720） | 299 |
  | far5_full | far5 の全長（長時間のメモリ用） | 全部 |

- `prepare`：クリップの sha256 を確かめ，サイドカーのコピー（`<データ>/sidecar/`）を `--repo` の `landmarker/` の
  `.py`・`pyproject.toml`・`uv.lock`・`models` で更新し（`.venv` は触らない．依存関係が変わったときだけ
  `uv sync --python 3.12 --extra depth`．`models` は gitignore なので worktree に無ければ本体のものを使う），
  Swift 版を Release でビルドする（`<データ>/dd/<main | worktree 名>/`．warning を含む行の数を記録する）．

## 測る

```bash
R="uv run --project bench python bench/run.py"
$R all --label baseline --save-ref           # HEAD で 1 度だけ：全部を測り，出力を基準（ref/）にする
$R all --repo ../wt-foo --label foo --base baseline     # worktree の変更を測り，基準と比べる
$R import --repo ../wt-foo --label foo --impls swift --clips listen2 --modes 2 --depths 1 --reps 3   # 一部だけ
$R report --label foo --base baseline        # 表（summary.md）を作り直す
$R special --repo ../wt-foo --label foo      # 特殊な動画の照合セット（両版．基準と照合）
$R ab --base-repo . --cand-repo ../wt-foo --impls swift --clips listen2 --modes 2 --depths 0   # A/B 判定（下）
```

| コマンド | 内容 |
|---|---|
| `import` | Python 版（`uv run --no-sync python -m motionlandmarker import <clip> <out> [--multi] [--depth]`）と Swift 版（`MotionLandmarker --import <clip> <sidecar> <out>`，`ML_PERSON_MODE=1\|2`，`ML_IMPORT_DEPTH=0\|1`）を，クリップ × 1 人 / 複数人 × 深度 on / off で `--warmup`（既定 1，捨てる）＋`--reps`（既定 3）回．壁時計，fps（全体と，最初と最後の進捗の行の間の定常），CPU 時間，プロセスツリー全体のピーク RSS と phys_footprint，出力の照合 |
| `stages` | 段階別の内訳（下） |
| `latency` | ライブ相当：Python 版 `Pipeline.process` の 1 フレームの時間（実時間で流す．深度は別スレッド），サイドカーの要求→応答（live：JPEG / BMP を実時間で，import：BMP を続けて） |
| `startup` | Python 版：import → `Pipeline()` → `prepare()`（モデル読み込み）→ 最初の結果（深度なら最初の深度マップ）．サイドカー：起動 → `{"pid"}` → `{"ready"}` → モード切り替え・深度の準備 → 最初の結果 |
| `special` | 特殊な動画（`make_special.sh`）の import を両版で `--special-reps`（既定 1）回．出力（JSON / CSV / フレーム数 / 動画）を基準と照合する（速さは測らない）|
| `ab` | A/B 判定（下）|
| `longmem` | far5_full（2361 フレーム）を複数人＋深度で両版．RSS / footprint の 1 秒ごとの時系列，ピーク，後半の傾き（MB/分） |

共通のオプション：`--repo`（既定はこの bench のあるリポジトリ），`--label`（既定は `<ブランチ>-<HEAD>`），
`--impls py,swift`，`--clips live,listen2,far5`，`--modes 1,2`，`--depths 0,1`，`--reps`，`--warmup`．

各測定の前に `pmset -g batt` で AC 電源を確かめ（バッテリーなら止める），他の MotionLandmarker のアプリ・サイドカー・
Python 版が動いていれば止める（殺さない）．`all` は前後でアプリの UserDefaults と Application Support の一覧が
変わっていないことを確かめて `all.json` に残す．測定中は GPU（MPS）を他に使わないこと．

## A/B 判定（`ab`）

改善の判定は，保存した数値とではなく，同じ回に基準と候補を交互に測って比べる（回が違うと，同じソースでも Python 版の
速さが 15〜25% ずれた．熱などの影響と思われる）．

```bash
$R ab --base-repo . --cand-repo ../wt-foo --impls py,swift --clips live --modes 1 --depths 0 --pairs 3
```

- 各ケースで `--warmup`（既定 1．基準で 1 回，捨てる）の後，基準→候補→基準→候補…と `--pairs`（既定 3）組．
  組ごとの比（候補 / 基準）の中央値（min–max）を，定常 fps・壁時計・footprint・RSS について出す．
- 候補と基準の出力は `ref/` と照合する（候補の照合の列）．
- 最初に，基準と候補の両方のサイドカーのコピー（本体は `<データ>/sidecar`，worktree は `<データ>/sidecar-<名前>`）を
  更新し，Swift 版をビルドする（`--no-prepare` でしない）．
- `--base-repo` と `--cand-repo` を同じにすると，比のノイズ幅（同じソースどうしの比の範囲）がわかる．候補の比がこの幅の
  外なら改善（または悪化）とみなす．
- 結果は `results/<label>/ab.json` と `summary.md`（既定のラベルは `ab-<基準>-vs-<候補>-<日時>`）．

## 特殊な動画（`special`）

`make_special.sh` が `clips/` の live / listen2 から作る（生成コマンドと sha256 は `<データ>/special/manifest.txt`）：

| 名前 | 内容 | 照合するケース |
|---|---|---|
| rot90 / rot180 / rot270 | 1280x720 の H.264 に回転のメタデータ（`-display_rotation`） | 1 人 |
| odd_mjpeg_641x361 | 奇数の大きさの MJPEG（4:2:0） | 1 人 |
| odd_h264_444_641x361 | 奇数の大きさの H.264 4:4:4 | 1 人 |
| odd_prores_639x359 | 奇数の大きさの ProRes 422 HQ | 1 人 |
| narrow_478x270 | 幅 640 未満 | 1 人，1 人＋深度 |
| bt709_tagged | 色空間のタグ付き（BT.709） | 1 人 |
| hevc | HEVC（hvc1） | 1 人 |
| empty_start | 先頭に 1.3 秒の空の編集（AVMutableMovie．`special_edit.swift`） | 1 人，1 人＋深度，複数人 |
| empty_mid | 途中に 0.5 秒の空の編集 | 1 人 |
| cancel_live | live を 100 フレームで中止（Python 版だけ．`py_cancel.py` が `import_video` の `is_cancelled` を使う） | 1 人 |

- 中止の出力の形（閉じた CSV・JSON の行数，動画のフレーム数）も同じ照合で比べる．Swift 版の `--import` には中止の経路が
  無い（`VideoImporter.run` の `isCancelled` は常に偽）ので，コードを変えずには測れない．
- 空の編集の .mov は AVMutableMovie が作成時刻を書くので，作り直すとバイトは変わる（デコードした画素は同じ）．
  `make_special.sh` は一度作ったファイルの sha256 を確かめるだけにする．

## 結果

`<データ>/results/<label>/`：`import.json`・`stages.json`・`latency.json`・`startup.json`・`longmem.json`（生の値と各反復），
`special.json`・`ab.json`，`summary.md`（中央値（min–max）の表），`logs/`（各実行の標準出力（時刻付き）・標準エラー，
トレース，sample）．処理した出力は `<データ>/runs/<label>/`（照合の後に動画は消し，JSON / CSV だけ残す）．

## 注意

- CPU 時間は待った子プロセスの rusage．Swift 版ではサイドカー（uv の子の python．アプリが SIGTERM で止める）の分が入らない．
- `prepare` は Swift 版を clean build するので，warning の行の数を毎回比べられる（HEAD の Release で 33 行・一意 16）．
- ライブ遅延の複数人は far5_full を 30 秒流す（listen2 は 5 秒しかなく，先頭へ戻る不連続で秒単位の外れ値が出ていた）．

## 出力の照合

- `--save-ref` の測定で，各ケースの最初の実行（warmup）の JSON / CSV と動画を `<データ>/ref/<py|swift>/<case>/` に保存し，
  残りの反復と比べる（`--add-ref-rep` で後から反復を足せる．far5_full は 2 回）．バイトが毎回同じだったファイルは `deterministic`，違ったファイルは反復間の数値の差の最大
  （`noise_max_abs`）と場所を `manifest.json` に残す．
- 以後の測定：deterministic なファイルはバイト一致（cmp）を求める（違えば `DIFFERENT`）．そうでないファイルは構造
  （キー・行数・数値以外・空欄）が同じで，数値の差が基準の反復の差以内なら `within_noise`，超えれば `exceeds_noise`
  （3 回の反復で見た範囲は狭いので，失敗ではなく目立つ印）．フレーム数（CSV の行数，JSON の配列の長さ）は常に一致を求める．
- 動画（mp4）：デコードしたフレーム数は常に一致を求める．
  - Python 版（OpenCV）：バイト一致（sha256）．基準の反復でバイトまで毎回同じだった．
  - Swift 版（AVAssetWriter / VideoToolbox の H.264）：基準の動画とのフレームごとの PSNR（Y・U・V の平均）の最小が
    45 dB 以上なら合格（判定 `psnr_ok`．画素まで同じなら `same_pixels`，バイトまで同じなら `identical`）．最小の PSNR は
    照合の結果（`video.min_psnr`）に残る．理由：VideoToolbox の符号化はフレームを渡す間隔（タイミング）で結果が変わり，
    描いた画像が同じでも画素が変わる（基準のコードを同じ速さで 2 回流しても 40 フレーム違うことがあった．処理を速くした
    候補では 105 フレームが PSNR 49〜51 dB で違い，差は全体に 1 階調程度の符号化の揺れだった）．しきい値はユーザーの判断で
    45 dB（`compare.SWIFT_VIDEO_MIN_PSNR`）．
  - 照合のやり方（Swift 版か）は基準の `manifest.json` の `meta.impl` で決まる．

## 段階別の内訳（`stages`）

- **Python 版**（`py_stages.py`）：コードは変えず，関数を壁時計の包みに差し替えて `import_video` を動かす．入れ子を除いた
  時間なので合計が全体になる（cProfile と違い Python の部分だけが膨らまない）．段階：読み出し（`VideoCapture.read`），
  縮小・色変換，MediaPipe Holistic，YOLO track，深度推定（Depth Pro 2）と深度の幾何，正規化，指標，描画（録画用と，
  import では使わない表示用），録画（動画の符号化，CSV / JSON），その他．
- **Swift 版**：`hook/sitecustomize.py` を `PYTHONPATH` で読ませ（`ML_BENCH_TRACE=<ファイル>`．アプリは環境変数を
  サイドカーに渡す），サイドカーの要求ごとに「ヘッダを受け取った・画像を受け取り終えた・応答を書いた」時刻を記録する．
  サイドカーの処理時間，パイプの受け取り，Swift 側の時間（応答を書いてから次の要求まで：結果の読み取り・描画・録画・
  次のフレームの読み出しと変換）がわかる．同時に macOS の `sample` でアプリのプロセスを 5 秒標本し，スレッドごとの
  分類（サイドカーの待ち，InferenceImage の変換，AVAssetReader，録画，描画など）を出す．Swift 側のデコードは
  CoreMedia のスレッドで並行に動くため，importer のスレッドの時間には一部しか出ない．

## ファイル

| ファイル | 動く環境 |
|---|---|
| `run.py`，`benchlib.py`，`compare.py` | ハーネス（`bench/.venv`） |
| `py_stages.py`，`py_live.py` | 測る対象の Python 版の環境（`<repo>/python/.venv`．worktree に無ければ本体のもの．`PYTHONPATH` で `<repo>/python` を読ませ，読み込んだ場所を確かめる） |
| `sidecar_probe.py` | サイドカーのコピーの環境（`<データ>/sidecar/.venv`） |
| `hook/sitecustomize.py` | サイドカーの中（`ML_BENCH_TRACE` があるときだけ動く） |
| `py_cancel.py` | 測る対象の Python 版の環境（special の中止のケース） |
| `make_clips.sh`，`make_special.sh` | bash＋ffmpeg（`special_edit.swift` は `swift` で動かす） |
