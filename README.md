# MotionLandmarker

Webカメラの映像から MediaPipe Holistic Landmarker で上半身のランドマークをリアルタイムに抽出し，
映像への重ね描き・動作の波形グラフ表示・録画（CSV / JSON / 動画3種）を行う macOS アプリです．

## Python 単体版（macOS / Windows）

`python/` に，同じ機能を Python だけで実装した版があります（Windows でも動きます）．出力の形式は共通で，互いの録画を再生できます．
セットアップと使い方は [python/README.md](python/README.md) を参照してください．

## 必要なもの

- macOS 26 以降，Xcode 26 以降
- [uv](https://docs.astral.sh/uv/)（`~/.local/bin/uv`，`/opt/homebrew/bin/uv` などに置かれていること）
- 初回起動時はネットワーク接続（Python 依存関係の取得のため）

推論は Swift ではなく Python（mediapipe 0.10 系）で行います．
MediaPipe には macOS 向けの Swift SDK が無いため，アプリが `landmarker/` を
子プロセス（サイドカー）として起動し，パイプでフレームとランドマークをやり取りします．

## 起動方法

### Xcode から

`MotionLandmarker.xcodeproj` を開き，スキーム `MotionLandmarker` を Run します．

### コマンドラインから

リポジトリのルート（`MotionLandmarker.xcodeproj` があるディレクトリ）で実行します．
中にある Swift ソースの `MotionLandmarker/` ディレクトリではありません．

```bash
DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer \
  xcodebuild -project MotionLandmarker.xcodeproj -scheme MotionLandmarker \
  -configuration Debug -derivedDataPath build build
open build/Build/Products/Debug/MotionLandmarker.app
```

Xcode の自動署名（Apple Development 証明書）でビルドされます．
`CODE_SIGN_IDENTITY=-`（ad-hoc 署名）は付けないでください．ad-hoc 署名はビルドのたびに
アプリの識別子が変わるため，一度与えたカメラの許可が次のビルドで効かなくなります（後述）．

### 初回起動時の流れ

1. カメラの使用許可を求めるダイアログが出るので「許可」を押す
2. `landmarker/` が `~/Library/Application Support/MotionLandmarker/landmarker/` へ展開され，`uv sync` が走る（数十秒，要ネットワーク）
3. MediaPipe のモデルが読み込まれ，画面上部の表示が「MediaPipe xx fps」に変われば動作中

### カメラの許可（システム設定での操作）

ダイアログで「許可しない」を押した場合や，映像の代わりに「カメラへのアクセスが許可されていません」と表示される場合は，
次の手順で許可します．

1. Apple メニュー → **システム設定** を開く
2. 左の一覧から **プライバシーとセキュリティ** を選ぶ
3. 右側の **カメラ** をクリックする
4. 一覧の **MotionLandmarker** のスイッチをオンにする（管理者パスワードを求められることがある）
5. **アプリをいったん終了して起動し直す**（許可は起動時にしか読み込まれない）

アプリ内の「システム設定のカメラ項目を開く」ボタンを押すと，3 の画面が直接開きます．

#### スイッチがオンなのに拒否される場合

macOS はカメラの許可を「バンドル ID ＋ アプリの署名」の組で記録します．
署名が変わったアプリ（ad-hoc 署名で再ビルドしたもの，別の Mac でビルドしたもの，
GitHub Releases からダウンロードした版を更新したもの）は，設定画面ではオンに見えても
別のアプリとして扱われ，拒否されます．この場合はターミナルで許可の記録を消してから起動し直します．

```bash
tccutil reset Camera Theta-Akihisa.MotionLandmarker
open /Applications/MotionLandmarker.app   # 起動し直すとダイアログが再度出る
```

Xcode の自動署名でビルドしている限り，署名は安定しているのでこの操作は不要です．

`landmarker.py` / `pyproject.toml` / `uv.lock` を変更すると，次回起動時に展開先が自動で更新されます．

## 画面

| 場所 | 内容 |
|------|------|
| 上部バー | 左から 人数（1人 / 複数人）の切り替え，見せ方（生映像 / skeleton / overlay / 非表示．2×2）の切り替え，顔 / 体（pose）/ 左手 / 右手の表示チェックボックスとミラー（表示だけ左右反転．録画や CSV は変わらない）．中央に Record / Play，右端に 選んで再生… / 動画を処理… / Reveal / 保存先… |
| 映像 | カメラ映像＋ランドマーク．複数人モードでは全体映像（各人の枠と番号つき）と人物ごとのタイル（3人以下は横1列，4〜5人は2×3．いない番号は「未検出」の枠）．映像の下に状態表示とカメラ選択のプルダウン |
| ボタン | Record（⌘R）/ Play（最新の録画を映像エリアで再生．もう一度押すとカメラ映像に戻る）/ 選んで再生…（過去の録画をファイル選択で再生）．再生中と動画処理中はカメラのキャプチャを止めて負荷を下げる（Live に戻すと再開）．再生中は録画全体の波形を出し，赤い線がシークバーと同じ位置を動く．グラフ上でトラックパッドのピンチまたはマウスホイールの上下でカーソル位置を中心に横軸をズーム（最小 0.2 秒），横スクロールで移動，「全体」で戻す．再生位置が表示範囲から外れると範囲が追従する / Reveal（保存先を Finder で開く）/ 動画を処理…（動画ファイルを読み込んで抽出・書き出し・再生）/ 保存先…（出力フォルダを選ぶ） |
| 下段 | 波形グラフ（チェックボックス列との境目を左右にドラッグすると横幅を調整できる）．「上半身」「手腕」の切り替えボタンでモードを選び，グラフ単位・系列単位のチェックボックスで表示 / 非表示を切り替え |

波形のモード：

| モード | グラフ |
|------|------|
| 上半身 | 頭の向き（ヨー・ピッチ・ロール），体の向き（肩のヨー・ロール），手首 x，手首 y，手首 速度 |
| 手腕 | 前腕の角度（肘→手首の向き），手の向き（手首→中指付け根の向き），手の開き（指先〜手首の距離を手のひら長で割った値），手首 速度 |

手腕モードの角度は画面上の向きで，右向きが 0，上向きが +90 です．
手の開きは握った状態でおよそ 1，開いた状態でおよそ 2 になります．左右はいつも同じ色（左が緑，右がオレンジ）です．

角度はランドマークの正規化座標から求めた推定値（度）です．
検出されなかったフレームでは値を出さず，その区間の線は途切れます．
表示のチェックボックスは録画内容には影響しません（録画時は常に全部位を描画します）．

### 画面の拡大 / 縮小

⌘+ で拡大，⌘- で縮小，⌘0 で既定に戻します（7 段階）．文字・ボタン・グラフの高さ・チェックボックス列の幅が連動して変わり，設定は次回起動時も保持されます．

### 1人 / 複数人

| モード | 推論 | 対象 |
|------|------|------|
| 1人 | Holistic Landmarker（1つのモデルで顔・手・体） | 検出した1人 |
| 複数人（分割） | YOLO（yolo11n）で人物の枠を検出・追跡し，人物ごとに切り出して Holistic Landmarker を適用（最大5人）．画面は全体映像と人物ごとの枠を並べたタイル表示（3人以下は横1列，4〜5人は2×3） | 描画は全員．グラフは人物セレクタで選んだ人（既定は1人目）の正規化した指標．face / hand / pose の CSV / JSON は画面中央に最も近い人（枠の中心が画面中央に近い人） |
| 複数人（重複） | 検出は複数人（分割）と同じ．画面は全体映像と，正規化した全員の骨格を 1 つに重ねた図の 2 マス | 重ね合わせの基準はグラフの人物セレクタで選んだ人．グラフと CSV / JSON は複数人（分割）と同じ |

複数人モードでもランドマークの精度と出力形式は1人モードと同じです（33点＋ワールド座標，顔478点，手21点）．
他の人物は半透明で描き，`json/{stem}/{stem}_people.json` に全員分のランドマーク（先頭が中央の人物）も保存します．

- 後ろにいる人（枠の高さが画面の 25% 未満）と信頼度の低い枠（0.4 未満）は検出対象から除きます．
  しきい値は `landmarker/landmarker.py` の `MultiDetector` の定数で変えられます．
- 推論は人数に比例して遅くなります（2人で 10 fps 前後）．
- YOLO の実行には Ultralytics と PyTorch が必要で，初回の `uv sync` で 1 GB 程度の依存関係を取得します．
  YOLO の重み（約 5 MB）は初回の切り替え時に自動でダウンロードされます．
- **Ultralytics は AGPL-3.0 ライセンス**です．研究利用は問題ありませんが，配布・商用利用の際は条件を確認してください．
- モードの設定は次回起動時も保持されます．

複数人（分割）と複数人（重複）は見せ方が違うだけで，検出と録画は同じです．切り替えてもモデルは読み直さず，
録画の再生中も切り替えられます．

#### 複数人での正規化と重ね合わせ

人どうしの動きを比べられるよう，複数人モードでは人物ごとに姿勢を正規化します（`python/motionlandmarker/normalize.py`
の冒頭に手順の詳細．Swift 版は `PoseNormalizer.swift`）．

1. 両肩の中点を原点にする
2. 両肩の線がカメラと平行になるよう体の向き（ヨー）を戻し，肩の線が水平になるよう傾き（ロール）を戻す
   （体の 3 次元座標は MediaPipe のワールド座標を使う）
3. 肩幅を 1 として割る（Skobov & Lepage, LREC 2020 の "base body distance"）
4. 手は手首に，顔は両耳の中点に付け直す（頭の向きは人どうしの違いとして残す）

- **グラフ**：複数人モードの人物ごとの指標のうち，手首 x / y / 速度（肩幅単位），前腕の角度，手の向きは正規化した座標から計算します．
  頭と体の向きは正規化すると消えるので元の座標から計算します．1 人モードと metrics CSV は従来どおりです
- **重ね合わせ（複数人（重複））**：基準の人を太く，他の人を半透明で重ねます．他の人は上腕・前腕・手のひら・顔の幅を基準の人に
  そろえ（向きだけを残す），体格の違いではなく関節の角度の違いが見えるようにしています．基準の人から肩幅の 15% 以上離れた
  肘・手首・人差し指・鼻に輪を付け，骨の向きの差が 15° 以上の部位を図の下に表示します
- 深度推定（Depth Pro 2）を使うと，人どうしが重なったときの切り出しが改善し，カメラからの距離と肩幅（m）がわかります（次の節）
- `{stem}_people.json` の各人物には，正規化に使うワールド座標（`"world"`）も保存します．`"world"` の無い以前の録画では，
  体の向きを画像の奥行きで代用するため，向きの補正が粗くなります

参考：V. Skobov, Y. Lepage, "Video-to-HamNoSys Automated Annotation System", LREC 2020 SignLang Workshop
（[論文](https://aclanthology.org/2020.signlang-1.34/)），[mp2signal](https://github.com/vskobov/mp2signal)（同じ著者の実装．
AGPL-3.0 のためコードは使わず，手法だけを参考にしています）．

#### 複数人モードの既知の制約（検証が不十分な点）

複数人モードは，2本の1人用動画を横に並べた合成動画でしか動作確認していません．
実際に複数人を撮影した映像では次の問題が残っている可能性があります．

- **人同士の重なり**：枠が重なると切り出し画像に他の人の体が入り，Holistic が別の人の手や顔を拾うことがある
- **「中央の人」の入れ替わり**：毎フレーム枠の中心で選び直すため，2人が画面中央から同じくらいの距離にいるとグラフの対象が入れ替わる
- **一時的な見失い**：YOLO が枠を見失うと追跡 ID が変わり，その人の Holistic が作り直されて数フレーム途切れる
- **切り出しの解像度**：人が小さく写ると切り出し後の画素が少なく，手や顔の精度が1人モードより落ちる
- **速度**：人数に比例して遅くなる（2人で 10 fps 前後）

複数人で撮影した映像での検証結果に応じて，追跡 ID による対象の固定，しきい値の調整，切り出し余白の見直しを行う予定です．

### 深度推定（任意・研究用）

Apple の深度推定モデル [Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2)（画素ごとのカメラからの距離を
メートルで推定する）を，すべてのモード（1人 / 複数人（分割）/ 複数人（重複））の補助に使えます．既定はオフで，
上部バーの人数の下にある「深度（研究用）」でオンにします．Swift 版と Python 版で同じ処理です（Swift 版は推論のサイドカー
`landmarker/depth_assist.py` で行う）．

- **距離と肩幅（全モード）**：両肩とその下の胸の範囲に平面を当てはめ，カメラからの距離と肩幅（m）を求めます．
  1人モードは映像の隅に「距離 1.1 m・肩幅 0.39 m」，複数人モードは人物タイルと全体映像の枠に「1人目 3.1 m」と表示します．
  記録は，1人モードは `json/{stem}/{stem}_depth.json`（フレームごとの `distance_m` / `shoulder_m`．深度推定を使ったときだけ），
  複数人モードは `{stem}_people.json` の各人物の `"distance_m"` / `"shoulder_m"` です．録画の再生でも表示します
- **深度の画像（1人モード）**：映像エリアを 2 マスにし，映像の右に深度の画像を出します（近いほど赤・黄，遠いほど青．
  見出しに「深度（近 1.0 m・遠 2.2 m）」）．ライブと動画の処理中だけで，録画の再生では深度マップが残っていないので出しません
- **人物ごとの切り出し（複数人モード）**：他の人の枠の中で，手前で重なっている別の人と，その人より奥の画素を塗りつぶしてから
  Holistic に渡し，別の人の顔や手を拾うのを減らします（重なりの多い録画で他の人の顔 43 → 0）
- 1人モードで「本人より奥の画素を塗る」ことも試しましたが，遠くに人が並ぶ録画で Holistic が奥の人を拾うようになり
  手の検出がほぼ半分になったため，使っていません
- 胸の平面から求めた体の向きはワールド座標より揺れが大きかったため，正規化には使っていません
- 推定は M5 の Mac で 1 枚 50〜250 ms です．カメラ映像では別のスレッドで間引いて推定し（1人モードは 0.5 秒ごと，
  複数人モードは重なりがあれば 0.5 秒・なければ 3 秒ごと），動画の処理では毎フレーム推定します．
  測定値は `python/README.md` の「深度推定」を見てください

**入れ方と禁止**：学習済みの重みは Apple Machine Learning Research Model License で，**非営利の研究目的に限って**使えます．
重みはリポジトリにも .app にも含めず，初回の推定時にダウンロードされます．
"Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model License Agreement."

- Swift 版：依存関係（depth_pro_2）は既定では入りません．「深度（研究用）」を初めてオンにしたときに，サイドカーの環境へ
  `uv sync --extra depth` で入れます
- Python 版：`uv sync --extra multi --extra depth` で入れます（入れなければ「深度（研究用）」は押せません）
- 環境全体で禁止：環境変数 `ML_DEPTH=off`（`0` / `false` / `no` も可）．Swift 版は Finder から起動すると環境変数が渡らないので，
  `defaults write Theta-Akihisa.MotionLandmarker depthDisabled -bool true` でも禁止できます．禁止中は「深度（研究用）」が押せず，
  前回オンでもオフで起動し，動画の処理でも使いません

## 録画

Record で保存先フォルダに書き出します．既定は `~/Documents/MotionLandmarker/results_data/` で，
「保存先…」ボタンで任意のフォルダに変更できます（設定は次回起動時も保持されます．
ボタン列の下に現在の保存先が表示され，「既定に戻す」で元に戻せます）．
ファイル名は `live_{日時}` で，配置と列構成は video2landmark のバッチ処理と同じです．

```
results_data/
├── csv/live_20260903_120000/live_20260903_120000_{face,hand,pose,metrics}.csv
├── json/live_20260903_120000/live_20260903_120000_{face,hand,pose}.json
├── video_raw/live_20260903_120000_raw.mp4             （生映像）
├── video_overlay/live_20260903_120000_overlay.mp4     （映像＋ランドマーク）
└── video_skeleton/live_20260903_120000_skeleton.mp4   （ランドマークのみ）
```

`{stem}_metrics.csv` はグラフ用の指標（頭・体の向き，手首の位置・速度，前腕の角度など）で，
再生時に波形を出すために使います．列名は指標の識別子で，値が無いフレームは空欄です．

3 本の動画はどれも推論を通ったフレームだけで構成され，フレームと時刻は互いに一致します．
このため動画のフレーム数と CSV / JSON の行数も通常一致します．
録画中にアプリを終了した場合も，書き出しが終わってから終了します．

動画では pose の手首（15, 16）とその先（17〜22）を描かず，前腕は pose の肘から hand の手首へ引きます．
hand が検出されなかった側は前腕を描きません（video2landmark と同じ規則）．
CSV / JSON には pose の 33 点すべてが記録されます．

推論には幅 640px に縮小した JPEG を渡しているため，同じ映像をバッチ処理した結果とはわずかに異なります．

## 動画ファイルを処理する

「動画を処理…」で動画ファイルを選ぶと，カメラを一時停止して，カメラと同じ流れで全フレームを推論・描画し，
保存先に録画と同じ構成（`csv` / `json` / `video_raw` / `video_overlay` / `video_skeleton`）で書き出します．
ファイル名（stem）は動画のファイル名です．同名の出力があれば上書きします．
処理中は映像エリアに進み具合が出て，映像とグラフも処理中のフレームに合わせて更新されます．
完了すると生成した overlay 動画と波形の再生に自動で切り替わります．「中止」で途中でやめられます（途中までの出力は残ります）．

先頭の 1 フレームは出力に含めません（録画サイズを決めるために使います）．

## 動画ファイルで検証する

カメラを使わずに，推論→描画→CSV / JSON / 動画3種の書き出しまでをアプリ本体と同じ経路で確認できます．

```bash
build/Build/Products/Debug/MotionLandmarker.app/Contents/MacOS/MotionLandmarker \
  --check <動画ファイル> "$PWD/landmarker" /tmp/sg_check
```

送受信したフレーム数，検出数，出力先が表示されます．
第2引数はサイドカーのディレクトリ（リポジトリ内の `landmarker/` を直接使う），第3引数は出力先です．

`landmarker/` で手動で `uv sync` を実行すると，以前の版で入った `opencv-python` / `opencv-python-headless` を
取り除く際に共有している `cv2/` のファイルまで消え，`import cv2` が失敗することがあります．
その場合は `--check` / `--import` を一度実行するか（アプリと同じ方法で直します），
`uv sync --reinstall-package opencv-contrib-python` を実行してください．

## 配布

### 配布用の .app をビルドする

```bash
scripts/release.sh
```

Release 構成でビルドし，カメラのエンタイトルメントを付けて署名し直したうえで
`dist/MotionLandmarker-<版数>.zip` を作ります．版数は Xcode の `MARKETING_VERSION` です．

- 署名は既定で ad-hoc です．Developer ID で署名する場合は証明書の名前を指定します．

  ```bash
  SIGN_IDENTITY="Developer ID Application: ..." scripts/release.sh
  ```

- Xcode が `/Applications/Xcode.app` 以外にある場合は `DEVELOPER_DIR` を指定します．
- 公証（notarization）は行いません．

### GitHub Releases で公開する

`v` で始まるタグを push すると，GitHub Actions（`.github/workflows/release.yml`，macOS 26 ランナー）が
`scripts/release.sh` を実行し，できた zip を GitHub Releases に添付します．

版数は次の 4 か所を同じ値（例：`1.2.3`）にそろえます．タグ名（`v` を除く）は zip のファイル名にだけ使われ，
これらの版数は自動では変わらないので，タグを打つ前に更新してコミットしてください．

| 対象 | 場所 |
|---|---|
| Swift 版のアプリ | Xcode の `MARKETING_VERSION`（`MotionLandmarker.xcodeproj/project.pbxproj` の 2 か所） |
| サイドカー | `landmarker/pyproject.toml` の `version` |
| Python 単体版 | `python/pyproject.toml` の `version` と `python/motionlandmarker/__init__.py` の `__version__` |

`pyproject.toml` を変えたら，それぞれのディレクトリで `uv lock` を実行して `uv.lock` も更新します
（依存関係の版は変わらず，本体の版数の行だけが変わります）．

```bash
git tag v1.2.3
```

```bash
git push origin v1.2.3
```

### 配布版のインストール（利用者向け）

1. zip を展開し，`MotionLandmarker.app` を `/Applications` などへ置く
2. [uv](https://docs.astral.sh/uv/) をインストールする（未導入の場合）

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

3. 初回は macOS（Gatekeeper）に止められるので，「[初回起動で止められる場合](#初回起動で止められる場合gatekeeper)」の手順で許可する
4. 初回起動時に Python 依存関係の取得と MediaPipe モデルのダウンロードが走る（要ネットワーク）
5. カメラの許可ダイアログで「許可」を押す．拒否した場合は「[カメラの許可](#カメラの許可システム設定での操作)」を参照
6. 以前の版から更新した場合は署名が変わるため，カメラが拒否されることがある．
   「[スイッチがオンなのに拒否される場合](#スイッチがオンなのに拒否される場合)」の `tccutil reset` を実行して起動し直す

#### 初回起動で止められる場合（Gatekeeper）

配布版は Apple の公証（notarization）を受けていない ad-hoc 署名のため，ダウンロードした版を初めて開くと
macOS に止められます．**macOS 15 以降では，以前の「右クリック →『開く』」では開けません．**
次のどちらかの方法で許可してください．

**方法 A：システム設定から許可する**

1. `MotionLandmarker.app` をダブルクリックする．開けない旨のダイアログが出たら「完了」を押す
   （「ゴミ箱に入れる」は押さない）
2. Apple メニュー → **システム設定** → **プライバシーとセキュリティ** を開く
3. 右側を一番下までスクロールし，「セキュリティ」の欄に出ている
   「"MotionLandmarker" は…ブロックされました」という表示の横の **「このまま開く」** を押す
   - この表示は，アプリを開こうとしてから 1 時間ほどしか出ません．見当たらなければ 1 からやり直してください
4. 管理者のパスワード（または Touch ID）を求められたら入力する
5. もう一度確認のダイアログが出るので **「このまま開く」** を押す

**方法 B：ターミナルで隔離属性を外す**

```bash
xattr -dr com.apple.quarantine /Applications/MotionLandmarker.app
```

`/Applications` 以外に置いた場合は，パスをその場所に置き換えてください．実行後はダブルクリックで開けます．

どちらの方法でも，一度許可すれば次からは普通に開けます．新しい版をダウンロードして置き換えたときは，もう一度同じ操作が必要です．

## ディレクトリ

| パス | 内容 |
|------|------|
| `MotionLandmarker/` | Swift ソース |
| `landmarker/` | Python サイドカー（`landmarker.py`，`pyproject.toml`，`uv.lock`，`models/`） |
| `landmarker/depth_assist.py` | サイドカーの深度推定（Depth Pro 2．任意・研究用）．Python 版 `python/motionlandmarker/depth.py` と同じ処理 |
| `landmarker/models/holistic_landmarker.task` | MediaPipe のモデル．無ければ初回起動時にダウンロードされる |
| `design/icon/` | アプリアイコンの元データ（`AppIcon.svg`，Windows 用の `AppIcon-windows.svg`，Icon Composer 用の背景と線の層） |
| `scripts/release.sh` | 配布用 .app のビルドと zip 化 |
| `scripts/make_normalize_fixture.py` | 複数人の正規化の照合用データ（`fixtures/normalize_cases.json`）を Python 版から作る．Swift 版は `--selftest --normalize-fixture` で同じ結果になるかを確かめる |
| `.github/workflows/release.yml` | タグの push で GitHub Releases に公開する |
