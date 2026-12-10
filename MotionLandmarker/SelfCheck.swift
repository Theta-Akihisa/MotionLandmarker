//
//  SelfCheck.swift
//  MotionLandmarker
//
//  `MotionLandmarker --check <動画> [サイドカーdir] [出力先]`
//  カメラの代わりに動画ファイルのフレームをアプリ本体と同じ LandmarkPipeline に流し，
//  CSV / JSON / raw / overlay / skeleton を書き出す。GUI もカメラも使わずにパイプライン全体を検証する。
//  サイドカーは指定ディレクトリ（既定は実行ファイルからみた ../../../../landmarker）を uv run で直接使う。
//  `MotionLandmarker --selftest` はサイドカーもカメラも使わず，純粋なロジック（タイルの並べ方，
//  人物番号の割り当て，people.json の読み込みと古い形式へのフォールバック）だけを確かめる。
//  `--selftest --normalize-fixture <fixtures/normalize_cases.json>` を付けると，複数人モードの正規化（PoseNormalizer）と
//  人物ごとの指標が Python 版（scripts/make_normalize_fixture.py が書く期待値）と許容誤差内で一致するかも確かめる。
//  深度推定の Swift 側の計算（禁止スイッチ・記録の読み書き・表示の文言）も確かめる。塗りつぶしと胸の平面はサイドカー側で
//  `uv run python depth_assist.py --selftest`（landmarker/ で．depth_pro_2 は不要）。
//  `--import` は環境変数 ML_IMPORT_DEPTH=1 で深度推定を使って処理する（ML_PERSON_MODE=2 で複数人）。
//

import AVFoundation
import QuartzCore
import Foundation
import ImageIO
import UniformTypeIdentifiers

nonisolated enum SelfCheck {
    /// 再生のタイル表示と同じ方法（AVPlayerItemVideoOutput）で，再生中・一時停止してシーク後に
    /// フレームを取り出せるかを確かめる（画面は使わない。AVPlayerLayer も付けない）
    private static func checkVideoOutput(_ url: URL) -> String {
        let player = AVPlayer(url: url)
        guard let item = player.currentItem else { return "no item" }
        let output = AVPlayerItemVideoOutput(pixelBufferAttributes: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
        ])
        item.add(output)
        func pull(for seconds: Double) -> (count: Int, last: Double) {
            var count = 0, last = -1.0
            let end = Date().addingTimeInterval(seconds)
            while Date() < end {
                RunLoop.main.run(until: Date().addingTimeInterval(1.0 / 60))
                let t = output.itemTime(forHostTime: CACurrentMediaTime())
                guard output.hasNewPixelBuffer(forItemTime: t) else { continue }
                var shown = CMTime.zero
                if let pb = output.copyPixelBuffer(forItemTime: t, itemTimeForDisplay: &shown),
                   FrameEncoder.cgImage(from: pb) != nil {
                    count += 1
                    last = shown.seconds
                }
            }
            return (count, last)
        }
        player.play()
        let playing = pull(for: 1.5)
        player.pause()
        player.seek(to: CMTime(seconds: 0.5, preferredTimescale: 600), toleranceBefore: .zero, toleranceAfter: .zero)
        let paused = pull(for: 1.0)
        return "playing frames=\(playing.count) / paused+seek(0.5s) frames=\(paused.count) at \(String(format: "%.3f", paused.last))s"
    }

    /// `--selftest [録画の動画...]`：純粋なロジックのチェック。失敗があれば 1 を返す。
    /// 動画を渡すと，その録画の people.json から復元した人物の番号・枠の有無を表示する（古い録画は「番号なし」）
    static func runLogicTests(arguments: [String] = []) -> Int32 {
        // `--normalize-fixture <path>`：正規化の照合用データ（Python 版で生成）。録画の動画の一覧からは除く
        var fixturePath: String?
        var rest = arguments
        if let j = rest.firstIndex(of: "--normalize-fixture") {
            fixturePath = j + 1 < rest.count ? rest[j + 1] : ""
            rest.removeSubrange(j..<min(j + 2, rest.count))
        }
        if let i = rest.firstIndex(of: "--selftest") {
            for path in rest.dropFirst(i + 1) {
                let url = URL(fileURLWithPath: path)
                if let t = PeopleTrack.load(forVideo: url) {
                    let shown = t.boxes.map(PersonTiles.personTileCount)
                    print("people: \(url.lastPathComponent) frames=\(t.timestamps.count) slots=\(t.slots) "
                          + "tiles(min/max)=\(shown.min() ?? 0)/\(shown.max() ?? 0) "
                          + "samples=\(t.slots.map { s in t.timelines[s]!.values[.bodyRoll]!.compactMap { $0 }.count })")
                    print("video output: \(checkVideoOutput(url))")
                } else {
                    print("people: \(url.lastPathComponent) 番号なし（従来の 1 枚表示）")
                }
            }
        }
        var failures = 0
        func check(_ ok: Bool, _ what: String) {
            print("\(ok ? "ok  " : "FAIL") \(what)")
            if !ok { failures += 1 }
        }

        // タイルの並べ方：合計 = 1 + 人数。4 以下は横 1 列，5〜6 は 2×3（左上が全体，5 人目が右下）
        let expected: [(Int, Int)] = [(1, 1), (1, 2), (1, 3), (1, 4), (2, 3), (2, 3)]
        for n in 0...5 {
            let g = PersonTiles.grid(personCount: n)
            check(g.rows == expected[n].0 && g.columns == expected[n].1, "grid(\(n) 人) = \(g.rows)×\(g.columns)")
        }
        check(PersonTiles.grid(personCount: 9) == (2, 3), "grid(上限超え) は 2×3")
        check(PersonTiles.cell(index: 0, personCount: 5) == (0, 0), "5 人：全体映像は左上")
        check(PersonTiles.cell(index: 5, personCount: 5) == (1, 2), "5 人：5 人目は右下")
        check(PersonTiles.cell(index: 3, personCount: 3) == (0, 3), "3 人：3 人目は右端")
        check(PersonTiles.cell(index: 3, personCount: 4) == (1, 0), "4 人：3 人目は 2 行目の左")
        checkTileCrop(check)

        // 人物タイルの数は見えている番号の最大値（空いた番号の枠を残す）
        let r0 = CGRect(x: 0.1, y: 0.1, width: 0.1, height: 0.1)
        check(PersonTiles.personTileCount([]) == 0, "0 人：全体映像のみ")
        check(PersonTiles.personTileCount([PersonBox(slot: 1, bbox: r0, detected: true),
                                           PersonBox(slot: 3, bbox: r0, detected: true)]) == 3,
              "1 人目と 3 人目 → 人物タイル 3 枚（2 人目は空き）")
        check(PersonTiles.grid(personCount: PersonTiles.personTileCount([PersonBox(slot: 4, bbox: r0, detected: true)])) == (2, 3),
              "4 人目だけ → 5 タイルなので 2×3")

        // 人物番号の割り当て
        let box = { (x: Double) in CGRect(x: x, y: 0.2, width: 0.1, height: 0.5) }
        var a = PersonSlotAssigner()
        check(a.assign([(10, box(0.1)), (20, box(0.5))], timestampMs: 0) == [1, 2], "新しい追跡 ID は小さい番号から")
        check(a.assign([(20, box(0.5)), (10, box(0.1))], timestampMs: 33) == [2, 1], "並びが変わっても同じ番号")
        check(a.assign([(20, box(0.5))], timestampMs: 66) == [2], "1 人消えても番号は変わらない")
        check(a.assign([(20, box(0.5)), (30, box(0.8))], timestampMs: 100) == [2, 3], "消えた人の番号は予約中で他人に渡さない")
        check(a.assign([(10, box(0.1)), (20, box(0.5)), (30, box(0.8))], timestampMs: 500) == [1, 2, 3], "戻ってきた人は元の番号")
        check(a.assign([(nil, box(0.51)), (30, box(0.8))], timestampMs: 533) == [2, 3], "追跡 ID が無い人は枠の重なりで当てる")
        check(a.assign([(40, box(0.3))], timestampMs: 5000) == [1], "予約期間を過ぎた番号は空きに戻る")
        var full = PersonSlotAssigner()
        _ = full.assign((1...5).map { (Int?($0), Optional(box(Double($0) * 0.15))) }, timestampMs: 0)
        _ = full.assign([(1, box(0.15)), (2, box(0.3)), (3, box(0.45)), (5, box(0.75))], timestampMs: 100)
        check(full.assign([(1, box(0.15)), (2, box(0.3)), (3, box(0.45)), (5, box(0.75)), (6, box(0.6))],
                          timestampMs: 200) == [1, 2, 3, 5, 4], "空きが無いときだけ最も長く見えていない番号を回す")
        // 同じ時刻で並んだら先に番号を受け取った方を回す（Python 版の dict の挿入順と同じ。実行ごとに変わらない）
        var tie = PersonSlotAssigner()
        _ = tie.assign((1...5).map { (Int?($0), Optional(box(Double($0) * 0.15))) }, timestampMs: 0)
        _ = tie.assign([(1, box(0.15)), (2, box(0.3)), (4, box(0.6)), (5, box(0.75))], timestampMs: 2900)
        check(tie.assign([(1, box(0.15)), (2, box(0.3)), (4, box(0.6)), (5, box(0.75)), (7, box(0.45))],
                         timestampMs: 3200) == [1, 2, 4, 5, 3], "予約期間を過ぎた番号 3 を新しい人に渡す")
        _ = tie.assign([(1, box(0.15)), (2, box(0.3)), (4, box(0.6))], timestampMs: 3300)
        check(tie.assign([(1, box(0.15)), (2, box(0.3)), (4, box(0.6)), (8, box(0.9))], timestampMs: 3400) == [1, 2, 4, 5],
              "最後に見えた時刻が同じなら先に番号を受け取った方（5）を回す")
        var back = PersonSlotAssigner()
        _ = back.assign([(7, box(0.1))], timestampMs: 1000)
        check(back.assign([(8, box(0.1))], timestampMs: 10) == [1], "時刻が戻ったら割り当てをやり直す")

        // 保持：1 フレームの検出漏れでは枠が消えない
        var hold = PersonHold()
        _ = hold.update([(1, box(0.1)), (2, box(0.5))], timestampMs: 0)
        let held = hold.update([(1, box(0.1))], timestampMs: 33)
        check(held.map(\.slot) == [1, 2] && held[1].detected == false, "検出漏れの人は直前の枠を残す")
        check(hold.update([(1, box(0.1))], timestampMs: 2000).map(\.slot) == [1], "保持時間を過ぎたら消す")

        // people.json：番号付きの形式と古い形式。
        // 人物ごとの指標は正規化した座標から出すため（両肩が取れないと出ない），pose には肩幅のある姿勢を入れる
        func person(_ slot: Int?, _ x: Double, world: Bool = false) -> [String: Any] {
            let pose: [[String: Any]] = (0..<LandmarkFrame.poseCount).map { i in
                let dx = i == 11 ? 0.03 : (i == 12 ? -0.03 : 0)
                return ["x": x + dx, "y": 0.4, "z": 0.0, "visibility": 1.0]
            }
            var d: [String: Any] = ["pose": pose, "face": NSNull(), "left": NSNull(),
                                    "right": (0..<21).map { i in ["x": x + 0.001 * Double(i), "y": 0.5, "z": 0.0] }]
            if let slot { d["slot"] = slot; d["bbox"] = [x, 0.2, 0.1, 0.5] }
            if world {
                // 本人の左肩（11）が奥へ下がった姿勢（体のヨーが出る）
                d["world"] = (0..<LandmarkFrame.poseCount).map { i -> [String: Any] in
                    i == 11 ? ["x": 0.15, "y": -0.4, "z": 0.1] : (i == 12 ? ["x": -0.15, "y": -0.4, "z": -0.1]
                                                                  : ["x": 0.0, "y": 0.0, "z": 0.0])
                }
            }
            return d
        }
        let newRows: [[String: Any]] = [
            ["frame": 0, "timestamp_ms": 1000, "people": [person(1, 0.1), person(2, 0.5)]],
            ["frame": 1, "timestamp_ms": 1033, "people": [person(2, 0.52)]],
            ["frame": 2, "timestamp_ms": 1066, "people": [person(2, 0.54, world: true), person(3, 0.8)]],
        ]
        let oldRows: [[String: Any]] = [["frame": 0, "timestamp_ms": 0, "people": [person(nil, 0.1)]]]
        if let data = try? JSONSerialization.data(withJSONObject: newRows), let t = PeopleTrack.parse(data) {
            check(t.slots == [1, 2, 3], "people.json：出てくる番号")
            check(t.timelines.values.allSatisfy { $0.values[.rightWristX]?.count == 3 }, "人物ごとの時系列はフレーム数と同じ長さ")
            check(t.timelines[1]?.values[.rightWristX]?[1] == nil, "いないフレームは欠損")
            check(t.timelines[3]?.values[.rightWristX]?[0] == nil && t.timelines[3]?.values[.rightWristX]?[2] != nil,
                  "途中から現れた人は前を欠損で埋める")
            check(t.boxes(atVideoTime: 0.04).map(\.slot) == [1, 2], "再生位置 0.04 秒は 2 フレーム目（1 人目は保持）")
            check(t.boxes(atVideoTime: 10).map(\.slot) == [1, 2, 3], "末尾より後は最終フレーム")
            check(t.timelines[2]?.values[.bodyYaw]?[2] != nil && t.timelines[2]?.values[.bodyYaw]?[1] == nil,
                  "people.json の world があれば人物ごとの体のヨーを出す（無い古い録画は出ない）")
            // 正規化した手首 x：両肩の中点が原点，肩幅 = 1（手首は x + 0 → 肩の中点と同じ位置で 0）
            check(t.timelines[1]?.values[.rightWristX]?[0].map { abs($0) < 1e-4 } ?? false,
                  "人物ごとの手首 x は正規化した座標（肩幅単位．両肩の中点が 0）")
            check(t.normalized.count == 3 && t.normalized(atVideoTime: 0.07).keys.sorted() == [2, 3],
                  "重ね合わせ用に各フレームの正規化した骨格を持つ")
            if let ov = SkeletonRenderer.overlayView(norms: t.normalized(atVideoTime: 0.07), reference: 9,
                                                      canvasAspect: 1.5) {
                check(ov.image.height == SkeletonRenderer.overlayHeight && ov.image.width == 720
                      && ov.reference == 2 && ov.notes.map(\.slot) == [3],
                      "重ね合わせ：高さ固定・幅は縦横比から，基準がいなければ番号の最小の人，メモは基準以外の人")
            } else {
                check(false, "重ね合わせの画像を作れない")
            }
        } else {
            check(false, "people.json（番号付き）を読めない")
        }
        if let data = try? JSONSerialization.data(withJSONObject: oldRows) {
            check(PeopleTrack.parse(data) == nil, "番号の無い古い people.json はタイル表示しない（nil）")
        }
        checkPeopleLines(newRows, check)
        // 再生の世代：開き直したら前の世代の非同期の更新は反映しない
        var generation = PlaybackGeneration()
        let g1 = generation.next()
        let g2 = generation.next()
        check(g1 != g2 && !generation.isCurrent(g1) && generation.isCurrent(g2), "再生：前の世代の非同期の更新は反映しない")
        // 録画の書き出し：番号と枠があるときだけ slot / bbox を書く
        var frame = LandmarkFrame.empty(timestampMs: 0)
        frame.pose = (0..<LandmarkFrame.poseCount).map { _ in Landmark(x: 0.5, y: 0.5, z: 0) }
        frame.poseWorld = (0..<LandmarkFrame.poseCount).map { _ in Landmark(x: 0.1, y: 0.2, z: 0.3) }
        frame.slot = 2
        frame.bbox = CGRect(x: 0.1, y: 0.2, width: 0.3, height: 0.4)
        var rows: [[String: Any]] = []
        LandmarkJSON.appendPeople(frameIndex: 0, frame: frame, into: &rows)
        let p0 = (rows.first?["people"] as? [[String: Any]])?.first
        check(p0?["slot"] as? Int == 2 && (p0?["bbox"] as? [Double])?.count == 4, "people.json に slot / bbox を書く")
        check((p0?["world"] as? [[String: Double]])?.count == LandmarkFrame.poseCount
              && (p0?["world"] as? [[String: Double]])?.first?["z"] == 0.3, "people.json に world（pose のワールド座標）を書く")

        // 正規化の基本：正面向きで肩が傾いていても，両肩は (±0.5, 0) に来る（左肩 11 が +x）
        var tilted = LandmarkFrame.empty(timestampMs: 0)
        tilted.pose = (0..<LandmarkFrame.poseCount).map { i in
            i == 11 ? Landmark(x: 0.6, y: 0.45, z: 0) : (i == 12 ? Landmark(x: 0.4, y: 0.35, z: 0) : Landmark(x: 0.5, y: 0.6, z: 0))
        }
        if let n = PoseNormalizer.normalize(tilted, aspect: 16.0 / 9.0) {
            let l = n.pose[11], r = n.pose[12]
            check(abs(l.x - 0.5) < 1e-9 && abs(l.y) < 1e-9 && abs(r.x + 0.5) < 1e-9 && abs(r.y) < 1e-9,
                  "正規化：両肩の中点が原点，肩が水平，肩幅 = 1")
        } else {
            check(false, "正規化：肩の取れる姿勢を正規化できない")
        }
        check(PoseNormalizer.normalize(LandmarkFrame.empty(timestampMs: 0), aspect: 1) == nil, "正規化：pose が無ければ nil")
        check(abs(PoseNormalizer.foldDegrees(-350) - 10) < 1e-9 && abs(PoseNormalizer.foldDegrees(190) - 170) < 1e-9,
              "角度の差は ±180° に折り返して絶対値")
        let wristX = MetricChart.all.first { $0.id == "wristX" }!
        check(wristX.yRange(normalized: false) == 0...1 && wristX.yRange(normalized: true) == -3...3
              && wristX.title(normalized: true) == "手首 x [肩幅]", "正規化した指標のグラフは縦軸範囲と見出しを切り替える")

        if let fixturePath { checkNormalizeFixture(fixturePath, check) }
        checkDepth(check)
        checkSidecarReplies(check)
        checkInferenceImage(check)
        checkStreamingJSON(check)
        checkRecorderOutput(check)

        print(failures == 0 ? "all logic checks passed" : "\(failures) check(s) failed")
        return failures == 0 ? 0 : 1
    }

    /// 動画ファイルのフレームの推論用の画像（InferenceImage）：色空間の判定，BT.601 の変換，面積で平均する縮小，BMP。
    /// 期待値は Python 版の OpenCV（cv2.VideoCapture（FFmpeg 7.1 の swscale）・cv2.resize の INTER_AREA）で求めた値。
    /// opencv-python 5.0.0.93（cv2 5.0.0，avcodec 61.19.101 / swscale 8.3.100）で測り，Python 版の
    /// opencv-contrib-python-headless 4.14.0.94（cv2 4.14.0，同じ FFmpeg）でも同じ値になることを確かめた
    /// （cv2 5.1.0（swscale 10.1.102）は YCbCr → RGB の値が違う）
    private static func checkInferenceImage(_ check: (Bool, String) -> Void) {
        let tagged: [String: Any] = [kCVImageBufferYCbCrMatrixKey as String: kCVImageBufferYCbCrMatrix_ITU_R_709_2 as String]
        check(InferenceImage.usesBT601(formatExtensions: nil) && InferenceImage.usesBT601(formatExtensions: [:])
              && !InferenceImage.usesBT601(formatExtensions: tagged),
              "推論用の画像：色空間の情報（YCbCr の係数）が無い動画だけ BT.601 で RGB にする")
        check(InferenceImage.yuvPixelFormat(formatExtensions: [kCMFormatDescriptionExtension_FullRangeVideo as String: true])
              == kCVPixelFormatType_420YpCbCr8PlanarFullRange
              && InferenceImage.yuvPixelFormat(formatExtensions: nil) == kCVPixelFormatType_420YpCbCr8Planar,
              "推論用の画像：YCbCr は 3 面で受け取る（フル レンジの動画は f420，それ以外は y420）")
        check(InferenceImage.scaledHeight(width: 1280, height: 720, to: 640) == 360
              && InferenceImage.scaledHeight(width: 1000, height: 563, to: 640) == 360
              && InferenceImage.scaledHeight(width: 1542, height: 868, to: 640) == 360,
              "推論用の画像：縮小後の高さは四捨五入（Python 版と同じ）")

        // BMP（24 bit，下から上）を読む：(幅, 高さ, 画素（上の行から．B, G, R）)。ImageIO でも読めること
        func pixels(_ p: InferencePayload?) -> (Int, Int, [[UInt8]])? {
            guard let p, p.data.count >= 54, p.data[0] == 0x42, p.data[1] == 0x4d,
                  let src = CGImageSourceCreateWithData(p.data as CFData, nil),
                  let img = CGImageSourceCreateImageAtIndex(src, 0, nil), img.width == p.width, img.height == p.height
            else { return nil }
            let bytes = [UInt8](p.data), stride = (p.width * 3 + 3) & ~3
            let rows = (0..<p.height).map { y -> [UInt8] in
                let start = 54 + (p.height - 1 - y) * stride
                return Array(bytes[start..<start + p.width * 3])
            }
            return (p.width, p.height, rows)
        }
        // BT.601（limited range）：2×2 ごとに同じ色差（最近傍）。左の 2 列は無彩色，右の 2 列は Cb = 90，Cr = 240
        let luma: [UInt8] = [235, 16, 81, 128, 200, 50, 81, 128]
        let cbs: [UInt8] = [128, 90], crs: [UInt8] = [128, 240]
        let yuv = luma.withUnsafeBufferPointer { l in
            cbs.withUnsafeBufferPointer { cb in
                crs.withUnsafeBufferPointer { cr in
                    pixels(InferenceImage.payload(luma: l.baseAddress!, lumaRowBytes: 4, cb: cb.baseAddress!, cr: cr.baseAddress!,
                                                  chromaRowBytes: 2, width: 4, height: 2, fullRange: false, outWidth: 4))
                }
            }
        }
        let expected601: [[UInt8]] = [[253, 253, 253, 0, 0, 0, 0, 0, 252, 52, 53, 255],
                                      [212, 212, 212, 38, 38, 38, 0, 0, 252, 52, 53, 255]]
        check(yuv?.0 == 4 && yuv?.1 == 2 && yuv?.2 == expected601,
              "推論用の画像：YCbCr を BT.601（limited range）で swscale の変換表を使って RGB にする（cv2.VideoCapture と同じ値．"
              + "BT.709 なら右下は 50, 79, 255）")
        let t = InferenceImage.swscaleLimited
        check(t.bgr(y: 32, cb: 128, cr: 128) == (17, 17, 17) && t.bgr(y: 17, cb: 128, cr: 128) == (0, 0, 0)
              && t.bgr(y: 18, cb: 128, cr: 128) == (1, 1, 1) && t.bgr(y: 96, cb: 128, cr: 128) == (91, 91, 91),
              "推論用の画像：swscale の変換表は式で計算した値より少し暗い（Y = 32 → 17．cv2.VideoCapture で測った値）")
        let fullRange = [UInt8](arrayLiteral: 255, 0).withUnsafeBufferPointer { l in
            [UInt8](arrayLiteral: 128).withUnsafeBufferPointer { c in
                pixels(InferenceImage.payload(luma: l.baseAddress!, lumaRowBytes: 2, cb: c.baseAddress!, cr: c.baseAddress!,
                                              chromaRowBytes: 1, width: 2, height: 1, fullRange: true, outWidth: 2))
            }
        }
        check(fullRange?.2 == [[255, 255, 255, 0, 0, 0]], "推論用の画像：フル レンジは Y をそのまま使う")

        // 幅・高さが奇数（3×3．色差は 2×2）：VideoToolbox が書かなかった（すべて 0 の）最後の列・行は隣の値を使う
        func odd(_ l: [UInt8], _ cb: [UInt8], _ cr: [UInt8]) -> [[UInt8]]? {
            l.withUnsafeBufferPointer { lp in cb.withUnsafeBufferPointer { bp in cr.withUnsafeBufferPointer { rp in
                pixels(InferenceImage.payload(luma: lp.baseAddress!, lumaRowBytes: 3, cb: bp.baseAddress!, cr: rp.baseAddress!,
                                              chromaRowBytes: 2, width: 3, height: 3, fullRange: false, outWidth: 3))?.2
            } } }
        }
        func edges(_ l: [UInt8], _ cb: [UInt8], _ cr: [UInt8], width: Int, height: Int) -> InferenceImage.MissingEdges {
            l.withUnsafeBufferPointer { lp in cb.withUnsafeBufferPointer { bp in cr.withUnsafeBufferPointer { rp in
                InferenceImage.missingOddEdges(luma: lp.baseAddress!, lumaRowBytes: width, cb: bp.baseAddress!, cr: rp.baseAddress!,
                                               chromaRowBytes: (width + 1) / 2, width: width, height: height)
            } } }
        }
        let filledY: [UInt8] = [60, 120, 120, 90, 150, 150, 90, 150, 150]
        let filledCb: [UInt8] = [100, 100, 100, 100], filledCr: [UInt8] = [200, 200, 200, 200]
        let missingY: [UInt8] = [60, 120, 0, 90, 150, 0, 0, 0, 0]
        let missingCb: [UInt8] = [100, 0, 0, 0], missingCr: [UInt8] = [200, 0, 0, 0]
        let all = InferenceImage.MissingEdges(lumaColumn: true, lumaRow: true, chromaColumn: true, chromaRow: true)
        check(edges(missingY, missingCb, missingCr, width: 3, height: 3) == all
              && edges(filledY, missingCb, missingCr, width: 3, height: 3)
                  == InferenceImage.MissingEdges(chromaColumn: true, chromaRow: true)
              && edges([UInt8](repeating: 0, count: 4), [0], [0], width: 2, height: 2) == InferenceImage.MissingEdges(),
              "推論用の画像：幅・高さが奇数のとき，すべて 0 の最後の列・行（Y と色差で別に）を書かれていないとみなす（偶数なら見ない）")
        let fromFilled = odd(filledY, filledCb, filledCr)
        check(fromFilled != nil && odd(missingY, missingCb, missingCr) == fromFilled,
              "推論用の画像：幅・高さが奇数で最後の列・行が 0 の YCbCr（VideoToolbox の y420）は隣の値で埋めて RGB にする（緑にならない）")

        // 面積で平均する縮小（BGRA．B, G, R に別の値を入れてチャンネルの順も確かめる）
        func area(_ rows: [[UInt8]], to width: Int) -> [[UInt8]]? {
            let h = rows.count, w = rows[0].count
            var bgra = [UInt8](repeating: 255, count: w * h * 4)
            for y in 0..<h { for x in 0..<w {
                let v = rows[y][x]
                bgra[(y * w + x) * 4] = v; bgra[(y * w + x) * 4 + 1] = 255 - v; bgra[(y * w + x) * 4 + 2] = 7
            } }
            return bgra.withUnsafeBufferPointer {
                pixels(InferenceImage.payload(bgra: $0.baseAddress!, width: w, height: h, rowBytes: w * 4, outWidth: width))?.2
            }
        }
        func bgr(_ vs: [UInt8]) -> [UInt8] { vs.flatMap { [$0, 255 - $0, 7] } }
        check(area([[0, 50, 100, 150, 200]], to: 2) == [bgr([40, 160])]
              && area([[10, 20, 30, 41], [50, 60, 70, 80]], to: 2) == [bgr([35, 55])]
              && area([[0, 0, 0, 255, 255, 255, 255]], to: 3) == [bgr([0, 182, 255])],
              "推論用の画像：面積で平均して縮小する（cv2.resize の INTER_AREA と同じ値）")
        // 2 つの出力（BGRA と YCbCr）のフレームを時刻で合わせる（時刻は 1/600 秒単位の整数で表す）
        func align(_ main: [Int64], _ second: [Int64]) -> ([Int64?], Int) {
            var aligner = VideoImporter.PresentationAligner<Int64>()
            var rest = second[...]
            let got = main.map { t in
                aligner.take(CMTime(value: t, timescale: 600)) {
                    rest.popFirst().map { (CMTime(value: $0, timescale: 600), $0) }
                }
            }
            return (got, aligner.unmatched)
        }
        let missingOne = align([0, 20, 40, 60], [0, 40, 60])
        let extraOne = align([0, 20, 40, 60], [0, 10, 20, 40, 60])
        let endsEarly = align([0, 20, 40], [0])
        // 先頭の空の編集のフレーム（時刻 0）は BGRA の側で捨て，YCbCr の側は読み進めて捨てる
        let afterEmptyEdit = align([780, 790], [0, 780, 790])
        check(missingOne.0 == [0, nil, 40, 60] && missingOne.1 == 1
              && extraOne.0 == [0, 20, 40, 60] && extraOne.1 == 0
              && endsEarly.0 == [0, nil, nil] && endsEarly.1 == 2
              && afterEmptyEdit.0 == [780, 790] && afterEmptyEdit.1 == 0,
              "動画の読み出し：YCbCr のフレームが抜けても余分でも，読み進めて BGRA のフレームと同じ時刻に戻す（合わなかった数を数える）")
        func emptyEdit(_ t: Double, _ end: Double) -> Bool {
            VideoImporter.isEmptyEditFrame(CMTime(seconds: t, preferredTimescale: 600_000),
                                           emptyRanges: [CMTimeRange(start: .zero, end: CMTime(seconds: end, preferredTimescale: 1000))],
                                           frameDuration: 1.0 / 30)
        }
        check(emptyEdit(0, 1.3) && !emptyEdit(1.3, 1.3) && !emptyEdit(1.4, 1.3)
              && emptyEdit(0, 0.02) && !emptyEdit(0.019987, 0.02) && emptyEdit(0, 0.004)
              && !VideoImporter.isEmptyEditFrame(.zero, emptyRanges: [], frameDuration: 1.0 / 30),
              "動画の読み出し：先頭の空の編集の区間に返る全画素 0 のフレームを捨てる（区間の終わりの直前の本来のフレームは残す）")
        check(CameraManager.shouldConfigure(isConfigured: false, isConfiguring: false)
              && !CameraManager.shouldConfigure(isConfigured: true, isConfiguring: false)
              && !CameraManager.shouldConfigure(isConfigured: false, isConfiguring: true),
              "カメラ：構成し終えた・構成の途中なら start（サイドカーの再起動）で構成し直さない（構成できなかったときだけ試し直す）")
        check(VideoImporter.estimatedFrameCount(durationSeconds: 10, fps: 29.97) == 300
              && VideoImporter.estimatedFrameCount(durationSeconds: .nan, fps: 30) == 0
              && VideoImporter.estimatedFrameCount(durationSeconds: .infinity, fps: 30) == 0
              && VideoImporter.estimatedFrameCount(durationSeconds: -.infinity, fps: 30) == 0
              && VideoImporter.estimatedFrameCount(durationSeconds: 10, fps: .nan) == 0
              && VideoImporter.estimatedFrameCount(durationSeconds: .infinity, fps: 0) == 0
              && VideoImporter.estimatedFrameCount(durationSeconds: 10, fps: 0) == 0
              && VideoImporter.estimatedFrameCount(durationSeconds: 1e300, fps: 30) == 0,
              "動画の読み出し：総フレーム数の見込みは長さ・フレームレートが NaN・無限大・大きすぎでも落ちずに 0")
        check(VideoImporter.presentationMs(CMTime(value: 1001, timescale: 30000)) == 33
              && VideoImporter.presentationMs(.zero) == 0
              && VideoImporter.presentationMs(CMTime(value: .max, timescale: 1)) == nil
              && VideoImporter.presentationMs(CMTime(value: .min, timescale: 1)) == nil
              && VideoImporter.presentationMs(.invalid) == nil,
              "動画の読み出し：サンプルの時刻の ms は Int に収まらなければ nil（落ちずにそのサンプルを飛ばす）")
        // 回転のメタデータ（preferredTransform の a, b）→ 表示の向きにする回転（cv2.VideoCapture と同じ向き．
        // ffmpeg の -display_rotation 90 / -90 / 180 / -display_hflip / 90 と hflip で作った動画の preferredTransform と cv2 の結果）
        check(VideoRotation(transformA: 1, b: 0) == .none && VideoRotation(transformA: 0, b: -1) == .clockwise270
              && VideoRotation(transformA: 0, b: 1) == .clockwise90 && VideoRotation(transformA: -1, b: 0) == .clockwise180
              && VideoRotation(transformA: -1, b: 0) == .clockwise180 /* hflip だけ：cv2 も 180° */
              && VideoRotation(transformA: 0, b: -1) == .clockwise270 /* 90 と hflip：cv2 は鏡映なしの 270° */
              && VideoRotation(transformA: 0, b: 0) == .none && VideoRotation(transformA: .nan, b: 1) == .none
              && VideoRotation(transformA: 0.0001, b: 0.9999) == .clockwise90,
              "動画の読み出し：回転のメタデータから cv2 と同じ 90° 単位の回転を決める")
        // 3×2 の画像を回し，各画素が sourcePoint の元の画素になっているか（vImage の回転の向き）。
        // 推論用の画像は，回してから縮小したもの（元の画像を先に回して渡したものと同じ）
        let rw = 3, rh = 2
        var rsrc = [UInt8](repeating: 0, count: rw * rh * 4)
        for i in 0..<(rw * rh) { rsrc[i * 4] = UInt8(10 * i); rsrc[i * 4 + 1] = UInt8(100 + i); rsrc[i * 4 + 2] = UInt8(200 - i) }
        var rotationOK = true
        for rot in [VideoRotation.none, .clockwise90, .clockwise180, .clockwise270] {
            let size = rot.rotatedSize(width: rw, height: rh)
            let out: [UInt8]? = rsrc.withUnsafeMutableBufferPointer { sp in
                guard let r = rot.rotate(bgra: sp.baseAddress!, width: rw, height: rh, rowBytes: rw * 4) else { return nil }
                defer { r.pixels.deallocate() }
                guard r.width == size.width, r.height == size.height else { return nil }
                return Array(UnsafeBufferPointer(start: r.pixels, count: r.rowBytes * r.height))
            }
            guard let out else { rotationOK = false; continue }
            for y in 0..<size.height {
                for x in 0..<size.width {
                    let p = rot.sourcePoint(x: x, y: y, width: rw, height: rh)
                    if out[(y * size.width + x) * 4] != rsrc[(p.y * rw + p.x) * 4] { rotationOK = false }
                }
            }
            // 推論用の画像：回して渡す（rotation）と，先に回した画像を渡すのが同じ
            let viaRotation = InferenceImage.payload(width: rw, height: rh, outWidth: size.width, rotation: rot) { y, b, g, r in
                for x in 0..<rw { let i = (y * rw + x) * 4; b[x] = Float(rsrc[i]); g[x] = Float(rsrc[i + 1]); r[x] = Float(rsrc[i + 2]) }
            }
            var pre = [UInt8](repeating: 0, count: size.width * size.height * 4)
            for y in 0..<size.height {
                for x in 0..<size.width {
                    let p = rot.sourcePoint(x: x, y: y, width: rw, height: rh)
                    for c in 0..<4 { pre[(y * size.width + x) * 4 + c] = rsrc[(p.y * rw + p.x) * 4 + c] }
                }
            }
            let direct = pre.withUnsafeBufferPointer {
                InferenceImage.payload(bgra: $0.baseAddress!, width: size.width, height: size.height,
                                       rowBytes: size.width * 4, outWidth: size.width)
            }
            if viaRotation == nil || viaRotation?.data != direct?.data || viaRotation?.width != size.width { rotationOK = false }
        }
        check(rotationOK, "推論用の画像・書き出す画像：回転の向き（vImage）と，元の大きさで回してから縮小すること")
        check(VideoImporter.reopensWithoutYUV(sent: 0, hasYUV: true) && VideoImporter.reopensWithoutYUV(sent: 1, hasYUV: true)
              && !VideoImporter.reopensWithoutYUV(sent: 2, hasYUV: true) && !VideoImporter.reopensWithoutYUV(sent: 0, hasYUV: false),
              "動画の読み出し：YCbCr の出力が最初のフレームの頃に失敗したら YCbCr なしで開き直す（その後の失敗や YCbCr なしでは開き直さない）")
        checkIntegerInferenceImage(check)
        let taps = InferenceImage.areaTaps(source: 1542, destination: 640)
        check(taps.count == 640 && taps.allSatisfy { abs($0.reduce(0) { $0 + $1.weight } - 1) < 1e-5 }
              && taps.first?.first?.index == 0 && taps.last?.last?.index == 1541,
              "推論用の画像：縮小の重みは出力の画素ごとに和が 1 で，元の画像の端から端までを覆う")
    }

    /// 推論用の画像の整数だけの経路（integerPayload）：使う大きさ・倍率の判定と，下の経路（float）と全バイトが同じこと
    private static func checkIntegerInferenceImage(_ check: (Bool, String) -> Void) {
        func scale(_ w: Int, _ h: Int, _ dw: Int, rowBytes: Int? = nil, chroma: Int? = nil, rotation: VideoRotation = .none) -> Int? {
            InferenceImage.integerScale(width: w, height: h, outWidth: dw, lumaRowBytes: rowBytes ?? w,
                                        chromaRowBytes: chroma ?? w / 2, rotation: rotation)
        }
        check(scale(1280, 720, 640) == 2 && scale(1920, 1080, 640) == 3 && scale(2560, 1440, 640) == 4
              && scale(3200, 1800, 640) == 5,
              "推論用の画像：整数倍（2〜5）の縮小は整数だけの経路")
        check(scale(3840, 2160, 640) == nil && scale(640, 360, 640) == nil && scale(1542, 868, 640) == nil
              && scale(1920, 1081, 640) == nil && scale(1300, 720, 640) == nil
              && scale(1280, 720, 640, rowBytes: 1344, chroma: 672) == nil && scale(1280, 720, 640, chroma: 704) == nil
              && scale(1280, 720, 640, rotation: .clockwise90) == nil && scale(1920, 1082, 640) == nil,
              "推論用の画像：6 倍・等倍・整数倍でない・奇数の大きさ・行の詰め物・回転・高さが割り切れないときは従来の経路")
        let lt = InferenceImage.swscaleLimited, ft = InferenceImage.swscaleFull
        check(lt.luma.first == 0 && lt.luma.last == 255 && ft.luma.first == 0 && ft.luma.last == 255,
              "推論用の画像：swscale の変換表の端は 0 と 255（整数の経路で表の外を 0〜255 に収めるのと同じ）")
        // 乱数（全範囲．表の外に出る組み合わせを含む）と，なめらかな画像＋小さな雑音（平均の端数が 0.5 に近い値が出やすい）
        var seed: UInt64 = 0x5eed
        func rnd() -> Int { seed = seed &* 6364136223846793005 &+ 1442695040888963407; return Int(seed >> 33) }
        var allSame = true
        var cases = 0
        for (w, h, k) in [(64, 36, 2), (96, 54, 3), (128, 72, 4), (160, 90, 5), (60, 30, 2), (90, 60, 3), (200, 50, 5)] {
            for full in [false, true] {
                for smooth in [false, true] {
                    let cw = w / 2, ch = h / 2
                    let l = (0..<(w * h)).map { i in
                        smooth ? UInt8(clamping: 30 + (i % w) * 190 / w + (i / w) % 7 + rnd() % 3) : UInt8(rnd() & 255)
                    }
                    let cb = (0..<(cw * ch)).map { _ in smooth ? UInt8(118 + rnd() % 6) : UInt8(rnd() & 255) }
                    let cr = (0..<(cw * ch)).map { _ in smooth ? UInt8(128 + rnd() % 6) : UInt8(rnd() & 255) }
                    let (a, b) = l.withUnsafeBufferPointer { lp in cb.withUnsafeBufferPointer { bp in cr.withUnsafeBufferPointer { rp in
                        func make(_ integer: Bool) -> InferencePayload? {
                            InferenceImage.payload(luma: lp.baseAddress!, lumaRowBytes: w, cb: bp.baseAddress!, cr: rp.baseAddress!,
                                                   chromaRowBytes: cw, width: w, height: h, fullRange: full, outWidth: w / k,
                                                   allowsInteger: integer)
                        }
                        return (make(true), make(false))
                    }}}
                    if scale(w, h, w / k) != k || a == nil || a?.data != b?.data || a?.width != b?.width || a?.height != b?.height {
                        allSame = false
                    }
                    cases += 1
                }
            }
        }
        check(allSame && cases == 28, "推論用の画像：整数だけの経路は従来の経路と全バイトが同じ（倍率 2〜5，limited / full，乱数となめらかな画像）")
    }

    /// サイドカーの応答の扱い：モードの応答と要求の通し番号の照合，読めない・有限でない結果の行
    private static func checkSidecarReplies(_ check: (Bool, String) -> Void) {
        // 結果の時刻が一致しないとき：動画ファイルのフレームは最も古いもの（推論と重ねると次のフレームも残っている），
        // カメラは以前どおり最新のもの
        if let ctx = CGContext(data: nil, width: 1, height: 1, bitsPerComponent: 8, bytesPerRow: 0,
                               space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue),
           let img = ctx.makeImage() {
            var file = SendState()
            file.pending = [10: (img, 100, true), 20: (img, 200, true)]
            var camera = SendState()
            camera.pending = [10: (img, 100, false), 20: (img, 200, false)]
            var empty = SendState()
            check(file.fallbackEntry()?.originalMs == 100 && file.pending.keys.sorted() == [20]
                  && camera.fallbackEntry()?.originalMs == 200 && camera.pending.keys.sorted() == [10]
                  && empty.fallbackEntry() == nil,
                  "結果の時刻が一致しないとき：動画ファイルのフレームは最も古いもの，カメラは最新のものを使う")
        }
        // 送った順に応答が来る。最後の要求への応答だけを採用する
        var order = ControlReplyOrder()
        order.didSend(1)
        order.didSend(2)
        let r1 = order.reply(), r2 = order.reply()
        check(r1 == 1 && r2 == 2 && order.reply() == nil, "応答：送った順に要求の番号を返す（無ければ nil）")
        check(!ControlReplyOrder.isCurrent(reply: r1, latest: 2) && ControlReplyOrder.isCurrent(reply: r2, latest: 2)
              && !ControlReplyOrder.isCurrent(reply: nil, latest: 2), "応答：最後の要求への応答だけを採用する")
        order.didSend(3)
        order.didSend(4)
        order.cancel(4)             // 送れなかった要求は取り消す
        check(order.reply() == 3 && order.reply() == nil, "応答：送れなかった要求は数えない")
        // 検出器の作り直し：制御メッセージの値はモード（1 / 2）・深度推定（16〜31）と重ならない。要求の番号は負の数で，
        // 画面のモードの切り替えの番号（0 以上）への応答として採用されない
        let reset = LandmarkerClient.resetDetectorControl
        check(reset == 3 && ![1, 2].contains(reset) && !(16...31).contains(reset), "作り直し：制御メッセージの値は 3")
        var resetSeq = ResetSeq()
        let s1 = resetSeq.next(), s2 = resetSeq.next()
        check(s1 == -1 && s2 == -2, "作り直し：要求の番号は負の数で毎回変わる")
        var mixed = ControlReplyOrder()
        mixed.didSend(5)
        mixed.didSend(s1)
        let m1 = mixed.reply(), m2 = mixed.reply()
        check(m1 == 5 && m2 == s1 && !ControlReplyOrder.isCurrent(reply: m2, latest: 5)
              && !ControlReplyOrder.isCurrent(reply: m2, latest: 0),
              "作り直し：応答はモードの切り替えと順に照合され，画面のモードの要求への応答にならない")
        // フレームの期限：重いフレーム（モードの切り替え・作り直し・入力サイズの変化の直後）だけ長くする
        check(LandmarkPipeline.frameDeadline(fromFile: false, heavy: false) == LandmarkerClient.frameDeadline
              && LandmarkPipeline.frameDeadline(fromFile: true, heavy: false) == LandmarkPipeline.fileFrameDeadline
              && LandmarkPipeline.frameDeadline(fromFile: false, heavy: true) == 60
              && LandmarkPipeline.frameDeadline(fromFile: true, heavy: true) == 60,
              "期限：重いフレームだけ 60 秒（カメラ 10 秒・動画 30 秒）")
        // 期限切れで SIGKILL を送る相手：python のプロセスだけ（終わった後に番号が別のプロセスに使われていたら送らない）
        check(!LandmarkerClient.isPythonProcess(getpid()) && !LandmarkerClient.isPythonProcess(0)
              && !LandmarkerClient.isPythonProcess(-1), "終了：python でないプロセスには送らない")
        // 期限はスリープ中に進まない時計（systemUptime）の値で測る
        let deadline = UptimeDeadline(seconds: 35, now: 1000)
        check(deadline.end == 1035 && !deadline.isExpired(now: 1035) && deadline.isExpired(now: 1035.01),
              "期限：systemUptime の値から期限を決め，過ぎたら期限切れ")
        // 結果の行：読めない（以前の版の NaN など）が "t" で始まる行は，フレームの結果として扱う（待っている側を止めない）
        let nanLine = Data(#"{"t":12,"pose":[[NaN,0.1,0.2,1.0]],"face":[]}"#.utf8)
        check(LandmarkFrame(jsonLine: nanLine) == nil && LandmarkerClient.looksLikeFrameResult(nanLine),
              "応答：NaN を含む結果の行は読めないが，フレームの結果の行と分かる")
        check(!LandmarkerClient.looksLikeFrameResult(Data(#"{"mode":2,"error":"x"}"#.utf8))
              && !LandmarkerClient.looksLikeFrameResult(Data(#"{"depth":{"on":false}}"#.utf8)),
              "応答：モード・深度推定の応答はフレームの結果の行ではない")
        let short = Data(#"{"t":3,"pose":[[0.1,0.2]],"lh":[[0.1,0.2,0.3]],"rh":[[0.1,0.2,0.3],[0.4]]}"#.utf8)
        let f = LandmarkFrame(jsonLine: short)
        check(f?.pose.isEmpty == true && f?.leftHand.count == 1 && f?.rightHand.isEmpty == true,
              "応答：座標の足りない点がある部位は未検出（空）にする（落ちない）")
        check(LandmarkFrame(jsonLine: Data(#"{"t":3,"pose":[[1e400,0.2,0.3]]}"#.utf8))?.pose.isEmpty ?? true,
              "応答：有限でない座標は読まない（行ごと読まないか，部位を空にする）")
        if let err = LandmarkFrame(jsonLine: Data(#"{"t":4,"pose":[],"face":[],"lh":[],"rh":[],"error":"RuntimeError: x"}"#.utf8)) {
            check(err.timestampMs == 4 && err.pose.isEmpty, "応答：失敗したフレームの結果（error 付きの空の結果）を読む")
        } else {
            check(false, "応答：失敗したフレームの結果を読めない")
        }
        // カメラ映像をサイドカーに送る画像：深度推定を使うときは圧縮しない（BMP），それ以外は JPEG。どちらも幅 640 に縮小する
        // （動画ファイルのフレームは InferenceImage で作る．checkInferenceImage）
        let gctx = CGContext(data: nil, width: 1280, height: 720, bitsPerComponent: 8, bytesPerRow: 0,
                             space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
        gctx?.setFillColor(CGColor(red: 0.2, green: 0.4, blue: 0.6, alpha: 1))
        gctx?.fill(CGRect(x: 0, y: 0, width: 1280, height: 720))
        if let src = gctx?.makeImage() {
            func decoded(_ d: Data?) -> (String, Int, Int)? {
                guard let d, let s = CGImageSourceCreateWithData(d as CFData, nil), let t = CGImageSourceGetType(s),
                      let img = CGImageSourceCreateImageAtIndex(s, 0, nil) else { return nil }
                return (t as String, img.width, img.height)
            }
            let bmp = decoded(FrameEncoder.encode(src, width: 640, lossless: true))
            let jpg = decoded(FrameEncoder.encode(src, width: 640, lossless: false))
            check(bmp?.0 == UTType.bmp.identifier && bmp?.1 == 640 && bmp?.2 == 360
                  && jpg?.0 == UTType.jpeg.identifier && jpg?.1 == 640 && jpg?.2 == 360,
                  "送る画像：深度推定を使うときは BMP（圧縮しない），それ以外は JPEG（幅 640）")
        }
        check(LandmarkPipeline.sendsLossless(fromFile: true, depthOn: false) && LandmarkPipeline.sendsLossless(fromFile: false, depthOn: true)
              && !LandmarkPipeline.sendsLossless(fromFile: false, depthOn: false),
              "送る画像：動画ファイルのフレームは深度推定によらず圧縮しない．カメラ映像は深度推定を使うときだけ")
        check(LandmarkPipeline.fileInferenceWidth(sourceWidth: 1920) == 640 && LandmarkPipeline.fileInferenceWidth(sourceWidth: 640) == 640
              && LandmarkPipeline.fileInferenceWidth(sourceWidth: 639) == 639 && LandmarkPipeline.fileInferenceWidth(sourceWidth: 478) == 478,
              "送る画像：動画ファイルは幅 640 に縮小し，640 未満は元の大きさのまま（拡大はサイドカーが cv2.resize で行う）")
        let syncReply = DepthStatus(json: ["on": true, "sync": true, "state": "ready"])
        check(syncReply?.sync == true && DepthStatus(json: ["on": false, "error": "x"])?.sync == nil,
              "深度：応答の sync を読む（無ければ nil）")
    }

    /// people.json の行ごとの読み込み（PeopleTrack.parseLines）が，全体の読み込み（parse）と同じ結果になるか。
    /// 1 行 1 要素になっていないファイル（まとめ書き・字下げ付き）は全体の読み込みに戻るか
    private static func checkPeopleLines(_ rows: [[String: Any]], _ check: (Bool, String) -> Void) {
        let fm = FileManager.default
        let dir = fm.temporaryDirectory.appendingPathComponent("ml_people_selftest_\(getpid())")
        try? fm.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: dir) }
        func same(_ a: PeopleTrack?, _ b: PeopleTrack?) -> Bool {
            guard let a, let b else { return a == nil && b == nil }
            return a.timestamps == b.timestamps && a.boxes == b.boxes && a.distances == b.distances && a.slots == b.slots
                && a.aspect == b.aspect
                && a.timelines.allSatisfy { slot, t in
                    MetricKind.allCases.allSatisfy { t.values[$0] == b.timelines[slot]?.values[$0] }
                }
                && a.normalized.count == b.normalized.count
                && zip(a.normalized, b.normalized).allSatisfy { x, y in
                    x.keys.sorted() == y.keys.sorted()
                        && x.allSatisfy { k, v in v.pose == y[k]?.pose && v.face == y[k]?.face }
                }
        }
        let streamed = dir.appendingPathComponent("streamed_people.json")
        let pretty = dir.appendingPathComponent("pretty_people.json")
        guard let w = try? JSONArrayFileWriter(url: streamed) else { check(false, "people.json：逐次書き出しを開けない"); return }
        for r in rows { w.append(r) }
        try? w.close()
        try? LandmarkJSON.write(rows, to: pretty)
        let whole = (try? Data(contentsOf: streamed)).flatMap { PeopleTrack.parse($0, aspect: 1.5) }
        if case .parsed(let lines) = PeopleTrack.parseLines(streamed, aspect: 1.5) {
            check(whole != nil && same(lines, whole), "people.json：1 行ずつ読んでも全体を読むのと同じ結果")
        } else {
            check(false, "people.json：逐次書き出しのファイルを 1 行ずつ読めない")
        }
        var fellBack = false
        if case .notLineFormat = PeopleTrack.parseLines(pretty) { fellBack = true }
        check(fellBack && same(PeopleTrack.load(jsonURL: pretty, aspect: 1.5), whole),
              "people.json：まとめ書き（字下げ付き）は全体の読み込みに戻る（同じ結果）")
        let empty = dir.appendingPathComponent("empty_people.json")
        if let e = try? JSONArrayFileWriter(url: empty) { try? e.close() }
        var emptyParsed = false
        if case .parsed(nil) = PeopleTrack.parseLines(empty) { emptyParsed = true }
        check(emptyParsed && PeopleTrack.load(jsonURL: empty) == nil, "people.json：空の配列は nil（全体の読み込みと同じ）")
        // 書きかけ（"]" が無い）：全体の読み込みに任せる（JSON として読めないので nil）
        let partial = dir.appendingPathComponent("partial_people.json")
        if let data = try? Data(contentsOf: streamed) {
            try? data.prefix(while: { $0 != UInt8(ascii: "]") }).write(to: partial)
        }
        check(PeopleTrack.load(jsonURL: partial) == nil, "people.json：書きかけのファイルは読まない（nil．従来と同じ）")
    }

    /// 逐次書き出しの JSON（JSONArrayFileWriter）が，以前のまとめ書き（LandmarkJSON.write）と同じ内容になるか
    private static func checkStreamingJSON(_ check: (Bool, String) -> Void) {
        let fm = FileManager.default
        let dir = fm.temporaryDirectory.appendingPathComponent("ml_json_selftest_\(getpid())")
        try? fm.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: dir) }
        func frame(_ i: Int) -> LandmarkFrame {
            var f = LandmarkFrame.empty(timestampMs: 33 * i)
            if i % 2 == 0 {
                f.pose = (0..<LandmarkFrame.poseCount).map { k in Landmark(x: 0.5 + Double(k) * 0.001, y: 0.25, z: -0.1, visibility: 0.9) }
                f.poseWorld = f.pose
                f.leftHand = (0..<LandmarkFrame.handCount).map { _ in Landmark(x: 0.1, y: 0.2, z: 0.3) }
                f.slot = 1
                f.bbox = CGRect(x: 0.1, y: 0.2, width: 0.3, height: 0.4)
                f.distanceM = 2.345_67
            }
            return f
        }
        for n in [0, 1, 5] {
            var face: [[String: Any]] = [], hand: [[String: Any]] = [], pose: [[String: Any]] = [], people: [[String: Any]] = []
            let streamed = dir.appendingPathComponent("people_\(n).json")
            let old = dir.appendingPathComponent("people_old_\(n).json")
            guard let w = try? JSONArrayFileWriter(url: streamed) else { check(false, "JSON：逐次書き出しを開けない"); return }
            for i in 0..<n {
                LandmarkJSON.append(frameIndex: i, frame: frame(i), face: &face, hand: &hand, pose: &pose)
                LandmarkJSON.appendPeople(frameIndex: i, frame: frame(i), into: &people)
                w.append(LandmarkJSON.peopleRow(frameIndex: i, frame: frame(i)))
            }
            let closed = (try? w.close()) != nil
            try? LandmarkJSON.write(people, to: old)
            let a = (try? Data(contentsOf: streamed)).flatMap { try? JSONSerialization.jsonObject(with: $0) } as? NSArray
            let b = (try? Data(contentsOf: old)).flatMap { try? JSONSerialization.jsonObject(with: $0) } as? NSArray
            check(closed && a != nil && a == b && a?.count == n, "JSON：逐次書き出しはまとめ書きと同じ内容（\(n) 要素）")
        }
        // JSON にできない要素（NaN）は落ちずにエラーになる
        let bad = dir.appendingPathComponent("bad.json")
        if let w = try? JSONArrayFileWriter(url: bad) {
            w.append(["x": 1.0])
            w.append(["x": Double.nan])
            let threw = (try? w.close()) == nil
            let parsed = (try? Data(contentsOf: bad)).flatMap { try? JSONSerialization.jsonObject(with: $0) } as? [Any]
            check(threw && parsed?.count == 2, "JSON：有限でない数値は書かずにエラーにする（ファイルは JSON のまま）")
        }
        // 書けるかの判定（Swift の値のままたどる）は isValidJSONObject と同じ答え（入れ子の奥の NaN・無限大も見つける）
        let nested: [Any] = [
            ["frame": 1, "landmarks": [["x": 0.5, "y": 1.0, "z": -2.0]]] as [String: Any],
            ["frame": 1, "landmarks": [["x": 0.5, "y": Double.nan, "z": -2.0]]] as [String: Any],
            ["people": [["pose": NSNull(), "bbox": [0.1, 0.2, Double.infinity, 0.4], "slot": 2] as [String: Any]]] as [String: Any],
            ["people": [["pose": NSNull(), "bbox": [0.1, 0.2, 0.3, 0.4], "slot": 2, "distance_m": 2.5] as [String: Any]]] as [String: Any],
            ["frame": 3, "timestamp_ms": 100, "distance_m": -Double.infinity] as [String: Any],
            ["ok": true, "f": Float(1.5), "s": "a"] as [String: Any],
            ["f": Float.nan] as [String: Any],
            [1: 2.0] as [Int: Double],
            Date(),
        ]
        check(nested.allSatisfy { JSONArrayFileWriter.isWritable($0) == JSONSerialization.isValidJSONObject([$0]) }
              && nested.map { JSONArrayFileWriter.isWritable($0) } == [true, false, false, true, false, true, false, false, false],
              "JSON：書けるかの判定は isValidJSONObject と同じ（入れ子の NaN・無限大，知らない型）")
    }

    /// 録画（LandmarkRecorder）の JSON を逐次書き出しにしても，以前と同じ内容・同じファイルになるか（一時ディレクトリに書く）
    private static func checkRecorderOutput(_ check: (Bool, String) -> Void) {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("ml_recorder_selftest_\(getpid())")
        defer { try? fm.removeItem(at: root) }
        func frame(_ i: Int, depth: Bool) -> LandmarkFrame {
            var f = LandmarkFrame.empty(timestampMs: 1000 + 33 * i)
            if i != 1 {
                f.pose = (0..<LandmarkFrame.poseCount).map { k in Landmark(x: 0.4 + Double(k) * 0.002, y: 0.3, z: 0.01, visibility: 0.8) }
                f.poseWorld = f.pose
                f.face = (0..<LandmarkFrame.faceCount).map { _ in Landmark(x: 0.5, y: 0.2, z: 0) }
                f.rightHand = (0..<LandmarkFrame.handCount).map { _ in Landmark(x: 0.6, y: 0.5, z: 0.02) }
                f.slot = 1
                f.bbox = CGRect(x: 0.2, y: 0.1, width: 0.4, height: 0.8)
            }
            if depth {
                f.depthStatus = DepthStatus(state: .ready, ms: 100)
                f.distanceM = i == 2 ? nil : 2.0 + Double(i) * 0.01
                f.shoulderM = 0.4
            }
            return f
        }
        func load(_ url: URL) -> NSArray? {
            (try? Data(contentsOf: url)).flatMap { try? JSONSerialization.jsonObject(with: $0) } as? NSArray
        }
        for (multi, depth) in [(false, true), (false, false), (true, false)] {
            let stem = "rec_\(multi ? "multi" : "single")_\(depth ? "depth" : "plain")"
            let jsonDir = root.appendingPathComponent("json").appendingPathComponent(stem)
            let depthURL = jsonDir.appendingPathComponent(DepthJSON.fileName(stem: stem))
            // 深度なしで処理し直したときに消すべき古い depth.json
            try? fm.createDirectory(at: jsonDir, withIntermediateDirectories: true)
            try? Data("[]".utf8).write(to: depthURL)
            // 複数人で処理した後に 1 人で処理し直したときに消すべき古い people.json
            try? Data("[]".utf8).write(to: jsonDir.appendingPathComponent("\(stem)_people.json"))
            guard let r = try? LandmarkRecorder(outputRoot: root, stem: stem, size: CGSize(width: 64, height: 48),
                                                multiPerson: multi) else {
                check(false, "録画：レコーダーを作れない"); continue
            }
            var face: [[String: Any]] = [], hand: [[String: Any]] = [], pose: [[String: Any]] = []
            var people: [[String: Any]] = [], depthRows: [[String: Any]] = []
            for i in 0..<4 {
                let f = frame(i, depth: depth)
                r.append(f, background: nil, metrics: [:])
                LandmarkJSON.append(frameIndex: i, frame: f, face: &face, hand: &hand, pose: &pose)
                LandmarkJSON.appendPeople(frameIndex: i, frame: f, into: &people)
                depthRows.append(DepthJSON.row(frameIndex: i, timestampMs: f.timestampMs, distance: f.distanceM, shoulder: f.shoulderM))
            }
            let done = DispatchSemaphore(value: 0)
            let box = ErrorHolder()
            r.finish { e in box.error = e; done.signal() }
            done.wait()
            func same(_ name: String, _ rows: [[String: Any]]) -> Bool {
                load(jsonDir.appendingPathComponent("\(stem)_\(name).json")) == (rows as NSArray)
            }
            let partials = ((try? fm.contentsOfDirectory(atPath: jsonDir.path)) ?? []).filter { $0.hasSuffix(".partial") }
            var ok = box.error == nil && same("face", face) && same("hand", hand) && same("pose", pose) && partials.isEmpty
            ok = ok && (multi ? same("people", people) : !fm.fileExists(atPath: jsonDir.appendingPathComponent("\(stem)_people.json").path))
            ok = ok && (depth ? load(depthURL) == (depthRows as NSArray) : !fm.fileExists(atPath: depthURL.path))
            check(ok, "録画：JSON を逐次書き出しても以前と同じ内容（\(multi ? "複数人" : "1 人")・深度\(depth ? "あり" : "なし")）")
            let csv = (try? String(contentsOf: root.appendingPathComponent("csv/\(stem)/\(stem)_pose.csv"), encoding: .utf8)) ?? ""
            check(csv.split(separator: "\n").count == 5, "録画：CSV は見出し＋フレーム数の行")
        }
    }

    private final class ErrorHolder: @unchecked Sendable {
        var error: Error?
    }

    /// 正規化（PoseNormalizer）と人物ごとの指標を Python 版の結果（scripts/make_normalize_fixture.py が書く
    /// fixtures/normalize_cases.json）と照合する。各ケースは連続したフレームで，速度は直前のケースの同じ番号の人物との差
    /// 深度推定の Swift 側の純粋な計算：禁止スイッチ，制御メッセージの値，サイドカーの応答の読み込み，記録の読み書き，表示の文言。
    /// 塗りつぶし（マスク）と胸の平面はサイドカーで計算するので，landmarker/depth_assist.py --selftest で確かめる。
    /// UserDefaults は読み書きしない（禁止スイッチは値を渡して確かめる）
    private static func checkDepth(_ check: (Bool, String) -> Void) {
        // 禁止スイッチ
        for v in ["off", "0", "false", "No", " OFF "] {
            check(DepthPolicy.disabledReason(environment: ["ML_DEPTH": v], defaultsDisabled: false) != nil,
                  "深度：ML_DEPTH=\(v) は禁止")
        }
        for v in ["", "on", "1"] {
            check(DepthPolicy.disabledReason(environment: ["ML_DEPTH": v], defaultsDisabled: false) == nil,
                  "深度：ML_DEPTH=\(v.isEmpty ? "(空)" : v) は禁止しない")
        }
        check(DepthPolicy.disabledReason(environment: [:], defaultsDisabled: false) == nil, "深度：既定では禁止しない")
        check(DepthPolicy.disabledReason(environment: [:], defaultsDisabled: true)?.contains("depthDisabled") == true,
              "深度：UserDefaults の depthDisabled で禁止")
        let uv = URL(fileURLWithPath: "/tmp/uv")
        check(SidecarBootstrap.environment(uv: uv, base: ["PATH": "/bin"], depthDisabled: true)["ML_DEPTH"] == "off",
              "深度：禁止ならサイドカーに ML_DEPTH=off を渡す")
        check(SidecarBootstrap.environment(uv: uv, base: ["PATH": "/bin"], depthDisabled: false)["ML_DEPTH"] == nil,
              "深度：禁止していなければ ML_DEPTH を足さない")
        // 制御メッセージの値（landmarker.py の DEPTH_CONTROL = 16 + bit0 使う / bit1 同期 / bit2 1 人モードの塗りつぶし）
        check(DepthConfig().controlValue == 16 && DepthConfig(on: true).controlValue == 17
              && DepthConfig(on: true, sync: true).controlValue == 19
              && DepthConfig(on: true, sync: false, singleMask: true).controlValue == 21,
              "深度：制御メッセージの値 16 / 17 / 19 / 21（モード 1 / 2 と重ならない）")
        // bit3：1 人モードの深度の画像（16〜31 に収まる）
        check(DepthConfig(on: true, preview: true).controlValue == 25
              && DepthConfig(on: true, sync: true, singleMask: true, preview: true).controlValue == 31,
              "深度：深度の画像を求める制御メッセージの値 25 / 31（bit3）")
        // サイドカーの応答と結果の読み込み
        let reply = DepthStatus(json: ["on": false, "error": "環境変数 ML_DEPTH=off で無効にされています"])
        check(reply?.isOn == false && reply?.error != nil && reply?.label == "深度：使えません", "深度：使えない応答")
        let ready = DepthStatus(json: ["on": true, "state": "ready", "ms": 163.4, "device": "mps:0"])
        check(ready?.state == .ready && ready?.label == "深度 163 ms", "深度：状態の表示")
        check(DepthStatus(json: ["on": true, "state": "loading"])?.label == "深度：準備中", "深度：読み込み中の表示")
        let line = #"{"t":5,"pose":[],"pose_world":[],"face":[],"lh":[],"rh":[],"distance_m":2.3149,"shoulder_m":0.41,"#
            + #""depth":{"on":true,"state":"ready","ms":120.5},"people":[{"pose":[],"id":3,"bbox":[0.1,0.1,0.2,0.5],"distance_m":3.25}]}"#
        if let f = LandmarkFrame(jsonLine: Data(line.utf8)) {
            check(f.distanceM == 2.3149 && f.shoulderM == 0.41 && f.depthStatus?.state == .ready,
                  "深度：結果の distance_m / shoulder_m / depth を読む")
            check(f.others.first?.distanceM == 3.25 && f.others.first?.shoulderM == nil && f.others.first?.depthStatus == nil,
                  "深度：人物ごとの distance_m（無いキーは nil）")
        } else {
            check(false, "深度：結果の行を読めない")
        }
        if let f = LandmarkFrame(jsonLine: Data(#"{"t":6,"pose":[]}"#.utf8)) {
            check(f.distanceM == nil && f.depthStatus == nil, "深度：深度推定を使っていない結果には値が無い")
        }
        // 1 人モードの記録（{stem}_depth.json）：値が無いフレームはキーを省き，4 桁に丸める
        let r0 = DepthJSON.row(frameIndex: 0, timestampMs: 1000, distance: 2.314_96, shoulder: nil)
        let r1 = DepthJSON.row(frameIndex: 1, timestampMs: 1033, distance: nil, shoulder: nil)
        let r2 = DepthJSON.row(frameIndex: 2, timestampMs: 1066, distance: 2.4, shoulder: .nan)
        check(r0["distance_m"] as? Double == 2.315 && r0["shoulder_m"] == nil && r0["frame"] as? Int == 0,
              "深度：depth.json の行（4 桁に丸める，無い値のキーは省く）")
        check(r1.keys.sorted() == ["frame", "timestamp_ms"] && r2["shoulder_m"] == nil, "深度：値が無い・有限でない値は書かない")
        if let data = try? JSONSerialization.data(withJSONObject: [r0, r1, r2]), let t = DepthTrack.parse(data) {
            check(t.value(atVideoTime: 0).distance == 2.315 && t.value(atVideoTime: 0.04).distance == nil
                  && t.value(atVideoTime: 9).distance == 2.4, "深度：depth.json を再生位置で引く")
        } else {
            check(false, "深度：depth.json を読めない")
        }
        check(DepthTrack.parse(Data("[]".utf8)) == nil, "深度：空の depth.json は使わない")
        // 複数人モードの記録（people.json の distance_m / shoulder_m）と再生
        var p = LandmarkFrame.empty(timestampMs: 0)
        p.pose = (0..<LandmarkFrame.poseCount).map { i in
            Landmark(x: 0.5 + (i == 11 ? 0.03 : (i == 12 ? -0.03 : 0)), y: 0.4, z: 0)
        }
        p.slot = 1
        p.bbox = CGRect(x: 0.4, y: 0.2, width: 0.2, height: 0.6)
        p.distanceM = 3.141_59
        p.shoulderM = 0.42
        var rows: [[String: Any]] = []
        LandmarkJSON.appendPeople(frameIndex: 0, frame: p, into: &rows)
        var noDepth = p
        noDepth.distanceM = nil
        noDepth.shoulderM = nil
        LandmarkJSON.appendPeople(frameIndex: 1, frame: noDepth, into: &rows)
        rows[1]["timestamp_ms"] = 33
        let q0 = (rows[0]["people"] as? [[String: Any]])?.first
        let q1 = (rows[1]["people"] as? [[String: Any]])?.first
        check(q0?["distance_m"] as? Double == 3.1416 && q0?["shoulder_m"] as? Double == 0.42 && q1?["distance_m"] == nil,
              "深度：people.json に distance_m / shoulder_m を書く（使わなければ書かない）")
        if let data = try? JSONSerialization.data(withJSONObject: rows), let t = PeopleTrack.parse(data) {
            check(t.distances(atVideoTime: 0)[1] == 3.1416 && t.distances(atVideoTime: 0.04).isEmpty,
                  "深度：people.json の距離を再生位置で引く")
        } else {
            check(false, "深度：people.json（距離付き）を読めない")
        }
        // 表示の文言
        check(DepthText.badge(distance: 2.314, shoulder: 0.4129) == "距離 2.3 m・肩幅 0.41 m", "深度：1 人モードのバッジ")
        check(DepthText.badge(distance: 2.314, shoulder: nil) == "距離 2.3 m" && DepthText.badge(distance: nil, shoulder: nil) == nil,
              "深度：値が無ければバッジを出さない")
        check("1人目" + DepthText.distanceSuffix(3.14) == "1人目  3.1 m" && DepthText.distanceSuffix(nil).isEmpty,
              "深度：人物の見出しの距離")
        checkDepthPreview(check)
        // 依存関係が入っているかの判定（一時ディレクトリに .venv の形を作る）
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("ml_depth_selftest_\(getpid())")
        defer { try? FileManager.default.removeItem(at: tmp) }
        let site = tmp.appendingPathComponent(".venv/lib/python3.12/site-packages")
        try? FileManager.default.createDirectory(at: site, withIntermediateDirectories: true)
        let before = SidecarBootstrap.hasDepthExtra(project: tmp)
        let pkg = site.appendingPathComponent("depth_pro_2")
        try? FileManager.default.createDirectory(at: pkg, withIntermediateDirectories: true)
        FileManager.default.createFile(atPath: pkg.appendingPathComponent("__init__.py").path, contents: Data())
        check(!before && SidecarBootstrap.hasDepthExtra(project: tmp), "深度：.venv に depth_pro_2 があるかの判定")
        checkSyncFallback(check)
    }

    /// uv sync の期限と，同期に失敗したときに使える前回の環境の判定（一時ディレクトリの偽の uv と .venv で確かめる）
    private static func checkSyncFallback(_ check: (Bool, String) -> Void) {
        let fm = FileManager.default
        let tmp = fm.temporaryDirectory.appendingPathComponent("ml_sync_selftest_\(getpid())")
        defer { try? fm.removeItem(at: tmp) }
        let site = tmp.appendingPathComponent(".venv/lib/python3.12/site-packages")
        try? fm.createDirectory(at: site, withIntermediateDirectories: true)
        let before = SidecarBootstrap.hasUsableEnvironment(project: tmp)
        try? fm.createDirectory(at: tmp.appendingPathComponent(".venv/bin"), withIntermediateDirectories: true)
        fm.createFile(atPath: tmp.appendingPathComponent(".venv/bin/python").path, contents: Data("#!/bin/sh\n".utf8),
                      attributes: [.posixPermissions: 0o755])
        func addPackage(_ name: String) {
            let dir = site.appendingPathComponent(name)
            try? fm.createDirectory(at: dir, withIntermediateDirectories: true)
            fm.createFile(atPath: dir.appendingPathComponent("__init__.py").path, contents: Data())
        }
        addPackage("mediapipe")
        let onlyMediaPipe = SidecarBootstrap.hasUsableEnvironment(project: tmp)
        addPackage("numpy")
        addPackage("cv2")
        addPackage("ultralytics")
        let noNativeCV2 = SidecarBootstrap.hasUsableEnvironment(project: tmp)
        fm.createFile(atPath: site.appendingPathComponent("cv2/cv2.abi3.so").path, contents: Data())
        check(!before && !onlyMediaPipe && !noNativeCV2 && SidecarBootstrap.hasUsableEnvironment(project: tmp),
              "同期：前回の環境（.venv に MediaPipe・NumPy・OpenCV（本体の .so）・ultralytics）があるかの判定")
        // 終わらない uv sync は期限で止めて失敗にする
        let fakeUV = tmp.appendingPathComponent("uv")
        fm.createFile(atPath: fakeUV.path, contents: Data("#!/bin/sh\necho syncing\nexec sleep 30\n".utf8),
                      attributes: [.posixPermissions: 0o755])
        let start = Date()
        var message = ""
        do { try SidecarBootstrap.sync(uv: fakeUV, project: tmp, timeout: 1) } catch { message = error.localizedDescription }
        let elapsed = Date().timeIntervalSince(start)
        check(elapsed < 10 && message.contains("終わらない") && message.contains("syncing"),
              "同期：uv sync が期限で終わらなければ止めて失敗にする（出力も残す）")
    }

    /// 1 人モードの深度の画像（"depth_preview"：JPEG の base64，"depth_range"：[近, 遠]）の読み込みと見出し
    private static func checkDepthPreview(_ check: (Bool, String) -> Void) {
        check(DepthText.previewTitle(near: 1.0, far: 6.2) == "深度（近 1.0 m・遠 6.2 m）"
              && DepthText.previewTitle(near: 0.44, far: 3.36) == "深度（近 0.4 m・遠 3.4 m）",
              "深度：深度の画像の見出し")
        // 8×4 の画像を JPEG → base64 にして，サイドカーの結果の行と同じ形で読む
        guard let ctx = CGContext(data: nil, width: 8, height: 4, bitsPerComponent: 8, bytesPerRow: 0,
                                  space: CGColorSpaceCreateDeviceRGB(),
                                  bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else {
            check(false, "深度：深度の画像のテスト用の画像を作れない"); return
        }
        ctx.setFillColor(CGColor(red: 1, green: 0, blue: 0, alpha: 1))
        ctx.fill(CGRect(x: 0, y: 0, width: 8, height: 4))
        guard let src = ctx.makeImage(), let jpeg = FrameEncoder.jpeg(src, width: 8) else {
            check(false, "深度：深度の画像のテスト用の JPEG を作れない"); return
        }
        let b64 = jpeg.base64EncodedString()
        let line = #"{"t":7,"pose":[],"depth":{"on":true,"state":"ready","ms":50},"depth_preview":""# + b64
            + #"","depth_range":[1.04,6.2]}"#
        if let f = LandmarkFrame(jsonLine: Data(line.utf8)), let p = f.depthPreview {
            check(p.image.width == 8 && p.image.height == 4 && p.near == 1.04 && p.far == 6.2
                  && p.title == "深度（近 1.0 m・遠 6.2 m）", "深度：結果の depth_preview / depth_range を読む")
        } else {
            check(false, "深度：結果の depth_preview を読めない")
        }
        check(LandmarkFrame(jsonLine: Data(#"{"t":8,"pose":[],"depth":{"on":true,"state":"ready"}}"#.utf8))?.depthPreview == nil,
              "深度：depth_preview の無いフレームには深度の画像が無い（前の画像を出し続ける）")
        check(DepthPreview(json: ["depth_preview": "これは base64 ではない", "depth_range": [1.0, 2.0]]) == nil
              && DepthPreview(json: ["depth_preview": Data("not a jpeg".utf8).base64EncodedString(), "depth_range": [1.0, 2.0]]) == nil,
              "深度：base64 や JPEG として読めなければ使わない")
        check(DepthPreview(json: ["depth_preview": b64]) == nil
              && DepthPreview(json: ["depth_preview": b64, "depth_range": [1.0]]) == nil
              && DepthPreview(json: ["depth_preview": b64, "depth_range": [3.0, 1.0]]) == nil
              && DepthPreview(json: ["depth_preview": b64, "depth_range": [1.0, "x"]]) == nil,
              "深度：depth_range が [近, 遠] の数値 2 つでなければ使わない")
        check(DepthPreview.parseRange([0.5, 0.5])?.far == 0.5, "深度：近と遠が同じ範囲は受け付ける")
    }

    private static func checkNormalizeFixture(_ path: String, _ check: (Bool, String) -> Void) {
        guard let data = FileManager.default.contents(atPath: path),
              let root = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let aspect = (root["aspect"] as? NSNumber)?.doubleValue,
              let cases = root["cases"] as? [[String: Any]] else {
            check(false, "正規化の照合用データを読めない: \(path)")
            return
        }
        let tol = (root["tolerance"] as? NSNumber)?.doubleValue ?? 1e-6
        func rows(_ v: Any?) -> [[Double]] {
            (v as? [[NSNumber]])?.map { $0.map(\.doubleValue) } ?? []
        }
        func landmarks(_ v: Any?) -> [Landmark] {
            rows(v).map { r in Landmark(x: r[0], y: r[1], z: r[2], visibility: r.count > 3 ? r[3] : 1) }
        }
        var maxErr = 0.0, maxWhere = ""
        var problems: [String] = []
        var people = 0
        /// 期待値との差を記録する（形の違いは problems に入れる）
        func cmp(_ a: Double, _ b: Double, _ what: @autoclosure () -> String) {
            let e = abs(a - b)
            if !(e <= tol) { problems.append("\(what()): swift=\(a) python=\(b)") }
            if !e.isFinite { maxErr = .infinity; maxWhere = what() } else if e > maxErr { maxErr = e; maxWhere = what() }
        }
        func cmpPoints(_ a: [SIMD2<Double>], _ b: [[Double]], _ what: String) {
            guard a.count == b.count else { problems.append("\(what): 点の数 \(a.count) != \(b.count)"); return }
            for (i, (p, q)) in zip(a, b).enumerated() {
                cmp(p.x, q[0], "\(what)[\(i)].x"); cmp(p.y, q[1], "\(what)[\(i)].y")
            }
        }
        func cmpNorm(_ n: NormPerson?, _ e: Any?, _ what: String) {
            guard let e = e as? [String: Any] else {
                if n != nil { problems.append("\(what): Swift だけ正規化できた") }
                return
            }
            guard let n else { problems.append("\(what): Swift で正規化できない"); return }
            let pose = rows(e["pose"])
            cmpPoints(n.pose, pose.map { Array($0.prefix(2)) }, "\(what).pose")
            if pose.count == n.poseVisibility.count {
                for (i, r) in pose.enumerated() where r.count > 2 { cmp(n.poseVisibility[i], r[2], "\(what).pose[\(i)].vis") }
            }
            cmpPoints(n.face, rows(e["face"]), "\(what).face")
            cmpPoints(n.leftHand, rows(e["left"]), "\(what).left")
            cmpPoints(n.rightHand, rows(e["right"]), "\(what).right")
        }

        var previous: [Int: LandmarkFrame] = [:]
        for (ci, c) in cases.enumerated() {
            let ts = (c["timestamp_ms"] as? NSNumber)?.intValue ?? 0
            let refSlot = (c["reference"] as? NSNumber)?.intValue ?? 1
            let entries = c["people"] as? [[String: Any]] ?? []
            var frames: [Int: LandmarkFrame] = [:]
            var order: [Int] = []
            for e in entries {
                guard let input = e["input"] as? [String: Any],
                      let slot = (input["slot"] as? NSNumber)?.intValue else { continue }
                var f = LandmarkFrame.empty(timestampMs: ts)
                f.pose = landmarks(input["pose"])
                f.poseWorld = landmarks(input["world"])
                f.face = landmarks(input["face"])
                f.leftHand = landmarks(input["left"])
                f.rightHand = landmarks(input["right"])
                f.slot = slot
                frames[slot] = f
                order.append(slot)
            }
            let norms = frames.mapValues { PoseNormalizer.normalize($0, aspect: aspect) }
            let ref = norms[refSlot] ?? nil
            for (e, slot) in zip(entries, order) {
                people += 1
                let tag = "case\(ci).slot\(slot)"
                let n = norms[slot] ?? nil
                cmpNorm(n, e["normalized"], "\(tag).normalized")
                // 人物ごとの指標（aspect 付き．速度は前のケースの同じ番号の人物との差）
                let m = MotionMetrics.compute(frames[slot]!, previous: previous[slot], aspect: aspect)
                let em = (e["metrics"] as? [String: NSNumber]) ?? [:]
                let swiftKeys = Set(m.keys.map(\.rawValue)), pyKeys = Set(em.keys)
                if swiftKeys != pyKeys {
                    problems.append("\(tag).metrics: 項目が違う swift だけ=\(swiftKeys.subtracting(pyKeys).sorted()) "
                                    + "python だけ=\(pyKeys.subtracting(swiftKeys).sorted())")
                }
                for (k, v) in m { if let ev = em[k.rawValue] { cmp(v, ev.doubleValue, "\(tag).metrics.\(k.rawValue)") } }

                guard e["retargeted"] != nil || e["bone_angle_diffs"] != nil || e["joint_offsets"] != nil else { continue }
                guard let n, let ref else { problems.append("\(tag): 基準の人か本人を正規化できない"); continue }
                let rt = PoseNormalizer.retarget(n, to: ref)
                cmpNorm(rt, e["retargeted"], "\(tag).retargeted")
                // 録画の再生で持つ縮めた形（顔は輪郭だけ）でも同じ結果になるか
                let rtc = PoseNormalizer.retarget(n.compacted(), to: ref.compacted())
                cmpPoints(rtc.faceOval, rt.faceOval.map { [$0.x, $0.y] }, "\(tag).retargeted(compacted).faceOval")
                // 骨の向きの差は合わせ込む前の人で，ずれの点は合わせ込んだ人で比べる（生成スクリプトと同じ）
                let diffs = PoseNormalizer.boneAngleDiffs(n, ref)
                let eDiffs = e["bone_angle_diffs"] as? [[Any]] ?? []
                if diffs.map(\.name) != eDiffs.map({ $0.first as? String ?? "" }) {
                    problems.append("\(tag).bone_angle_diffs: 部位が違う \(diffs.map(\.name))")
                } else {
                    for (d, ed) in zip(diffs, eDiffs) {
                        cmp(d.degrees, (ed[1] as? NSNumber)?.doubleValue ?? .nan, "\(tag).bone_angle_diffs.\(d.name)")
                    }
                }
                let offs = PoseNormalizer.jointOffsets(rt, ref)
                let eOffs = e["joint_offsets"] as? [[Any]] ?? []
                if offs.map(\.name) != eOffs.map({ $0.first as? String ?? "" }) {
                    problems.append("\(tag).joint_offsets: 点が違う \(offs.map(\.name))")
                } else {
                    for (o, eo) in zip(offs, eOffs) {
                        let pt = (eo[1] as? [NSNumber])?.map(\.doubleValue) ?? [.nan, .nan]
                        cmp(o.point.x, pt[0], "\(tag).joint_offsets.\(o.name).x")
                        cmp(o.point.y, pt[1], "\(tag).joint_offsets.\(o.name).y")
                        cmp(o.distance, (eo[2] as? NSNumber)?.doubleValue ?? .nan, "\(tag).joint_offsets.\(o.name).d")
                    }
                }
            }
            previous = frames
        }
        for p in problems.prefix(20) { print("     \(p)") }
        check(problems.isEmpty && !cases.isEmpty,
              "正規化の照合（Python 版と一致）: \(cases.count) ケース / \(people) 人，最大誤差 \(String(format: "%.3g", maxErr))（\(maxWhere)）"
              + "（許容 \(tol)）" + (problems.isEmpty ? "" : "，不一致 \(problems.count) 件"))
    }

    /// 人物タイルの切り出し：枠の形・大きさによらず画像の大きさが一定か，画像の外にはみ出した部分が
    /// クリップされず（縦横比を保ち）黒で埋まるか。元画像は上半分が赤・下半分が緑（上下の向きも確かめる）
    private static func checkTileCrop(_ check: (Bool, String) -> Void) {
        let size = CGSize(width: 640, height: 480)
        let space = CGColorSpaceCreateDeviceRGB()
        let info = CGImageAlphaInfo.premultipliedLast.rawValue
        guard let src = CGContext(data: nil, width: 640, height: 480, bitsPerComponent: 8, bytesPerRow: 0,
                                  space: space, bitmapInfo: info) else {
            check(false, "タイル検査用の画像を作れない")
            return
        }
        src.setFillColor(CGColor(red: 0, green: 1, blue: 0, alpha: 1))
        src.fill(CGRect(x: 0, y: 0, width: 640, height: 240))     // 下半分（CoreGraphics は左下原点）
        src.setFillColor(CGColor(red: 1, green: 0, blue: 0, alpha: 1))
        src.fill(CGRect(x: 0, y: 240, width: 640, height: 240))   // 上半分
        guard let image = src.makeImage() else { return }

        /// タイル画像の (fx, fy)（左上原点の割合）の画素 (r, g, b)
        func pixel(_ img: CGImage, _ fx: CGFloat, _ fy: CGFloat) -> (Int, Int, Int)? {
            let w = img.width, h = img.height
            var buf = [UInt8](repeating: 0, count: w * h * 4)
            let ok: Bool = buf.withUnsafeMutableBytes { raw in
                guard let ctx = CGContext(data: raw.baseAddress, width: w, height: h, bitsPerComponent: 8,
                                          bytesPerRow: w * 4, space: space, bitmapInfo: info) else { return false }
                ctx.draw(img, in: CGRect(x: 0, y: 0, width: w, height: h))
                return true
            }
            guard ok else { return nil }
            let x = min(w - 1, Int(fx * CGFloat(w))), y = min(h - 1, Int(fy * CGFloat(h)))
            let i = (y * w + x) * 4
            return (Int(buf[i]), Int(buf[i + 1]), Int(buf[i + 2]))
        }
        func isBlack(_ p: (Int, Int, Int)?) -> Bool { p.map { $0.0 < 16 && $0.1 < 16 && $0.2 < 16 } ?? false }
        func isRed(_ p: (Int, Int, Int)?) -> Bool { p.map { $0.0 > 200 && $0.1 < 50 && $0.2 < 50 } ?? false }

        // 形・大きさの違う枠（縦長・横長・小・大・画像からはみ出す）を同じ縦横比で切り出す
        let boxes = [CGRect(x: 0.4, y: 0.2, width: 0.1, height: 0.6), CGRect(x: 0.2, y: 0.4, width: 0.6, height: 0.15),
                     CGRect(x: 0.45, y: 0.45, width: 0.03, height: 0.05), CGRect(x: 0.05, y: 0.05, width: 0.9, height: 0.9),
                     CGRect(x: 0.85, y: 0.3, width: 0.2, height: 0.4)]
        for aspect in [CGFloat(0.75), 1.6] {
            let expected = PersonTiles.tileSize(aspect: aspect)
            var sizes = Set<String>()
            var shapeOK = true
            for b in boxes {
                guard let r = PersonTiles.cropRect(for: b, imageSize: size, aspect: aspect) else { shapeOK = false; continue }
                shapeOK = shapeOK && abs(r.width / r.height - aspect) < 1e-6
                    && abs(r.midX - b.midX * size.width) < 1e-6 && abs(r.midY - b.midY * size.height) < 1e-6
                    && r.width >= b.width * size.width && r.height >= b.height * size.height
                for bg in [image, nil] {
                    let t = SkeletonRenderer.personTile(nil, background: bg, crop: r, fullSize: size, outputSize: expected)
                    sizes.insert(t.map { "\($0.width)x\($0.height)" } ?? "nil")
                }
            }
            check(shapeOK, "cropRect は枠の中心のまま縦横比 \(aspect) に広げる（枠を含む）")
            check(sizes == ["\(Int(expected.width))x\(PersonTiles.tileHeight)"],
                  "枠の形・大きさによらずタイル画像は \(Int(expected.width))×\(PersonTiles.tileHeight)（得られた大きさ: \(sizes.sorted())）")
        }
        check(PersonTiles.cellAspects(for: CGSize(width: 1000, height: 300))[1].map { abs($0 - (498.0 / 300)) < 1e-6 } ?? false,
              "マスの縦横比：横 1 列 2 タイル（間隔 4）")
        check(PersonTiles.cellAspects(for: CGSize(width: 1000, height: 300))[5].map { abs($0 - (992.0 / 3 / 148)) < 1e-6 } ?? false,
              "マスの縦横比：5 人は 2×3")

        // 右端からはみ出す枠：クリップせず縦横比を保ち，はみ出した部分は黒
        let right = CGRect(x: 0.85, y: 0.3, width: 0.2, height: 0.4)
        if let r = PersonTiles.cropRect(for: right, imageSize: size, aspect: 0.75),
           let t = SkeletonRenderer.personTile(nil, background: image, crop: r, fullSize: size,
                                               outputSize: PersonTiles.tileSize(aspect: 0.75)) {
            check(r.maxX > size.width && abs(r.width / r.height - 0.75) < 1e-6, "右にはみ出す枠：切り出し範囲はクリップしない")
            check(isBlack(pixel(t, 0.95, 0.4)) && isRed(pixel(t, 0.3, 0.4)), "右にはみ出す枠：外は黒，内側は元画像")
        } else {
            check(false, "右にはみ出す枠のタイルを作れない")
        }
        // 上端からはみ出す横長の枠：上が黒，下に元画像（上半分の赤）が来る（上下が逆になっていない）
        let top = CGRect(x: 0.3, y: 0.0, width: 0.4, height: 0.2)
        if let r = PersonTiles.cropRect(for: top, imageSize: size, aspect: 0.75),
           let t = SkeletonRenderer.personTile(nil, background: image, crop: r, fullSize: size,
                                               outputSize: PersonTiles.tileSize(aspect: 0.75)) {
            check(r.minY < 0 && abs(r.width / r.height - 0.75) < 1e-6, "上にはみ出す枠：切り出し範囲はクリップしない")
            check(isBlack(pixel(t, 0.5, 0.1)) && isRed(pixel(t, 0.5, 0.8)), "上にはみ出す枠：上は黒，下は元画像の上半分")
        } else {
            check(false, "上にはみ出す枠のタイルを作れない")
        }
        // skeleton 表示（背景なし）もはみ出しの有無によらず同じ大きさ
        if let r = PersonTiles.cropRect(for: top, imageSize: size, aspect: 0.75),
           let t = SkeletonRenderer.personTile(nil, background: nil, crop: r, fullSize: size,
                                               outputSize: PersonTiles.tileSize(aspect: 0.75)) {
            check(t.height == PersonTiles.tileHeight, "skeleton のスケッチ背景も固定の高さ")
        }
        check(PersonTiles.cropRect(for: CGRect(x: 0.5, y: 0.5, width: 0.001, height: 0.001), imageSize: size, aspect: 0.75) == nil,
              "小さすぎる枠は切り出さない")
    }

    /// `--import <動画> [サイドカーdir] [出力先]`：アプリの「動画を処理…」と同じ VideoImporter を GUI 無しで動かす
    static func runImport(arguments: [String]) -> Int32 {
        guard let i = arguments.firstIndex(of: "--import"), i + 1 < arguments.count else { return 2 }
        let videoURL = URL(fileURLWithPath: arguments[i + 1])
        let sidecar = URL(fileURLWithPath: i + 2 < arguments.count ? arguments[i + 2]
                          : FileManager.default.currentDirectoryPath + "/landmarker")
        let outputRoot = URL(fileURLWithPath: i + 3 < arguments.count ? arguments[i + 3]
                             : FileManager.default.temporaryDirectory.appendingPathComponent("MotionLandmarker_import").path)
        guard let uv = SidecarBootstrap.locateUV() else { print("uv not found"); return 1 }
        let client = LandmarkerClient()
        let ready = DispatchSemaphore(value: 0)
        client.onReady = { ready.signal() }
        let exited = DispatchSemaphore(value: 0)
        client.onExit = { code, log in
            if code != 0 { print("sidecar exited \(code)\n\(log)") }
            exited.signal()
        }
        let pipeline = LandmarkPipeline(client: client)
        // 環境変数 ML_IMPORT_DEPTH=1 で深度推定を使って処理する（アプリの「深度（研究用）」をオンにしたのと同じ．
        // 依存関係が無ければ uv sync --extra depth で入れる）。1 人モードの塗りつぶし（ML_IMPORT_DEPTH_MASK=1）は使わない。
        // アプリの設定（UserDefaults）は読み書きしない
        let env = ProcessInfo.processInfo.environment
        let useDepth = env["ML_IMPORT_DEPTH"] == "1"
        // アプリと同じ sync を先に行う（素の uv sync で壊れた cv2 もここで直る）
        do {
            try SidecarBootstrap.sync(uv: uv, project: sidecar,
                                      withDepth: useDepth || SidecarBootstrap.hasDepthExtra(project: sidecar))
        } catch { print("sidecar sync failed: \(error)"); return 1 }
        do { try client.start(uv: uv, project: sidecar) } catch { print("sidecar start failed: \(error)"); return 1 }
        guard ready.wait(timeout: .now() + 120) == .success else { print("sidecar did not become ready"); return 1 }
        if useDepth {
            // 画面のチェックと同じくカメラ映像用の設定にしておく（VideoImporter が処理の間だけ同期に切り替える）
            let config = DepthConfig(on: true, sync: false)
            // let config = DepthConfig(on: true, sync: false, singleMask: env["ML_IMPORT_DEPTH_MASK"] == "1")
            pipeline.onDepthStatus = { s in print("depth status: \(s.state.rawValue) \(s.error ?? "")") }
            pipeline.setDepth(config)
        }
        // アプリ内と同じ条件にするため，環境変数 ML_FAKE_CAMERA に動画を指定すると
        // 別スレッドからカメラ相当のフレームを流し続ける（処理開始まで 1 秒流し，処理中は捨てられる）
        var fakeCameraRunning = true
        if let camPath = ProcessInfo.processInfo.environment["ML_FAKE_CAMERA"] {
            Thread.detachNewThread {
                let asset = AVURLAsset(url: URL(fileURLWithPath: camPath))
                guard let track = asset.tracks(withMediaType: .video).first,
                      let reader = try? AVAssetReader(asset: asset) else { return }
                let out = AVAssetReaderTrackOutput(track: track, outputSettings: [
                    kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA])
                reader.add(out); reader.startReading()
                var ms = 0
                while fakeCameraRunning, let sb = out.copyNextSampleBuffer() {
                    if let pb = CMSampleBufferGetImageBuffer(sb) { pipeline.handleCameraFrame(pb, ms) }
                    ms += 33; usleep(33_000)
                }
            }
            sleep(1)
        }
        pipeline.setCameraPaused(true)
        defer { fakeCameraRunning = false }
        // 環境変数 ML_PERSON_MODE=2 で複数人モードを検証する
        let multi = ProcessInfo.processInfo.environment["ML_PERSON_MODE"] == "2"
        if multi {
            let switched = DispatchSemaphore(value: 0)
            pipeline.onModeReply = { _, m, error in print("mode -> \(m)" + (error.map { " error=\($0)" } ?? "")); switched.signal() }
            pipeline.setPersonMode(2)
            guard switched.wait(timeout: .now() + 300) == .success else { print("mode switch timed out"); return 1 }
        }
        do {
            let r = try VideoImporter.run(videoURL: videoURL, outputRoot: outputRoot, pipeline: pipeline,
                                          multiPerson: multi,
                                          progress: { done, total in if done % 50 == 0 { print("\(done)/\(total)") } },
                                          isCancelled: { false })
            print("imported stem=\(r.stem) frames=\(r.frames) skipped=\(r.skippedVideoFrames) overlay=\(r.overlayURL.path)"
                  + (r.depthNote.map { " depth_note=\($0)" } ?? "") + " bgra_fallback=\(r.bgraFallbackFrames)"
                  + (r.trackInfoNote.map { " track_note=\($0)" } ?? ""))
        } catch {
            print("import failed: \(error.localizedDescription)")
            // サイドカーが終了していれば，その標準エラーの末尾（onExit）を出してから終わる
            if !client.isRunning { _ = exited.wait(timeout: .now() + 5) }
            client.stop(); return 1
        }
        client.stop()
        return 0
    }

    static func run(arguments: [String]) -> Int32 {
        guard let i = arguments.firstIndex(of: "--check"), i + 1 < arguments.count else { return 2 }
        let videoPath = arguments[i + 1]
        let sidecar = URL(fileURLWithPath: i + 2 < arguments.count ? arguments[i + 2]
                          : FileManager.default.currentDirectoryPath + "/landmarker")
        let outputRoot = URL(fileURLWithPath: i + 3 < arguments.count ? arguments[i + 3]
                             : FileManager.default.temporaryDirectory.appendingPathComponent("MotionLandmarker_check").path)
        guard let uv = SidecarBootstrap.locateUV() else { print("uv not found"); return 1 }

        let client = LandmarkerClient()
        let ready = DispatchSemaphore(value: 0)
        let done = DispatchSemaphore(value: 0)
        client.onReady = { ready.signal() }
        client.onExit = { code, log in if code != 0 { print("sidecar exited \(code)\n\(log)") } }
        let pipeline = LandmarkPipeline(client: client)
        let stats = Stats()
        pipeline.onFrame = { _, frame, _, _, recorded in
            stats.add(frame, recorded: recorded)
            done.signal()
        }
        // アプリと同じ sync を先に行う（素の uv sync で壊れた cv2 もここで直る．深度推定の依存関係は入っていれば残す）
        do {
            try SidecarBootstrap.sync(uv: uv, project: sidecar, withDepth: SidecarBootstrap.hasDepthExtra(project: sidecar))
        } catch { print("sidecar sync failed: \(error)"); return 1 }
        do { try client.start(uv: uv, project: sidecar) } catch { print("sidecar start failed: \(error)"); return 1 }
        guard ready.wait(timeout: .now() + 120) == .success else { print("sidecar did not become ready"); return 1 }

        let asset = AVURLAsset(url: URL(fileURLWithPath: videoPath))
        guard let track = asset.tracks(withMediaType: .video).first,
              let reader = try? AVAssetReader(asset: asset) else { print("cannot open video: \(videoPath)"); return 1 }
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
        ])
        reader.add(output)
        reader.startReading()

        let stem = "check_" + URL(fileURLWithPath: videoPath).deletingPathExtension().lastPathComponent
        var sent = 0
        let start = Date()
        while let sb = output.copyNextSampleBuffer() {
            guard let pb = CMSampleBufferGetImageBuffer(sb) else { continue }
            let ms = Int((CMSampleBufferGetPresentationTimeStamp(sb).seconds * 1000).rounded())
            pipeline.waitUntilIdle()
            pipeline.handleCameraFrame(pb, ms)
            sent += 1
            guard done.wait(timeout: .now() + 30) == .success else { print("timeout at frame \(sent)"); return 1 }
            if sent == 1 {
                // 録画サイズは最初のフレームから決まる（カメラと同じ流れ）
                do { try pipeline.startRecording(outputRoot: outputRoot, stem: stem) } catch {
                    print("recorder failed: \(error)"); return 1
                }
            }
        }
        let elapsed = Date().timeIntervalSince(start)

        let finished = DispatchSemaphore(value: 0)
        let result = ResultBox()
        pipeline.stopRecording { r, e in result.set(r, e); finished.signal() }
        finished.wait()
        client.stop()

        let (recorder, error) = result.get()
        let s = stats.snapshot()
        print("frames sent=\(sent) received=\(s.received) recorded=\(s.recorded) skipped_video=\(recorder?.skippedVideoFrames ?? 0) fps=\(String(format: "%.1f", Double(sent) / elapsed))")
        print("detected face=\(s.face) left=\(s.left) right=\(s.right) pose=\(s.pose)")
        if let error { print("finish error: \(error)"); return 1 }
        if let r = recorder {
            for u in [r.csvDirectory, r.jsonDirectory, r.rawURL, r.overlayURL, r.skeletonURL] { print("output: \(u.path)") }
        }
        return sent == s.received && sent > 0 ? 0 : 1
    }

    private final class Stats: @unchecked Sendable {
        private let lock = NSLock()
        private var received = 0, recorded = 0, face = 0, left = 0, right = 0, pose = 0
        func add(_ f: LandmarkFrame, recorded r: Int) {
            lock.lock(); defer { lock.unlock() }
            received += 1; recorded = r
            if f.face.count == LandmarkFrame.faceCount { face += 1 }
            if f.leftHand.count == LandmarkFrame.handCount { left += 1 }
            if f.rightHand.count == LandmarkFrame.handCount { right += 1 }
            if f.pose.count == LandmarkFrame.poseCount { pose += 1 }
        }
        func snapshot() -> (received: Int, recorded: Int, face: Int, left: Int, right: Int, pose: Int) {
            lock.lock(); defer { lock.unlock() }
            return (received, recorded, face, left, right, pose)
        }
    }

    private final class ResultBox: @unchecked Sendable {
        private let lock = NSLock()
        private var value: (LandmarkRecorder?, Error?) = (nil, nil)
        func set(_ r: LandmarkRecorder?, _ e: Error?) { lock.lock(); value = (r, e); lock.unlock() }
        func get() -> (LandmarkRecorder?, Error?) { lock.lock(); defer { lock.unlock() }; return value }
    }
}
