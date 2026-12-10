//
//  VideoImporter.swift
//  MotionLandmarker
//
//  動画ファイルを読み込み，カメラと同じパイプラインで全フレームを推論・描画・書き出しする。
//  出力は録画と同じ配置（csv / json / video_raw / video_overlay / video_skeleton），stem は動画のファイル名。
//

import AVFoundation
import Foundation

nonisolated enum VideoImporter {
    struct Result: Sendable {
        let stem: String
        let frames: Int
        let overlayURL: URL
        let skippedVideoFrames: Int
        /// 深度推定を使う設定だったのに使えなかったときの理由（深度なしで処理を続けた）
        var depthNote: String?
        /// 推論用の画像を YCbCr から作れなかったフレームの数（BGRA から作った．Python 版と色が少し違う）
        var bgraFallbackFrames = 0
        /// トラックの情報（色空間・空の編集・回転）を読めなかったときの注記（読めなかった情報は無いものとして処理した）
        var trackInfoNote: String?
    }

    enum ImportError: LocalizedError {
        case cannotOpen, noFrames, timeout(Int), recorder(Error), sidecarExited(Int), readFailed(Error?), closeTimeout
        var errorDescription: String? {
            switch self {
            case .cannotOpen: return "動画を開けません"
            case .noFrames: return "動画からフレームを読み出せません"
            case .timeout(let n): return "推論が応答しません（フレーム \(n)）"
            case .recorder(let e): return "書き出しを開始できません: \(e.localizedDescription)"
            case .sidecarExited(let n): return "処理の途中で推論プロセスが終了しました（フレーム \(n)）"
            case .readFailed(let e): return "動画の読み出しに失敗しました" + (e.map { ": \($0.localizedDescription)" } ?? "")
            case .closeTimeout: return "書き出しを閉じられません（\(Int(VideoImporter.closeTimeout)) 秒で終わりません）"
            }
        }
    }

    /// 録画を閉じる（動画の末尾を書く）のを待つ期限（秒）
    static let closeTimeout: TimeInterval = 60
    /// 送れなかったフレーム（推論中と重なったなど）を送り直す回数
    static let sendAttempts = 5

    /// バックグラウンドスレッドで呼ぶこと。`progress` は (処理済み, 総フレーム数の見込み)。
    static func run(videoURL: URL, outputRoot: URL, pipeline: LandmarkPipeline,
                    multiPerson: Bool = false,
                    progress: @escaping @Sendable (Int, Int) -> Void,
                    isCancelled: @escaping @Sendable () -> Bool) throws -> Result {
        // 処理の間はアイドルスリープを止める（スリープの間は推論が進まず，長い動画の処理が終わらない）
        let activity = ProcessInfo.processInfo.beginActivity(
            options: [.userInitiated, .idleSystemSleepDisabled], reason: "動画ファイルの処理")
        defer { ProcessInfo.processInfo.endActivity(activity) }
        let asset = AVURLAsset(url: videoURL)
        guard let track = asset.tracks(withMediaType: .video).first else { throw ImportError.cannotOpen }
        let fps = Double(track.nominalFrameRate)
        let total = estimatedFrameCount(durationSeconds: asset.duration.seconds, fps: fps)
        // サイドカーへ送る推論用の画像は Python 版（OpenCV）に揃える（InferenceImage）。色空間の情報が無い動画は
        // AVFoundation が BT.709 として RGB にするが OpenCV は BT.601 とするので，同じトラックを YCbCr でも受け取り，
        // OpenCV（swscale）と同じ変換表で BT.601 の RGB にする。情報がある動画はその情報に従う（BGRA をそのまま使う）
        let info = trackInfo(of: track)
        // 回転のメタデータ（iPhone の縦撮りなど）：AVAssetReader は回さずに返すので，Python 版（cv2.VideoCapture は自動で回す）
        // と同じく表示の向きに回してから推論・書き出しに使う（録画の大きさは回した後の最初のフレームから決まる）
        let rotation = VideoRotation(transformA: Double(info.transform.a), b: Double(info.transform.b))
        let yuvFormat = InferenceImage.usesBT601(formatExtensions: info.formatExtensions)
            ? InferenceImage.yuvPixelFormat(formatExtensions: info.formatExtensions) : nil
        // YCbCr の出力を足すと読み出せない動画は，YCbCr なしで開き直す（推論用の画像は BGRA から作る）
        var opened = try openReader(asset: asset, track: track, yuvFormat: yuvFormat)
        // 先頭に空の編集がある動画（映像のトラックが 0 秒より後に始まる）では，AVAssetReader が空の区間に全画素 0 の
        // フレームを 1 枚返す（OpenCV は返さない）。深度推定は最初のフレームで焦点距離を決めて使い回すため，黒い画像から
        // 決まって動画全体の距離がずれる（LISTEN2 の 2 秒で 0.55 倍）。空の区間のフレームは送らない（Python 版とフレーム数を揃える）
        let frameDuration = fps > 0 ? 1 / fps : 1.0 / 30

        let stem = videoURL.deletingPathExtension().lastPathComponent
        // ライブで使った検出器（Holistic の前フレームの状態・YOLO の追跡・覚えている距離）を持ち込まないよう，処理の前に
        // サイドカーの検出器を作り直す（Python 版 importer の reset_tracking と同じ）。応答で人物番号も振り直す
        pipeline.resetDetectorAndWait(isCancelled: isCancelled)
        // 深度推定を使う設定なら，カメラ映像のように間引かず毎フレームその場で推定させる（Python 版 importer と同じ）。
        // 重みの読み込み（初回はダウンロード）を待つ（中止・サイドカーの終了で諦める）。使えなければ深度なしで続け，理由を結果に残す
        let depth = pipeline.currentDepthConfig
        var depthNote: String?
        if depth.on {
            var sync = depth
            sync.sync = true
            let status = pipeline.setDepthAndWait(sync, timeout: 900, isCancelled: isCancelled)
            if status?.isOn != true { depthNote = status?.error ?? "深度推定の準備が応答しません" }
        }
        defer { if depth.on { pipeline.setDepth(depth) } }   // カメラ映像用の設定に戻す
        // 処理の後も作り直す（動画の追跡・人物番号をカメラ映像に持ち込まない）。録画を閉じた後に走る。
        // 中止・アプリの終了のときは応答を待たない（作り直しは送られる）
        defer { pipeline.resetDetectorAndWait(isCancelled: isCancelled) }
        // 処理の直前に送ったカメラのフレームの結果を流し切ってから待ち始める（onProcessed はファイルのフレームでだけ呼ばれる）。
        // 中止したら待たない（中止した深度推定の同期の設定の応答（重みの読み込み）を待ち続けないように．下のループで抜ける）
        _ = pipeline.waitUntilIdle(isCancelled: isCancelled)
        pipeline.drain()
        let done = DispatchSemaphore(value: 0)
        pipeline.onProcessed = { done.signal() }
        defer { pipeline.onProcessed = nil }

        // 推論と重ねて処理する（出力は 1 フレームずつ待つのと同じ）：
        //  - フレーム N の推論中に，このスレッドで N+1 を読み出して変換しておく（先読みは 1 フレームだけ．送る順・読む順は
        //    以前と同じなので，開き直しの判断（送ったフレームの数）と lastSentPTS は変わらない）
        //  - N の結果を受け取ったら（推論が空いたら）N+1 を送る。N の描画・録画は pipeline の queue で並行に進む
        //  - 背圧：処理の終わっていないフレームは推論中のものを除いて 1 つまで（N+1 を送る前に N−1 の処理の終わりを待つ）
        //  - 最初のフレームは処理の終わりを待ってから録画を始める（録画の大きさを決め，記録に含めない）
        var sent = 0
        var recorderStarted = false
        // YCbCr の出力のフレームを BGRA のフレームの時刻に合わせる（一度ずれても読み進めて戻す）
        var aligner = PresentationAligner<CVPixelBuffer>()
        var bgraFallbackFrames = 0
        /// 最後に送ったフレームの時刻（YCbCr なしで開き直したとき，そこまでのフレームを飛ばす）
        var lastSentPTS: CMTime?
        var resumeAfter: CMTime?
        /// 処理が終わった（onProcessed）フレームの数。送った順に終わる（pipeline の queue）
        var processed = 0
        /// 送ったフレームの番号 → 処理の終わりを待つ期限（処理が終わったら消す）
        var limits: [Int: UptimeDeadline] = [:]

        /// 処理が終わったフレームを 1 つ数える（進み具合は 1 フレームずつ順に知らせる）
        func countProcessed() {
            processed += 1
            limits[processed] = nil
            progress(processed, max(total, processed))
        }
        /// フレーム k までの処理が終わるのを待つ。短い刻みで待ち，推論中のフレームを待っている間にサイドカーが終了したら失敗，
        /// 期限（そのフレームの結果の期限＋5 秒．handleFileFrame が返した値）を過ぎたら失敗にする
        func waitProcessed(through k: Int) throws {
            while processed < k {
                if done.wait(timeout: .now() + 0.25) == .success { countProcessed(); continue }
                let frame = processed + 1
                // 送ったばかりのフレームより前のフレームは結果を受け取り済み（次を送ったのは推論が空いた後）
                if frame == sent, !pipeline.isSidecarRunning { throw ImportError.sidecarExited(sent) }
                if limits[frame]?.isExpired() == true { throw ImportError.timeout(frame) }
            }
        }
        /// 送ったフレームの結果を受け取る（推論が空く）のを待つ。中止されたら false。
        /// 送ったフレームの処理が終わるまではその期限で諦める（終わった後も空かないのは画面の操作の制御メッセージ．
        /// 以前と同じく期限なしで待つ）。サイドカーが終了したら空いたことになり，送れずに失敗する（sidecarExited）。
        /// 送るのを待っている制御メッセージがあれば，それが送られるまで次のフレームを送らずに譲る
        func waitSendable() throws -> Bool {
            while pipeline.isInferenceBusy || pipeline.isControlWaiting {
                if isCancelled() { return false }
                if done.wait(timeout: .now() + 0.001) == .success { countProcessed(); continue }
                if processed < sent, limits[sent]?.isExpired() == true { throw ImportError.timeout(sent) }
            }
            return true
        }

        /// 次に送るフレームを読み出して変換する（送らないフレームは飛ばす）。読み終わり・読み出しの失敗なら end
        func prepareNext(_ output: AVAssetReaderTrackOutput, _ yuvOutput: AVAssetReaderTrackOutput?) -> Next {
            while let sb = output.copyNextSampleBuffer() {
                if isCancelled() { return .cancelled }
                guard let sourcePB = CMSampleBufferGetImageBuffer(sb) else { continue }
                let pts = CMSampleBufferGetPresentationTimeStamp(sb)
                // 時刻の無いサンプル（壊れた動画）は飛ばす（時刻から ms を作れない）
                guard pts.isNumeric else { continue }
                if let resumeAfter, pts <= resumeAfter { continue }   // 開き直す前に送ったフレーム
                if isEmptyEditFrame(pts, emptyRanges: info.emptyRanges, frameDuration: frameDuration) { continue }
                // ms が Int に収まらない時刻（壊れた動画）のサンプルも飛ばす
                guard let ms = Self.presentationMs(pts) else { continue }
                // 同じ時刻の YCbCr のフレーム（無ければ BGRA から作る）
                let yuvPB = yuvOutput.flatMap { o in
                    aligner.take(pts) {
                        while let y = o.copyNextSampleBuffer() {
                            let ypts = CMSampleBufferGetPresentationTimeStamp(y)
                            if ypts.isNumeric, let ypb = CMSampleBufferGetImageBuffer(y) { return (ypts, ypb) }
                        }
                        return nil
                    }
                }
                // 書き出す動画・表示の画像を表示の向きに回す（回さない動画はそのまま）
                guard let pb = rotation.rotated(sourcePB) else { continue }
                let width = LandmarkPipeline.fileInferenceWidth(sourceWidth: CVPixelBufferGetWidth(pb))
                let yuvPayload = yuvPB.flatMap { InferenceImage.payload(yuv: $0, width: width, rotation: rotation) }
                if yuvFormat != nil, yuvPayload == nil { bgraFallbackFrames += 1 }
                guard let payload = yuvPayload ?? InferenceImage.payload(bgra: pb, width: width) else { continue }
                return .frame(Prepared(pts: pts, ms: ms, image: LandmarkPipeline.fileImage(pb), payload: payload))
            }
            return .end
        }

        do {
            reading: while true {
                let (reader, output, yuvOutput) = (opened.reader, opened.output, opened.yuvOutput)
                frames: while true {
                    // 次のフレームを読み出して変換する（送ったフレームの推論中に進む）
                    let f: Prepared
                    switch prepareNext(output, yuvOutput) {
                    case .frame(let p): f = p
                    case .end: break frames
                    case .cancelled: break reading
                    }
                    // 背圧：前の前のフレームの処理（描画・録画）が終わるのを待つ
                    try waitProcessed(through: sent - 1)
                    // 送れなかったとき：サイドカーが落ちていれば失敗（成功扱いにしない）。推論中と重なっただけ（画面の操作で
                    // 制御メッセージが割り込んだなど）なら，空くのを待って同じフレームを送り直す。何度送っても送れなければ
                    // （画像の変換に失敗したなど）飛ばす
                    guard try waitSendable() else { break reading }
                    var deadline: TimeInterval?
                    for attempt in 0..<sendAttempts {
                        guard pipeline.waitUntilIdle(isCancelled: isCancelled) else { break }
                        deadline = pipeline.handleFileFrame(image: f.image, f.ms, payload: f.payload)
                        if deadline != nil { break }
                        if !pipeline.isSidecarRunning { throw ImportError.sidecarExited(sent) }
                        if attempt + 1 < sendAttempts { usleep(20_000) }
                    }
                    if let deadline {
                        sent += 1
                        lastSentPTS = f.pts
                        // 期限はスリープ中に進まない時計（systemUptime）で測る。サイドカーの期限（LandmarkerClient が止まった
                        // サイドカーを終了させる）より少しだけ長く待つ
                        limits[sent] = UptimeDeadline(seconds: deadline + 5)
                    }
                    if isCancelled() { break reading }
                    guard deadline != nil else { continue }
                    if !recorderStarted {
                        // 録画サイズは最初のフレームから決まる（カメラと同じ流れ）。先頭フレームは記録に含めない
                        try waitProcessed(through: sent)
                        do {
                            try pipeline.startRecording(outputRoot: outputRoot, stem: stem, multiPerson: multiPerson,
                                                        waitsForEncoder: true)
                        } catch {
                            throw ImportError.recorder(error)
                        }
                        recorderStarted = true
                    }
                }
                // 読み終わった（か読み出しに失敗した）：送ったフレームの処理が終わるのを待ってから決める
                try waitProcessed(through: sent)
                if isCancelled() || reader.status != .failed { break reading }
                // YCbCr の出力を足した状態で読み出せなくなった（最初のフレームか，最初の BGRA のフレームを送った直後）なら，
                // YCbCr なしで開き直し，送ったフレームの後から続ける（推論用の画像は BGRA から作る）。
                // 先読みは送る直前にしかしないので，送っていないフレームは残っていない
                guard reopensWithoutYUV(sent: sent, hasYUV: yuvOutput != nil) else { throw ImportError.readFailed(reader.error) }
                reader.cancelReading()
                opened = try openReader(asset: asset, track: track, yuvFormat: nil)
                aligner = PresentationAligner()
                resumeAfter = lastSentPTS
            }
            // 中止したときも，送ったフレームの処理が終わるのを待つ（送ったフレームは全部記録する．待てなければそのまま閉じる）
            if processed < sent { try? waitProcessed(through: sent) }
            guard sent > 0 else { throw ImportError.noFrames }
        } catch {
            // 失敗しても必ず録画を閉じる（閉じないとレコーダーが付いたまま残り，カメラの映像が書き足され続ける）
            opened.reader.cancelReading()
            if recorderStarted { _ = stopRecordingAndWait(pipeline) }
            throw error
        }

        let (recorder, error) = stopRecordingAndWait(pipeline)
        if let error { throw error }
        guard let recorder else { throw ImportError.noFrames }
        return Result(stem: stem, frames: recorder.frameCount, overlayURL: recorder.overlayURL,
                      skippedVideoFrames: recorder.skippedVideoFrames, depthNote: depthNote,
                      bgraFallbackFrames: bgraFallbackFrames, trackInfoNote: info.note)
    }

    /// 読み出して変換したフレーム（まだ送っていない）
    private struct Prepared {
        let pts: CMTime
        let ms: Int
        /// 書き出す動画・表示の画像（画素のコピー．作れなければ nil で，送れないフレームとして扱う）
        let image: CGImage?
        let payload: InferencePayload
    }
    /// 次に送るフレームを読んだ結果（フレーム，読み終わり（か読み出しの失敗），中止）
    private enum Next { case frame(Prepared), end, cancelled }

    /// 読み出しに失敗したときに YCbCr の出力なしで開き直すか：YCbCr の出力を足していて，送ったフレームが
    /// 0 か 1（最初の BGRA のフレームの読み出しの後で YCbCr の出力が失敗した）のときだけ。それより後で失敗したら
    /// 開き直さない（推論用の画像の色が途中で変わるため．読み出しの失敗にする）
    static func reopensWithoutYUV(sent: Int, hasYUV: Bool) -> Bool { hasYUV && sent <= 1 }

    private struct OpenedReader {
        let reader: AVAssetReader
        /// 書き出す動画・表示の画像（BGRA．AVFoundation の色の変換．書き出す動画の見た目は変えない）
        let output: AVAssetReaderTrackOutput
        /// 推論用の画像（YCbCr．色空間の情報が無い動画だけ）
        let yuvOutput: AVAssetReaderTrackOutput?
    }

    /// 読み出しを始める。YCbCr の出力を足すと始められなければ，YCbCr なしで開き直す
    private static func openReader(asset: AVAsset, track: AVAssetTrack, yuvFormat: OSType?) throws -> OpenedReader {
        func open(withYUV: Bool) -> OpenedReader? {
            guard let reader = try? AVAssetReader(asset: asset) else { return nil }
            let output = AVAssetReaderTrackOutput(track: track, outputSettings: [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            ])
            // 読み出したバッファは書き換えない（回転は別のバッファに書き，推論用の画像・書き出す画像は読んで作る．保持するのは
            // 合わせ待ちの YCbCr の 1 枚だけ）ので，デコーダのバッファをコピーせずに受け取る
            output.alwaysCopiesSampleData = false
            guard reader.canAdd(output) else { return nil }
            reader.add(output)
            var yuvOutput: AVAssetReaderTrackOutput?
            if withYUV, let yuvFormat {
                let o = AVAssetReaderTrackOutput(track: track, outputSettings: [
                    kCVPixelBufferPixelFormatTypeKey as String: yuvFormat,
                ])
                o.alwaysCopiesSampleData = false
                if reader.canAdd(o) { reader.add(o); yuvOutput = o }
            }
            guard reader.startReading() else { return nil }
            return OpenedReader(reader: reader, output: output, yuvOutput: yuvOutput)
        }
        if yuvFormat != nil, let r = open(withYUV: true) { return r }
        guard let r = open(withYUV: false) else { throw ImportError.cannotOpen }
        return r
    }

    /// トラックの形式の拡張情報（色空間の情報など．読めなければ nil），空の編集の区間（動画の時刻），回転のメタデータ
    private struct TrackInfo: @unchecked Sendable {
        var formatExtensions: [String: Any]?
        var emptyRanges: [CMTimeRange] = []
        var transform: CGAffineTransform = .identity
        /// 読めなかった情報（期限切れ・失敗）の注記（全部読めたら nil）
        var note: String?
    }

    /// トラックの情報を読む期限（秒）。期限までに読めなかった情報は無いもの（色空間の情報が無い・空の編集なし・回転なし）
    /// として続け，結果に注記を残す
    static let trackInfoTimeout: TimeInterval = 10

    /// トラックの情報を 1 つずつ別に読む（1 つが読めなくても他は使う）
    private static func trackInfo(of track: AVAssetTrack) -> TrackInfo {
        let box = TrackInfoBox()
        let group = DispatchGroup()
        // 同期の formatDescriptions / segments / preferredTransform は使わない（非推奨）。読み込みが終わらなくても期限で諦める
        func load(_ key: TrackInfoBox.Key, _ body: @escaping @Sendable () async throws -> Void) {
            group.enter()
            Task.detached {
                do { try await body(); box.done(key, error: nil) } catch { box.done(key, error: error) }
                group.leave()
            }
        }
        load(.format) {
            let fds = try await track.load(.formatDescriptions)
            box.update { $0.formatExtensions = fds.first.flatMap { CMFormatDescriptionGetExtensions($0) as? [String: Any] } }
        }
        load(.segments) {
            let segments = try await track.load(.segments)
            box.update { $0.emptyRanges = segments.filter(\.isEmpty).map(\.timeMapping.target) }
        }
        load(.transform) {
            let t = try await track.load(.preferredTransform)
            box.update { $0.transform = t }
        }
        _ = group.wait(timeout: .now() + trackInfoTimeout)
        return box.result()
    }

    private final class TrackInfoBox: @unchecked Sendable {
        enum Key: String, CaseIterable {
            case format = "色空間", segments = "空の編集", transform = "回転"
        }
        private let lock = NSLock()
        private var value = TrackInfo()
        private var finished: [Key: Error?] = [:]
        func update(_ body: (inout TrackInfo) -> Void) { lock.lock(); body(&value); lock.unlock() }
        func done(_ key: Key, error: Error?) { lock.lock(); finished[key] = .some(error); lock.unlock() }
        /// 読めた情報と，読めなかった情報の注記
        func result() -> TrackInfo {
            lock.lock(); defer { lock.unlock() }
            var v = value
            let problems: [String] = Key.allCases.compactMap { key in
                guard let entry = finished[key] else { return "\(key.rawValue)（\(Int(VideoImporter.trackInfoTimeout)) 秒で読めません）" }
                return entry.map { "\(key.rawValue)（\($0.localizedDescription)）" }
            }
            if !problems.isEmpty {
                v.note = "動画のトラックの情報を読めなかったので無いものとして処理しました: " + problems.joined(separator: "，")
            }
            return v
        }
    }

    /// 総フレーム数の見込み（進み具合の表示だけに使う）。長さ・フレームレートが分からない（NaN・無限大）か Int に
    /// 収まらない動画では 0（表示は処理済みの数を総数とする）
    static func estimatedFrameCount(durationSeconds: Double, fps: Double) -> Int {
        let n = (durationSeconds * fps).rounded()
        guard n.isFinite, n > 0 else { return 0 }
        return Int(exactly: n) ?? 0
    }

    /// サンプルの時刻（ms．四捨五入）。NaN・無限大か Int に収まらない時刻なら nil（Int(_:) はトラップする）
    static func presentationMs(_ pts: CMTime) -> Int? {
        Int(exactly: (pts.seconds * 1000).rounded())
    }

    /// 空の編集の区間に AVAssetReader が返すフレーム（全画素 0）か。そのフレームは区間の始めの時刻に来る。
    /// 区間の終わりの直前に来る本来のフレーム（編集の長さの丸めで 0.01 ms ほど早い．off0.02 の動画）は残すため，
    /// 区間の終わりから半フレーム（区間が短ければその半分）までは空の区間とみなさない
    static func isEmptyEditFrame(_ pts: CMTime, emptyRanges: [CMTimeRange], frameDuration: Double) -> Bool {
        let t = pts.seconds
        return emptyRanges.contains { r in
            let start = r.start.seconds, end = r.end.seconds
            guard start.isFinite, end.isFinite, end > start else { return false }
            return t >= start && t < end - min(frameDuration / 2, (end - start) / 2)
        }
    }

    /// 2 つ目の出力（YCbCr）のフレームを 1 つ目の出力（BGRA）のフレームの時刻に合わせる。
    /// 時刻が前のフレームは捨てて読み進め，後のフレームは次の BGRA のフレームのために残す
    struct PresentationAligner<Item> {
        private var held: (pts: CMTime, item: Item)?
        /// 同じ時刻のフレームが無かった（BGRA から作った）フレームの数
        private(set) var unmatched = 0

        /// pts のフレームに合う 2 つ目の出力のフレーム。next は 2 つ目の出力の次のフレーム（終わりなら nil）
        mutating func take(_ pts: CMTime, next: () -> (CMTime, Item)?) -> Item? {
            while true {
                let h: (pts: CMTime, item: Item)
                if let held { h = held } else {
                    guard let n = next() else { unmatched += 1; return nil }
                    h = (n.0, n.1)
                }
                held = nil
                if h.pts == pts { return h.item }
                if h.pts > pts { held = h; unmatched += 1; return nil }
            }
        }
    }

    /// 録画を閉じるのを待つ。closeTimeout 秒で終わらなければ諦めてエラーにする（書き出しが止まっても処理が終わるように）
    private static func stopRecordingAndWait(_ pipeline: LandmarkPipeline) -> (LandmarkRecorder?, Error?) {
        let finished = DispatchSemaphore(value: 0)
        let box = ResultBox()
        pipeline.stopRecording { r, e in box.set(r, e); finished.signal() }
        if finished.wait(timeout: .now() + closeTimeout) == .timedOut { return (nil, ImportError.closeTimeout) }
        return box.get()
    }

    private final class ResultBox: @unchecked Sendable {
        private let lock = NSLock()
        private var value: (LandmarkRecorder?, Error?) = (nil, nil)
        func set(_ r: LandmarkRecorder?, _ e: Error?) { lock.lock(); value = (r, e); lock.unlock() }
        func get() -> (LandmarkRecorder?, Error?) { lock.lock(); defer { lock.unlock() }; return value }
    }
}
