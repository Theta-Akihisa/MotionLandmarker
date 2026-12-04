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
        guard let track = asset.tracks(withMediaType: .video).first,
              let reader = try? AVAssetReader(asset: asset) else { throw ImportError.cannotOpen }
        let total = Int((asset.duration.seconds * Double(track.nominalFrameRate)).rounded())
        // 書き出す動画・表示の画像は従来どおり BGRA で受け取る（AVFoundation の色の変換．書き出す動画の見た目は変えない）
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
        ])
        reader.add(output)
        // サイドカーへ送る推論用の画像は Python 版（OpenCV）に揃える（InferenceImage）。色空間の情報が無い動画は
        // AVFoundation が BT.709 として RGB にするが OpenCV は BT.601 とするので，同じトラックを YCbCr でも受け取り，
        // OpenCV（swscale）と同じ変換表で BT.601 の RGB にする。情報がある動画はその情報に従う（BGRA をそのまま使う）
        let ext = formatExtensions(of: track)
        var yuvOutput: AVAssetReaderTrackOutput?
        if InferenceImage.usesBT601(formatExtensions: ext) {
            let o = AVAssetReaderTrackOutput(track: track, outputSettings: [
                kCVPixelBufferPixelFormatTypeKey as String: InferenceImage.yuvPixelFormat(formatExtensions: ext),
            ])
            if reader.canAdd(o) { reader.add(o); yuvOutput = o }
        }
        reader.startReading()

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

        var sent = 0
        var recorderStarted = false
        do {
            while let sb = output.copyNextSampleBuffer() {
                if isCancelled() { break }
                // YCbCr の出力も 1 フレーム進める（同じトラックなので同じ時刻のフレームが来る．来なければ BGRA から作る）
                let yuv = yuvOutput?.copyNextSampleBuffer()
                guard let pb = CMSampleBufferGetImageBuffer(sb) else { continue }
                let pts = CMSampleBufferGetPresentationTimeStamp(sb)
                let ms = Int((pts.seconds * 1000).rounded())
                let yuvPB = yuv.flatMap { CMSampleBufferGetPresentationTimeStamp($0) == pts ? CMSampleBufferGetImageBuffer($0) : nil }
                let width = LandmarkPipeline.inferenceWidth
                guard let payload = yuvPB.flatMap({ InferenceImage.payload(yuv: $0, width: width) })
                        ?? InferenceImage.payload(bgra: pb, width: width) else { continue }
                // 送れなかったとき：サイドカーが落ちていれば失敗（成功扱いにしない）。推論中と重なっただけ（画面の操作で
                // 制御メッセージが割り込んだなど）なら，空くのを待って同じフレームを送り直す。何度送っても送れなければ
                // （画像の変換に失敗したなど）飛ばす
                var deadline: TimeInterval?
                for attempt in 0..<sendAttempts {
                    guard pipeline.waitUntilIdle(isCancelled: isCancelled) else { break }
                    deadline = pipeline.handleFileFrame(pb, ms, payload: payload)
                    if deadline != nil { break }
                    if !pipeline.isSidecarRunning { throw ImportError.sidecarExited(sent) }
                    if attempt + 1 < sendAttempts { usleep(20_000) }
                }
                if isCancelled() { break }
                guard let deadline else { continue }
                sent += 1
                try waitProcessed(done, pipeline: pipeline, frame: sent, deadline: deadline)
                if !recorderStarted {
                    // 録画サイズは最初のフレームから決まる（カメラと同じ流れ）。先頭フレームは記録に含めない
                    do { try pipeline.startRecording(outputRoot: outputRoot, stem: stem, multiPerson: multiPerson) } catch {
                        throw ImportError.recorder(error)
                    }
                    recorderStarted = true
                }
                progress(sent, max(total, sent))
            }
            if !isCancelled(), reader.status == .failed { throw ImportError.readFailed(reader.error) }
            guard sent > 0 else { throw ImportError.noFrames }
        } catch {
            // 失敗しても必ず録画を閉じる（閉じないとレコーダーが付いたまま残り，カメラの映像が書き足され続ける）
            reader.cancelReading()
            if recorderStarted { _ = stopRecordingAndWait(pipeline) }
            throw error
        }

        let (recorder, error) = stopRecordingAndWait(pipeline)
        if let error { throw error }
        guard let recorder else { throw ImportError.noFrames }
        return Result(stem: stem, frames: recorder.frameCount, overlayURL: recorder.overlayURL,
                      skippedVideoFrames: recorder.skippedVideoFrames, depthNote: depthNote)
    }

    /// トラックの最初の形式の拡張情報（色空間の情報など）。読めなければ nil
    private static func formatExtensions(of track: AVAssetTrack) -> [String: Any]? {
        let box = ExtensionsBox()
        let loaded = DispatchSemaphore(value: 0)
        Task.detached {
            let fd = try? await track.load(.formatDescriptions).first
            box.set(fd.flatMap { CMFormatDescriptionGetExtensions($0) as? [String: Any] })
            loaded.signal()
        }
        loaded.wait()
        return box.get()
    }

    private final class ExtensionsBox: @unchecked Sendable {
        private let lock = NSLock()
        private var value: [String: Any]?
        func set(_ v: [String: Any]?) { lock.lock(); value = v; lock.unlock() }
        func get() -> [String: Any]? { lock.lock(); defer { lock.unlock() }; return value }
    }

    /// 送ったフレームの処理が終わるのを待つ。短い刻みで待ち，サイドカーが終了したら失敗にする
    /// deadline はそのフレームの結果の期限（handleFileFrame が返した値．重いフレームは長い）
    private static func waitProcessed(_ done: DispatchSemaphore, pipeline: LandmarkPipeline, frame: Int,
                                      deadline: TimeInterval) throws {
        // サイドカーの期限（LandmarkerClient が止まったサイドカーを終了させる）より少しだけ長く待つ
        // 期限はスリープ中に進まない時計（systemUptime）で測る（スリープから戻った直後に期限切れにしない）
        let limit = UptimeDeadline(seconds: deadline + 5)
        while done.wait(timeout: .now() + 0.25) == .timedOut {
            if !pipeline.isSidecarRunning { throw ImportError.sidecarExited(frame) }
            if limit.isExpired() { throw ImportError.timeout(frame) }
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
