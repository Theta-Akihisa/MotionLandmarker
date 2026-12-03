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
        case cannotOpen, noFrames, timeout(Int), recorder(Error), sidecarExited(Int), readFailed(Error?)
        var errorDescription: String? {
            switch self {
            case .cannotOpen: return "動画を開けません"
            case .noFrames: return "動画からフレームを読み出せません"
            case .timeout(let n): return "推論が応答しません（フレーム \(n)）"
            case .recorder(let e): return "書き出しを開始できません: \(e.localizedDescription)"
            case .sidecarExited(let n): return "処理の途中で推論プロセスが終了しました（フレーム \(n)）"
            case .readFailed(let e): return "動画の読み出しに失敗しました" + (e.map { ": \($0.localizedDescription)" } ?? "")
            }
        }
    }

    /// バックグラウンドスレッドで呼ぶこと。`progress` は (処理済み, 総フレーム数の見込み)。
    static func run(videoURL: URL, outputRoot: URL, pipeline: LandmarkPipeline,
                    multiPerson: Bool = false,
                    progress: @escaping @Sendable (Int, Int) -> Void,
                    isCancelled: @escaping @Sendable () -> Bool) throws -> Result {
        let asset = AVURLAsset(url: videoURL)
        guard let track = asset.tracks(withMediaType: .video).first,
              let reader = try? AVAssetReader(asset: asset) else { throw ImportError.cannotOpen }
        let total = Int((asset.duration.seconds * Double(track.nominalFrameRate)).rounded())
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
        ])
        reader.add(output)
        reader.startReading()

        let stem = videoURL.deletingPathExtension().lastPathComponent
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
        // 処理の直前に送ったカメラのフレームの結果を流し切ってから待ち始める（onProcessed はファイルのフレームでだけ呼ばれる）
        pipeline.waitUntilIdle()
        pipeline.drain()
        let done = DispatchSemaphore(value: 0)
        pipeline.onProcessed = { done.signal() }
        defer { pipeline.onProcessed = nil }

        var sent = 0
        var recorderStarted = false
        do {
            while let sb = output.copyNextSampleBuffer() {
                if isCancelled() { break }
                guard let pb = CMSampleBufferGetImageBuffer(sb) else { continue }
                let ms = Int((CMSampleBufferGetPresentationTimeStamp(sb).seconds * 1000).rounded())
                pipeline.waitUntilIdle()
                guard pipeline.handleFileFrame(pb, ms) else {
                    // 送れなかった：サイドカーが落ちていれば失敗（成功扱いにしない）。画像の変換に失敗しただけなら飛ばす
                    if !pipeline.isSidecarRunning { throw ImportError.sidecarExited(sent) }
                    continue
                }
                sent += 1
                try waitProcessed(done, pipeline: pipeline, frame: sent)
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

    /// 送ったフレームの処理が終わるのを待つ。短い刻みで待ち，サイドカーが終了したら失敗にする
    private static func waitProcessed(_ done: DispatchSemaphore, pipeline: LandmarkPipeline, frame: Int) throws {
        // サイドカーの期限（LandmarkerClient が止まったサイドカーを終了させる）より少しだけ長く待つ
        let limit = Date().addingTimeInterval(LandmarkPipeline.fileFrameDeadline + 5)
        while done.wait(timeout: .now() + 0.25) == .timedOut {
            if !pipeline.isSidecarRunning { throw ImportError.sidecarExited(frame) }
            if Date() > limit { throw ImportError.timeout(frame) }
        }
    }

    private static func stopRecordingAndWait(_ pipeline: LandmarkPipeline) -> (LandmarkRecorder?, Error?) {
        let finished = DispatchSemaphore(value: 0)
        let box = ResultBox()
        pipeline.stopRecording { r, e in box.set(r, e); finished.signal() }
        finished.wait()
        return box.get()
    }

    private final class ResultBox: @unchecked Sendable {
        private let lock = NSLock()
        private var value: (LandmarkRecorder?, Error?) = (nil, nil)
        func set(_ r: LandmarkRecorder?, _ e: Error?) { lock.lock(); value = (r, e); lock.unlock() }
        func get() -> (LandmarkRecorder?, Error?) { lock.lock(); defer { lock.unlock() }; return value }
    }
}
