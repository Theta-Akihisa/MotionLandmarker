//
//  LandmarkPipeline.swift
//  MotionLandmarker
//
//  カメラフレーム → JPEG → サイドカー推論 → 描画 / 指標 / 録画 の流れ。メインアクタの外で動く。
//  状態はすべて `queue` 上で触る。
//

import AVFoundation
import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

/// 複数人モードの 1 フレーム分の表示用データ（1 人モードでは空）
nonisolated struct MultiPersonOutput: Sendable {
    /// 表示する人物の枠（人物番号順．PersonHold で直前の枠を少し残す）
    var boxes: [PersonBox] = []
    /// 人物番号 → 人物タイルの画像（枠で切り出した映像にその人の骨格を現在の表示モードで描いたもの）
    var tiles: [Int: CGImage] = [:]
    /// 人物番号 → その人の指標（このフレームにいない人は含まない）。
    /// 人どうしで比べられるよう，位置と向きの指標は正規化した座標から出す（MotionMetrics.compute の aspect）
    var metrics: [Int: [MetricKind: Double]] = [:]
    /// 複数人（重複）：正規化した全員の骨格の重ね合わせ（分割表示・非表示のときは nil）
    var overlay: PersonOverlay?
    /// 人物番号 → カメラからの距離（m．深度推定を使ったときだけ．見出しに出す）
    var distances: [Int: Double] = [:]
}

nonisolated final class LandmarkPipeline: @unchecked Sendable {
    /// サイドカーに送る画像の幅（高さはアスペクト比から）。ランドマークは正規化座標なので表示解像度に影響しない。
    static let inferenceWidth = 640

    /// 1 フレームの処理結果：(描画済み画像, フレーム, 指標（中央の人物）, 複数人モードの表示用データ, 録画済みフレーム数)
    var onFrame: (@Sendable (CGImage?, LandmarkFrame, [MetricKind: Double], MultiPersonOutput, Int) -> Void)?

    /// 1 フレームの処理が終わるたびに呼ばれる（onFrame の後）。ファイル処理の同期用
    var onProcessed: (@Sendable () -> Void)?
    /// 深度推定の設定にサイドカーが応答したとき（状態の表示用）
    var onDepthStatus: (@Sendable (DepthStatus) -> Void)?

    private let queue = DispatchQueue(label: "landmark.pipeline")
    /// 制御メッセージ（モード・深度推定）を 1 つずつ順に送るためのキュー。前の応答を待ってから次を送る
    private let controlQueue = DispatchQueue(label: "landmark.control")
    /// 深度推定の設定の応答を待つ側（動画の処理）
    private let depthReplyLock = NSLock()
    private var depthReplyWaiter: (DispatchSemaphore, DepthStatusBox)?
    /// 画面で選んだ深度推定の設定（動画の処理の後に戻す）
    private var depthConfig = DepthConfig()
    private let client: LandmarkerClient
    private var recorder: LandmarkRecorder?
    /// サイドカーへ送った時刻（単調増加）→ (元画像, 元のタイムスタンプ)
    private var pending: [Int: (image: CGImage, originalMs: Int)] = [:]
    private var previousFrame: LandmarkFrame?
    private var frameSize = CGSize(width: 1280, height: 720)
    private var drawOptions = DrawOptions()
    private var liveStyle = LiveStyle.overlay
    /// サイドカーは単調増加のタイムスタンプを要求する。カメラと動画ファイルで時刻の基準が違うため，
    /// 送信時刻には必要に応じてオフセットを足し，結果を受け取るときに元の時刻へ戻す。
    private var wireOffset = 0
    private var lastWire = -1
    /// true のあいだカメラのフレームを捨てる（動画ファイルの処理中）
    private var cameraPaused = false
    /// 人数モード（サイドカーのモード．1: 1 人，2: 複数人）。複数人のときだけ人物番号・タイル・人物ごとの指標を作る
    private var personMode = 1
    /// 複数人の見せ方：false は分割（人物ごとのタイル），true は重複（正規化した骨格の重ね合わせ）。
    /// 検出は同じなので，切り替えてもサイドカーや人物番号は変えない
    private var overlayView = false
    /// 重ね合わせの基準の人（グラフの人物セレクタで選んだ人）
    private var referenceSlot = 1
    /// 追跡 ID → 人物番号（番号の決め方は PersonSlotAssigner 参照）
    private var slotAssigner = PersonSlotAssigner()
    private var personHold = PersonHold()
    /// 人物番号ごとの直前のフレーム（人物ごとの手首の速度用）
    private var previousBySlot: [Int: LandmarkFrame] = [:]
    /// 人物タイルの数 → 表示のマスの縦横比（画面側が映像エリアの大きさから計算して渡す．無ければ既定値）
    private var tileAspects: [Int: CGFloat] = [:]

    init(client: LandmarkerClient) {
        self.client = client
        client.onResult = { [weak self] frame in self?.handleResult(frame) }
        client.onDepth = { [weak self] status in self?.handleDepthReply(status) }
    }

    func setDrawOptions(_ o: DrawOptions) { queue.async { self.drawOptions = o } }
    func setLiveStyle(_ st: LiveStyle) { queue.async { self.liveStyle = st } }
    func setTileAspects(_ a: [Int: CGFloat]) { queue.async { self.tileAspects = a } }
    /// 複数人の見せ方（false: 分割，true: 重複）
    func setOverlayView(_ on: Bool) { queue.async { self.overlayView = on } }
    func setReferenceSlot(_ slot: Int) { queue.async { self.referenceSlot = slot } }

    var currentFrameSize: CGSize { queue.sync { frameSize } }
    var isRecording: Bool { queue.sync { recorder != nil } }

    /// カメラのフレームを捨てるかどうか（動画ファイルの処理中に true にする）
    func setCameraPaused(_ paused: Bool) {
        queue.sync {
            cameraPaused = paused
            previousFrame = nil   // 入力源が変わるので速度の基準をリセット
            resetPeople()         // 追跡 ID も入力源ごとに振り直される
        }
    }

    /// 人物番号の割り当てと人物ごとの状態を捨てる（queue 上で呼ぶ）
    private func resetPeople() {
        slotAssigner.reset()
        personHold.reset()
        previousBySlot.removeAll()
    }

    /// カメラのスレッドから呼ばれる。推論中なら何もしない（フレームを捨てる）。
    func handleCameraFrame(_ pb: CVPixelBuffer, _ ms: Int) {
        guard !queue.sync(execute: { cameraPaused }) else { return }
        submit(pb, originalMs: ms)
    }

    /// 動画ファイルのフレームを送る（呼び出し側で 1 フレームずつ完了を待つこと）
    func handleFileFrame(_ pb: CVPixelBuffer, _ ms: Int) -> Bool {
        submit(pb, originalMs: ms)
    }

    @discardableResult
    private func submit(_ pb: CVPixelBuffer, originalMs: Int) -> Bool {
        guard client.isReady, !client.isBusy,
              let image = FrameEncoder.cgImage(from: pb),
              let jpeg = FrameEncoder.jpeg(image, width: Self.inferenceWidth) else { return false }
        let wire: Int = queue.sync {
            var w = originalMs + wireOffset
            if w <= lastWire {
                wireOffset = lastWire + 1 - originalMs
                w = originalMs + wireOffset
            }
            lastWire = w
            pending[w] = (image, originalMs)
            if pending.count > 4 {
                for k in pending.keys.sorted().dropLast(4) { pending[k] = nil }
            }
            return w
        }
        return client.send(jpeg: jpeg, timestampMs: wire)
    }

    private func handleResult(_ result: LandmarkFrame) {
        queue.async { [self] in
            // 送信時刻で元画像と元のタイムスタンプを引く。見つからなければ最新のものを使う
            let entry = pending.removeValue(forKey: result.timestampMs)
                ?? pending.keys.max().flatMap { pending.removeValue(forKey: $0) }
            var frame = result
            if let entry { frame.timestampMs = entry.originalMs }
            let background = entry?.image
            let size = background.map { CGSize(width: $0.width, height: $0.height) } ?? frameSize
            frameSize = size
            // 表示用の画像（見せ方に応じて背景・ランドマークを出し分ける。録画は常に全部）
            let image: CGImage?
            switch liveStyle {
            case .hidden:
                image = nil
            case .raw:
                image = SkeletonRenderer.image(nil, background: background, size: size, options: drawOptions)
            case .skeleton:
                image = SkeletonRenderer.image(frame, background: nil, size: size, options: drawOptions)
            case .overlay:
                image = SkeletonRenderer.image(frame, background: background, size: size, options: drawOptions)
            }
            let metrics = MotionMetrics.compute(frame, previous: previousFrame)
            previousFrame = frame
            var people = personMode == 2 ? numberPeople(&frame, background: background, size: size) : MultiPersonOutput()
            if personMode == 2 {
                for p in frame.allPeople { if let s = p.slot, let d = p.distanceM { people.distances[s] = d } }
            }
            recorder?.append(frame, background: background, metrics: metrics)
            onFrame?(image, frame, metrics, people, recorder?.frameCount ?? 0)
            onProcessed?()
        }
    }

    /// 複数人モード：人物番号を割り当てて frame に書き込み（録画の people.json に残る），
    /// 人物タイルと人物ごとの指標を作る。queue 上で呼ぶ
    private func numberPeople(_ frame: inout LandmarkFrame, background: CGImage?, size: CGSize) -> MultiPersonOutput {
        // 中央の人物（検出されていれば）が先頭，続いて others
        let centerDetected = frame.pose.count == LandmarkFrame.poseCount
        var people = (centerDetected ? [frame] : []) + frame.others
        let slots = slotAssigner.assign(people.map { ($0.trackID, $0.bbox) }, timestampMs: frame.timestampMs)
        for i in people.indices { people[i].slot = slots[i] }
        if centerDetected { frame.slot = people[0].slot }
        frame.others = Array(people.dropFirst(centerDetected ? 1 : 0))

        var out = MultiPersonOutput()
        var bySlot: [Int: LandmarkFrame] = [:]
        for p in people { if let s = p.slot, p.bbox != nil { bySlot[s] = p } }
        out.boxes = personHold.update(bySlot.map { ($0.key, $0.value.bbox!) }, timestampMs: frame.timestampMs)
        // 人物ごとの指標（速度は同じ番号の前フレームとの差）。人どうしで比べられるよう，位置と向きは正規化した座標から
        let imageAspect = size.height > 0 ? Double(size.width / size.height) : 16.0 / 9.0
        for (slot, p) in bySlot {
            out.metrics[slot] = MotionMetrics.compute(p, previous: previousBySlot[slot], aspect: imageAspect)
            previousBySlot[slot] = p
        }
        guard liveStyle != .hidden else { return out }
        if overlayView {
            // 複数人（重複）：全体映像の枠と，正規化した全員の骨格の重ね合わせ（マスは全体映像＋重ね合わせの 2 つ）
            out.overlay = SkeletonRenderer.overlayView(
                people: Array(bySlot.values), imageAspect: imageAspect, reference: referenceSlot,
                canvasAspect: tileAspects[1] ?? PersonTiles.defaultAspect, options: drawOptions)
            return out
        }
        // 切り出しはこのフレームのタイル数での表示のマスと同じ縦横比にし，画像の大きさを一定にする
        let aspect = tileAspects[PersonTiles.personTileCount(out.boxes)] ?? PersonTiles.defaultAspect
        for box in out.boxes {
            guard let crop = PersonTiles.cropRect(for: box.bbox, imageSize: size, aspect: aspect) else { continue }
            out.tiles[box.slot] = SkeletonRenderer.personTile(
                liveStyle.showsLandmarks ? bySlot[box.slot] : nil,
                background: liveStyle.showsCamera ? background : nil,
                crop: crop, fullSize: size, outputSize: PersonTiles.tileSize(aspect: aspect), options: drawOptions)
        }
        return out
    }

    func startRecording(outputRoot: URL, stem: String, multiPerson: Bool = false) throws {
        try queue.sync {
            recorder = try LandmarkRecorder(outputRoot: outputRoot, stem: stem, size: frameSize, multiPerson: multiPerson)
        }
    }

    /// 録画を閉じる。completion は (recorder, error)。録画していなければ recorder は nil。
    func stopRecording(completion: @escaping @Sendable (LandmarkRecorder?, Error?) -> Void) {
        queue.async { [self] in
            guard let r = recorder else { completion(nil, nil); return }
            recorder = nil
            r.finish { error in completion(r, error) }
        }
    }

    /// 人数モード（サイドカーのモード）を切り替える（1: 1 人，2: 複数人）。推論が空くのを待ってから送る。
    /// 完了は client.onMode で通知される
    func setPersonMode(_ mode: Int) {
        controlQueue.async { [self] in
            sendControlWhenIdle { client.sendControl(mode: mode) }
            queue.async {
                self.previousFrame = nil
                self.personMode = mode
                self.resetPeople()
            }
        }
    }

    /// 深度推定の設定（画面のチェック）をサイドカーへ送る。応答は onDepthStatus で通知される
    func setDepth(_ config: DepthConfig) {
        controlQueue.async { [self] in
            queue.sync { depthConfig = config }
            sendControlWhenIdle { client.sendControl(depth: config) }
        }
    }

    /// 画面で選んでいる深度推定の設定
    var currentDepthConfig: DepthConfig { queue.sync { depthConfig } }

    /// 深度推定の設定を送り，応答を待って返す（動画の処理用．画面の設定は変えない）。
    /// 同期の設定では重みの読み込み（初回はダウンロード）を待つので，timeout は長めにする。応答が無ければ nil
    func setDepthAndWait(_ config: DepthConfig, timeout: TimeInterval) -> DepthStatus? {
        let done = DispatchSemaphore(value: 0)
        let box = DepthStatusBox()
        depthReplyLock.lock(); depthReplyWaiter = (done, box); depthReplyLock.unlock()
        controlQueue.async { [self] in
            if !sendControlWhenIdle({ client.sendControl(depth: config) }) { done.signal() }
        }
        let ok = done.wait(timeout: .now() + timeout) == .success
        depthReplyLock.lock(); depthReplyWaiter = nil; depthReplyLock.unlock()
        return ok ? box.get() : nil
    }

    private func handleDepthReply(_ status: DepthStatus) {
        depthReplyLock.lock()
        let waiter = depthReplyWaiter
        depthReplyWaiter = nil
        depthReplyLock.unlock()
        if let (sem, box) = waiter { box.set(status); sem.signal() }
        onDepthStatus?(status)
    }

    /// 推論が空くのを待って制御メッセージを送る（controlQueue 上で呼ぶ）。送れたら true。
    /// 前の制御メッセージ（モデルの読み込みで数秒〜数十秒）の応答を待つので，サイドカーが動いている間は諦めない
    @discardableResult
    private func sendControlWhenIdle(_ send: () -> Bool) -> Bool {
        while client.isRunning {
            waitUntilIdle()
            if send() { return true }
            usleep(5000)
        }
        return false
    }

    /// サイドカーが空くまで待つ（ファイル入力の検証用）
    func waitUntilIdle() {
        while client.isReady && client.isBusy { usleep(1000) }
    }
}

nonisolated private final class DepthStatusBox: @unchecked Sendable {
    private let lock = NSLock()
    private var value: DepthStatus?
    func set(_ v: DepthStatus) { lock.lock(); value = v; lock.unlock() }
    func get() -> DepthStatus? { lock.lock(); defer { lock.unlock() }; return value }
}

nonisolated enum FrameEncoder {
    /// CVPixelBuffer（32BGRA）→ CGImage。
    /// 画素は必ずコピーする。カメラはバッファをプールで再利用するため，バッファのメモリを
    /// 参照したままの CGImage を推論待ちの間（数十 ms）保持すると次のフレームで上書きされる。
    static func cgImage(from pixelBuffer: CVPixelBuffer) -> CGImage? {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return nil }
        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        let copy = Data(bytes: base, count: bytesPerRow * height)
        guard let provider = CGDataProvider(data: copy as CFData) else { return nil }
        return CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
                       bytesPerRow: bytesPerRow, space: CGColorSpaceCreateDeviceRGB(),
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedFirst.rawValue
                                                | CGBitmapInfo.byteOrder32Little.rawValue),
                       provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
    }

    /// 幅 `width` に縮小して JPEG にする
    static func jpeg(_ image: CGImage, width: Int, quality: Double = 0.85) -> Data? {
        let height = max(1, image.height * width / max(1, image.width))
        guard let ctx = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8,
                                  bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
                                  bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return nil }
        ctx.interpolationQuality = .low
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        guard let small = ctx.makeImage() else { return nil }
        let data = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(data, UTType.jpeg.identifier as CFString, 1, nil)
        else { return nil }
        CGImageDestinationAddImage(dest, small, [kCGImageDestinationLossyCompressionQuality: quality] as CFDictionary)
        guard CGImageDestinationFinalize(dest) else { return nil }
        return data as Data
    }
}
