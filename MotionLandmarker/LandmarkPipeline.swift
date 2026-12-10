//
//  LandmarkPipeline.swift
//  MotionLandmarker
//
//  カメラフレーム → JPEG → サイドカー推論 → 描画 / 指標 / 録画 の流れ。メインアクタの外で動く。
//  状態は `queue` 上で触る。ただし送信の状態（送信時刻・送ったフレーム・重いフレームの見込み．SendState）は
//  sendLock で守る（動画の処理で，前のフレームの描画・録画が queue で進んでいる間に次のフレームを送るため）。
//

import AVFoundation
import CoreGraphics
import Foundation
import ImageIO
import os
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

    typealias FrameHandler = @Sendable (CGImage?, LandmarkFrame, [MetricKind: Double], MultiPersonOutput, Int) -> Void
    /// 1 フレームの処理結果：(描画済み画像, フレーム, 指標（中央の人物）, 複数人モードの表示用データ, 録画済みフレーム数)
    var onFrame: FrameHandler? {
        get { callbacks.withLock { $0.frame } } set { callbacks.withLock { $0.frame = newValue } }
    }
    /// 動画ファイルのフレーム（handleFileFrame で送ったもの）の処理が終わるたびに呼ばれる（onFrame の後）。ファイル処理の同期用。
    /// カメラのフレームでは呼ばない（処理を始める直前のカメラのフレームの結果で 1 フレームずれないように）
    var onProcessed: (@Sendable () -> Void)? {
        get { callbacks.withLock { $0.processed } } set { callbacks.withLock { $0.processed = newValue } }
    }
    /// 深度推定の設定にサイドカーが応答したとき（状態の表示用）
    var onDepthStatus: (@Sendable (DepthStatus) -> Void)? {
        get { callbacks.withLock { $0.depthStatus } } set { callbacks.withLock { $0.depthStatus = newValue } }
    }
    /// モードの切り替えにサイドカーが応答したとき：(要求の通し番号（setPersonMode の seq）, サイドカーのモード, 切り替えられなかった理由)
    var onModeReply: (@Sendable (Int?, Int, String?) -> Void)? {
        get { callbacks.withLock { $0.modeReply } } set { callbacks.withLock { $0.modeReply = newValue } }
    }

    private struct Callbacks {
        var frame: FrameHandler?
        var processed: (@Sendable () -> Void)?
        var depthStatus: (@Sendable (DepthStatus) -> Void)?
        var modeReply: (@Sendable (Int?, Int, String?) -> Void)?
    }
    /// コールバックは画面側（メインスレッド）・処理スレッドから設定し，pipeline の queue やサイドカーの読み取りから呼ぶのでロックで守る
    private let callbacks = OSAllocatedUnfairLock(initialState: Callbacks())
    /// モードの切り替えの要求の通し番号（送った順）。サイドカーは送った順に応答する
    private let modeReplies = OSAllocatedUnfairLock(initialState: ControlReplyOrder())
    /// 検出器の作り直しの応答を待つ側（動画の処理）と，作り直しの要求の通し番号（ResetSeq）
    private let resetWaiter = OSAllocatedUnfairLock<ResetWaiter?>(initialState: nil)
    private let resetSeqs = OSAllocatedUnfairLock(initialState: ResetSeq())

    private let queue = DispatchQueue(label: "landmark.pipeline")
    /// 制御メッセージ（モード・深度推定）を 1 つずつ順に送るためのキュー。前の応答を待ってから次を送る
    private let controlQueue = DispatchQueue(label: "landmark.control")
    /// 推論が空くのを待っている（まだ送れていない）制御メッセージの数。動画の処理は次のフレームを送るのを譲る
    /// （結果を受け取ってすぐ次を送るので，譲らないと制御メッセージが空きを取れずに待たされ続ける）
    private let controlWaiting = OSAllocatedUnfairLock(initialState: 0)
    /// 深度推定の設定の応答を待つ側（動画の処理）
    private let depthReplyLock = NSLock()
    private var depthReplyWaiter: (DispatchSemaphore, DepthStatusBox)?
    /// 画面で選んだ深度推定の設定（動画の処理の後に戻す）
    private var depthConfig = DepthConfig()
    private let client: LandmarkerClient
    private var recorder: LandmarkRecorder?
    /// 送信の状態（送信時刻・送ったフレーム・重いフレームの見込み）。送る側（カメラ・動画の処理のスレッド）と
    /// 結果の処理（queue）とサイドカーの読み取り（モードの応答）から触るので，queue ではなくロックで守る
    /// （動画の処理で，前のフレームの描画・録画が queue で進んでいる間に次のフレームを送れるように）。
    /// ロックを持ったまま送信・queue・コールバックを呼ばない
    private let sendLock = NSLock()
    private var sendState = SendState()
    private var previousFrame: LandmarkFrame?
    private var frameSize = CGSize(width: 1280, height: 720)
    private var drawOptions = DrawOptions()
    private var liveStyle = LiveStyle.overlay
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
        client.onMode = { [weak self] mode, error in self?.handleModeReply(mode, error: error) }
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
        submit(pb, originalMs: ms, fromFile: false)
    }

    /// 動画ファイルの 1 フレームの結果を待つ期限（秒）。深度推定を毎フレーム同期で行うと CPU では数秒かかる
    static let fileFrameDeadline: TimeInterval = 30

    /// フレームの結果の期限（秒）。重いフレーム（モードの切り替え・検出器の作り直し・入力サイズの変化の直後の 1 フレーム）は
    /// heavyFrameDeadline まで延ばす
    static func frameDeadline(fromFile: Bool, heavy: Bool) -> TimeInterval {
        let base = fromFile ? fileFrameDeadline : LandmarkerClient.frameDeadline
        return heavy ? max(base, LandmarkerClient.heavyFrameDeadline) : base
    }

    /// サイドカーへ圧縮しない画像（BMP）を送るか：動画ファイルのフレームと，深度推定を使うとき
    /// （動画ファイルのフレームは VideoImporter が InferenceImage で圧縮しない画像を作って渡す）
    static func sendsLossless(fromFile: Bool, depthOn: Bool) -> Bool { fromFile || depthOn }

    /// 動画ファイルのフレームを送る幅：幅 inferenceWidth 以上の動画は inferenceWidth に縮小し，それより狭い動画は
    /// 元の大きさのまま送る。Python 版は狭い動画を cv2.resize（INTER_AREA）で 640 に拡大して検出に使い，深度推定は
    /// 元の大きさで行う。INTER_AREA の拡大は面積の重みと ±1 違うため，拡大はサイドカーで同じ cv2.resize に任せる
    /// （478×270 の動画で 1 人モードの選ぶ人が 22/82 フレーム，distance_m が 0.87 倍違っていた）
    static func fileInferenceWidth(sourceWidth: Int) -> Int { min(inferenceWidth, max(1, sourceWidth)) }

    /// 動画ファイルのフレームを送る（呼び出し側で，前のフレームの結果を受け取ってから送ること．VideoImporter）。
    /// image は書き出す動画・表示に使う画像（fileImage で作ったもの．作れなかったら nil で，送らない），
    /// payload はサイドカーへ送る推論用の画像（InferenceImage．Python 版に揃えたもの）。
    /// 送れたら結果の期限（秒．frameDeadline），送れなければ nil
    func handleFileFrame(image: CGImage?, _ ms: Int, payload: InferencePayload) -> TimeInterval? {
        guard let image else { return nil }
        return submit(image: image, originalMs: ms, fromFile: true, payload: payload)
    }

    /// 動画ファイルのフレームの書き出す動画・表示に使う画像（画素をコピーする．FrameEncoder.cgImage）。
    /// 前のフレームの推論中に先に作っておくため，handleFileFrame と分けている
    static func fileImage(_ pb: CVPixelBuffer) -> CGImage? { FrameEncoder.cgImage(from: pb) }

    /// 推論中（送ったフレームの結果・制御メッセージの応答待ち）か。準備ができていない・終了したサイドカーでは false
    var isInferenceBusy: Bool { client.isReady && client.isBusy }

    /// 送るのを待っている制御メッセージがあるか（動画の処理は次のフレームを送らずに譲る）。
    /// 制御メッセージは送れるか，サイドカーが終了するか，諦めたら数えなくなる
    var isControlWaiting: Bool { controlWaiting.withLock { $0 > 0 } }

    /// サイドカーが動いているか（終了していれば false）
    var isSidecarRunning: Bool { client.isRunning }

    /// それまでに受け取った結果の処理（queue に積んだもの）が終わるのを待つ
    func drain() { queue.sync {} }

    /// 送れたら結果の期限（秒），送れなければ nil
    @discardableResult
    private func submit(_ pb: CVPixelBuffer, originalMs: Int, fromFile: Bool) -> TimeInterval? {
        guard client.isReady, !client.isBusy else { return nil }
        guard let image = FrameEncoder.cgImage(from: pb) else { return nil }
        return submit(image: image, originalMs: originalMs, fromFile: fromFile, payload: nil)
    }

    /// 送れたら結果の期限（秒），送れなければ nil
    private func submit(image: CGImage, originalMs: Int, fromFile: Bool,
                        payload: InferencePayload?) -> TimeInterval? {
        guard client.isReady, !client.isBusy else { return nil }
        let jpeg: Data
        let size: (width: Int, height: Int)
        if let payload {
            // 動画ファイルのフレーム：呼び出し側で作った推論用の画像（InferenceImage）をそのまま送る
            jpeg = payload.data
            size = (payload.width, payload.height)
        } else {
            // カメラ映像：深度推定を使うときは画素を平均して縮小し，圧縮しない（BMP）で送る（Python 版は元の画像を
            // INTER_AREA で縮小して圧縮せずに使う）。Depth Pro 2 の焦点距離の推定（最初のフレームで 1 度だけ）が入力の画質に
            // 敏感で，粗い縮小と JPEG の圧縮で距離が Python 版より大きく出ていた。深度推定なしは従来どおり JPEG
            let lossless = Self.sendsLossless(fromFile: fromFile, depthOn: queue.sync { depthConfig.on })
            guard let encoded = FrameEncoder.encode(image, width: Self.inferenceWidth, lossless: lossless) else { return nil }
            jpeg = encoded
            size = (Self.inferenceWidth, FrameEncoder.scaledHeight(image, width: Self.inferenceWidth))
        }
        let (wire, heavy): (Int, Bool) = withSendState { st in
            let heavy = st.expectHeavyFrame || st.lastSentSize.map { $0 != size } ?? true
            var w = originalMs + st.wireOffset
            if w <= st.lastWire {
                st.wireOffset = st.lastWire + 1 - originalMs
                w = originalMs + st.wireOffset
            }
            st.lastWire = w
            st.pending[w] = (image, originalMs, fromFile)
            if st.pending.count > 4 {
                for k in st.pending.keys.sorted().dropLast(4) { st.pending[k] = nil }
            }
            return (w, heavy)
        }
        let deadline = Self.frameDeadline(fromFile: fromFile, heavy: heavy)
        guard client.send(jpeg: jpeg, timestampMs: wire, deadline: deadline) else {
            // 送れなかったフレームは結果が来ないので残さない（キーが一致しない結果に付けないように）
            withSendState { st in _ = st.pending.removeValue(forKey: wire) }
            return nil
        }
        withSendState { st in
            st.lastSentSize = size
            st.expectHeavyFrame = false
        }
        return deadline
    }

    private func handleResult(_ result: LandmarkFrame) {
        queue.async { [self] in
            // 送信時刻で元画像と元のタイムスタンプを引く。見つからなければ，カメラのフレームは最新のものを使う。
            // 動画ファイルのフレームは最も古いもの（結果は送った順に来る．推論と重ねると次のフレームも pending にあるので，
            // 最新を引くと次のフレームの画像・時刻を付けてしまう）
            let entry = withSendState { st in
                st.pending.removeValue(forKey: result.timestampMs) ?? st.fallbackEntry()
            }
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
            if entry?.fromFile == true { onProcessed?() }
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

    private func withSendState<T>(_ body: (inout SendState) -> T) -> T {
        sendLock.lock(); defer { sendLock.unlock() }
        return body(&sendState)
    }

    /// waitsForEncoder：動画ファイルの処理（エンコーダが受け付けるまで待ち，フレームを捨てない．LandmarkRecorder）
    func startRecording(outputRoot: URL, stem: String, multiPerson: Bool = false, waitsForEncoder: Bool = false) throws {
        try queue.sync {
            recorder = try LandmarkRecorder(outputRoot: outputRoot, stem: stem, size: frameSize, multiPerson: multiPerson,
                                            waitsForEncoder: waitsForEncoder)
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
    /// 完了は onModeReply で seq（要求の通し番号）と一緒に通知される
    func setPersonMode(_ mode: Int, seq: Int = 0) {
        controlQueue.async { [self] in
            sendControlWhenIdle {
                modeReplies.withLock { $0.didSend(seq) }
                if client.sendControl(mode: mode) { return true }
                modeReplies.withLock { $0.cancel(seq) }
                return false
            }
            // パイプラインのモードは応答（handleModeReply）で合わせる（失敗なら元のモードのまま）
        }
    }

    private func handleModeReply(_ mode: Int, error: String?) {
        let seq = modeReplies.withLock { $0.reply() }
        // 検出器の作り直しへの応答なら，待っている側（動画の処理）に知らせる（人物番号などは下で捨てる）
        if let seq, let waiter = resetWaiter.withLock({ w -> ResetWaiter? in
            guard let current = w, current.seq == seq else { return nil }
            w = nil
            return current
        }) {
            waiter.reply(error: error)
        }
        // 新しい検出器の最初のフレームは重い（YOLO の初回の推論など）。推論中の解除（LandmarkerClient.finish）より前に
        // ここで立てる（次のフレームを送る側は queue を待たずに送信の状態を読むため）
        if mode == 1 || mode == 2 { withSendState { $0.expectHeavyFrame = true } }
        // サイドカーの今のモードに合わせる（切り替えられなかったときは元のモードが返る）。応答までフレームは送らないので，
        // ここで速度の基準と人物番号を捨てても取りこぼしは無い
        queue.async { [self] in
            guard mode == 1 || mode == 2 else { return }
            previousFrame = nil
            personMode = mode
            resetPeople()
        }
        onModeReply?(seq, mode, error)
    }

    /// サイドカーの検出器を作り直す（動画の処理の前後．Python 版 importer の reset_tracking と同じ）。
    /// 推論が空くのを待って送り，応答を待つ。応答でパイプラインの速度の基準と人物番号も捨てる（handleModeReply）。
    /// 中止（isCancelled）・サイドカーの終了・timeout で待つのはやめる（送るのはやめない．後から作り直される）。
    /// 応答が来たら true（作り直せなかった理由は error）
    @discardableResult
    func resetDetectorAndWait(timeout: TimeInterval = LandmarkerClient.modeDeadline + 5,
                              isCancelled: () -> Bool) -> (replied: Bool, error: String?) {
        let seq = resetSeqs.withLock { $0.next() }
        let waiter = ResetWaiter(seq: seq)
        resetWaiter.withLock { $0 = waiter }
        controlQueue.async { [self] in
            let sent = sendControlWhenIdle {
                modeReplies.withLock { $0.didSend(seq) }
                if client.sendResetDetector() { return true }
                modeReplies.withLock { $0.cancel(seq) }
                return false
            }
            if !sent { waiter.giveUp() }
        }
        let limit = UptimeDeadline(seconds: timeout)
        while !waiter.wait(0.2) {
            if isCancelled() || !client.isRunning || limit.isExpired() { break }
        }
        resetWaiter.withLock { if $0 === waiter { $0 = nil } }
        return waiter.result
    }

    /// カメラを切り替えたことをサイドカーへ知らせる（深度推定の覚えている焦点距離と前のカメラの深度マップを捨てさせる）。
    /// 推論が空くのを待って送る。応答はモードの切り替えとして扱わない（LandmarkerClient）
    func notifyCameraChanged() {
        controlQueue.async { [self] in
            sendControlWhenIdle { client.sendCameraChanged() }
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
    /// 同期の設定では重みの読み込み（初回はダウンロード）を待つので，timeout は長めにする。
    /// 短い刻みで待ち，中止（isCancelled）・サイドカーの終了・timeout で諦めて nil を返す。
    /// 同期の設定（config.sync）を送ったのに同期でない状態が返ったら，使えなかったものとして扱う
    func setDepthAndWait(_ config: DepthConfig, timeout: TimeInterval,
                         isCancelled: @escaping @Sendable () -> Bool = { false }) -> DepthStatus? {
        let done = DispatchSemaphore(value: 0)
        let box = DepthStatusBox()
        controlQueue.async { [self] in
            let sent = sendControlWhenIdle(giveUp: { box.isAbandoned }) {
                // 待ち手は送る直前に登録する（前の制御メッセージの応答と取り違えないように．送れるのは推論が空いているときだけ）
                depthReplyLock.lock(); depthReplyWaiter = (done, box); depthReplyLock.unlock()
                if client.sendControl(depth: config) { return true }
                depthReplyLock.lock()
                if depthReplyWaiter?.1 === box { depthReplyWaiter = nil }
                depthReplyLock.unlock()
                return false
            }
            if !sent { done.signal() }
        }
        let limit = UptimeDeadline(seconds: timeout)   // スリープ中は進まない（スリープから戻った直後に諦めない）
        while done.wait(timeout: .now() + 0.2) == .timedOut {
            if isCancelled() || !client.isRunning || limit.isExpired() {
                box.abandon()
                depthReplyLock.lock()
                if depthReplyWaiter?.1 === box { depthReplyWaiter = nil }
                depthReplyLock.unlock()
                return nil
            }
        }
        guard let status = box.get() else { return nil }
        if config.sync, status.isOn, status.sync != true {
            return DepthStatus(state: .off, error: "深度推定の設定の応答が同期の設定ではありません")
        }
        return status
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
    private func sendControlWhenIdle(giveUp: () -> Bool = { false }, _ send: () -> Bool) -> Bool {
        controlWaiting.withLock { $0 += 1 }
        defer { controlWaiting.withLock { $0 -= 1 } }
        while client.isRunning && !giveUp() {
            waitUntilIdle()
            if giveUp() { return false }
            if send() { return true }
            usleep(5000)
        }
        return false
    }

    /// サイドカーが空くまで待つ（ファイル入力の検証用）
    func waitUntilIdle() {
        while client.isReady && client.isBusy { usleep(1000) }
    }

    /// サイドカーが空くまで待つ。中止（isCancelled）されたら待つのをやめて false を返す（動画の処理用．
    /// 推論が止まったときはサイドカーの期限で終了させられて抜ける）
    func waitUntilIdle(isCancelled: () -> Bool) -> Bool {
        while client.isReady && client.isBusy {
            if isCancelled() { return false }
            usleep(1000)
        }
        return true
    }
}

/// サイドカーへの送信の状態（LandmarkPipeline の sendLock で守る）
nonisolated struct SendState {
    /// サイドカーは単調増加のタイムスタンプを要求する。カメラと動画ファイルで時刻の基準が違うため，
    /// 送信時刻には必要に応じてオフセットを足し，結果を受け取るときに元の時刻へ戻す。
    var wireOffset = 0
    var lastWire = -1
    /// サイドカーへ送った時刻（単調増加）→ (元画像, 元のタイムスタンプ, 動画ファイルのフレームか)
    var pending: [Int: (image: CGImage, originalMs: Int, fromFile: Bool)] = [:]
    /// 最後にサイドカーへ送った画像の大きさ（変わるとサイドカーは検出器を作り直すので，次の 1 フレームは重い）
    var lastSentSize: (width: Int, height: Int)?
    /// 次のフレームが重い（モードの切り替え・検出器の作り直しの直後）か
    var expectHeavyFrame = true

    /// 結果の時刻が送ったどのフレームとも一致しないときに使うフレーム（取り出す）：最も古いものが動画ファイルのフレームなら
    /// それ（送った順に結果が来る），そうでなければ（カメラ）以前どおり最新のもの
    mutating func fallbackEntry() -> (image: CGImage, originalMs: Int, fromFile: Bool)? {
        guard let oldest = pending.keys.min(), let newest = pending.keys.max() else { return nil }
        return pending.removeValue(forKey: pending[oldest]?.fromFile == true ? oldest : newest)
    }
}

/// 検出器の作り直しの要求の通し番号。画面のモードの切り替えの番号（0 以上）と重ならないよう負の数にする
/// （応答はモードの切り替えと同じ {"mode": n} で，同じ ControlReplyOrder で照合するため．画面側は自分の番号の応答だけを採用する）
nonisolated struct ResetSeq: Sendable {
    private var last = 0
    mutating func next() -> Int {
        last -= 1
        return last
    }
}

/// 検出器の作り直しの応答を待つ側
nonisolated private final class ResetWaiter: @unchecked Sendable {
    let seq: Int
    private let done = DispatchSemaphore(value: 0)
    private let lock = NSLock()
    private var value: (replied: Bool, error: String?) = (false, nil)

    init(seq: Int) { self.seq = seq }
    /// 応答が来た
    func reply(error: String?) { lock.lock(); value = (true, error); lock.unlock(); done.signal() }
    /// 送れなかった（サイドカーが終了した）
    func giveUp() { done.signal() }
    /// seconds 秒まで待つ（応答が来たか送れなかったら true）
    func wait(_ seconds: TimeInterval) -> Bool {
        guard done.wait(timeout: .now() + seconds) == .success else { return false }
        done.signal()
        return true
    }
    var result: (replied: Bool, error: String?) { lock.lock(); defer { lock.unlock() }; return value }
}

nonisolated private final class DepthStatusBox: @unchecked Sendable {
    private let lock = NSLock()
    private var value: DepthStatus?
    private var abandoned = false
    func set(_ v: DepthStatus) { lock.lock(); value = v; lock.unlock() }
    func get() -> DepthStatus? { lock.lock(); defer { lock.unlock() }; return value }
    /// 待つのをやめた（まだ送っていなければ送らない）
    func abandon() { lock.lock(); abandoned = true; lock.unlock() }
    var isAbandoned: Bool { lock.lock(); defer { lock.unlock() }; return abandoned }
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

    /// サイドカーに送る画像：幅 `width` に縮小して符号化する（サイドカーは cv2.imdecode で読むので形式は問わない）。
    /// lossless（深度推定を使うとき）は画素を平均して縮小し（.high．Python 版の INTER_AREA に近い），圧縮しない BMP にする。
    /// それ以外は従来どおり（.low で縮小して JPEG 0.85）
    static func encode(_ image: CGImage, width: Int, lossless: Bool) -> Data? {
        lossless ? encode(image, width: width, type: .bmp, quality: nil, interpolation: .high)
            : jpeg(image, width: width)
    }

    /// 幅 `width` に縮小して JPEG にする
    static func jpeg(_ image: CGImage, width: Int, quality: Double = 0.85) -> Data? {
        encode(image, width: width, type: .jpeg, quality: quality, interpolation: .low)
    }

    /// 幅 width に縮小したときの高さ
    static func scaledHeight(_ image: CGImage, width: Int) -> Int {
        max(1, image.height * width / max(1, image.width))
    }

    private static func encode(_ image: CGImage, width: Int, type: UTType, quality: Double?,
                               interpolation: CGInterpolationQuality) -> Data? {
        let height = scaledHeight(image, width: width)
        guard let ctx = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8,
                                  bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
                                  bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return nil }
        ctx.interpolationQuality = interpolation
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        guard let small = ctx.makeImage() else { return nil }
        let data = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(data, type.identifier as CFString, 1, nil)
        else { return nil }
        let props: [CFString: Any] = quality.map { [kCGImageDestinationLossyCompressionQuality: $0] } ?? [:]
        CGImageDestinationAddImage(dest, small, props as CFDictionary)
        guard CGImageDestinationFinalize(dest) else { return nil }
        return data as Data
    }
}
