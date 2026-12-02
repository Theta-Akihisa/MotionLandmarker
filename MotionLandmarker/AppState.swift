//
//  AppState.swift
//  MotionLandmarker
//
//  画面の状態。カメラ・サイドカー・パイプラインをまとめて持つ。
//

import AppKit
import AVFoundation
import Foundation
import Observation
import QuartzCore
import UniformTypeIdentifiers

@Observable
final class AppState {
    enum SidecarState: Equatable {
        case idle, preparing(String), ready, failed(String)
    }

    var sidecarState: SidecarState = .idle
    var drawOptions = DrawOptions() {
        didSet { pipeline?.setDrawOptions(drawOptions) }
    }
    /// 人数モード（1 人 / 複数人（分割）/ 複数人（重複））。次回起動時も保持する。
    /// 保存値は 1: 1 人，2: 複数人（分割．以前の「複数人」と同じ値），3: 複数人（重複）
    enum PersonMode: Int, CaseIterable, Identifiable {
        case single = 1, multi = 2, overlay = 3
        var id: Int { rawValue }
        var label: String {
            switch self {
            case .single: return "1人"
            case .multi: return "複数人（分割）"
            case .overlay: return "複数人（重複）"
            }
        }
        /// 複数人の検出（YOLO ＋人物ごとの Holistic）を使うか。分割と重複は見せ方が違うだけで検出は同じ
        var isMulti: Bool { self != .single }
        /// サイドカーに送るモード（1: 1 人，2: 複数人）
        var sidecarMode: Int { isMulti ? 2 : 1 }
    }
    var personMode: PersonMode = PersonMode(rawValue: UserDefaults.standard.integer(forKey: "personMode")) ?? .single {
        didSet {
            UserDefaults.standard.set(personMode.rawValue, forKey: "personMode")
            guard oldValue != personMode else { return }
            pipeline?.setOverlayView(personMode == .overlay)
            // 再生中・一時停止中も今のフレームを新しい見せ方で描き直す
            videoOutputNeedsRefresh = true
            // 分割 ↔ 重複 は検出が同じなので，サイドカーも人物番号も履歴もそのまま（見せ方だけ変える）
            guard oldValue.isMulti != personMode.isMulti else { return }
            // 人物番号は追跡 ID ごとに振り直されるので，表示と人物ごとの履歴を捨てる
            livePeople = MultiPersonOutput()
            resetSlotHistories()
            guard let pipeline else { return }
            isSwitchingPersonMode = true
            pipeline.setPersonMode(personMode.sidecarMode)
        }
    }
    /// モード切り替え中（モデルの読み込み中）
    var isSwitchingPersonMode = false

    /// ライブ表示の見せ方（生映像 / skeleton / overlay / 非表示）。次回起動時も保持する
    var liveStyle: LiveStyle = LiveStyle(rawValue: UserDefaults.standard.string(forKey: "liveStyle") ?? "") ?? .overlay {
        didSet {
            UserDefaults.standard.set(liveStyle.rawValue, forKey: "liveStyle")
            pipeline?.setLiveStyle(liveStyle)
            if liveStyle == .hidden { displayImage = nil }
        }
    }
    /// 波形の表示モード（上半身 / 手腕）。次回起動時も保持する。
    var metricMode: MetricMode = MetricMode(rawValue: UserDefaults.standard.string(forKey: "metricMode") ?? "") ?? .upperBody {
        didSet { UserDefaults.standard.set(metricMode.rawValue, forKey: "metricMode") }
    }
    /// 複数人モードでグラフに出す人物の番号（1 始まり）。ライブと再生で共通。
    /// 複数人（重複）では重ね合わせの基準の人も兼ねる
    var selectedPerson = 1 {
        didSet {
            guard oldValue != selectedPerson else { return }
            historyDirty = true
            refreshGraphTimeline()
            pipeline?.setReferenceSlot(selectedPerson)
            videoOutputNeedsRefresh = true   // 一時停止中も重ね合わせを描き直す
        }
    }
    /// グラフの人物セレクタに出す番号。複数人モードのライブは 1〜5，再生は録画に出てくる番号。それ以外は空（セレクタを出さない）
    var personChoices: [Int] {
        if playbackURL != nil { return playbackPeople?.slots ?? [] }
        return personMode.isMulti ? Array(1...PersonTiles.maxPeople) : []
    }
    /// グラフに人物ごとの正規化した指標（肩幅単位）を出しているか（複数人モードのライブと，人物番号付きの録画の再生）。
    /// 縦軸の範囲と見出しを切り替える
    var showsNormalizedMetrics: Bool {
        playbackURL != nil ? playbackPeople != nil : personMode.isMulti
    }
    /// 人物タイルの数 → 表示のマスの縦横比。映像エリアの大きさが変わるたびに画面側から設定し，
    /// ライブ（パイプライン）と再生の切り出しを合わせ直す
    var tileAspects: [Int: CGFloat] = [:] {
        didSet {
            guard oldValue != tileAspects else { return }
            pipeline?.setTileAspects(tileAspects)
            videoOutputNeedsRefresh = true
        }
    }
    /// 一時停止中に縦横比が変わったとき，今のフレームを切り出し直すための印
    @ObservationIgnored private var videoOutputNeedsRefresh = false
    /// 複数人モードのライブ表示用（人物の枠とタイル）。displayImage と同じタイミングで更新する
    var livePeople = MultiPersonOutput()
    /// 非表示にしたグラフと系列（モードをまたいで保持する）
    var hiddenCharts: Set<String> = []
    var hiddenMetrics: Set<MetricKind> = []
    var displayImage: CGImage?
    /// グラフに渡す履歴。推論フレームごとではなく一定間隔（chartRefreshInterval）で更新して描画負荷を抑える
    var history = MetricHistory(capacity: 600)
    /// 推論フレームごとに更新する履歴（監視対象外）。10 秒分の表示に十分な長さ
    @ObservationIgnored private var liveHistory = MetricHistory(capacity: 600)
    /// 複数人モード：人物番号ごとの履歴（liveHistory と同じ時刻で揃えて積む．その人がいないフレームは欠損）
    @ObservationIgnored private var liveSlotHistories: [Int: MetricHistory] = AppState.emptySlotHistories()
    @ObservationIgnored private var historyDirty = false
    @ObservationIgnored private var chartTimer: Timer?
    /// グラフの更新周期（120 Hz）。横軸の右端を現在時刻にして，新しいデータが無くても波形を流す
    static let chartRefreshInterval: TimeInterval = 1.0 / 120
    /// ライブのグラフの横軸の右端（現在時刻）。更新周期ごとに進む
    var chartNow = Date()
    var inferenceFPS: Double = 0
    var isRecording = false
    var recordedFrames = 0
    var lastOverlayURL: URL?
    var lastOutputRoot: URL?
    /// 映像エリアで再生中の動画。nil ならカメラ映像を表示する。
    var playbackURL: URL? {
        didSet { setUpPlayback() }
    }
    /// 再生用プレイヤー（playbackURL に対応）
    @ObservationIgnored private(set) var player: AVPlayer?
    @ObservationIgnored private var timeObserver: Any?
    /// 再生中の録画の指標時系列（同じ録画の CSV から読む）。無ければ nil
    var playbackTimeline: PlaybackTimeline? {
        didSet { refreshGraphTimeline() }
    }
    /// 再生中の録画の人物ごとの枠と指標（{stem}_people.json に人物番号と枠があるときだけ）。
    /// あれば映像エリアをタイル表示にし，グラフは選んだ人物の指標を出す
    var playbackPeople: PeopleTrack? {
        didSet { refreshGraphTimeline() }
    }
    /// グラフに出す再生中の時系列：人物番号付きの録画なら選んだ人物の分，それ以外は playbackTimeline
    private(set) var graphTimeline: PlaybackTimeline?
    /// graphTimeline の全フレームの時刻（毎フレーム計算しないようキャッシュ）
    private(set) var playbackAllTimes: [Date] = []
    /// 再生のタイル表示用：動画から取り出した現在のフレームと，その時刻の人物の枠・タイル
    var playbackFrame: CGImage?
    var playbackBoxes: [PersonBox] = []
    var playbackTiles: [Int: CGImage] = [:]
    /// 再生の複数人（重複）表示用：現在のフレームの重ね合わせ
    var playbackOverlay: PersonOverlay?
    /// playbackFrame の動画上の時刻（秒）
    @ObservationIgnored private var playbackFrameSeconds: Double = 0
    @ObservationIgnored private var videoOutput: AVPlayerItemVideoOutput?
    @ObservationIgnored private var frameTimer: Timer?

    private func refreshGraphTimeline() {
        if let people = playbackPeople {
            graphTimeline = people.timelines[selectedPerson]
        } else {
            graphTimeline = playbackTimeline
        }
        playbackAllTimes = graphTimeline?.allTimes ?? []
    }

    /// タイル表示の材料（全体映像，人物の枠，人物タイル，重ね合わせ）。nil なら従来の 1 枚表示。
    /// 複数人モードのライブ，または人物番号付きの録画の再生（映像の種類が非表示でないとき）。
    /// 複数人（重複）では人物タイルの代わりに重ね合わせ（overlay）を使う
    var tileSource: (frame: CGImage, boxes: [PersonBox], tiles: [Int: CGImage], overlay: PersonOverlay?)? {
        if playbackURL != nil {
            guard playbackPeople != nil, playbackVariant != .hidden, let f = playbackFrame else { return nil }
            return (f, playbackBoxes, playbackTiles, personMode == .overlay ? playbackOverlay : nil)
        }
        guard personMode.isMulti, liveStyle != .hidden, let img = displayImage else { return nil }
        return (img, livePeople.boxes, livePeople.tiles, personMode == .overlay ? livePeople.overlay : nil)
    }
    /// 動画の再生位置（秒）
    var playbackSeconds: Double = 0
    /// 動画の長さ（秒）
    var playbackDuration: Double = 0
    /// 再生中か（一時停止中は false）
    var isPlaying = false
    /// 動画のフレームレート（コマ送り用）
    var playbackFPS: Double = 30
    @ObservationIgnored private var statusObservation: NSKeyValueObservation?
    /// 再生中の動画の縦横比（幅 / 高さ）。動画の実サイズから取る
    var playbackAspect: CGFloat = 16.0 / 9.0

    /// 再生する映像の種類（同じ録画の raw / skeleton / overlay を切り替える）
    enum PlaybackVariant: String, CaseIterable, Identifiable {
        case raw, skeleton, overlay, hidden
        var id: String { rawValue }
        var label: String {
            switch self {
            case .raw: return "生映像"
            case .skeleton: return "skeleton"
            case .overlay: return "overlay"
            case .hidden: return "非表示"
            }
        }
        /// 出力フォルダ名とファイル名の接尾辞
        var folder: String { "video_\(rawValue)" }
        var suffix: String { "_\(rawValue)" }
    }
    var playbackVariant: PlaybackVariant = .overlay {
        didSet { if oldValue != playbackVariant { switchPlaybackVariant(from: oldValue) } }
    }
    /// 再生中の録画に存在する映像の種類
    var availableVariants: Set<PlaybackVariant> = []

    /// 動画 URL から（stem, 出力ルート）を取り出す。録画の配置（video_xxx/{stem}_xxx.mp4）でなければ nil
    private static func recordingParts(of url: URL) -> (stem: String, root: URL, variant: PlaybackVariant)? {
        let name = url.deletingPathExtension().lastPathComponent
        for v in [PlaybackVariant.raw, .skeleton, .overlay] where name.hasSuffix(v.suffix) {
            let stem = String(name.dropLast(v.suffix.count))
            let root = url.deletingLastPathComponent().deletingLastPathComponent()
            return (stem, root, v)
        }
        return nil
    }

    private static func variantURL(_ v: PlaybackVariant, stem: String, root: URL) -> URL {
        root.appendingPathComponent(v.folder).appendingPathComponent("\(stem)\(v.suffix).mp4")
    }

    /// 再生中の動画を別の種類（同じ録画）に差し替える。再生位置と再生状態は保つ
    private func switchPlaybackVariant(from old: PlaybackVariant) {
        guard let url = playbackURL, let player else { return }
        if playbackVariant == .hidden { return }          // 表示だけ消す（再生は続ける）
        guard let parts = Self.recordingParts(of: url) else { return }
        let target = Self.variantURL(playbackVariant, stem: parts.stem, root: parts.root)
        guard FileManager.default.fileExists(atPath: target.path) else { return }
        guard currentPlaybackFile != target else { return }   // 非表示から戻しただけなら差し替え不要
        let time = player.currentTime()
        let wasPlaying = player.rate > 0
        player.replaceCurrentItem(with: AVPlayerItem(url: target))
        player.seek(to: time, toleranceBefore: .zero, toleranceAfter: .zero)
        if wasPlaying { player.play() }
        currentPlaybackFile = target
        attachVideoOutput()   // 出力は AVPlayerItem ごとなので付け直す
    }
    /// 実際にプレイヤーに入っているファイル（playbackURL は選択時の URL のまま保つ）
    private(set) var currentPlaybackFile: URL?
    var playbackHasWaveform: Bool { !(graphTimeline?.isEmpty ?? true) }

    /// 動画ファイルの処理中か
    var isImporting = false
    var importProgress: (done: Int, total: Int) = (0, 0)
    var importName = ""
    /// 処理スレッドから読むため，メインアクタ外でも安全なフラグにする
    @ObservationIgnored private let importCancel = CancelFlag()

    private func setUpPlayback() {
        // 再生中はカメラのキャプチャを止めて負荷を下げる。Live に戻すと再開する
        if playbackURL != nil { camera.stop() } else if !isImporting { camera.resume() }
        if let player, let timeObserver { player.removeTimeObserver(timeObserver) }
        timeObserver = nil
        statusObservation = nil
        player?.pause()
        player = nil
        playbackTimeline = nil
        playbackPeople = nil
        detachVideoOutput()
        playbackSeconds = 0
        guard let url = playbackURL else { return }
        // 同じ録画にある映像の種類を調べ，選んだファイルの種類を初期値にする
        if let parts = Self.recordingParts(of: url) {
            availableVariants = Set([PlaybackVariant.raw, .skeleton, .overlay].filter {
                FileManager.default.fileExists(atPath: Self.variantURL($0, stem: parts.stem, root: parts.root).path)
            }).union([.hidden])
            if playbackVariant == .hidden || !availableVariants.contains(playbackVariant) {
                playbackVariant = parts.variant   // didSet は URL が同じなので何もしない
            }
        } else {
            availableVariants = [.hidden]
        }
        let p = AVPlayer(url: url)
        player = p
        currentPlaybackFile = url
        playbackDuration = 0
        isPlaying = false
        statusObservation = p.observe(\.timeControlStatus, options: [.initial, .new]) { p, _ in
            let playing = p.timeControlStatus == .playing
            Task { @MainActor in self.isPlaying = playing }
        }
        Task {
            if let d = try? await p.currentItem?.asset.load(.duration), d.seconds.isFinite {
                self.playbackDuration = d.seconds
            }
        }
        // 縦横比は動画のトラックから取る（回転メタデータも考慮）
        if let track = AVURLAsset(url: url).tracks(withMediaType: .video).first {
            let size = track.naturalSize.applying(track.preferredTransform)
            let w = abs(size.width), h = abs(size.height)
            if w > 0, h > 0 { playbackAspect = w / h }
            if track.nominalFrameRate > 0 { playbackFPS = Double(track.nominalFrameRate) }
        }
        // 波形は同じ録画の CSV から復元する（別スレッドで読む）
        let aspect = Double(playbackAspect)
        Task.detached { [url] in
            let t = PlaybackTimeline.load(forVideo: url)
            await MainActor.run { if self.playbackURL == url { self.playbackTimeline = t } }
            // 複数人モードの録画なら人物ごとの枠と指標も読む（people.json は大きいことがあるので別スレッドで）。
            // 人物ごとの指標と重ね合わせは動画の縦横比で正規化する
            let people = PeopleTrack.load(forVideo: url, aspect: aspect)
            await MainActor.run {
                guard self.playbackURL == url, let people else { return }
                if !people.slots.contains(self.selectedPerson), let first = people.slots.first {
                    self.selectedPerson = first
                }
                self.playbackPeople = people
                self.attachVideoOutput()
            }
        }
        timeObserver = p.addPeriodicTimeObserver(forInterval: CMTime(value: 1, timescale: 30), queue: .main) { time in
            Task { @MainActor in self.playbackSeconds = time.seconds.isFinite ? time.seconds : 0 }
        }
        p.play()
    }

    /// 再生中の動画からフレームを取り出す出力を付ける（タイル表示用）。人物番号付きの録画のときだけ
    private func attachVideoOutput() {
        guard playbackPeople != nil, let item = player?.currentItem else { return }
        let output = AVPlayerItemVideoOutput(pixelBufferAttributes: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
        ])
        item.add(output)
        videoOutput = output
        if frameTimer == nil {
            // 一時停止中のシーク・コマ送りでも新しいフレームを拾えるよう，再生状態によらず定期的に見る
            let t = Timer(timeInterval: 1.0 / 60, repeats: true) { _ in
                Task { @MainActor in self.pullPlaybackFrame() }
            }
            RunLoop.main.add(t, forMode: .common)
            frameTimer = t
        }
    }

    private func detachVideoOutput() {
        frameTimer?.invalidate()
        frameTimer = nil
        videoOutput = nil
        playbackFrame = nil
        playbackBoxes = []
        playbackTiles = [:]
        playbackOverlay = nil
    }

    /// 新しいフレームがあれば取り出し，その時刻の人物の枠で人物タイルを切り出す。
    /// 新しいフレームが無くても，マスの縦横比が変わっていれば（一時停止中のウィンドウの大きさ変更など）切り出し直す
    private func pullPlaybackFrame() {
        guard let output = videoOutput, let people = playbackPeople, playbackVariant != .hidden else { return }
        let itemTime = output.itemTime(forHostTime: CACurrentMediaTime())
        if output.hasNewPixelBuffer(forItemTime: itemTime) {
            var shown = CMTime.zero
            guard let pb = output.copyPixelBuffer(forItemTime: itemTime, itemTimeForDisplay: &shown),
                  let image = FrameEncoder.cgImage(from: pb) else { return }
            // 枠は表示するフレームの時刻で引く（再生位置の通知を待たずに映像と揃う）
            let seconds = shown.isValid && shown.seconds.isFinite ? shown.seconds : playbackSeconds
            playbackFrame = image
            playbackFrameSeconds = seconds
            playbackBoxes = people.boxes(atVideoTime: seconds)
        } else if !videoOutputNeedsRefresh || playbackFrame == nil {
            return
        }
        videoOutputNeedsRefresh = false
        guard let image = playbackFrame else { return }
        if personMode == .overlay {
            // 複数人（重複）：正規化した全員の骨格の重ね合わせ（基準はグラフの人物）。マスは全体映像＋重ね合わせの 2 つ
            playbackTiles = [:]
            playbackOverlay = SkeletonRenderer.overlayView(
                norms: people.normalized(atVideoTime: playbackFrameSeconds), reference: selectedPerson,
                canvasAspect: tileAspects[1] ?? PersonTiles.defaultAspect, options: drawOptions)
            return
        }
        playbackOverlay = nil
        var tiles: [Int: CGImage] = [:]
        let size = CGSize(width: image.width, height: image.height)
        let aspect = tileAspects[PersonTiles.personTileCount(playbackBoxes)] ?? PersonTiles.defaultAspect
        for b in playbackBoxes {
            // 録画の映像（overlay / skeleton / raw）をそのまま切り出す。overlay では近くの人の骨格も写り込む
            if let r = PersonTiles.cropRect(for: b.bbox, imageSize: size, aspect: aspect),
               let tile = SkeletonRenderer.personTile(nil, background: image, crop: r, fullSize: size,
                                                      outputSize: PersonTiles.tileSize(aspect: aspect)) {
                tiles[b.slot] = tile
            }
        }
        playbackTiles = tiles
    }

    var statusMessage: String?
    /// 推論プロセスが終了したときの標準エラー出力（原因調査用）
    var sidecarExitLog: String = ""

    let camera = CameraManager()

    /// 既定の出力先
    static let defaultOutputRoot = FileManager.default.homeDirectoryForCurrentUser
        .appendingPathComponent("Documents/MotionLandmarker/results_data", isDirectory: true)
    static let outputRootDefaultsKey = "outputRoot"

    /// 録画の出力先。「保存先…」で変更でき，UserDefaults に保持する。
    var outputRoot: URL = {
        if let saved = UserDefaults.standard.string(forKey: AppState.outputRootDefaultsKey), !saved.isEmpty {
            return URL(fileURLWithPath: saved, isDirectory: true)
        }
        return AppState.defaultOutputRoot
    }() {
        didSet {
            UserDefaults.standard.set(outputRoot.path, forKey: Self.outputRootDefaultsKey)
            refreshLastRecording()
        }
    }

    /// 保存先にある最新の overlay 動画を Play の対象にする（起動直後や保存先の変更後）
    func refreshLastRecording() {
        let dir = outputRoot.appendingPathComponent("video_overlay")
        let fm = FileManager.default
        guard let items = try? fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: [.contentModificationDateKey]) else {
            lastOverlayURL = nil
            return
        }
        let latest = items
            .filter { $0.pathExtension.lowercased() == "mp4" }
            .max { a, b in
                let da = (try? a.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
                let db = (try? b.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
                return da < db
            }
        lastOverlayURL = latest
        if playbackURL != nil, latest == nil { playbackURL = nil }
    }
    var isDefaultOutputRoot: Bool { outputRoot.standardizedFileURL == Self.defaultOutputRoot.standardizedFileURL }

    @ObservationIgnored private var client: LandmarkerClient?
    @ObservationIgnored private var pipeline: LandmarkPipeline?
    @ObservationIgnored private var fpsWindow: [TimeInterval] = []

    var isReady: Bool { sidecarState == .ready && camera.isCameraAvailable && !isSwitchingPersonMode }

    func start() {
        guard client == nil else { return }
        refreshLastRecording()
        camera.start()
        sidecarState = .preparing("サイドカーを準備中…")
        Task.detached { [self] in
            do {
                guard let uv = SidecarBootstrap.locateUV() else { throw SidecarError.uvNotFound }
                let project = try SidecarBootstrap.prepareProject()
                await MainActor.run { self.sidecarState = .preparing("Python 依存関係を同期中（初回は数十秒）…") }
                try SidecarBootstrap.sync(uv: uv, project: project)
                await MainActor.run { self.launch(uv: uv, project: project) }
            } catch {
                await MainActor.run { self.sidecarState = .failed(error.localizedDescription) }
            }
        }
    }

    /// 推論プロセスを起動し直す（落ちたとき用）
    func restartSidecar() {
        guard !isRecording, !isImporting else { return }
        client?.stop()
        client = nil
        pipeline = nil
        sidecarState = .idle
        start()
    }

    /// 推論プロセスの終了ログをダイアログで表示する
    func showSidecarLog() {
        let alert = NSAlert()
        alert.messageText = "推論プロセスのログ"
        alert.informativeText = sidecarExitLog.isEmpty ? "（ログはありません）" : String(sidecarExitLog.suffix(3000))
        alert.addButton(withTitle: "閉じる")
        alert.addButton(withTitle: "ログをコピー")
        if alert.runModal() == .alertSecondButtonReturn {
            NSPasteboard.general.clearContents()
            NSPasteboard.general.setString(sidecarExitLog, forType: .string)
        }
    }

    private func launch(uv: URL, project: URL) {
        let client = LandmarkerClient()
        let pipeline = LandmarkPipeline(client: client)
        pipeline.setDrawOptions(drawOptions)
        pipeline.setLiveStyle(liveStyle)
        pipeline.setTileAspects(tileAspects)
        pipeline.setOverlayView(personMode == .overlay)
        pipeline.setReferenceSlot(selectedPerson)
        client.onReady = {
            Task { @MainActor in
                self.sidecarState = .ready
                // 前回のモードが複数人なら起動後に切り替える（サイドカーは 1 人モードで起動する）
                if self.personMode.isMulti {
                    self.isSwitchingPersonMode = true
                    pipeline.setPersonMode(self.personMode.sidecarMode)
                }
            }
        }
        client.onMode = { m in
            Task { @MainActor in
                self.isSwitchingPersonMode = false
                // サイドカーは 1 / 2 しか返さない。複数人（分割 / 重複）のどちらでも 2 なので，検出の種類だけを比べる
                if let mode = PersonMode(rawValue: m), mode.isMulti != self.personMode.isMulti { self.personMode = mode }
            }
        }
        client.onExit = { code, log in
            Task { @MainActor in
                self.sidecarExitLog = log
                self.sidecarState = .failed("推論プロセスが終了しました (code \(code))．「ログ」で詳細を表示")
            }
        }
        pipeline.onFrame = { image, _, metrics, people, recorded in
            Task { @MainActor in self.receive(image: image, metrics: metrics, people: people, recorded: recorded) }
        }
        camera.onFrame = { pb, ms in pipeline.handleCameraFrame(pb, ms) }
        do {
            try client.start(uv: uv, project: project)
            sidecarState = .preparing("MediaPipe モデルを読み込み中…")
            self.client = client
            self.pipeline = pipeline
        } catch {
            sidecarState = .failed(error.localizedDescription)
        }
    }

    private func receive(image: CGImage?, metrics: [MetricKind: Double], people: MultiPersonOutput, recorded: Int) {
        if liveStyle != .hidden {
            displayImage = image
            livePeople = people
        }
        recordedFrames = recorded
        let receivedAt = Date()
        liveHistory.push(metrics, at: receivedAt)
        if personMode.isMulti {
            // 全員分を同じ時刻で積む（その人がいないフレームは欠損になる）
            for slot in 1...PersonTiles.maxPeople {
                liveSlotHistories[slot, default: MetricHistory(capacity: 600)].push(people.metrics[slot] ?? [:], at: receivedAt)
            }
        }
        historyDirty = true
        if chartTimer == nil {
            let t = Timer(timeInterval: Self.chartRefreshInterval, repeats: true) { _ in
                Task { @MainActor in self.flushHistory() }
            }
            t.tolerance = 0
            RunLoop.main.add(t, forMode: .common)
            chartTimer = t
        }
        let now = Date().timeIntervalSince1970
        fpsWindow.append(now)
        fpsWindow.removeAll { $0 < now - 2 }
        inferenceFPS = Double(fpsWindow.count) / 2
    }

    private func flushHistory() {
        chartNow = Date()
        guard historyDirty else { return }
        historyDirty = false
        history = personMode.isMulti
            ? liveSlotHistories[selectedPerson, default: MetricHistory(capacity: 600)] : liveHistory
    }

    private static func emptySlotHistories() -> [Int: MetricHistory] {
        Dictionary(uniqueKeysWithValues: (1...PersonTiles.maxPeople).map { ($0, MetricHistory(capacity: 600)) })
    }

    private func resetSlotHistories() {
        liveSlotHistories = Self.emptySlotHistories()
        historyDirty = true
    }

    // MARK: - 録画

    func toggleRecording() {
        isRecording ? stopRecording() : startRecording()
    }

    private func startRecording() {
        guard let pipeline, isReady, !isImporting else { return }
        let f = DateFormatter()
        f.dateFormat = "yyyyMMdd_HHmmss"
        let stem = "live_" + f.string(from: Date())
        playbackURL = nil
        do {
            try pipeline.startRecording(outputRoot: outputRoot, stem: stem, multiPerson: personMode.isMulti)
            isRecording = true
            recordedFrames = 0
            statusMessage = nil
        } catch {
            statusMessage = "録画を開始できません: \(error.localizedDescription)"
        }
    }

    private func stopRecording(completion: (@MainActor () -> Void)? = nil) {
        isRecording = false
        guard let pipeline else { completion?(); return }
        pipeline.stopRecording { recorder, error in
            Task { @MainActor in
                if let error {
                    self.statusMessage = "録画の保存に失敗: \(error.localizedDescription)"
                } else if let recorder {
                    self.lastOverlayURL = recorder.overlayURL
                    self.lastOutputRoot = self.outputRoot
                    var msg = "\(recorder.frameCount) フレームを保存: \(self.outputRoot.path)"
                    if recorder.skippedVideoFrames > 0 {
                        msg += "（動画に書けなかったフレーム \(recorder.skippedVideoFrames)）"
                    }
                    self.statusMessage = msg
                }
                completion?()
            }
        }
    }

    /// 直前の録画（overlay 動画）を映像エリアで再生する。再生中なら止めてカメラ映像に戻す。
    func togglePlayback() {
        if playbackURL != nil {
            playbackURL = nil
        } else if let url = lastOverlayURL, !isRecording {
            playbackURL = url
        }
    }

    // MARK: - 動画ファイルの読み込み

    /// 動画を選んで処理し，完了したら overlay 動画と波形を再生する
    func importVideo() {
        guard let pipeline, isReady, !isRecording, !isImporting else { return }
        let panel = NSOpenPanel()
        panel.title = "処理する動画を選ぶ"
        panel.message = "動画のランドマークを抽出し，保存先に CSV / JSON / 動画3種を生成します"
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        panel.allowedContentTypes = [.movie, .mpeg4Movie, .quickTimeMovie, .avi]
        panel.prompt = "処理"
        guard panel.runModal() == .OK, let url = panel.url else { return }

        playbackURL = nil
        isImporting = true
        importCancel.reset()
        importName = url.lastPathComponent
        importProgress = (0, 0)
        statusMessage = nil
        pipeline.setCameraPaused(true)
        camera.stop()   // 動画処理中もカメラを止める
        let outputRoot = self.outputRoot
        let multi = personMode.isMulti
        Task.detached { [self] in
            let result = Result {
                try VideoImporter.run(videoURL: url, outputRoot: outputRoot, pipeline: pipeline,
                                      multiPerson: multi,
                                      progress: { done, total in
                                          Task { @MainActor in self.importProgress = (done, total) }
                                      },
                                      isCancelled: { [importCancel] in importCancel.isCancelled })
            }
            await MainActor.run { self.finishImport(result) }
        }
    }

    func cancelImport() { importCancel.cancel() }

    // MARK: - 再生操作

    func togglePlayPause() {
        guard let player else { return }
        if isPlaying { player.pause() } else {
            // 末尾で止まっていたら先頭から
            if playbackDuration > 0, playbackSeconds >= playbackDuration - 0.05 {
                player.seek(to: .zero, toleranceBefore: .zero, toleranceAfter: .zero)
            }
            player.play()
        }
    }

    /// 秒で指定した位置へ移動する（シークバー用）
    func seek(to seconds: Double) {
        guard let player else { return }
        let t = min(max(0, seconds), max(0, playbackDuration))
        playbackSeconds = t
        player.seek(to: CMTime(seconds: t, preferredTimescale: 1000), toleranceBefore: .zero, toleranceAfter: .zero)
    }

    /// コマ送り（正で進む，負で戻る）
    func step(frames: Int) {
        guard let player else { return }
        player.pause()
        seek(to: playbackSeconds + Double(frames) / playbackFPS)
    }

    private func finishImport(_ result: Result<VideoImporter.Result, Error>) {
        pipeline?.setCameraPaused(false)
        isImporting = false
        if playbackURL == nil { camera.resume() }
        switch result {
        case .success(let r):
            var msg = "\(importName) を処理しました（\(r.frames) フレーム）→ \(outputRoot.path)"
            if r.skippedVideoFrames > 0 { msg += "（動画に書けなかったフレーム \(r.skippedVideoFrames)）" }
            statusMessage = msg
            lastOverlayURL = r.overlayURL
            lastOutputRoot = outputRoot
            playbackURL = r.overlayURL   // 生成した overlay 動画と波形を再生
        case .failure(let e):
            var msg = "動画の処理に失敗: \(e.localizedDescription)"
            if case .failed = sidecarState { msg += "（推論プロセスが終了しました．上部の「ログ」で詳細を確認）" }
            statusMessage = msg
            refreshLastRecording()
        }
    }

    /// 過去の録画をファイル選択ダイアログで選んで映像エリアで再生する
    func openRecordingForPlayback() {
        guard !isRecording else { return }
        let panel = NSOpenPanel()
        panel.title = "再生する録画を選ぶ"
        panel.message = "再生する動画（overlay / raw / skeleton）を選んでください"
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        panel.allowedContentTypes = [.mpeg4Movie, .quickTimeMovie]
        let overlayDir = outputRoot.appendingPathComponent("video_overlay")
        panel.directoryURL = FileManager.default.fileExists(atPath: overlayDir.path) ? overlayDir : outputRoot
        panel.prompt = "再生"
        if panel.runModal() == .OK, let url = panel.url {
            playbackURL = url
        }
    }

    func revealOutput() {
        try? FileManager.default.createDirectory(at: outputRoot, withIntermediateDirectories: true)
        NSWorkspace.shared.activateFileViewerSelecting([lastOverlayURL ?? outputRoot])
    }

    /// フォルダ選択ダイアログで出力先を変える。録画中は変更しない。
    func chooseOutputRoot() {
        guard !isRecording else { return }
        let panel = NSOpenPanel()
        panel.title = "録画の保存先"
        panel.message = "CSV / JSON / 動画を保存するフォルダを選んでください（この中に results_data の構成で保存されます）"
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        panel.allowsMultipleSelection = false
        panel.directoryURL = outputRoot
        panel.prompt = "選択"
        if panel.runModal() == .OK, let url = panel.url {
            outputRoot = url
            // 保存先はボタン列の下に常時表示しているため，ここでは重ねて出さない
            statusMessage = nil
        }
    }

    func resetOutputRoot() {
        guard !isRecording else { return }
        outputRoot = Self.defaultOutputRoot
        statusMessage = nil
    }

    /// 終了処理。録画中なら書き出し完了後に completion を呼ぶ。
    func shutdown(completion: @escaping @MainActor () -> Void) {
        camera.stop()
        let finish: @MainActor () -> Void = { [self] in
            client?.stop()
            completion()
        }
        if isRecording { stopRecording(completion: finish) } else { finish() }
    }
}

/// スレッド間で共有する中止フラグ
nonisolated final class CancelFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var flag = false
    var isCancelled: Bool { lock.lock(); defer { lock.unlock() }; return flag }
    func cancel() { lock.lock(); flag = true; lock.unlock() }
    func reset() { lock.lock(); flag = false; lock.unlock() }
}
