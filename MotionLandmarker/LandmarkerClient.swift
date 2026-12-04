//
//  LandmarkerClient.swift
//  MotionLandmarker
//
//  Python (uv) で動く MediaPipe Holistic サイドカーの起動と通信。
//  stdin: [uint32 BE len][uint64 BE timestamp_ms][画像（JPEG．動画ファイルのフレームと深度推定を使うときは BMP．cv2.imdecode で読む）]
//         len = 0 は制御メッセージ（timestamp の値：1 / 2 はモード，3 は検出器の作り直し，16〜31 は深度推定の設定．DepthConfig）
//  stdout: 1 行 1 JSON（起動時に {"pid": n}，準備ができたら {"ready": true}．
//          制御メッセージには必ず 1 行で応答する：{"mode": n} / {"depth": {...}}）
//

import Foundation
import CryptoKit

nonisolated enum SidecarError: LocalizedError {
    case uvNotFound
    case bundleMissing
    case syncFailed(String)

    var errorDescription: String? {
        switch self {
        case .uvNotFound:
            return "uv が見つかりません。https://docs.astral.sh/uv/ からインストールしてください。"
        case .bundleMissing:
            return "アプリ内に landmarker サイドカーが含まれていません（ビルド設定を確認してください）。"
        case .syncFailed(let log):
            return "Python 依存関係のインストールに失敗しました:\n\(log)"
        }
    }
}

nonisolated enum SidecarBootstrap {
    static let sidecarPathDefaultsKey = "sidecarProjectPath"

    /// uv 実行ファイルを探す（GUI アプリはシェルの PATH を継承しないため明示的に探索）。
    static func locateUV() -> URL? {
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        let candidates = [
            "\(home)/.local/bin/uv",
            "\(home)/.cargo/bin/uv",
            "/opt/homebrew/bin/uv",
            "/usr/local/bin/uv",
        ]
        return candidates.first { FileManager.default.isExecutableFile(atPath: $0) }.map { URL(fileURLWithPath: $0) }
    }

    /// サイドカーのプロジェクトディレクトリを用意する。
    /// UserDefaults に開発用パスが設定されていればそれを使い、無ければバンドル内容を
    /// ~/Library/Application Support/MotionLandmarker/landmarker へ展開する。
    static func prepareProject() throws -> URL {
        let fm = FileManager.default
        if let custom = UserDefaults.standard.string(forKey: sidecarPathDefaultsKey), !custom.isEmpty,
           fm.fileExists(atPath: (custom as NSString).appendingPathComponent("landmarker.py")) {
            return URL(fileURLWithPath: custom)
        }
        guard let bundled = Bundle.main.resourceURL?.appendingPathComponent("landmarker"),
              fm.fileExists(atPath: bundled.appendingPathComponent("landmarker.py").path) else {
            throw SidecarError.bundleMissing
        }
        let support = try fm.url(for: .applicationSupportDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
            .appendingPathComponent("MotionLandmarker", isDirectory: true)
        let dest = support.appendingPathComponent("landmarker", isDirectory: true)
        try fm.createDirectory(at: dest, withIntermediateDirectories: true)

        let stamp = try contentStamp(of: bundled)
        let stampURL = dest.appendingPathComponent(".stamp")
        if (try? String(contentsOf: stampURL, encoding: .utf8)) == stamp { return dest }

        // .venv は残し、それ以外を上書きコピーする
        for item in try fm.contentsOfDirectory(at: bundled, includingPropertiesForKeys: nil) {
            let target = dest.appendingPathComponent(item.lastPathComponent)
            if fm.fileExists(atPath: target.path) { try fm.removeItem(at: target) }
            try fm.copyItem(at: item, to: target)
        }
        try stamp.write(to: stampURL, atomically: true, encoding: .utf8)
        return dest
    }

    private static func contentStamp(of dir: URL) throws -> String {
        var hasher = SHA256()
        for name in ["landmarker.py", "depth_assist.py", "pyproject.toml", "uv.lock"] {
            if let data = try? Data(contentsOf: dir.appendingPathComponent(name)) { hasher.update(data: data) }
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    /// `uv sync` を実行して依存関係を揃える（初回は数十秒かかる）。
    /// withDepth は深度推定の任意の依存関係（extra "depth"：depth_pro_2）も入れるか。uv sync は指定しない extra を
    /// 取り除くので，一度入れたら同期のたびに指定する（呼び出し側が hasDepthExtra と設定から決める）。
    /// 深度推定を禁止しているとき（DepthPolicy）は指定しても入れない。
    /// timeout 秒で終わらなければ（ネットワークが止まっているなど）止めて失敗にする
    static func sync(uv: URL, project: URL, withDepth: Bool = false, timeout: TimeInterval = 900) throws {
        let p = Process()
        p.executableURL = uv
        var arguments = ["sync", "--project", project.path, "--python", "3.12"]
        if withDepth && DepthPolicy.currentDisabledReason == nil {
            arguments += ["--extra", "depth"]
        }
        if needsOpenCVReinstall(project: project) {
            arguments += ["--reinstall-package", "opencv-contrib-python"]
        }
        p.arguments = arguments
        p.environment = environment(uv: uv)
        let pipe = Pipe()
        p.standardOutput = pipe
        p.standardError = pipe
        let exited = DispatchSemaphore(value: 0)
        p.terminationHandler = { _ in exited.signal() }
        try p.run()
        // 出力は別のスレッドで読み切る（読み終わりを待つと期限で止められない）
        let output = SyncOutput()
        DispatchQueue.global().async { output.finish(pipe.fileHandleForReading.readDataToEndOfFile()) }
        if exited.wait(timeout: .now() + timeout) == .timedOut {
            p.terminate()
            if exited.wait(timeout: .now() + 5) == .timedOut { kill(p.processIdentifier, SIGKILL) }
            throw SidecarError.syncFailed("uv sync が \(Int(timeout)) 秒で終わらないので止めました\n" + output.text(wait: 2))
        }
        if p.terminationStatus != 0 {
            throw SidecarError.syncFailed(output.text(wait: 5))
        }
    }

    /// 前回の同期でできた環境（.venv にサイドカーが読み込むパッケージ：MediaPipe・NumPy・OpenCV（本体の .so を含む）・
    /// ultralytics が入っている）があるか。同期に失敗しても，あればそれで起動する（uv run --no-sync）。
    /// 一部が欠けた環境（同期の中断など）で起動すると，読み込みに失敗して終了を繰り返すので使わない
    static func hasUsableEnvironment(project: URL) -> Bool {
        let fm = FileManager.default
        let venv = project.appendingPathComponent(".venv", isDirectory: true)
        guard fm.isExecutableFile(atPath: venv.appendingPathComponent("bin/python").path) else { return false }
        let lib = venv.appendingPathComponent("lib", isDirectory: true)
        guard let pythons = try? fm.contentsOfDirectory(atPath: lib.path) else { return false }
        return pythons.contains { python in
            guard python.hasPrefix("python") else { return false }
            let site = lib.appendingPathComponent(python, isDirectory: true)
                .appendingPathComponent("site-packages", isDirectory: true)
            let packages = ["mediapipe", "numpy", "cv2", "ultralytics"]
            guard packages.allSatisfy({ fm.fileExists(atPath: site.appendingPathComponent("\($0)/__init__.py").path) })
            else { return false }
            let cv2 = (try? fm.contentsOfDirectory(atPath: site.appendingPathComponent("cv2").path)) ?? []
            return cv2.contains { $0.hasPrefix("cv2") && $0.hasSuffix(".so") }
        }
    }

    /// opencv-contrib-python を入れ直す必要があるか。
    /// 以前の版は opencv-python / -headless も入れていた。これらは opencv-contrib-python と
    /// 同じ cv2/ のファイル（本体の .so を含む）を共有するため，sync が取り除くと cv2 本体まで消える。
    /// それらが .venv に残っているとき，または cv2 本体が欠けているとき（移行の中断など）だけ入れ直す。
    /// 毎回入れ直すと，uv のキャッシュが無いオフライン環境で sync が失敗するため。
    static func needsOpenCVReinstall(project: URL) -> Bool {
        let fm = FileManager.default
        let lib = project.appendingPathComponent(".venv/lib", isDirectory: true)
        guard let pythons = try? fm.contentsOfDirectory(atPath: lib.path) else { return false }
        for python in pythons where python.hasPrefix("python") {
            let site = lib.appendingPathComponent(python, isDirectory: true)
                .appendingPathComponent("site-packages", isDirectory: true)
            guard let entries = try? fm.contentsOfDirectory(atPath: site.path) else { continue }
            let distInfos = entries.filter { $0.hasSuffix(".dist-info") }
            if distInfos.contains(where: { $0.hasPrefix("opencv_python-") || $0.hasPrefix("opencv_python_headless-") }) {
                return true
            }
            if distInfos.contains(where: { $0.hasPrefix("opencv_contrib_python-") }) {
                let cv2 = site.appendingPathComponent("cv2", isDirectory: true)
                let files = (try? fm.contentsOfDirectory(atPath: cv2.path)) ?? []
                let hasNative = files.contains { $0.hasPrefix("cv2") && $0.hasSuffix(".so") }
                if !hasNative || !files.contains("__init__.py") { return true }
            }
        }
        return false
    }

    /// サイドカーの環境に深度推定の依存関係（depth_pro_2）が入っているか（.venv の site-packages を見る）
    static func hasDepthExtra(project: URL) -> Bool {
        let fm = FileManager.default
        let lib = project.appendingPathComponent(".venv/lib", isDirectory: true)
        guard let pythons = try? fm.contentsOfDirectory(atPath: lib.path) else { return false }
        return pythons.contains { python in
            python.hasPrefix("python") && fm.fileExists(atPath: lib.appendingPathComponent(python)
                .appendingPathComponent("site-packages/depth_pro_2/__init__.py").path)
        }
    }

    static func environment(uv: URL) -> [String: String] {
        environment(uv: uv, base: ProcessInfo.processInfo.environment,
                    depthDisabled: DepthPolicy.currentDisabledReason != nil)
    }

    /// depthDisabled（UserDefaults の禁止スイッチを含む）なら，サイドカーにも ML_DEPTH=off を渡して確実に止める
    static func environment(uv: URL, base: [String: String], depthDisabled: Bool) -> [String: String] {
        var env = base
        let extra = [uv.deletingLastPathComponent().path, "/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin"]
        env["PATH"] = (extra + [(env["PATH"] ?? "")]).joined(separator: ":")
        env["PYTHONUNBUFFERED"] = "1"
        if depthDisabled { env["ML_DEPTH"] = "off" }
        return env
    }
}

/// uv sync の出力（読み取りのスレッドが書き，呼び出し側が読む）
nonisolated private final class SyncOutput: @unchecked Sendable {
    private let done = DispatchSemaphore(value: 0)
    private let lock = NSLock()
    private var data = Data()

    func finish(_ d: Data) {
        lock.lock(); data = d; lock.unlock()
        done.signal()
    }

    /// 読み終わりを最長 wait 秒待って，出力を文字列で返す
    func text(wait: TimeInterval) -> String {
        if done.wait(timeout: .now() + wait) == .success { done.signal() }
        lock.lock(); defer { lock.unlock() }
        return String(decoding: data, as: UTF8.self)
    }
}

/// スリープ中は進まない時計（ProcessInfo.systemUptime）で測る期限。壁時計（Date）で測ると，スリープから戻った直後や
/// 時計の変更で，進んでいる処理を期限切れとみなしてしまう
nonisolated struct UptimeDeadline: Sendable {
    /// 期限の時刻（systemUptime）
    let end: TimeInterval

    init(seconds: TimeInterval, now: TimeInterval = ProcessInfo.processInfo.systemUptime) {
        end = now + seconds
    }

    func isExpired(now: TimeInterval = ProcessInfo.processInfo.systemUptime) -> Bool { now > end }
}

/// 制御メッセージの応答と要求の対応付け（通し番号）。
/// サイドカーは制御メッセージに送った順で 1 行ずつ応答するので，送った通し番号を順に積み，応答のたびに先頭を取り出す。
/// 画面側は最後に要求した番号の応答だけを採用する（古い要求への応答で状態を書き戻さない）
nonisolated struct ControlReplyOrder: Sendable {
    private var sent: [Int] = []

    /// 送る要求の番号を積む
    mutating func didSend(_ seq: Int) { sent.append(seq) }
    /// 送れなかった要求を取り消す
    mutating func cancel(_ seq: Int) {
        if let i = sent.lastIndex(of: seq) { sent.remove(at: i) }
    }
    /// 応答が来た：対応する要求の番号（積んでいなければ nil）
    mutating func reply() -> Int? { sent.isEmpty ? nil : sent.removeFirst() }

    /// 応答 replySeq を，最後に要求した番号 latest に対する応答として採用するか
    static func isCurrent(reply replySeq: Int?, latest: Int) -> Bool { replySeq == latest }
}

/// サイドカープロセスとの通信。スレッドセーフ。
/// 送った要求（フレーム・制御メッセージ）には期限を持たせ，期限までに応答が無ければサイドカーが止まったとみなして終了させる
/// （onExit で失敗として通知され，画面の「再起動」で起動し直せる）。応答を待ったまま推論が永久に止まらないように
nonisolated final class LandmarkerClient: @unchecked Sendable {
    /// フレームの応答の既定の期限（秒）
    static let frameDeadline: TimeInterval = 10
    /// 重いフレーム（モードの切り替え・検出器の作り直し・入力サイズの変化の直後の 1 フレーム．YOLO の初回の推論と
    /// 人物ごとの Holistic の作成が重なり，複数人では数秒〜十数秒かかる）の期限（秒）
    static let heavyFrameDeadline: TimeInterval = 60
    /// モードの切り替え（モデルの読み込み．初回は YOLO の重みのダウンロード）の期限（秒）
    static let modeDeadline: TimeInterval = 600
    /// 深度推定の設定の期限（秒）。同期の設定は重みの読み込み（初回はダウンロード）を待つので長い
    static let depthDeadline: TimeInterval = 120
    static let depthSyncDeadline: TimeInterval = 900
    /// 検出器の作り直しの制御メッセージの値（応答は {"mode": 今のモード}．3 を知らない古いサイドカーも同じ応答を返す）
    static let resetDetectorControl = 3
    /// カメラの切り替えの制御メッセージの値（深度推定の焦点距離を推定し直させる）。応答は {"mode": 今のモード}
    /// （4 を知らない古いサイドカーも同じ応答を返す）。応答はモードの切り替えとして扱わない（handle(line:)）
    static let cameraChangedControl = 4

    private enum RequestKind { case frame, mode, reset, depth, camera }
    private struct InFlight {
        let kind: RequestKind
        let timestampMs: Int
        /// 期限（ProcessInfo.systemUptime．スリープ中は進まないので，スリープから戻った直後に動いているサイドカーを止めない）
        let deadline: TimeInterval
    }

    var onResult: (@Sendable (LandmarkFrame) -> Void)? {
        get { locked { _onResult } } set { locked { _onResult = newValue } }
    }
    var onReady: (@Sendable () -> Void)? {
        get { locked { _onReady } } set { locked { _onReady = newValue } }
    }
    /// モード切り替えの応答（サイドカーが返したモード番号，切り替えられなかったときの理由）
    var onMode: (@Sendable (Int, String?) -> Void)? {
        get { locked { _onMode } } set { locked { _onMode = newValue } }
    }
    /// 深度推定の設定の応答（サイドカーが返した状態）
    var onDepth: (@Sendable (DepthStatus) -> Void)? {
        get { locked { _onDepth } } set { locked { _onDepth = newValue } }
    }
    /// プロセスの終了（終了コード，標準エラー出力の末尾）。標準出力・標準エラーを読み切ってから呼ぶ
    var onExit: (@Sendable (Int32, String) -> Void)? {
        get { locked { _onExit } } set { locked { _onExit = newValue } }
    }

    private var _onResult: (@Sendable (LandmarkFrame) -> Void)?
    private var _onReady: (@Sendable () -> Void)?
    private var _onMode: (@Sendable (Int, String?) -> Void)?
    private var _onDepth: (@Sendable (DepthStatus) -> Void)?
    private var _onExit: (@Sendable (Int32, String) -> Void)?

    private let process = Process()
    private let stdinPipe = Pipe()
    private let stdoutPipe = Pipe()
    private let stderrPipe = Pipe()
    private let lock = NSLock()
    private var inFlight: InFlight?
    private var started = false
    private var running = false
    private var ready = false
    private var timedOut = false
    /// サイドカー（python）の PID（起動時に {"pid": n} で知らせる）。uv run の子なので，期限切れで uv を SIGKILL したとき
    /// python が残らないよう，こちらにも送る
    private var sidecarPID: pid_t?
    /// 標準出力の読みかけの行（stdout の readabilityHandler の中だけで触る）
    private var lineBuffer = Data()
    /// 標準エラー出力の末尾（バイト列で溜め，終了時に復号する．UTF-8 の文字の途中で切れても読めるように）
    private var stderrData = Data()
    private static let stderrKeepBytes = 16_000
    /// 標準出力・標準エラーをそれぞれ読み切ったら signal する（終了の通知はその後）。DispatchGroup は enter したまま解放すると
    /// 落ちるので（stop でハンドラを外したとき），初期値 0 のセマフォを使う
    private let drained = DispatchSemaphore(value: 0)

    /// 推論の準備ができているか（{"ready": true} を受け取ってから終了まで）
    var isReady: Bool { locked { ready } }
    /// 推論中（送ったフレームの結果・制御メッセージの応答待ち）かどうか。期限を過ぎていればここでサイドカーを終了させる
    var isBusy: Bool {
        expireIfNeeded()
        return locked { inFlight != nil }
    }
    /// プロセスが動いているか（終了したら false）
    var isRunning: Bool { locked { running } }

    private func locked<T>(_ body: () -> T) -> T {
        lock.lock(); defer { lock.unlock() }
        return body()
    }

    /// noSync：uv run に環境の同期をさせない（同期に失敗したとき，既にある .venv で起動する）。
    /// 2 回目以降の呼び出しは何もしない（1 つのクライアントで起動するサイドカーは 1 つ）
    func start(uv: URL, project: URL, noSync: Bool = false) throws {
        let first: Bool = locked {
            defer { started = true }
            return !started
        }
        guard first else { return }
        process.executableURL = uv
        process.arguments = ["run", "--project", project.path, "--python", "3.12"]
            + (noSync ? ["--no-sync"] : []) + ["landmarker.py"]
        process.currentDirectoryURL = project
        process.environment = SidecarBootstrap.environment(uv: uv)
        process.standardInput = stdinPipe
        process.standardOutput = stdoutPipe
        process.standardError = stderrPipe

        // 終了後は空のデータ（EOF）で呼ばれ続けるので，空を受け取ったらハンドラを外す
        stdoutPipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            guard let self else { handle.readabilityHandler = nil; return }
            if data.isEmpty {
                handle.readabilityHandler = nil
                self.drained.signal()
                return
            }
            self.consume(data)
        }
        stderrPipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            guard let self else { handle.readabilityHandler = nil; return }
            if data.isEmpty {
                handle.readabilityHandler = nil
                self.drained.signal()
                return
            }
            self.appendStderr(data)
        }
        process.terminationHandler = { [weak self] p in
            guard let self else { return }
            self.lock.lock()
            self.running = false
            self.ready = false
            self.inFlight = nil
            self.lock.unlock()
            let status = p.terminationStatus
            // 残りの出力（最後の行・エラーの末尾）を読み切ってから通知する。孫プロセスがパイプを持ったまま残っても
            // 止まらないよう，待つのは少しだけ
            DispatchQueue.global().async {
                let limit = DispatchTime.now() + 3
                for _ in 0..<2 { _ = self.drained.wait(timeout: limit) }
                let log = self.locked { String(decoding: self.stderrData, as: UTF8.self) }
                self.onExit?(status, String(log.suffix(4000)))
            }
        }
        // 起動の前に動いていることにする（起動の直後に終了すると，終了の通知（running = false）の後に true に
        // 戻してしまい，終了したのに動いていることになっていた）
        lock.lock(); running = true; lock.unlock()
        do {
            try process.run()
        } catch {
            lock.lock(); running = false; lock.unlock()
            stdoutPipe.fileHandleForReading.readabilityHandler = nil
            stderrPipe.fileHandleForReading.readabilityHandler = nil
            throw error
        }
    }

    func stop() {
        stdoutPipe.fileHandleForReading.readabilityHandler = nil
        stderrPipe.fileHandleForReading.readabilityHandler = nil
        try? stdinPipe.fileHandleForWriting.close()
        if process.isRunning { process.terminate() }
        // 準備中（モデルのダウンロードなど）で標準入力を読んでいない python も，少し待って終わっていなければ止める
        killSidecarLater(after: 5)
    }

    /// seconds 秒後に uv と python がまだ動いていれば SIGKILL を送る
    private func killSidecarLater(after seconds: TimeInterval = 3) {
        let process = self.process
        let pid = locked { sidecarPID }
        DispatchQueue.global().asyncAfter(deadline: .now() + seconds) {
            if process.isRunning { kill(process.processIdentifier, SIGKILL) }
            if let pid, Self.isPythonProcess(pid) { kill(pid, SIGKILL) }
        }
    }

    /// pid が動いている python のプロセスか（終わった後に同じ番号が別のプロセスに使われていたら止めないように）
    static func isPythonProcess(_ pid: pid_t) -> Bool {
        guard pid > 0 else { return false }
        var buf = [CChar](repeating: 0, count: 4 * Int(MAXPATHLEN))
        let n = proc_pidpath(pid, &buf, UInt32(buf.count))
        guard n > 0 else { return false }
        let name = (String(cString: buf) as NSString).lastPathComponent.lowercased()
        return name.hasPrefix("python")
    }

    private func appendStderr(_ data: Data) {
        lock.lock()
        stderrData.append(data)
        if stderrData.count > Self.stderrKeepBytes {
            stderrData = Data(stderrData.suffix(Self.stderrKeepBytes))
        }
        lock.unlock()
    }

    /// 送った要求が期限を過ぎていたら，サイドカーが止まったとみなして終了させる（1 回だけ）
    private func expireIfNeeded() {
        lock.lock()
        guard let f = inFlight, running, !timedOut, ProcessInfo.processInfo.systemUptime > f.deadline else { lock.unlock(); return }
        timedOut = true
        let what: String
        switch f.kind {
        case .frame: what = "フレーム（\(f.timestampMs) ms）の推論"
        case .mode: what = "モードの切り替え"
        case .reset: what = "検出器の作り直し"
        case .depth: what = "深度推定の設定"
        case .camera: what = "カメラの切り替えの通知"
        }
        stderrData.append(Data("\n[MotionLandmarker] \(what)が期限までに応答しないので，推論プロセスを終了します\n".utf8))
        lock.unlock()
        process.terminate()
        // SIGTERM で終わらなければ uv と python の両方に SIGKILL を送る（uv だけを止めると python が残ることがある）
        killSidecarLater()
    }

    /// 送れる状態なら要求を登録する（推論中・未準備なら false）
    private func begin(_ kind: RequestKind, timestampMs: Int, deadline: TimeInterval) -> Bool {
        expireIfNeeded()
        lock.lock(); defer { lock.unlock() }
        guard running, ready, inFlight == nil else { return false }
        inFlight = InFlight(kind: kind, timestampMs: timestampMs, deadline: ProcessInfo.processInfo.systemUptime + deadline)
        // 誰も isBusy を見ていなくても（動画の処理で結果を待っている間など）期限で確かめる
        DispatchQueue.global().asyncAfter(deadline: .now() + deadline + 0.05) { [weak self] in self?.expireIfNeeded() }
        return true
    }

    private func write(_ data: Data) -> Bool {
        do {
            try stdinPipe.fileHandleForWriting.write(contentsOf: data)
            return true
        } catch {
            lock.lock(); inFlight = nil; lock.unlock()
            return false
        }
    }

    private static func header(length: UInt32, value: UInt64) -> Data {
        var header = Data(capacity: 12)
        var len = length.bigEndian
        var v = value.bigEndian
        header.append(Data(bytes: &len, count: 4))
        header.append(Data(bytes: &v, count: 8))
        return header
    }

    /// 推論中でなければフレームを送る。送れなかった場合は false（フレームは捨てる）。
    /// deadline 秒までに結果が無ければサイドカーを終了させる
    @discardableResult
    func send(jpeg: Data, timestampMs: Int, deadline: TimeInterval = LandmarkerClient.frameDeadline) -> Bool {
        let ts = max(0, timestampMs)
        guard begin(.frame, timestampMs: ts, deadline: deadline) else { return false }
        return write(Self.header(length: UInt32(jpeg.count), value: UInt64(ts)) + jpeg)
    }

    /// 制御メッセージ（payload_len = 0，timestamp = モード番号）を送る。推論中は送れない（false）。
    /// 応答（{"mode": n}）が来るまで busy にして，フレームの送信を止める。
    @discardableResult
    func sendControl(mode: Int) -> Bool { sendControl(.mode, value: mode, deadline: Self.modeDeadline) }

    /// 検出器の作り直しを送る（動画の処理の前後）。応答（{"mode": n}）が来るまで busy
    @discardableResult
    func sendResetDetector() -> Bool { sendControl(.reset, value: Self.resetDetectorControl, deadline: Self.modeDeadline) }

    /// カメラの切り替えを知らせる（サイドカーが深度推定の焦点距離を推定し直す）。応答（{"mode": n}）が来るまで busy
    @discardableResult
    func sendCameraChanged() -> Bool { sendControl(.camera, value: Self.cameraChangedControl, deadline: Self.depthDeadline) }

    /// 深度推定の設定を送る。応答（{"depth": {...}}）が来るまで busy（同期の設定では重みの読み込みを待つ）
    @discardableResult
    func sendControl(depth: DepthConfig) -> Bool {
        sendControl(.depth, value: depth.controlValue, deadline: depth.sync ? Self.depthSyncDeadline : Self.depthDeadline)
    }

    private func sendControl(_ kind: RequestKind, value: Int, deadline: TimeInterval) -> Bool {
        guard begin(kind, timestampMs: value, deadline: deadline) else { return false }
        return write(Self.header(length: 0, value: UInt64(value)))
    }

    private func consume(_ data: Data) {
        lineBuffer.append(data)
        while let nl = lineBuffer.firstIndex(of: UInt8(ascii: "\n")) {
            let line = lineBuffer.subdata(in: lineBuffer.startIndex..<nl)
            lineBuffer.removeSubrange(lineBuffer.startIndex...nl)
            handle(line: line)
        }
    }

    /// フレームの結果の行（{"t": ... で始まる．サイドカーは "t" を先頭に書く）か
    static func looksLikeFrameResult(_ line: Data) -> Bool {
        line.starts(with: Data(#"{"t":"#.utf8))
    }

    /// 応答を受け取った：コールバックを呼んでから推論中を解除する（解除を先にすると，空くのを待っていた側が
    /// 次の要求を送ってからこの応答が届き，取り違えることがある）
    private func finish(_ callback: () -> Void) {
        callback()
        lock.lock(); inFlight = nil; lock.unlock()
    }

    private func handle(line: Data) {
        if let frame = LandmarkFrame(jsonLine: line) {
            finish { onResult?(frame) }
        } else if let obj = try? JSONSerialization.jsonObject(with: line) as? [String: Any] {
            if let pid = obj["pid"] as? Int, obj["ready"] == nil {
                lock.lock(); sidecarPID = pid_t(pid); lock.unlock()
            } else if obj["ready"] as? Bool == true {
                lock.lock(); ready = true; inFlight = nil; lock.unlock()
                onReady?()
            } else if locked({ inFlight?.kind }) == .camera, obj["mode"] != nil || obj["depth"] != nil {
                // カメラの切り替えの通知への応答（{"mode": n}）：モードの切り替え・検出器の作り直しの応答として扱わない
                // （人物番号を捨てたり，モードの要求の通し番号を進めたりしない）
                finish {}
            } else if let m = obj["mode"] as? Int {
                finish { onMode?(m, obj["error"] as? String) }
            } else if obj["depth"] != nil {
                finish { onDepth?(DepthStatus(json: obj["depth"]) ?? DepthStatus(state: .off, error: "応答を読めません")) }
            }
        } else if Self.looksLikeFrameResult(line) {
            // フレームの結果なのに読めない行（以前の版のサイドカーの NaN など）。結果を待っている側が止まらないよう，
            // 送ったフレームを未検出として渡す
            let f = locked { inFlight }
            if let f, f.kind == .frame { finish { onResult?(LandmarkFrame.empty(timestampMs: f.timestampMs)) } }
        }
    }
}
