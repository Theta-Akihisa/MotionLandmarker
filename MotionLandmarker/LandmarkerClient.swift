//
//  LandmarkerClient.swift
//  MotionLandmarker
//
//  Python (uv) で動く MediaPipe Holistic サイドカーの起動と通信。
//  stdin: [uint32 BE len][uint64 BE timestamp_ms][JPEG]
//         len = 0 は制御メッセージ（timestamp の値：1 / 2 はモード，16〜31 は深度推定の設定．DepthConfig）
//  stdout: 1 行 1 JSON（制御メッセージには必ず 1 行で応答する：{"mode": n} / {"depth": {...}}）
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
    /// 深度推定を禁止しているとき（DepthPolicy）は指定しても入れない
    static func sync(uv: URL, project: URL, withDepth: Bool = false) throws {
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
        try p.run()
        let out = pipe.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        if p.terminationStatus != 0 {
            throw SidecarError.syncFailed(String(data: out, encoding: .utf8) ?? "")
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

/// サイドカープロセスとの通信。スレッドセーフ。
nonisolated final class LandmarkerClient: @unchecked Sendable {
    var onResult: (@Sendable (LandmarkFrame) -> Void)?
    var onReady: (@Sendable () -> Void)?
    /// モード切り替えの完了（サイドカーが返したモード番号）
    var onMode: (@Sendable (Int) -> Void)?
    /// 深度推定の設定の応答（サイドカーが返した状態）
    var onDepth: (@Sendable (DepthStatus) -> Void)?
    var onExit: (@Sendable (Int32, String) -> Void)?

    private let process = Process()
    private let stdinPipe = Pipe()
    private let stdoutPipe = Pipe()
    private let stderrPipe = Pipe()
    private let lock = NSLock()
    private var busy = false
    private var running = false
    private var lineBuffer = Data()
    private var stderrLog = ""

    private(set) var isReady = false

    /// 推論中（送ったフレームの結果待ち）かどうか
    var isBusy: Bool { lock.lock(); defer { lock.unlock() }; return busy }
    /// プロセスが動いているか（終了したら false）
    var isRunning: Bool { lock.lock(); defer { lock.unlock() }; return running }

    func start(uv: URL, project: URL) throws {
        process.executableURL = uv
        process.arguments = ["run", "--project", project.path, "--python", "3.12", "landmarker.py"]
        process.currentDirectoryURL = project
        process.environment = SidecarBootstrap.environment(uv: uv)
        process.standardInput = stdinPipe
        process.standardOutput = stdoutPipe
        process.standardError = stderrPipe

        stdoutPipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            self?.consume(handle.availableData)
        }
        stderrPipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            guard let self, let s = String(data: handle.availableData, encoding: .utf8) else { return }
            self.lock.lock()
            self.stderrLog = String((self.stderrLog + s).suffix(4000))
            self.lock.unlock()
        }
        process.terminationHandler = { [weak self] p in
            guard let self else { return }
            self.lock.lock()
            self.running = false
            self.isReady = false
            let log = self.stderrLog
            self.lock.unlock()
            self.onExit?(p.terminationStatus, log)
        }
        try process.run()
        lock.lock(); running = true; lock.unlock()
    }

    func stop() {
        stdoutPipe.fileHandleForReading.readabilityHandler = nil
        stderrPipe.fileHandleForReading.readabilityHandler = nil
        try? stdinPipe.fileHandleForWriting.close()
        if process.isRunning { process.terminate() }
    }

    /// 推論中でなければフレームを送る。送れなかった場合は false（フレームは捨てる）。
    @discardableResult
    func send(jpeg: Data, timestampMs: Int) -> Bool {
        lock.lock()
        guard running, isReady, !busy else { lock.unlock(); return false }
        busy = true
        lock.unlock()

        var header = Data(capacity: 12)
        var len = UInt32(jpeg.count).bigEndian
        var ts = UInt64(max(0, timestampMs)).bigEndian
        header.append(Data(bytes: &len, count: 4))
        header.append(Data(bytes: &ts, count: 8))
        do {
            try stdinPipe.fileHandleForWriting.write(contentsOf: header + jpeg)
        } catch {
            lock.lock(); busy = false; lock.unlock()
            return false
        }
        return true
    }

    /// 制御メッセージ（payload_len = 0，timestamp = モード番号）を送る。推論中は送れない（false）。
    /// 応答（{"mode": n}）が来るまで busy にして，フレームの送信を止める。
    @discardableResult
    func sendControl(mode: Int) -> Bool { sendControl(value: mode) }

    /// 深度推定の設定を送る。応答（{"depth": {...}}）が来るまで busy（同期の設定では重みの読み込みを待つ）
    @discardableResult
    func sendControl(depth: DepthConfig) -> Bool { sendControl(value: depth.controlValue) }

    private func sendControl(value: Int) -> Bool {
        lock.lock()
        guard running, isReady, !busy else { lock.unlock(); return false }
        busy = true
        lock.unlock()
        var header = Data(capacity: 12)
        var len = UInt32(0).bigEndian
        var m = UInt64(value).bigEndian
        header.append(Data(bytes: &len, count: 4))
        header.append(Data(bytes: &m, count: 8))
        do {
            try stdinPipe.fileHandleForWriting.write(contentsOf: header)
        } catch {
            lock.lock(); busy = false; lock.unlock()
            return false
        }
        return true
    }

    private func consume(_ data: Data) {
        guard !data.isEmpty else { return }
        lineBuffer.append(data)
        while let nl = lineBuffer.firstIndex(of: UInt8(ascii: "\n")) {
            let line = lineBuffer.subdata(in: lineBuffer.startIndex..<nl)
            lineBuffer.removeSubrange(lineBuffer.startIndex...nl)
            handle(line: line)
        }
    }

    private func handle(line: Data) {
        if let frame = LandmarkFrame(jsonLine: line) {
            lock.lock(); busy = false; lock.unlock()
            onResult?(frame)
        } else if let obj = try? JSONSerialization.jsonObject(with: line) as? [String: Any] {
            if obj["ready"] as? Bool == true {
                lock.lock(); isReady = true; busy = false; lock.unlock()
                onReady?()
            } else if let m = obj["mode"] as? Int {
                lock.lock(); busy = false; lock.unlock()
                onMode?(m)
            } else if obj["depth"] != nil {
                lock.lock(); busy = false; lock.unlock()
                onDepth?(DepthStatus(json: obj["depth"]) ?? DepthStatus(state: .off, error: "応答を読めません"))
            }
        }
    }
}
