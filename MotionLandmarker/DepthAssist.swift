//
//  DepthAssist.swift
//  MotionLandmarker
//
//  深度推定（Apple Depth Pro 2．任意・研究用）の Swift 側：
//    - 使ってよいかの判定（禁止スイッチ．DepthPolicy）
//    - サイドカーへの指示（DepthConfig）と，サイドカーが返す状態（DepthStatus）
//    - 1 人モードの記録 {stem}_depth.json の書き出しと読み込み（DepthJSON / DepthTrack）
//    - 表示の文言（DepthText）
//    - 1 人モードの深度の画像（DepthPreview．サイドカーが色を付けて JPEG の base64 で返す）
//  推定そのものと塗りつぶし（マスク）はサイドカー（landmarker/depth_assist.py）で行い，結果は JSON で受け取る。
//
//  ライセンス：学習済みの重みは Apple Machine Learning Research Model License で「非営利の研究目的に限る」。
//  depth_pro_2 は既定では入れず（アプリで「深度（研究用）」を初めてオンにしたときだけ uv sync --extra depth），
//  重みも .app に含めない（初回の推定時にサイドカーが自動でダウンロードする）。既定はオフ。
//  環境全体で禁止するには環境変数 ML_DEPTH=off（0 / false / no も可），Finder から起動するアプリには
//  `defaults write Theta-Akihisa.MotionLandmarker depthDisabled -bool true`。どちらかが立っていればチェックは押せず，
//  サイドカーにも ML_DEPTH=off を渡す。禁止中の起動では depth_pro_2 を環境から外し（--extra depth を付けずに同期），
//  外したことを UserDefaults（depthReinstallAfterUnblock）に残して，禁止を解除した次の起動で入れ直す。
//

import CoreGraphics
import Foundation
import ImageIO

nonisolated enum DepthPolicy {
    /// 「深度（研究用）」のチェック（既定はオフ）
    static let enabledDefaultsKey = "depthAssist"
    /// 禁止スイッチ（defaults write Theta-Akihisa.MotionLandmarker depthDisabled -bool true）
    static let disabledDefaultsKey = "depthDisabled"
    /// 禁止中の同期で depth_pro_2 を環境から外したことの印。禁止を解除した次の起動で入れ直し，入れ直せたら消す
    static let reinstallDefaultsKey = "depthReinstallAfterUnblock"
    /// 1 人モードで本人より奥の画素を塗りつぶすか（効果を検証中．画面には出さない．既定はオフ）
    static let singleMaskDefaultsKey = "depthSingleMask"

    /// 環境変数 ML_DEPTH で禁止しているか（Python 版 depth.disabled_by_env と同じ値を受け付ける）
    static func disabledByEnvironment(_ env: [String: String]) -> Bool {
        let v = (env["ML_DEPTH"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return ["off", "0", "false", "no"].contains(v)
    }

    /// 使えない理由（使えるなら nil）。環境変数と UserDefaults の禁止スイッチを渡す（selftest で既定値を書き換えないように）
    static func disabledReason(environment env: [String: String], defaultsDisabled: Bool) -> String? {
        if disabledByEnvironment(env) { return "環境変数 ML_DEPTH=off で無効にされています" }
        if defaultsDisabled {
            return "設定 depthDisabled で無効にされています（解除: defaults delete Theta-Akihisa.MotionLandmarker depthDisabled）"
        }
        return nil
    }

    /// このプロセスで使えない理由（起動中に変わらない前提で毎回読む）
    static var currentDisabledReason: String? {
        disabledReason(environment: ProcessInfo.processInfo.environment,
                       defaultsDisabled: UserDefaults.standard.bool(forKey: disabledDefaultsKey))
    }

    /// チェックの説明（ヘルプ）
    static let helpText = "Apple Depth Pro 2 の深度推定を使う（全モード）：カメラからの距離と肩幅（m）を求めて表示・記録し，"
        + "複数人モードでは人物ごとの切り出しで手前で重なる別の人と後ろの人を塗りつぶす．\n"
        + "初めてオンにしたときに依存関係（depth_pro_2）を入れ，初回の推定で学習済みの重み（約 100 MB）を自動でダウンロードする．\n"
        + "学習済みの重みは非営利の研究目的に限る（Apple Machine Learning Research Model License）．"
        + "使えない場面では環境変数 ML_DEPTH=off か，defaults write Theta-Akihisa.MotionLandmarker depthDisabled -bool true で無効にできる"
}

/// サイドカーへの深度推定の指示（制御メッセージの値 = 16 + ビット．landmarker.py の DEPTH_CONTROL）
nonisolated struct DepthConfig: Equatable, Sendable {
    var on = false
    /// 毎フレーム同期して推定する（動画の処理）。false はカメラ映像用（別スレッドで最新のフレームだけ）
    var sync = false
    /// 1 人モードで本人より奥の画素を塗りつぶす
    var singleMask = false
    /// 1 人モードで新しい深度マップができたときに深度の画像（depth_preview）を返す（複数人モードでは作らない）
    var preview = false

    static let controlBase = 16
    var controlValue: Int {
        Self.controlBase + (on ? 1 : 0) + (sync ? 2 : 0) + (singleMask ? 4 : 0) + (preview ? 8 : 0)
    }
}

/// サイドカーが返す深度推定の状態（制御の応答 {"depth": {...}} と，深度推定中の各フレームの "depth"）
nonisolated struct DepthStatus: Sendable, Equatable {
    enum State: String, Sendable { case off, loading, ready, error }
    var state: State
    /// 直近の推定にかかった時間（ms）
    var ms: Double?
    var device: String = ""
    /// 使えない理由・失敗の内容
    var error: String?
    /// 毎フレーム同期して推定する設定か（サイドカーの応答の "sync"．無ければ nil）
    var sync: Bool?

    var isOn: Bool { state != .off }

    init(state: State, ms: Double? = nil, device: String = "", error: String? = nil) {
        self.state = state; self.ms = ms; self.device = device; self.error = error
    }

    init?(json value: Any?) {
        guard let d = value as? [String: Any] else { return nil }
        error = d["error"] as? String
        ms = (d["ms"] as? NSNumber)?.doubleValue
        device = d["device"] as? String ?? ""
        sync = d["sync"] as? Bool
        if (d["on"] as? Bool) != true {
            state = .off
        } else {
            state = State(rawValue: d["state"] as? String ?? "") ?? .loading
        }
    }

    /// 状態表示（例：「深度 160 ms」）
    var label: String {
        switch state {
        case .off: return error == nil ? "" : "深度：使えません"
        case .loading: return "深度：準備中"
        case .error: return "深度：使えません"
        case .ready: return ms.map { String(format: "深度 %.0f ms", $0) } ?? "深度"
        }
    }
}

nonisolated enum DepthText {
    /// 1 人モードの映像の隅のバッジ（例：「距離 2.3 m・肩幅 0.41 m」）。値が無ければ nil
    static func badge(distance: Double?, shoulder: Double?) -> String? {
        var parts: [String] = []
        if let d = distance { parts.append(String(format: "距離 %.1f m", d)) }
        if let s = shoulder { parts.append(String(format: "肩幅 %.2f m", s)) }
        return parts.isEmpty ? nil : parts.joined(separator: "・")
    }

    /// 1 人モードの深度の画像の見出し（例：「深度（近 1.0 m・遠 6.2 m）」）
    static func previewTitle(near: Double, far: Double) -> String {
        String(format: "深度（近 %.1f m・遠 %.1f m）", near, far)
    }

    /// 深度の画像がまだ無いときの文言
    static let previewPending = "深度を推定中…"

    /// 複数人モードの見出しに足す距離（例：「1人目  3.1 m」の「  3.1 m」）
    static func distanceSuffix(_ distance: Double?) -> String {
        distance.map { String(format: "  %.1f m", $0) } ?? ""
    }

    /// 記録に書く値（4 桁に丸める．有限でなければ nil）
    static func rounded(_ v: Double?) -> Double? {
        guard let v, v.isFinite else { return nil }
        return (v * 10000).rounded() / 10000
    }
}

/// 1 人モードの深度の画像（サイドカーの "depth_preview"：色を付けた JPEG の base64，"depth_range"：[近 m, 遠 m]）。
/// 新しい深度マップができたフレームにだけ付くので，表示側は最後に受け取ったものを出し続ける。録画には書かない
nonisolated struct DepthPreview: @unchecked Sendable {
    let image: CGImage
    let near: Double
    let far: Double

    var title: String { DepthText.previewTitle(near: near, far: far) }

    /// 結果の JSON（最上位）から読む。無い・読めなければ nil
    init?(json obj: [String: Any]) {
        guard let b64 = obj["depth_preview"] as? String, let range = Self.parseRange(obj["depth_range"]),
              let image = Self.decode(base64: b64) else { return nil }
        self.image = image
        self.near = range.near
        self.far = range.far
    }

    /// [近, 遠]（有限の数値 2 つで，近 ≤ 遠）
    static func parseRange(_ value: Any?) -> (near: Double, far: Double)? {
        guard let a = value as? [Any], a.count == 2,
              let near = LandmarkFrame.parseNumber(a[0]), let far = LandmarkFrame.parseNumber(a[1]), near <= far
        else { return nil }
        return (near, far)
    }

    /// base64 の JPEG → CGImage
    static func decode(base64: String) -> CGImage? {
        guard let data = Data(base64Encoded: base64),
              let src = CGImageSourceCreateWithData(data as CFData, nil) else { return nil }
        return CGImageSourceCreateImageAtIndex(src, 0, nil)
    }
}

/// 1 人モードの記録 {stem}_depth.json（深度推定を使ったときだけ書く）：
///   [{"frame": i, "timestamp_ms": t, "distance_m": 2.31, "shoulder_m": 0.41}, ...]（値が無いフレームはキーを省く）
nonisolated enum DepthJSON {
    static func fileName(stem: String) -> String { "\(stem)_depth.json" }

    static func row(frameIndex: Int, timestampMs: Int, distance: Double?, shoulder: Double?) -> [String: Any] {
        var d: [String: Any] = ["frame": frameIndex, "timestamp_ms": timestampMs]
        if let v = DepthText.rounded(distance) { d["distance_m"] = v }
        if let v = DepthText.rounded(shoulder) { d["shoulder_m"] = v }
        return d
    }
}

/// 再生用：{stem}_depth.json から復元した 1 人モードの距離と肩幅の時系列
nonisolated struct DepthTrack: Sendable {
    let timestamps: [Int]
    let distance: [Double?]
    let shoulder: [Double?]

    /// 動画ファイル（video_overlay / video_raw / video_skeleton のいずれか）から同じ録画の depth.json を探す
    static func load(forVideo url: URL) -> DepthTrack? {
        let name = url.deletingPathExtension().lastPathComponent
        var stem = name
        for suffix in ["_overlay", "_raw", "_skeleton"] where name.hasSuffix(suffix) {
            stem = String(name.dropLast(suffix.count))
        }
        let root = url.deletingLastPathComponent().deletingLastPathComponent()
        let jsonURL = root.appendingPathComponent("json").appendingPathComponent(stem)
            .appendingPathComponent(DepthJSON.fileName(stem: stem))
        guard let data = try? Data(contentsOf: jsonURL) else { return nil }
        return parse(data)
    }

    static func parse(_ data: Data) -> DepthTrack? {
        guard let rows = try? JSONSerialization.jsonObject(with: data) as? [[String: Any]], !rows.isEmpty else { return nil }
        var ts: [Int] = [], dist: [Double?] = [], sh: [Double?] = []
        for row in rows {
            ts.append((row["timestamp_ms"] as? NSNumber)?.intValue ?? (ts.last ?? 0))
            dist.append((row["distance_m"] as? NSNumber)?.doubleValue)
            sh.append((row["shoulder_m"] as? NSNumber)?.doubleValue)
        }
        return DepthTrack(timestamps: ts, distance: dist, shoulder: sh)
    }

    /// 動画の再生位置（秒）に対応する値。動画の 0 秒は先頭フレームの timestamp_ms
    func value(atVideoTime seconds: Double) -> (distance: Double?, shoulder: Double?) {
        guard let i = FrameIndex.at(videoSeconds: seconds, timestamps: timestamps) else { return (nil, nil) }
        return (distance[i], shoulder[i])
    }
}

nonisolated enum FrameIndex {
    /// 動画の再生位置（秒）に対応するフレームの番号（timestamps は単調増加．動画の 0 秒は先頭の値）
    static func at(videoSeconds seconds: Double, timestamps: [Int]) -> Int? {
        guard let first = timestamps.first else { return nil }
        let ms = first + Int((seconds * 1000).rounded())
        // ms 以下で最後のフレームを二分探索
        var lo = 0, hi = timestamps.count
        while lo < hi {
            let mid = (lo + hi) / 2
            if timestamps[mid] <= ms { lo = mid + 1 } else { hi = mid }
        }
        return max(0, lo - 1)
    }
}
