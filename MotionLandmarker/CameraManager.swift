//
//  CameraManager.swift
//  MotionLandmarker
//
//  カメラのフレームを AVCaptureVideoDataOutput で受け取り，パイプラインへ渡す。
//  （動画の保存は AVCaptureMovieFileOutput ではなく LandmarkRecorder が行う）
//

import Foundation
import Observation
import AVFoundation

@Observable
class CameraManager {
    var currentCameraName = ""
    var canSwitchCamera = false
    var isCameraAvailable = false
    var permissionDenied = false
    /// 選択肢（uniqueID と表示名）。接続・切断で更新される。
    var devices: [(id: String, name: String)] = []
    /// 選択中のカメラの uniqueID。UI から変更すると切り替わる。
    var selectedDeviceID: String = "" {
        didSet {
            guard selectedDeviceID != oldValue, !selectedDeviceID.isEmpty,
                  let device = allVideoDevices.first(where: { $0.uniqueID == selectedDeviceID }) else { return }
            select(device)
        }
    }

    @ObservationIgnored let captureSession = AVCaptureSession()
    @ObservationIgnored private let sessionQueue = DispatchQueue(label: "camera.session")
    @ObservationIgnored private let videoOutput = AVCaptureVideoDataOutput()
    @ObservationIgnored private let tap = FrameTap()
    @ObservationIgnored private var allVideoDevices: [AVCaptureDevice] = []
    @ObservationIgnored private var currentDeviceIndex = 0
    /// セッションにカメラの入力と出力を入れ終えたか。入れ終えたら start（サイドカーの再起動など）で構成し直さない
    /// （選択中のカメラが既定のカメラに戻る・止めたキャプチャが動き出すのを防ぐ）
    @ObservationIgnored private var isConfigured = false
    /// 構成の途中か（許可の確認・カメラの検出の間に start がもう一度呼ばれても 2 回構成しない）
    @ObservationIgnored private var isConfiguring = false
    /// カメラの接続・切断の通知を受け取り始めたか（受け取り手を増やさない）
    @ObservationIgnored private var isObservingDevices = false
    /// キャプチャを動かしてよいか（stop で false，resume で true）。構成し終えたとき false なら動かさない（再生中など）
    @ObservationIgnored private var wantsRunning = true

    /// カメラを切り替えた（セッションの入力を入れ替え終わった）ときにメインスレッドで呼ばれる
    @ObservationIgnored var onCameraChanged: (@MainActor @Sendable () -> Void)?

    /// (BGRA ピクセルバッファ, セッション開始からの経過ミリ秒)
    var onFrame: (@Sendable (CVPixelBuffer, Int) -> Void)? {
        get { tap.onFrame }
        set { tap.onFrame = newValue }
    }

    /// カメラを構成して動かす。構成し終えていれば（または構成の途中なら）何もしない。許可が無い・カメラが無いなどで
    /// 構成できなかったときは，次の start（サイドカーの再起動など）でもう一度試す
    func start() {
        guard Self.shouldConfigure(isConfigured: isConfigured, isConfiguring: isConfiguring) else { return }
        isConfiguring = true
        Task { await configureSession() }
    }

    /// start でセッションを構成するか（構成し終えていない，かつ構成の途中でない）
    nonisolated static func shouldConfigure(isConfigured: Bool, isConfiguring: Bool) -> Bool {
        !isConfigured && !isConfiguring
    }

    /// キャプチャを止める（再生中や動画処理中に負荷を下げるため）。設定は保持し，resume で再開できる
    func stop() {
        wantsRunning = false
        sessionQueue.async { [captureSession] in captureSession.stopRunning() }
    }

    /// stop で止めたキャプチャを再開する
    func resume() {
        wantsRunning = true
        guard isCameraAvailable else { return }
        sessionQueue.async { [captureSession] in
            if !captureSession.isRunning { captureSession.startRunning() }
        }
    }

    private func configureSession() async {
        let granted = await AVCaptureDevice.requestAccess(for: .video)
        guard granted else { permissionDenied = true; isConfiguring = false; return }

        let tap = self.tap
        let videoOutput = self.videoOutput
        let session = self.captureSession
        sessionQueue.async { [weak self] in
            guard let self else { return }

            // 構成できなければ，次の start でもう一度試せるようにする
            let fail = { _ = Task { @MainActor in self.isConfiguring = false } }
            let devices = Self.discoverVideoDevices()
            guard !devices.isEmpty else { fail(); return }

            let device = AVCaptureDevice.systemPreferredCamera
                ?? AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .unspecified)
                ?? AVCaptureDevice.default(for: .video)
                ?? devices[0]

            guard let deviceInput = try? AVCaptureDeviceInput(device: device) else { fail(); return }

            session.beginConfiguration()
            if session.canSetSessionPreset(.hd1280x720) { session.sessionPreset = .hd1280x720 }
            if session.canAddInput(deviceInput) { session.addInput(deviceInput) }
            videoOutput.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
            videoOutput.alwaysDiscardsLateVideoFrames = true
            videoOutput.setSampleBufferDelegate(tap, queue: DispatchQueue(label: "camera.frames"))
            if session.canAddOutput(videoOutput) { session.addOutput(videoOutput) }
            session.commitConfiguration()

            let initialIndex = devices.firstIndex(of: device) ?? 0
            let name = device.localizedName
            let id = device.uniqueID
            let list = devices.map { (id: $0.uniqueID, name: $0.localizedName) }
            Task { @MainActor in
                self.allVideoDevices = devices
                self.currentDeviceIndex = initialIndex
                self.currentCameraName = name
                self.devices = list
                self.selectedDeviceID = id
                self.canSwitchCamera = devices.count > 1
                self.isCameraAvailable = true
                self.isConfigured = true
                self.isConfiguring = false
                // 構成の間に stop された（再生中・動画処理中）なら動かさない（resume で動き出す）
                if self.wantsRunning { self.resume() }
            }
        }
        observeDeviceChanges()
    }

    /// カメラの接続・切断で一覧を更新する
    private func observeDeviceChanges() {
        guard !isObservingDevices else { return }
        isObservingDevices = true
        let center = NotificationCenter.default
        for name in [AVCaptureDevice.wasConnectedNotification, AVCaptureDevice.wasDisconnectedNotification] {
            center.addObserver(forName: name, object: nil, queue: .main) { [weak self] _ in
                Task { @MainActor in self?.refreshDevices() }
            }
        }
    }

    func refreshDevices() {
        let found = Self.discoverVideoDevices()
        allVideoDevices = found
        devices = found.map { (id: $0.uniqueID, name: $0.localizedName) }
        canSwitchCamera = found.count > 1
        if !found.contains(where: { $0.uniqueID == selectedDeviceID }), let first = found.first {
            selectedDeviceID = first.uniqueID
        }
    }

    nonisolated private static func discoverVideoDevices() -> [AVCaptureDevice] {
        let discovered = AVCaptureDevice.DiscoverySession(
            deviceTypes: [.builtInWideAngleCamera, .external, .continuityCamera],
            mediaType: .video,
            position: .unspecified
        ).devices
        if !discovered.isEmpty { return discovered }
        if let fallback = AVCaptureDevice.default(for: .video) { return [fallback] }
        return []
    }

    /// 次のカメラへ順送りで切り替える
    func switchCamera() {
        guard canSwitchCamera, allVideoDevices.count > 1 else { return }
        let next = allVideoDevices[(currentDeviceIndex + 1) % allVideoDevices.count]
        selectedDeviceID = next.uniqueID   // didSet で select が呼ばれる
    }

    private func select(_ nextDevice: AVCaptureDevice) {
        currentDeviceIndex = allVideoDevices.firstIndex(of: nextDevice) ?? 0
        let session = captureSession
        let notify = onCameraChanged
        sessionQueue.async {
            session.beginConfiguration()
            session.inputs
                .compactMap { $0 as? AVCaptureDeviceInput }
                .filter { $0.device.hasMediaType(.video) }
                .forEach { session.removeInput($0) }
            if let input = try? AVCaptureDeviceInput(device: nextDevice), session.canAddInput(input) {
                session.addInput(input)
            }
            session.commitConfiguration()
            // 入力を入れ替えてから知らせる（深度推定の焦点距離を新しいカメラのフレームで推定し直させる）
            Task { @MainActor in notify?() }
        }
        currentCameraName = nextDevice.localizedName
    }
}

/// ビデオフレームの受け口。キャプチャ用スレッドで呼ばれるためメインアクタから切り離す。
nonisolated final class FrameTap: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate, @unchecked Sendable {
    private let lock = NSLock()
    private var _onFrame: (@Sendable (CVPixelBuffer, Int) -> Void)?
    private var startTime: CMTime?

    var onFrame: (@Sendable (CVPixelBuffer, Int) -> Void)? {
        get { lock.lock(); defer { lock.unlock() }; return _onFrame }
        set { lock.lock(); _onFrame = newValue; lock.unlock() }
    }

    // タイムスタンプの起点は最初のフレームで一度だけ決める。
    // セッションの PTS はカメラ切り替え後も連続するため，切り替え時にリセットしない。

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        guard let pb = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
        lock.lock()
        if startTime == nil { startTime = pts }
        let ms = Int((CMTimeSubtract(pts, startTime!).seconds * 1000).rounded())
        let cb = _onFrame
        lock.unlock()
        cb?(pb, ms)
    }
}
