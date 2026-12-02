//
//  SkeletonRenderer.swift
//  MotionLandmarker
//
//  ランドマークを CoreGraphics で描画する。画面表示と録画（overlay / skeleton 動画）で共有。
//

import CoreGraphics
import Foundation

/// 画面表示で描く部位。録画では常に全部位を描く。
nonisolated struct DrawOptions: Equatable, Sendable {
    var face = true
    var pose = true
    var leftHand = true
    var rightHand = true
    static let all = DrawOptions()
}

/// ライブ表示の見せ方（録画の再生と同じ 4 種類）。録画される内容には影響しない。
nonisolated enum LiveStyle: String, CaseIterable, Sendable {
    case raw, skeleton, overlay, hidden
    var showsCamera: Bool { self == .raw || self == .overlay }
    var showsLandmarks: Bool { self == .skeleton || self == .overlay }
}

/// 映像のランドマークとグラフの線で共通に使う色。部位ごとに 1 色を割り当てる。
/// グラフ側は SwiftUI の Color に変換して使う（ContentView 参照）。
nonisolated enum Palette {
    /// 顔のランドマーク／頭の向き
    static let face = CGColor(red: 0.4, green: 0.85, blue: 1.0, alpha: 1)
    /// 頭の向きグラフの 2・3 本目（顔色と同系統で区別できる色）
    static let faceAlt1 = CGColor(red: 0.45, green: 0.55, blue: 1.0, alpha: 1)
    static let faceAlt2 = CGColor(red: 0.8, green: 0.55, blue: 1.0, alpha: 1)
    /// 体（pose）の関節／体の向き
    static let body = CGColor(red: 1.0, green: 0.35, blue: 0.35, alpha: 1)
    /// 体の向きグラフの 2 本目
    static let bodyAlt = CGColor(red: 1.0, green: 0.6, blue: 0.75, alpha: 1)
    /// 体（pose）の骨線
    static let bodyLine = CGColor(red: 1, green: 1, blue: 1, alpha: 0.95)
    /// 左手
    static let leftHand = CGColor(red: 0.35, green: 0.9, blue: 0.45, alpha: 1)
    /// 右手
    static let rightHand = CGColor(red: 1.0, green: 0.7, blue: 0.2, alpha: 1)

    /// 複数人モードの人物番号ごとの色（全体映像の枠とタイルの枠・番号で共通）
    static let people: [CGColor] = [
        CGColor(red: 1.0, green: 0.85, blue: 0.2, alpha: 1),   // 1 人目
        CGColor(red: 0.3, green: 0.75, blue: 1.0, alpha: 1),   // 2 人目
        CGColor(red: 1.0, green: 0.4, blue: 0.7, alpha: 1),    // 3 人目
        CGColor(red: 0.55, green: 0.95, blue: 0.4, alpha: 1),  // 4 人目
        CGColor(red: 0.75, green: 0.55, blue: 1.0, alpha: 1),  // 5 人目
    ]
    static func person(_ slot: Int) -> CGColor { people[(max(1, slot) - 1) % people.count] }
}

nonisolated enum SkeletonRenderer {
    static let poseLine = Palette.bodyLine
    static let poseJoint = Palette.body
    static let leftHand = Palette.leftHand
    static let rightHand = Palette.rightHand
    static let face = Palette.face
    static let sketchBackground = CGColor(red: 0.08, green: 0.09, blue: 0.11, alpha: 1)

    /// `ctx` は左上原点（y 下向き）に設定済みであること。
    static func draw(_ frame: LandmarkFrame?, in ctx: CGContext, size: CGSize, options: DrawOptions = .all) {
        guard let frame else { return }
        let scale = max(1, min(size.width, size.height) / 720)
        ctx.setLineCap(.round)
        ctx.setLineJoin(.round)

        // 顔（輪郭線 + 点）
        if options.face, frame.face.count == LandmarkFrame.faceCount {
            ctx.setStrokeColor(face)
            ctx.setLineWidth(1.5 * scale)
            let oval = LandmarkTopology.faceOval.map { point(frame.face[$0], size) }
            ctx.addLines(between: oval)
            ctx.strokePath()
            ctx.setFillColor(face)
            let r = 1.2 * scale
            for lm in frame.face {
                let p = point(lm, size)
                ctx.fillEllipse(in: CGRect(x: p.x - r, y: p.y - r, width: 2 * r, height: 2 * r))
            }
        }

        // 体
        if options.pose, frame.pose.count == LandmarkFrame.poseCount {
            ctx.setStrokeColor(poseLine)
            ctx.setLineWidth(4 * scale)
            for (a, b) in LandmarkTopology.poseConnections {
                let la = frame.pose[a], lb = frame.pose[b]
                guard la.visibility > 0.5, lb.visibility > 0.5 else { continue }
                ctx.move(to: point(la, size))
                ctx.addLine(to: point(lb, size))
            }
            // 前腕：pose の肘 → hand の手首。hand が検出されていない側は描かない。
            let forearms: [(Int, [Landmark])] = [
                (LandmarkTopology.poseElbow.left, frame.leftHand),
                (LandmarkTopology.poseElbow.right, frame.rightHand),
            ]
            for (elbow, hand) in forearms where hand.count == LandmarkFrame.handCount {
                let le = frame.pose[elbow]
                guard le.visibility > 0.5 else { continue }
                ctx.move(to: point(le, size))
                ctx.addLine(to: point(hand[0], size))
            }
            ctx.strokePath()
            ctx.setFillColor(poseJoint)
            let r = 5 * scale
            for (i, lm) in frame.pose.enumerated()
            where lm.visibility > 0.5 && !LandmarkTopology.poseHidden.contains(i) {
                let p = point(lm, size)
                ctx.fillEllipse(in: CGRect(x: p.x - r, y: p.y - r, width: 2 * r, height: 2 * r))
            }
        }

        if options.leftHand { drawHand(frame.leftHand, color: leftHand, ctx: ctx, size: size, scale: scale) }
        if options.rightHand { drawHand(frame.rightHand, color: rightHand, ctx: ctx, size: size, scale: scale) }
    }

    /// 背景（カメラ画像，無ければ sketchBackground）の上にランドマークを描く。
    /// `ctx` は CoreGraphics 標準の左下原点のままでよい。
    static func compose(_ frame: LandmarkFrame?, background: CGImage?, in ctx: CGContext,
                        size: CGSize, options: DrawOptions = .all) {
        let rect = CGRect(origin: .zero, size: size)
        if let background {
            ctx.draw(background, in: rect)
        } else {
            ctx.setFillColor(sketchBackground)
            ctx.fill(rect)
        }
        ctx.saveGState()
        ctx.translateBy(x: 0, y: size.height)
        ctx.scaleBy(x: 1, y: -1)
        // 複数人モード：中央の人物以外は半透明で描く
        if let frame, !frame.others.isEmpty {
            ctx.saveGState()
            ctx.setAlpha(0.55)
            for other in frame.others { draw(other, in: ctx, size: size, options: options) }
            ctx.restoreGState()
        }
        draw(frame, in: ctx, size: size, options: options)
        ctx.restoreGState()
    }

    /// compose の結果を CGImage として返す（画面表示用）。
    static func image(_ frame: LandmarkFrame?, background: CGImage?, size: CGSize,
                      options: DrawOptions = .all) -> CGImage? {
        guard let ctx = CGContext(data: nil, width: Int(size.width), height: Int(size.height),
                                  bitsPerComponent: 8, bytesPerRow: 0,
                                  space: CGColorSpaceCreateDeviceRGB(),
                                  bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue
                                      | CGBitmapInfo.byteOrder32Little.rawValue) else { return nil }
        compose(frame, background: background, in: ctx, size: size, options: options)
        return ctx.makeImage()
    }

    /// 人物タイル：元画像の `crop`（画素，左上原点．画像の外にはみ出してよい）を `outputSize` に拡大縮小して切り出し，
    /// その人のランドマークだけを描く。画像の外の部分は黒。`background` が nil なら sketchBackground の上に描く
    /// （skeleton 表示）。`person` が nil なら映像だけ。出力の大きさは枠の形によらず `outputSize` で一定
    static func personTile(_ person: LandmarkFrame?, background: CGImage?, crop: CGRect, fullSize: CGSize,
                           outputSize: CGSize, options: DrawOptions = .all) -> CGImage? {
        let w = Int(outputSize.width), h = Int(outputSize.height)
        guard w > 0, h > 0, crop.width > 0, crop.height > 0,
              let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 0,
                                  space: CGColorSpaceCreateDeviceRGB(),
                                  bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue
                                      | CGBitmapInfo.byteOrder32Little.rawValue) else { return nil }
        let out = CGRect(x: 0, y: 0, width: w, height: h)
        let sx = CGFloat(w) / crop.width, sy = CGFloat(h) / crop.height
        if let background {
            ctx.setFillColor(CGColor(red: 0, green: 0, blue: 0, alpha: 1))
            ctx.fill(out)
            // 元画像全体を，切り出し範囲が出力いっぱいになる位置・倍率で描く（CoreGraphics は左下原点）
            ctx.interpolationQuality = .medium
            ctx.draw(background, in: CGRect(x: -crop.minX * sx, y: CGFloat(h) - (fullSize.height - crop.minY) * sy,
                                            width: fullSize.width * sx, height: fullSize.height * sy))
        } else {
            ctx.setFillColor(sketchBackground)
            ctx.fill(out)
        }
        if let person {
            // 正規化座標（元画像基準）→ 切り出し範囲基準の正規化座標。線の太さはタイルの大きさで決まる
            func conv(_ lms: [Landmark]) -> [Landmark] {
                lms.map { var l = $0
                    l.x = (l.x * fullSize.width - crop.minX) / crop.width
                    l.y = (l.y * fullSize.height - crop.minY) / crop.height
                    return l }
            }
            var p = LandmarkFrame.empty(timestampMs: person.timestampMs)
            p.pose = conv(person.pose); p.face = conv(person.face)
            p.leftHand = conv(person.leftHand); p.rightHand = conv(person.rightHand)
            ctx.translateBy(x: 0, y: CGFloat(h))
            ctx.scaleBy(x: 1, y: -1)
            draw(p, in: ctx, size: outputSize, options: options)
        }
        return ctx.makeImage()
    }

    private static func drawHand(_ hand: [Landmark], color: CGColor, ctx: CGContext, size: CGSize, scale: CGFloat) {
        guard hand.count == LandmarkFrame.handCount else { return }
        ctx.setStrokeColor(color)
        ctx.setLineWidth(3 * scale)
        for (a, b) in LandmarkTopology.handConnections {
            ctx.move(to: point(hand[a], size))
            ctx.addLine(to: point(hand[b], size))
        }
        ctx.strokePath()
        ctx.setFillColor(color)
        let r = 3.5 * scale
        for lm in hand {
            let p = point(lm, size)
            ctx.fillEllipse(in: CGRect(x: p.x - r, y: p.y - r, width: 2 * r, height: 2 * r))
        }
    }

    @inline(__always)
    private static func point(_ lm: Landmark, _ size: CGSize) -> CGPoint {
        CGPoint(x: lm.x * size.width, y: lm.y * size.height)
    }
}

// MARK: - 複数人（重複）の重ね合わせ（Python 版 renderer.overlay_view と同じ描き方）

/// 複数人（重複）の表示。image は正規化した全員の骨格を重ねた画像。
/// notes は人物ごとの（人物番号，ずれの説明）。文字は鏡映表示で反転しないよう画面側で描く
nonisolated struct PersonOverlay: Sendable {
    struct Note: Sendable, Identifiable {
        let slot: Int
        let text: String
        var id: Int { slot }
    }
    let image: CGImage
    /// 基準の人の番号（グラフで選んだ人。いなければ番号の最も小さい人）
    let reference: Int
    let notes: [Note]
}

nonisolated extension SkeletonRenderer {
    /// 重ね合わせ画像の高さ（固定．幅は表示のマスの縦横比から）
    static let overlayHeight = 480
    /// 基準の人からこれ以上（肩幅単位）離れた点に輪を付ける
    static let overlayRing = 0.15
    /// 骨の向きの差がこれ以上（度）の部位を文字で出す
    static let overlayNoteDegrees = 15.0
    /// 基準以外の人の不透明度
    static let overlayAlpha: CGFloat = 0.7

    /// 人物番号のある人を正規化して（PoseNormalizer）1 枚に重ねる。
    /// people は人物番号を持つ人（LandmarkFrame．slot 付き），imageAspect は元画像の幅 / 高さ
    static func overlayView(people: [LandmarkFrame], imageAspect: Double, reference: Int,
                            canvasAspect: CGFloat, options: DrawOptions = .all) -> PersonOverlay? {
        var norms: [Int: NormPerson] = [:]
        for p in people {
            guard let slot = p.slot, slot > 0, let n = PoseNormalizer.normalize(p, aspect: imageAspect) else { continue }
            norms[slot] = n
        }
        return overlayView(norms: norms, reference: reference, canvasAspect: canvasAspect, options: options)
    }

    /// 正規化済みの骨格（人物番号 → 骨格）を 1 枚に重ねる。
    /// 基準の人（reference．いなければ番号の最も小さい人）は不透明で太く描き，他の人は骨の長さを基準の人に合わせて
    /// （retarget）半透明で重ねる。基準の人から離れた点には輪を付け，骨の向きの差が大きい部位を notes に入れる
    static func overlayView(norms: [Int: NormPerson], reference: Int, canvasAspect: CGFloat,
                            options: DrawOptions = .all) -> PersonOverlay? {
        let h = overlayHeight
        let w = max(1, Int((CGFloat(h) * canvasAspect).rounded()))
        guard let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 0,
                                  space: CGColorSpaceCreateDeviceRGB(),
                                  bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue
                                      | CGBitmapInfo.byteOrder32Little.rawValue) else { return nil }
        ctx.setFillColor(sketchBackground)
        ctx.fill(CGRect(x: 0, y: 0, width: w, height: h))
        guard let refSlot = norms[reference] != nil ? reference : norms.keys.min(), let ref = norms[refSlot] else {
            return ctx.makeImage().map { PersonOverlay(image: $0, reference: reference, notes: []) }
        }
        ctx.translateBy(x: 0, y: CGFloat(h))
        ctx.scaleBy(x: 1, y: -1)
        ctx.setLineCap(.round)
        ctx.setLineJoin(.round)
        // 両肩の中点を画面の上寄り中央に置く（腕を上げても下ろしても収まる大きさ）
        let unit = min(CGFloat(w) / 5, CGFloat(h) / 4.2)
        let ox = CGFloat(w) / 2, oy = CGFloat(h) * 0.42
        let toPx: (SIMD2<Double>) -> CGPoint = { CGPoint(x: ox + CGFloat($0.x) * unit, y: oy + CGFloat($0.y) * unit) }
        let scale = max(1, CGFloat(h) / 480)
        // 目安の線（肩の高さと体の中心）
        ctx.setStrokeColor(CGColor(red: 0.25, green: 0.27, blue: 0.3, alpha: 1))
        ctx.setLineWidth(1)
        ctx.move(to: CGPoint(x: 0, y: oy)); ctx.addLine(to: CGPoint(x: CGFloat(w), y: oy))
        ctx.move(to: CGPoint(x: ox, y: 0)); ctx.addLine(to: CGPoint(x: ox, y: CGFloat(h)))
        ctx.strokePath()

        let others = norms.filter { $0.key != refSlot }.sorted { $0.key < $1.key }
            .map { (slot: $0.key, person: PoseNormalizer.retarget($0.value, to: ref)) }
        if !others.isEmpty {
            ctx.saveGState()
            ctx.setAlpha(overlayAlpha)
            ctx.beginTransparencyLayer(auxiliaryInfo: nil)
            for o in others {
                drawNormalized(o.person, color: Palette.person(o.slot), thickness: 2.5 * scale, options: options, ctx: ctx, toPx: toPx)
            }
            ctx.endTransparencyLayer()
            ctx.restoreGState()
        }
        drawNormalized(ref, color: Palette.person(refSlot), thickness: 4 * scale, options: options, ctx: ctx, toPx: toPx)
        var notes: [PersonOverlay.Note] = []
        for o in others {
            ctx.setStrokeColor(Palette.person(o.slot))
            ctx.setLineWidth(max(1, (2 * scale).rounded()))
            let r = (9 * scale).rounded()
            for j in PoseNormalizer.jointOffsets(o.person, ref) where j.distance >= overlayRing {
                let c = toPx(j.point)
                ctx.strokeEllipse(in: CGRect(x: c.x - r, y: c.y - r, width: 2 * r, height: 2 * r))
            }
            let diffs = PoseNormalizer.boneAngleDiffs(o.person, ref)
                .filter { $0.degrees >= overlayNoteDegrees }
                .sorted { $0.degrees > $1.degrees }
            let text = diffs.isEmpty ? "大きなずれなし"
                : diffs.prefix(3).map { "\($0.name) \(String(format: "%.0f", $0.degrees))°" }.joined(separator: "  ")
            notes.append(PersonOverlay.Note(slot: o.slot, text: text))
        }
        return ctx.makeImage().map { PersonOverlay(image: $0, reference: refSlot, notes: notes) }
    }

    /// 正規化した 1 人分を 1 色で描く（toPx は肩幅単位の座標 → 画素．ctx は左上原点）
    private static func drawNormalized(_ n: NormPerson, color: CGColor, thickness: CGFloat, options: DrawOptions,
                                       ctx: CGContext, toPx: (SIMD2<Double>) -> CGPoint) {
        let t = max(1, thickness.rounded(.toNearestOrEven))
        ctx.setStrokeColor(color)
        ctx.setFillColor(color)
        func line(_ a: SIMD2<Double>, _ b: SIMD2<Double>) {
            ctx.move(to: toPx(a)); ctx.addLine(to: toPx(b))
        }
        let oval = n.faceOval
        if options.face, !oval.isEmpty {
            ctx.setLineWidth(max(1, t - 1))
            ctx.addLines(between: oval.map(toPx))
            ctx.closePath()
            ctx.strokePath()
        }
        ctx.setLineWidth(t)
        if options.pose, n.pose.count == LandmarkFrame.poseCount {
            let P = n.pose
            typealias N = PoseNormalizer
            // 首（両肩の中点 → 両耳の中点），肩，上腕，前腕，体幹
            if n.seen(N.lEar), n.seen(N.rEar) { line(.zero, (P[N.lEar] + P[N.rEar]) / 2) }
            line(P[N.lShoulder], P[N.rShoulder])
            for (sh, el, wr) in [(N.lShoulder, N.lElbow, N.lWrist), (N.rShoulder, N.rElbow, N.rWrist)] where n.seen(el) {
                line(P[sh], P[el])
                if n.seen(wr) { line(P[el], P[wr]) }
            }
            for (a, b) in [(11, 23), (12, 24), (23, 24)] where n.seen(a) && n.seen(b) { line(P[a], P[b]) }
            ctx.strokePath()
            let r = t + 2
            for i in [N.lShoulder, N.rShoulder, N.lElbow, N.rElbow, N.lWrist, N.rWrist] where n.seen(i) {
                let c = toPx(P[i])
                ctx.fillEllipse(in: CGRect(x: c.x - r, y: c.y - r, width: 2 * r, height: 2 * r))
            }
        }
        for (on, hand) in [(options.leftHand, n.leftHand), (options.rightHand, n.rightHand)]
        where on && hand.count == LandmarkFrame.handCount {
            for (a, b) in LandmarkTopology.handConnections { line(hand[a], hand[b]) }
            ctx.strokePath()
        }
    }
}
