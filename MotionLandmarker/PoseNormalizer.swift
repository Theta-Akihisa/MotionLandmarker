//
//  PoseNormalizer.swift
//  MotionLandmarker
//
//  複数人モードの姿勢の正規化（人どうしを重ね合わせて比べるため）。Python 版 normalize.py と同じ計算
//  （仕様の正本は normalize.py の冒頭の説明。fixtures/normalize_cases.json で照合する：
//   `MotionLandmarker --selftest --normalize-fixture <path>`）。
//
//  参考:
//  - V. Skobov, Y. Lepage, "Video-to-HamNoSys Automated Annotation System", LREC 2020 SignLang Workshop
//    （https://aclanthology.org/2020.signlang-1.34/）4.1.2 節：両肩の距離を基準の長さ（base body distance = 1）として
//    キーポイントを割る。
//  - mp2signal（https://github.com/vskobov/mp2signal）：両肩の中点を原点にし，肩の線がカメラと平行になるよう
//    体を回してから，骨の長さを体の比率にそろえて向きだけを残す。
//    （AGPL-3.0 のためコードや定数は使わず，手法だけを参考にして書いている）
//
//  正規化（normalize．人ごと・フレームごと）:
//    pose の 3 次元座標には，ワールド座標（poseWorld．メートル，x 右・y 下・z 奥）があればそれを使う。
//    無ければ（古い録画）画像の正規化座標 (x, y, z) を高さ基準にそろえて使う: X = x·W/H，Y = y，Z = z·W/H。
//    1. 原点：pose の両肩（11, 12）の中点。
//    2. ヨーの補正：両肩のベクトル s = 左肩(11) − 右肩(12) について yaw = atan2(s.z, s.x) とし，
//       pose の全点を縦軸まわりに −yaw 回す（x' = x·cos(yaw) + z·sin(yaw)）。
//    3. ロールの補正：回したあとの肩のベクトルについて roll = atan2(s.y, s.x) とし，画像の面内で −roll 回す。
//    4. 大きさ：3 次元の肩幅 |s| で割る（肩幅 = 1）。
//    5. 手（21 点）と顔（478 点）はヨーでは回さず，各部位の基準点からの画像上の相対位置（高さ基準）を 3. と同じ角度で
//       面内に回し，画像上の長さを肩幅単位に直す倍率を掛けて，手は正規化した pose の手首（15 / 16）に，顔は両耳（7, 8）の
//       中点に付け直す（顔の基準点は 234, 454 の中点）。倍率はワールド座標があれば k·|s_world.xy| / |s_img.xy|，
//       ほぼ真横（|s_world.xy| < sideways·肩幅）のときとワールド座標が無いときは 1 / |s_img|（画像の X, Y, Z の肩幅）。
//       手の z（手首が原点）と顔の z は pose と基準が違うので使わない。
//    結果は x が画像の右向き，y が下向き（画像と同じ）で，単位は肩幅。
//
//  骨の長さの合わせ込み（retarget．重ね合わせ表示のときだけ）:
//    基準の人の上腕・前腕の長さに向きを保ったまま合わせ，手は手首の移動に合わせて動かしたうえで手のひらの長さ（0 → 9）を，
//    顔は顔の幅（234 ↔ 454）を基準の人に合わせる。体格の違いが消え，関節の角度の違いだけが残る。
//

import Foundation

/// 正規化した 1 人分の点（x, y．単位は肩幅，原点は両肩の中点）。未検出の部位は空配列
nonisolated struct NormPerson: Sendable {
    var pose: [SIMD2<Double>]          // 33 点
    var poseVisibility: [Double]       // 33 点（元の pose の visibility）
    var face: [SIMD2<Double>]          // 478 点 or 空
    var leftHand: [SIMD2<Double>]      // 21 点 or 空
    var rightHand: [SIMD2<Double>]     // 21 点 or 空
    var slot: Int = 0
    /// face が顔の輪郭（LandmarkTopology.faceOval の順）だけに縮めてあるか（録画の再生で保持する量を減らすため．compacted 参照）
    var faceIsOval = false

    /// 顔の左右端（234, 454）。顔が無ければ nil
    var faceEnds: (left: SIMD2<Double>, right: SIMD2<Double>)? {
        if faceIsOval {
            guard let l = PoseNormalizer.ovalLeft, let r = PoseNormalizer.ovalRight,
                  l < face.count, r < face.count else { return nil }
            return (face[l], face[r])
        }
        guard face.count > PoseNormalizer.faceRight else { return nil }
        return (face[PoseNormalizer.faceLeft], face[PoseNormalizer.faceRight])
    }

    /// 顔の輪郭の点（描画用）
    var faceOval: [SIMD2<Double>] {
        if faceIsOval { return face }
        guard face.count == LandmarkFrame.faceCount else { return [] }
        return LandmarkTopology.faceOval.map { face[$0] }
    }

    /// 重ね合わせの描画と retarget に要る点だけを残したもの（顔は輪郭だけ）。録画の全フレーム分を持つときに使う
    func compacted() -> NormPerson {
        guard !faceIsOval else { return self }
        var c = self
        c.face = faceOval
        c.faceIsOval = true
        return c
    }

    func point(_ ref: PoseNormalizer.PointRef) -> SIMD2<Double>? {
        let a: [SIMD2<Double>]
        switch ref.part {
        case .pose: a = pose
        case .left: a = leftHand
        case .right: a = rightHand
        }
        return ref.index < a.count ? a[ref.index] : nil
    }

    func seen(_ i: Int) -> Bool { i < poseVisibility.count && poseVisibility[i] > 0.5 }
}

nonisolated enum PoseNormalizer {
    static let lShoulder = 11, rShoulder = 12
    static let lElbow = 13, rElbow = 14
    static let lWrist = 15, rWrist = 16
    static let lEar = 7, rEar = 8
    static let faceLeft = 234, faceRight = 454
    static let handWrist = 0, handMiddleMCP = 9
    static let minShoulder = 1e-4
    /// 顔の輪郭（faceOval）の中での 234 / 454 の位置
    static let ovalLeft = LandmarkTopology.faceOval.firstIndex(of: faceLeft)
    static let ovalRight = LandmarkTopology.faceOval.firstIndex(of: faceRight)
    /// 両肩のベクトルの画像の面への写りがこれ未満（肩幅比）ならほぼ真横とみなす
    static let sideways = 0.3

    nonisolated enum Part: Sendable { case pose, left, right }
    nonisolated struct PointRef: Sendable {
        let part: Part
        let index: Int
        init(_ part: Part, _ index: Int) { self.part = part; self.index = index }
    }

    /// 骨の向きを比べる部位（表示名，始点，終点）
    static let bones: [(name: String, a: PointRef, b: PointRef)] = [
        ("左 上腕", PointRef(.pose, 13), PointRef(.pose, 11)), ("右 上腕", PointRef(.pose, 14), PointRef(.pose, 12)),
        ("左 前腕", PointRef(.pose, 15), PointRef(.pose, 13)), ("右 前腕", PointRef(.pose, 16), PointRef(.pose, 14)),
        ("左 手", PointRef(.left, 9), PointRef(.left, 0)), ("右 手", PointRef(.right, 9), PointRef(.right, 0)),
    ]
    /// ずれを示す点（表示名，点）。重ね合わせで基準の人から離れている点に印を付ける
    static let joints: [(name: String, point: PointRef)] = [
        ("左 肘", PointRef(.pose, 13)), ("右 肘", PointRef(.pose, 14)),
        ("左 手首", PointRef(.pose, 15)), ("右 手首", PointRef(.pose, 16)),
        ("左 人差し指", PointRef(.left, 8)), ("右 人差し指", PointRef(.right, 8)), ("鼻", PointRef(.pose, 0)),
    ]

    /// 面内で −roll 回す
    @inline(__always)
    private static func rot(_ v: SIMD2<Double>, _ c: Double, _ s: Double) -> SIMD2<Double> {
        SIMD2(v.x * c + v.y * s, -v.x * s + v.y * c)
    }

    @inline(__always)
    private static func norm(_ v: SIMD2<Double>) -> Double { (v * v).sum().squareRoot() }

    /// 1 人分を正規化する（手順はファイル冒頭の説明のとおり）。aspect は画像の幅 / 高さ。肩が取れなければ nil
    static func normalize(_ p: LandmarkFrame, aspect: Double) -> NormPerson? {
        guard p.pose.count == LandmarkFrame.poseCount else { return nil }
        let img = p.pose.map { SIMD3<Double>($0.x * aspect, $0.y, $0.z * aspect) }
        let hasWorld = p.poseWorld.count == p.pose.count
        let src = hasWorld ? p.poseWorld.map { SIMD3<Double>($0.x, $0.y, $0.z) } : img
        let origin = (src[lShoulder] + src[rShoulder]) / 2
        let P = src.map { $0 - origin }
        let s = P[lShoulder] - P[rShoulder]
        let width = (s * s).sum().squareRoot()
        guard width >= minShoulder else { return nil }
        let yaw = atan2(s.z, s.x)
        let cy = cos(yaw), sy = sin(yaw)
        let xy = P.map { SIMD2<Double>($0.x * cy + $0.z * sy, $0.y) }
        let sx = xy[lShoulder] - xy[rShoulder]
        let roll = atan2(sx.y, sx.x)
        let cr = cos(roll), sr = sin(roll)
        let k = 1 / width
        let poseXY = xy.map { rot($0, cr, sr) * k }

        // 手と顔は画像上の長さを肩幅単位に直す（手順 5. の倍率）
        let si = img[lShoulder] - img[rShoulder]
        let imgXY = norm(SIMD2(si.x, si.y)), worldXY = norm(SIMD2(s.x, s.y))
        let kImg: Double
        if hasWorld, worldXY >= sideways * width, imgXY >= minShoulder {
            kImg = k * worldXY / imgXY
        } else {
            let imgWidth = (si * si).sum().squareRoot()
            kImg = imgWidth >= minShoulder ? 1 / imgWidth : k
        }
        func attach(_ a: [Landmark], base: SIMD2<Double>, anchor: SIMD2<Double>) -> [SIMD2<Double>] {
            a.map { l in
                let rel = SIMD2((l.x - base.x) * aspect, l.y - base.y)
                return rot(rel, cr, sr) * kImg + anchor
            }
        }
        func xy2(_ l: Landmark) -> SIMD2<Double> { SIMD2(l.x, l.y) }
        let left = p.leftHand.count == LandmarkFrame.handCount
            ? attach(p.leftHand, base: xy2(p.leftHand[handWrist]), anchor: poseXY[lWrist]) : []
        let right = p.rightHand.count == LandmarkFrame.handCount
            ? attach(p.rightHand, base: xy2(p.rightHand[handWrist]), anchor: poseXY[rWrist]) : []
        var face: [SIMD2<Double>] = []
        if p.face.count == LandmarkFrame.faceCount {
            let base = (xy2(p.face[faceLeft]) + xy2(p.face[faceRight])) / 2
            face = attach(p.face, base: base, anchor: (poseXY[lEar] + poseXY[rEar]) / 2)
        }
        return NormPerson(pose: poseXY, poseVisibility: p.pose.map(\.visibility),
                          face: face, leftHand: left, rightHand: right, slot: p.slot ?? 0)
    }

    private static func setLength(_ start: SIMD2<Double>, _ end: SIMD2<Double>, _ length: Double) -> SIMD2<Double> {
        let v = end - start
        let n = norm(v)
        return n < 1e-9 ? end : start + v / n * length
    }

    /// 骨の長さを基準の人（ref）に合わせる（向きは保つ）
    static func retarget(_ n: NormPerson, to ref: NormPerson) -> NormPerson {
        var out = n
        for (isLeft, sh, el, wr) in [(true, lShoulder, lElbow, lWrist), (false, rShoulder, rElbow, rWrist)] {
            let oldWrist = out.pose[wr]
            let upper = norm(ref.pose[el] - ref.pose[sh])
            let fore = norm(ref.pose[wr] - ref.pose[el])
            // 肘 → 手首の向きは元の肘から測る（肘を動かす前に取っておく）
            let foreDir = out.pose[wr] - out.pose[el]
            out.pose[el] = setLength(out.pose[sh], out.pose[el], upper)
            out.pose[wr] = setLength(out.pose[el], out.pose[el] + foreDir, fore)
            var h = isLeft ? out.leftHand : out.rightHand
            if !h.isEmpty {
                let shift = out.pose[wr] - oldWrist
                h = h.map { $0 + shift }
                let rh = isLeft ? ref.leftHand : ref.rightHand
                if !rh.isEmpty {
                    let own = norm(h[handMiddleMCP] - h[handWrist])
                    let target = norm(rh[handMiddleMCP] - rh[handWrist])
                    if own > 1e-9 {
                        let w = h[handWrist], f = target / own
                        h = h.map { ($0 - w) * f + w }
                    }
                }
                if isLeft { out.leftHand = h } else { out.rightHand = h }
            }
        }
        if let fe = out.faceEnds, let re = ref.faceEnds {
            let own = norm(fe.right - fe.left)
            let target = norm(re.right - re.left)
            if own > 1e-9 {
                let c = (fe.left + fe.right) / 2, f = target / own
                out.face = out.face.map { ($0 - c) * f + c }
            }
        }
        return out
    }

    /// 角度の差（度）を 0〜180 に折り返す（Python の (d + 180) % 360 − 180 の絶対値と同じ．% は床関数の剰余）
    static func foldDegrees(_ d: Double) -> Double {
        let x = d + 180
        return abs(x - 360 * (x / 360).rounded(.down) - 180)
    }

    /// 骨の向きの差（度．0〜180）を部位ごとに返す（どちらかに無い部位は含まない）
    static func boneAngleDiffs(_ n: NormPerson, _ ref: NormPerson) -> [(name: String, degrees: Double)] {
        var out: [(String, Double)] = []
        for b in bones {
            guard let pa = n.point(b.a), let pb = n.point(b.b), let ra = ref.point(b.a), let rb = ref.point(b.b) else { continue }
            let v = pa - pb, w = ra - rb
            guard norm(v) >= 1e-9, norm(w) >= 1e-9 else { continue }
            let d = (atan2(v.y, v.x) - atan2(w.y, w.x)) * 180 / .pi
            out.append((b.name, foldDegrees(d)))
        }
        return out
    }

    /// ずれを示す点ごとに（表示名，その人の位置，基準の人からの距離［肩幅］）を返す
    static func jointOffsets(_ n: NormPerson, _ ref: NormPerson) -> [(name: String, point: SIMD2<Double>, distance: Double)] {
        joints.compactMap { j in
            guard let p = n.point(j.point), let r = ref.point(j.point) else { return nil }
            return (j.name, p, norm(p - r))
        }
    }
}
