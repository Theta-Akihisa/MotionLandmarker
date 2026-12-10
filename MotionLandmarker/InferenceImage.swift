//
//  InferenceImage.swift
//  MotionLandmarker
//
//  動画ファイルのフレームをサイドカーへ送るときの推論用の画像を作る（書き出す動画の画像とは別）。
//  Python 版（cv2.VideoCapture で読み，cv2.resize の INTER_AREA で幅 640 に縮小し，圧縮しない）にできるだけ揃える
//  （幅 640 未満の動画は元の大きさで作り，拡大はサイドカーが cv2.resize で行う．LandmarkPipeline.fileInferenceWidth）：
//    - 色：OpenCV（FFmpeg の swscale）は動画の色空間の情報によらず BT.601（色差は最近傍で拡大，swscale の変換表）で
//      RGB にする。AVFoundation は情報の無い動画を BT.709 として RGB にするため，1 人モードで別の人を選ぶことがあった
//      （108DA の動画で全フレーム）。色空間の情報が無い動画は YCbCr のまま受け取り，swscale と同じ変換表で RGB にする
//      （OpenCV と同じ値）。情報がある動画はその情報に従う（AVFoundation の BGRA をそのまま使う．OpenCV は情報があっても
//      BT.601 にするので，その場合は Python 版と色が揃わない）。
//    - 縮小：画素の重なりの面積で平均する（INTER_AREA と同じ重み）。CGContext の .high はこれよりぼけ，
//      far5 で最初に人が見つかるまでが遅れていた。
//    - 圧縮しない（24 bit の BMP．サイドカーは cv2.imdecode で読む）。Depth Pro 2 の焦点距離の推定は画素の値の小さな違い
//      （JPEG の圧縮，1 の明るさの差）でも数 % 変わるため，Python 版と同じ画素にする。
//  「OpenCV と同じ値」は OpenCV が同梱する FFmpeg の版に依存する：Python 版の opencv-contrib-python-headless 4.14.0.94
//  （cv2 4.14.0，FFmpeg 7.1 = avcodec 61.19.101 / swscale 8.3.100）と一致することを確かめた（以前の Python 版が読み込んで
//  いた opencv-python 5.0.0.93（cv2 5.0.0）も同じ FFmpeg で，偶数の大きさの動画と録画の全フレームで画素が同じ）。
//  opencv-python-headless 5.1.0.95（cv2 5.1.0，swscale 10.1.102）は YCbCr → RGB の値が違い，同じ動画で約 50 % の値が
//  1〜3 違う（Python 版の cv2 の版が変わったら測り直す）。
//

import Accelerate
import CoreMedia
import CoreVideo
import Foundation

/// サイドカーへ送る画像（符号化したもの）とその大きさ
nonisolated struct InferencePayload: Sendable {
    let data: Data
    let width: Int
    let height: Int
}

nonisolated enum InferenceImage {
    /// 動画のトラックの形式（拡張情報）から，推論用の画像を YCbCr から BT.601 で作るか。
    /// YCbCr の係数（kCVImageBufferYCbCrMatrixKey）が無い動画（色空間の情報が無い）だけ true
    static func usesBT601(formatExtensions ext: [String: Any]?) -> Bool {
        ext?[kCVImageBufferYCbCrMatrixKey as String] == nil
    }

    /// YCbCr で受け取るときの画素形式（3 面の 4:2:0．フル レンジの動画は f420，それ以外は y420）。
    /// 2 面の 420v で受け取ると色差が FFmpeg のデコードと少し違う値になる（far5 で最大 11．y420 は Y も色差も一致する）
    static func yuvPixelFormat(formatExtensions ext: [String: Any]?) -> OSType {
        (ext?[kCMFormatDescriptionExtension_FullRangeVideo as String] as? Bool) == true
            ? kCVPixelFormatType_420YpCbCr8PlanarFullRange : kCVPixelFormatType_420YpCbCr8Planar
    }

    /// 幅 width に縮小したときの高さ（Python 版と同じく四捨五入）
    static func scaledHeight(width w: Int, height h: Int, to width: Int) -> Int {
        max(1, Int((Double(h) * Double(width) / Double(max(1, w))).rounded()))
    }

    /// 面積で平均する縮小の重み（cv2 の INTER_AREA の縮小と同じ）：出力の i 番目の画素は元の [i·s, (i+1)·s) を覆い
    /// （s = source / destination），元の画素 j の重みは重なりの長さ / s。拡大（s < 1）も同じ式で求める
    static func areaTaps(source: Int, destination: Int) -> [[(index: Int, weight: Float)]] {
        let s = Double(source) / Double(destination)
        return (0..<destination).map { i in
            let a = Double(i) * s, b = min(Double(source), Double(i + 1) * s)
            var taps: [(index: Int, weight: Float)] = []
            var j = Int(a.rounded(.down))
            while j < source, Double(j) < b - 1e-9 {
                let overlap = min(b, Double(j + 1)) - max(a, Double(j))
                if overlap > 1e-9 { taps.append((j, Float(overlap / s))) }
                j += 1
            }
            return taps
        }
    }

    /// 動画ファイルのフレーム（32BGRA．色空間の情報がある動画）→ 推論用の画像
    static func payload(bgra pb: CVPixelBuffer, width: Int) -> InferencePayload? {
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        guard CVPixelBufferGetPixelFormatType(pb) == kCVPixelFormatType_32BGRA,
              let base = CVPixelBufferGetBaseAddress(pb) else { return nil }
        return payload(bgra: base.assumingMemoryBound(to: UInt8.self), width: CVPixelBufferGetWidth(pb),
                       height: CVPixelBufferGetHeight(pb), rowBytes: CVPixelBufferGetBytesPerRow(pb), outWidth: width)
    }

    /// BGRA（1 画素 4 バイト）の画素 → 推論用の画像
    static func payload(bgra pixels: UnsafePointer<UInt8>, width w: Int, height h: Int, rowBytes: Int,
                        outWidth: Int) -> InferencePayload? {
        payload(width: w, height: h, outWidth: outWidth) { y, b, g, r in
            let row = pixels + y * rowBytes
            vDSP_vfltu8(row, 4, b, 1, vDSP_Length(w))
            vDSP_vfltu8(row + 1, 4, g, 1, vDSP_Length(w))
            vDSP_vfltu8(row + 2, 4, r, 1, vDSP_Length(w))
        }
    }

    /// BT.601 の YCbCr → RGB の変換表（FFmpeg 7.1 の swscale 8.3（libswscale/yuv2rgb.c の ff_yuv2rgb_c_init_tables，
    /// 24 bit の場合）と同じ作り方．cv2 4.14.0 / 5.0.0 が同梱する版）。OpenCV の cv2.VideoCapture は BGR24 への変換にこの表を使うので，同じ表で同じ値になる
    /// （係数を固定小数点で丸めるため，式で計算した値より 1〜2 暗い）。
    /// 出力のチャンネルの値は luma[Y + offset]，offset は B: b[Cb]，G: gU[Cb] + gV[Cr]，R: r[Cr]
    struct SwscaleTable: Sendable {
        let luma: [Float]          // 2048 個
        let b: [Float], gU: [Float], gV: [Float], r: [Float]   // 256 個ずつ

        init(fullRange: Bool) {
            // ff_yuv2rgb_coeffs[SWS_CS_ITU601] = {crv, cbu, cgu, cgv}，contrast = saturation = 1 << 16，brightness = 0
            var crv: Int64 = 104597, cbu: Int64 = 132201, cgu: Int64 = -25675, cgv: Int64 = -53279
            var cy: Int64 = 1 << 16, oy: Int64 = 0
            if !fullRange {
                cy = cy * 255 / 219
                oy = 16 << 16
            } else {
                crv = crv * 224 / 255; cbu = cbu * 224 / 255; cgu = cgu * 224 / 255; cgv = cgv * 224 / 255
            }
            // 色差の係数を cy で割る（C の整数の割り算と同じく 0 に向かって切り捨てる．Swift の / も同じ）
            func scaled(_ k: Int64) -> Int64 { (k * (1 << 16) + 0x8000) / max(cy, 1) }
            crv = scaled(crv); cbu = scaled(cbu); cgu = scaled(cgu); cgv = scaled(cgv)
            let yoffs: Int64 = (fullRange ? 384 : 326) + 512
            let yb: Int64 = -(384 << 16) - 512 * cy - oy
            luma = (0..<Int64(2048)).map { i in Float(min(255, max(0, (yb + i * cy + 0x8000) >> 16))) }
            func offsets(_ k: Int64, base: Int64) -> [Float] {
                (0..<Int64(256)).map { c in Float(base - (k >> 9) + ((c * k) >> 16)) }
            }
            b = offsets(cbu, base: yoffs)
            r = offsets(crv, base: yoffs)
            gU = offsets(cgu, base: yoffs)
            gV = offsets(cgv, base: 0)
        }

        /// 1 画素の (B, G, R)（SelfCheck 用．payload と同じ表を引く）
        func bgr(y: UInt8, cb: UInt8, cr: UInt8) -> (UInt8, UInt8, UInt8) {
            func at(_ o: Float) -> UInt8 { UInt8(luma[Int(o) + Int(y)]) }
            return (at(b[Int(cb)]), at(gU[Int(cb)] + gV[Int(cr)]), at(r[Int(cr)]))
        }
    }

    static let swscaleLimited = SwscaleTable(fullRange: false)
    static let swscaleFull = SwscaleTable(fullRange: true)

    /// 動画ファイルのフレーム（y420 / f420）→ BT.601 で RGB にした推論用の画像。OpenCV（swscale）と同じく，
    /// 色差は最近傍で拡大し（2 画素・2 行で同じ値），元の大きさの 8 bit の RGB にしてから縮小する。
    /// rotation は表示の向きにする回転（回転のメタデータ．cv2.VideoCapture と同じく元の大きさで回してから縮小する）。
    /// width は回した後の画像の幅に対して決めること
    static func payload(yuv pb: CVPixelBuffer, width: Int, rotation: VideoRotation = .none) -> InferencePayload? {
        let full: Bool
        switch CVPixelBufferGetPixelFormatType(pb) {
        case kCVPixelFormatType_420YpCbCr8Planar: full = false
        case kCVPixelFormatType_420YpCbCr8PlanarFullRange: full = true
        default: return nil
        }
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        guard CVPixelBufferGetPlaneCount(pb) == 3,
              let yBase = CVPixelBufferGetBaseAddressOfPlane(pb, 0),
              let cbBase = CVPixelBufferGetBaseAddressOfPlane(pb, 1),
              let crBase = CVPixelBufferGetBaseAddressOfPlane(pb, 2) else { return nil }
        return payload(luma: yBase.assumingMemoryBound(to: UInt8.self), lumaRowBytes: CVPixelBufferGetBytesPerRowOfPlane(pb, 0),
                       cb: cbBase.assumingMemoryBound(to: UInt8.self), cr: crBase.assumingMemoryBound(to: UInt8.self),
                       chromaRowBytes: CVPixelBufferGetBytesPerRowOfPlane(pb, 1),
                       width: CVPixelBufferGetWidth(pb), height: CVPixelBufferGetHeight(pb), fullRange: full, outWidth: width,
                       rotation: rotation)
    }

    /// 4:2:0 の YCbCr（Y・Cb・Cr の 3 面．Cb と Cr の面は 1 行のバイト数が同じ）→ BT.601 で RGB にした推論用の画像。
    /// 整数倍の縮小で使える大きさ（integerScale）なら整数だけで作る（バイト列は同じ．allowsInteger は SelfCheck で比べる用）
    static func payload(luma: UnsafePointer<UInt8>, lumaRowBytes: Int, cb cbPlane: UnsafePointer<UInt8>,
                        cr crPlane: UnsafePointer<UInt8>, chromaRowBytes: Int,
                        width w: Int, height h: Int, fullRange: Bool, outWidth: Int,
                        rotation: VideoRotation = .none, allowsInteger: Bool = true) -> InferencePayload? {
        if allowsInteger, let k = integerScale(width: w, height: h, outWidth: outWidth, lumaRowBytes: lumaRowBytes,
                                               chromaRowBytes: chromaRowBytes, rotation: rotation) {
            return integerPayload(luma: luma, cb: cbPlane, cr: crPlane, width: w, height: h, fullRange: fullRange, scale: k)
        }
        let table = fullRange ? swscaleFull : swscaleLimited
        let cw = (w + 1) / 2
        let yRow = UnsafeMutablePointer<Float>.allocate(capacity: w)
        let cb = UnsafeMutablePointer<Float>.allocate(capacity: cw)
        let cr = UnsafeMutablePointer<Float>.allocate(capacity: cw)
        let offB = UnsafeMutablePointer<Float>.allocate(capacity: 2 * cw)
        let offG = UnsafeMutablePointer<Float>.allocate(capacity: 2 * cw)
        let offGV = UnsafeMutablePointer<Float>.allocate(capacity: 2 * cw)
        let offR = UnsafeMutablePointer<Float>.allocate(capacity: 2 * cw)
        defer { [yRow, cb, cr, offB, offG, offGV, offR].forEach { $0.deallocate() } }
        let n = vDSP_Length(w), cn = vDSP_Length(cw)
        var one: Float = 1, zero: Float = 0
        // 表を引く（vDSP_vtabi は位置が整数なら表の値そのもの）。色差の表は 2 画素ずつ同じ値を書く
        func lookup(_ src: UnsafeMutablePointer<Float>, _ t: [Float], _ dst: UnsafeMutablePointer<Float>) {
            t.withUnsafeBufferPointer { tp in
                vDSP_vtabi(src, 1, &one, &zero, tp.baseAddress!, vDSP_Length(tp.count), dst, 2, cn)
                vDSP_vtabi(src, 1, &one, &zero, tp.baseAddress!, vDSP_Length(tp.count), dst + 1, 2, cn)
            }
        }
        let ch = (h + 1) / 2
        let missing = missingOddEdges(luma: luma, lumaRowBytes: lumaRowBytes, cb: cbPlane, cr: crPlane,
                                      chromaRowBytes: chromaRowBytes, width: w, height: h)
        var chromaRow = -1
        return payload(width: w, height: h, outWidth: outWidth, rotation: rotation) { y, b, g, r in
            if y / 2 != chromaRow {
                chromaRow = y / 2
                let row = missing.chromaRow && chromaRow == ch - 1 ? chromaRow - 1 : chromaRow
                vDSP_vfltu8(cbPlane + row * chromaRowBytes, 1, cb, 1, cn)
                vDSP_vfltu8(crPlane + row * chromaRowBytes, 1, cr, 1, cn)
                if missing.chromaColumn {
                    cb[cw - 1] = cb[cw - 2]
                    cr[cw - 1] = cr[cw - 2]
                }
                lookup(cb, table.b, offB)
                lookup(cr, table.r, offR)
                lookup(cb, table.gU, offG)
                lookup(cr, table.gV, offGV)
                vDSP_vadd(offG, 1, offGV, 1, offG, 1, vDSP_Length(2 * cw))
            }
            let lumaRow = missing.lumaRow && y == h - 1 ? y - 1 : y
            vDSP_vfltu8(luma + lumaRow * lumaRowBytes, 1, yRow, 1, n)
            if missing.lumaColumn { yRow[w - 1] = yRow[w - 2] }
            table.luma.withUnsafeBufferPointer { lp in
                for (off, out) in [(offB, b), (offG, g), (offR, r)] {
                    vDSP_vadd(yRow, 1, off, 1, out, 1, n)
                    vDSP_vtabi(out, 1, &one, &zero, lp.baseAddress!, vDSP_Length(lp.count), out, 1, n)
                }
            }
        }
    }

    /// 整数だけで作る経路（integerPayload）を使える縮小の倍率（使えなければ nil）。
    /// 下の経路（float で重みを掛けて足し，0.5 を足して切り捨てる）と全バイトが同じになる場合だけ：
    ///  - 倍率 k は 2〜5（幅・高さとも k で割り切れ，出力の高さが scaledHeight と同じ）。k = 2, 4 は重み 1/k が float で
    ///    正確なので和も正確，k = 3, 5 は平均の端数がちょうど 0.5 にならない（k² が奇数）ので float の誤差で丸めが変わらない。
    ///    k = 6 など（偶数で 2 の冪でない）は端数 0.5 が出て float の誤差で丸めが変わる（試作で 85 バイト違った）
    ///  - 幅・高さが偶数（奇数の動画は最後の列・行の扱い（missingOddEdges）が要る），行に詰め物が無い，回転なし
    static func integerScale(width w: Int, height h: Int, outWidth dw: Int, lumaRowBytes: Int, chromaRowBytes: Int,
                             rotation: VideoRotation) -> Int? {
        guard rotation == .none, dw > 0, w % 2 == 0, h % 2 == 0, lumaRowBytes == w, chromaRowBytes == w / 2,
              w % dw == 0 else { return nil }
        let k = w / dw
        guard (2...5).contains(k), h % k == 0, scaledHeight(width: w, height: h, to: dw) == h / k else { return nil }
        return k
    }

    /// swscale の変換表（SwscaleTable）を整数で引く形：チャンネルの値は min(255, max(0, (Y·cy + offset·cy + bias) >> 16))。
    /// SwscaleTable.luma[i] は (yb + i·cy + 0x8000) >> 16 を 0〜255 に収めたもの（i の外では端の値と同じ 0 / 255）なので，
    /// 表の位置 Y + offset で引いた値と同じになる
    struct IntegerTable: Sendable {
        let cy: Int32, bias: Int32
        let b: [Int32], gU: [Int32], gV: [Int32], r: [Int32]

        init(_ t: SwscaleTable, fullRange: Bool) {
            var cy: Int64 = 1 << 16, oy: Int64 = 0
            if !fullRange { cy = cy * 255 / 219; oy = 16 << 16 }
            self.cy = Int32(cy)
            bias = Int32(-(384 << 16) - 512 * cy - oy + 0x8000)
            b = t.b.map { Int32($0) }; gU = t.gU.map { Int32($0) }; gV = t.gV.map { Int32($0) }; r = t.r.map { Int32($0) }
        }
    }

    static let integerLimited = IntegerTable(swscaleLimited, fullRange: false)
    static let integerFull = IntegerTable(swscaleFull, fullRange: true)

    /// 4:2:0 の YCbCr を整数だけで BT.601 の RGB にし，k × k の画素の平均（四捨五入．0.5 は切り上げ）で縮小して
    /// 24 bit の BMP にする（integerScale が k を返した大きさだけ．行に詰め物は無い）
    static func integerPayload(luma: UnsafePointer<UInt8>, cb cbPlane: UnsafePointer<UInt8>, cr crPlane: UnsafePointer<UInt8>,
                               width w: Int, height h: Int, fullRange: Bool, scale k: Int) -> InferencePayload {
        let t = fullRange ? integerFull : integerLimited
        let dw = w / k, dh = h / k, cw = w / 2
        let stride = (dw * 3 + 3) & ~3
        let area = Int32(k * k)
        let offB = UnsafeMutablePointer<Int32>.allocate(capacity: w)
        let offG = UnsafeMutablePointer<Int32>.allocate(capacity: w)
        let offR = UnsafeMutablePointer<Int32>.allocate(capacity: w)
        let acc = UnsafeMutablePointer<Int32>.allocate(capacity: 3 * w)
        defer { [offB, offG, offR, acc].forEach { $0.deallocate() } }
        var data = Data(count: 54 + stride * dh)
        data.withUnsafeMutableBytes { raw in
            let out = raw.baseAddress!.assumingMemoryBound(to: UInt8.self)
            writeBMPHeader(out, width: dw, height: dh, stride: stride)
            t.b.withUnsafeBufferPointer { tb in t.gU.withUnsafeBufferPointer { tgu in
            t.gV.withUnsafeBufferPointer { tgv in t.r.withUnsafeBufferPointer { tr in
                let cy = t.cy, bias = t.bias
                var chromaRow = -1
                for oy in 0..<dh {
                    acc.update(repeating: 0, count: 3 * w)
                    for sy in (oy * k)..<(oy * k + k) {
                        if sy / 2 != chromaRow {
                            // 色差は最近傍で拡大する（2 画素で同じ値）
                            chromaRow = sy / 2
                            let cb = cbPlane + chromaRow * cw, cr = crPlane + chromaRow * cw
                            for c in 0..<cw {
                                let u = Int(cb[c]), v = Int(cr[c])
                                let ob = tb[u] &* cy &+ bias
                                let og = (tgu[u] &+ tgv[v]) &* cy &+ bias
                                let or = tr[v] &* cy &+ bias
                                offB[2 * c] = ob; offB[2 * c + 1] = ob
                                offG[2 * c] = og; offG[2 * c + 1] = og
                                offR[2 * c] = or; offR[2 * c + 1] = or
                            }
                        }
                        let yr = luma + sy * w
                        let aB = acc, aG = acc + w, aR = acc + 2 * w
                        for x in 0..<w {
                            let yy = Int32(yr[x]) &* cy
                            aB[x] &+= min(255, max(0, (yy &+ offB[x]) >> 16))
                            aG[x] &+= min(255, max(0, (yy &+ offG[x]) >> 16))
                            aR[x] &+= min(255, max(0, (yy &+ offR[x]) >> 16))
                        }
                    }
                    // BMP の行（下から上）に B, G, R の順で書く
                    let row = out + 54 + (dh - 1 - oy) * stride
                    for c in 0..<3 {
                        let a = acc + c * w
                        for x in 0..<dw {
                            var sum: Int32 = 0
                            for j in 0..<k { sum &+= a[x * k + j] }
                            row[3 * x + c] = UInt8((2 &* sum &+ area) / (2 &* area))
                        }
                    }
                }
            }}}}
        }
        return InferencePayload(data: data, width: dw, height: dh)
    }

    /// 幅・高さが奇数の動画で，VideoToolbox が y420 / f420 に書かなかった（0 のまま返した）最後の列・最後の行。
    /// 色差の面の最後の列・行はいつも 0 で（MJPEG・ProRes・H.264 の 4:4:4 で確認．2 面の 420v は埋まっているが値が
    /// FFmpeg と大きく違うことがある），Y の面の最後の列・行も 0 になることがある（ProRes・H.264 の 4:4:4 は列も行も，
    /// MJPEG は 640×361・641×361 で行だけ．列と 33×17 の行は正しい値）。
    /// そのままでは右端の列・下端の行が緑や黒になるので，面の最後の列・行がすべて 0 なら書かれていないとみなし，
    /// 左隣の列・1 つ上の行の値を使う（実際の値が 0 の列でも隣の値はほぼ同じ）
    struct MissingEdges: Equatable {
        var lumaColumn = false, lumaRow = false, chromaColumn = false, chromaRow = false
    }

    static func missingOddEdges(luma: UnsafePointer<UInt8>, lumaRowBytes: Int, cb: UnsafePointer<UInt8>,
                                cr: UnsafePointer<UInt8>, chromaRowBytes: Int, width w: Int, height h: Int) -> MissingEdges {
        let cw = (w + 1) / 2, ch = (h + 1) / 2
        func zeroColumn(_ planes: [UnsafePointer<UInt8>], rowBytes: Int, column: Int, rows: Int) -> Bool {
            planes.allSatisfy { p in (0..<rows).allSatisfy { p[$0 * rowBytes + column] == 0 } }
        }
        func zeroRow(_ planes: [UnsafePointer<UInt8>], rowBytes: Int, row: Int, count: Int) -> Bool {
            planes.allSatisfy { p in (0..<count).allSatisfy { p[row * rowBytes + $0] == 0 } }
        }
        var m = MissingEdges()
        if w % 2 == 1, w >= 3 {
            m.lumaColumn = zeroColumn([luma], rowBytes: lumaRowBytes, column: w - 1, rows: h)
            m.chromaColumn = zeroColumn([cb, cr], rowBytes: chromaRowBytes, column: cw - 1, rows: ch)
        }
        if h % 2 == 1, h >= 3 {
            m.lumaRow = zeroRow([luma], rowBytes: lumaRowBytes, row: h - 1, count: w)
            m.chromaRow = zeroRow([cb, cr], rowBytes: chromaRowBytes, row: ch - 1, count: cw)
        }
        return m
    }

    /// 元の画像（readRow が y 行目の B, G, R を 0〜255 の float で書く）を幅 outWidth に面積で平均して縮小し，
    /// 24 bit の BMP にする。rotation があれば元の大きさの 8 bit の画像にして回してから縮小する（outWidth は回した後の幅に対して）
    static func payload(width w: Int, height h: Int, outWidth dw: Int, rotation: VideoRotation = .none,
                        readRow: (_ y: Int, _ b: UnsafeMutablePointer<Float>, _ g: UnsafeMutablePointer<Float>,
                                  _ r: UnsafeMutablePointer<Float>) -> Void) -> InferencePayload? {
        guard w > 0, h > 0, dw > 0 else { return nil }
        if rotation != .none {
            // 元の大きさの BGRA（8 bit．readRow の値は 0〜255 の整数なので値は変わらない）にして回し，回した画像を縮小する
            let rowBytes = w * 4
            let src = UnsafeMutablePointer<UInt8>.allocate(capacity: rowBytes * h)
            let b = UnsafeMutablePointer<Float>.allocate(capacity: 3 * w)
            defer { src.deallocate(); b.deallocate() }
            var hi: Float = 255, lo: Float = 0
            for y in 0..<h {
                readRow(y, b, b + w, b + 2 * w)
                vDSP_vclip(b, 1, &lo, &hi, b, 1, vDSP_Length(3 * w))
                let row = src + y * rowBytes
                for c in 0..<3 { vDSP_vfixu8(b + c * w, 1, row + c, 4, vDSP_Length(w)) }
            }
            guard let rotated = rotation.rotate(bgra: src, width: w, height: h, rowBytes: rowBytes) else { return nil }
            defer { rotated.pixels.deallocate() }
            return payload(bgra: rotated.pixels, width: rotated.width, height: rotated.height, rowBytes: rotated.rowBytes,
                           outWidth: dw)
        }
        let dh = scaledHeight(width: w, height: h, to: dw)
        let stride = (dw * 3 + 3) & ~3
        guard stride * dh < Int(UInt32.max) - 54 else { return nil }   // BMP に書ける大きさ
        let xTaps = areaTaps(source: w, destination: dw)
        let yTaps = areaTaps(source: h, destination: dh)
        let headerSize = 54
        // 縦に縮小（元の行に重みを掛けて足す）→ 横に縮小（列ごとに重みを掛けて足す）。B, G, R の面ごとに持つ
        let src = UnsafeMutablePointer<Float>.allocate(capacity: 3 * w)
        let vert = UnsafeMutablePointer<Float>.allocate(capacity: 3 * dh * w)
        let small = UnsafeMutablePointer<Float>.allocate(capacity: dh * dw)
        defer { src.deallocate(); vert.deallocate(); small.deallocate() }
        vDSP_vclr(vert, 1, vDSP_Length(3 * dh * w))
        var loaded = -1
        for (i, taps) in yTaps.enumerated() {
            for t in taps {
                if t.index != loaded {
                    readRow(t.index, src, src + w, src + 2 * w)
                    loaded = t.index
                }
                var wgt = t.weight
                for c in 0..<3 {
                    let v = vert + (c * dh + i) * w
                    vDSP_vsma(src + c * w, 1, &wgt, v, 1, v, 1, vDSP_Length(w))
                }
            }
        }
        var data = Data(count: headerSize + stride * dh)
        data.withUnsafeMutableBytes { raw in
            let out = raw.baseAddress!.assumingMemoryBound(to: UInt8.self)
            writeBMPHeader(out, width: dw, height: dh, stride: stride)
            for c in 0..<3 {
                let plane = vert + c * dh * w
                vDSP_vclr(small, 1, vDSP_Length(dh * dw))
                for (j, taps) in xTaps.enumerated() {
                    for t in taps {
                        var wgt = t.weight
                        vDSP_vsma(plane + t.index, w, &wgt, small + j, dw, small + j, dw, vDSP_Length(dh))
                    }
                }
                // 0.5 を足して切り捨てる（四捨五入．0.5 は切り上げ：cv2 の INTER_AREA の整数倍の縮小と同じ）。
                // 0〜255 に収め，BMP の行（下から上）の c 番目のバイト（B, G, R の順）に書く
                var half: Float = 0.5, lo: Float = 0, hi: Float = 255
                vDSP_vsadd(small, 1, &half, small, 1, vDSP_Length(dh * dw))
                vDSP_vclip(small, 1, &lo, &hi, small, 1, vDSP_Length(dh * dw))
                for y in 0..<dh {
                    vDSP_vfixu8(small + y * dw, 1, out + headerSize + (dh - 1 - y) * stride + c, 3, vDSP_Length(dw))
                }
            }
        }
        return InferencePayload(data: data, width: dw, height: dh)
    }

    /// 24 bit・下から上の BMP（BITMAPFILEHEADER + BITMAPINFOHEADER，54 バイト）のヘッダを書く
    static func writeBMPHeader(_ p: UnsafeMutablePointer<UInt8>, width: Int, height: Int, stride: Int) {
        func put(_ v: UInt32, _ at: Int, _ n: Int) { for k in 0..<n { p[at + k] = UInt8((v >> (8 * UInt32(k))) & 0xff) } }
        for k in 0..<54 { p[k] = 0 }
        p[0] = 0x42; p[1] = 0x4d                          // "BM"
        put(UInt32(54 + stride * height), 2, 4)           // ファイルの大きさ
        put(54, 10, 4)                                    // 画素の位置
        put(40, 14, 4)                                    // BITMAPINFOHEADER の大きさ
        put(UInt32(width), 18, 4); put(UInt32(height), 22, 4)
        put(1, 26, 2); put(24, 28, 2)                     // 面の数，1 画素のビット数
        put(UInt32(stride * height), 34, 4)               // 画素の大きさ
        put(2835, 38, 4); put(2835, 42, 4)                // 解像度（72 dpi）
    }
}

/// 回転のメタデータ（トラックの preferredTransform）から決める，表示の向きにする 90° 単位の回転。
/// Python 版（cv2.VideoCapture の CAP_PROP_ORIENTATION_AUTO）と同じ向きにする：cv2 は表示の行列の回転の角度だけを使い
/// （90° 単位に丸める），鏡映は使わない。preferredTransform の (a, b) から角度を求めると，鏡映のある行列でも cv2 と同じ
/// 回転になる（-display_hflip の動画は cv2 も 180° 回す．鏡映だけの動画は Python 版と同じく表示と違う向きになる）
nonisolated enum VideoRotation: Int, Sendable, Equatable {
    /// 時計回りの回転
    case none = 0, clockwise90 = 90, clockwise180 = 180, clockwise270 = 270

    /// preferredTransform の a, b（x 軸の行き先）から。90° 単位に丸める（a = b = 0 などの壊れた行列は回さない）
    init(transformA a: Double, b: Double) {
        guard a.isFinite, b.isFinite, a != 0 || b != 0 else { self = .none; return }
        let degrees = atan2(b, a) * 180 / .pi        // 画像の座標（y は下向き）で時計回り
        let quarter = (Int((degrees / 90).rounded()) % 4 + 4) % 4
        self = [.none, .clockwise90, .clockwise180, .clockwise270][quarter]
    }

    /// 回した後の大きさ
    func rotatedSize(width: Int, height: Int) -> (width: Int, height: Int) {
        self == .clockwise90 || self == .clockwise270 ? (height, width) : (width, height)
    }

    /// 回した後の画像の (x, y) に来る元の画像の画素の位置（SelfCheck 用．rotate と同じ向き）
    func sourcePoint(x: Int, y: Int, width w: Int, height h: Int) -> (x: Int, y: Int) {
        switch self {
        case .none: return (x, y)
        case .clockwise90: return (y, h - 1 - x)
        case .clockwise180: return (w - 1 - x, h - 1 - y)
        case .clockwise270: return (w - 1 - y, x)
        }
    }

    /// 1 画素 4 バイトの画像を回す。戻り値の pixels は呼び出し側で deallocate する
    func rotate(bgra src: UnsafeMutablePointer<UInt8>, width w: Int, height h: Int,
                rowBytes: Int) -> (pixels: UnsafeMutablePointer<UInt8>, width: Int, height: Int, rowBytes: Int)? {
        let size = rotatedSize(width: w, height: h)
        let dstRowBytes = size.width * 4
        let dst = UnsafeMutablePointer<UInt8>.allocate(capacity: dstRowBytes * size.height)
        var s = vImage_Buffer(data: src, height: vImagePixelCount(h), width: vImagePixelCount(w), rowBytes: rowBytes)
        var d = vImage_Buffer(data: dst, height: vImagePixelCount(size.height), width: vImagePixelCount(size.width),
                              rowBytes: dstRowBytes)
        guard rotate(&s, &d) else { dst.deallocate(); return nil }
        return (dst, size.width, size.height, dstRowBytes)
    }

    /// vImage の回転（BGRA の画素の並びは変えない）。d は回した後の大きさで用意しておく
    func rotate(_ s: inout vImage_Buffer, _ d: inout vImage_Buffer) -> Bool {
        let constant: Int
        switch self {
        case .none: constant = kRotate0DegreesClockwise
        case .clockwise90: constant = kRotate90DegreesClockwise
        case .clockwise180: constant = kRotate180DegreesClockwise
        case .clockwise270: constant = kRotate270DegreesClockwise
        }
        var black: [UInt8] = [0, 0, 0, 0]
        return vImageRotate90_ARGB8888(&s, &d, UInt8(constant), &black, vImage_Flags(kvImageNoFlags)) == kvImageNoError
    }

    /// 動画ファイルのフレーム（32BGRA）を回した新しいピクセルバッファ（書き出す動画・表示用）。回さないなら pb をそのまま返す
    func rotated(_ pb: CVPixelBuffer) -> CVPixelBuffer? {
        guard self != .none else { return pb }
        let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb)
        let size = rotatedSize(width: w, height: h)
        var out: CVPixelBuffer?
        guard CVPixelBufferGetPixelFormatType(pb) == kCVPixelFormatType_32BGRA,
              CVPixelBufferCreate(kCFAllocatorDefault, size.width, size.height, kCVPixelFormatType_32BGRA,
                                  [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary, &out) == kCVReturnSuccess,
              let out else { return nil }
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        CVPixelBufferLockBaseAddress(out, [])
        defer {
            CVPixelBufferUnlockBaseAddress(out, [])
            CVPixelBufferUnlockBaseAddress(pb, .readOnly)
        }
        guard let sBase = CVPixelBufferGetBaseAddress(pb), let dBase = CVPixelBufferGetBaseAddress(out) else { return nil }
        var s = vImage_Buffer(data: sBase, height: vImagePixelCount(h), width: vImagePixelCount(w),
                              rowBytes: CVPixelBufferGetBytesPerRow(pb))
        var d = vImage_Buffer(data: dBase, height: vImagePixelCount(size.height), width: vImagePixelCount(size.width),
                              rowBytes: CVPixelBufferGetBytesPerRow(out))
        guard rotate(&s, &d) else { return nil }
        // 色空間などの添付情報を引き継ぐ（表示・書き出しの色を変えない）
        CVBufferPropagateAttachments(pb, out)
        return out
    }
}
