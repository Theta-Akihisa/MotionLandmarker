// 動画に空の編集（映像の無い区間）を入れた .mov を作る（AVMutableMovie．メディアのデータは出力に写す）．
//   swift bench/special_edit.swift <入力> <出力.mov> <空の区間の開始 秒> <長さ 秒>
// 開始 0 なら「先頭に空の編集」（映像のトラックが 0 秒より後に始まる），それ以外は途中に空の区間が入る．
import AVFoundation

let args = CommandLine.arguments
guard args.count == 5, let start = Double(args[3]), let length = Double(args[4]) else {
    FileHandle.standardError.write("usage: special_edit.swift <in> <out.mov> <start s> <length s>\n".data(using: .utf8)!)
    exit(2)
}
let src = AVMovie(url: URL(fileURLWithPath: args[1]))
let outURL = URL(fileURLWithPath: args[2])
try? FileManager.default.removeItem(at: outURL)
let movie = try AVMutableMovie(settingsFrom: src, options: nil)
movie.defaultMediaDataStorage = AVMediaDataStorage(url: outURL)
let semaphore = DispatchSemaphore(value: 0)
var duration = CMTime.zero
Task {
    duration = (try? await src.load(.duration)) ?? .zero
    semaphore.signal()
}
semaphore.wait()
do {
    try movie.insertTimeRange(CMTimeRange(start: .zero, duration: duration), of: src, at: .zero, copySampleData: true)
    let timescale: CMTimeScale = 600
    movie.insertEmptyTimeRange(CMTimeRange(start: CMTime(seconds: start, preferredTimescale: timescale),
                                           duration: CMTime(seconds: length, preferredTimescale: timescale)))
    try movie.writeHeader(to: outURL, fileType: .mov, options: .addMovieHeaderToDestination)
} catch {
    FileHandle.standardError.write("failed: \(error)\n".data(using: .utf8)!)
    exit(1)
}
