import QuartzCore
import SwiftUI

/// Launch argument `-autoSwitchBenchmark`: switches between Photo, Live camera and Drive a
/// few times and measures how long the main thread is blocked, then writes the result to
/// `Documents/switch-result.txt`.
///
/// For each switch it records the time the `source` assignment itself took, the delay until
/// the next screen frame after it, and the longest gap between frames in the 1.5 s that
/// follow (a gap over 100 ms is a visible hitch).
@MainActor
enum SwitchBenchmark {

    static let argument = "-autoSwitchBenchmark"

    static func runIfRequested(_ model: AppModel) async {
        guard ProcessInfo.processInfo.arguments.contains(argument) else { return }
        // Let launch settle first.
        try? await Task.sleep(for: .seconds(3))
        let monitor = FrameMonitor()
        monitor.start()
        let order: [AppModel.Source] = [
            .live, .drive, .live, .photo, .drive, .photo, .live, .drive, .live, .photo, .drive, .photo,
        ]
        var lines = ["switch            assign  firstFrame  worstGap  (ms)"]
        var worst: [String: [Double]] = [:]
        for target in order {
            let from = model.source
            let mark = CACurrentMediaTime()
            model.source = target
            let assigned = (CACurrentMediaTime() - mark) * 1000
            let first = await monitor.nextFrame(after: mark)
            try? await Task.sleep(for: .milliseconds(1500))
            let gap = monitor.worstGap(since: mark) * 1000
            let name = "\(from.short)->\(target.short)"
            worst[name, default: []].append(max(first, gap))
            lines.append(
                String(
                    format: "%-16@ %7.0f %11.0f %9.0f", name as NSString, assigned, first, gap))
        }
        monitor.stop()
        let all = worst.values.flatMap { $0 }.sorted()
        lines.append(
            String(
                format: "median worst %.0f ms, max %.0f ms over %d switches",
                all[all.count / 2], all.last ?? 0, all.count))
        let result = lines.joined(separator: "\n")
        print("AUTO-SWITCH:\n\(result)")
        if let documents = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first {
            try? result.write(
                to: documents.appendingPathComponent("switch-result.txt"), atomically: true,
                encoding: .utf8)
        }
    }
}

extension AppModel.Source {
    var short: String {
        switch self {
        case .photo: return "photo"
        case .live: return "live"
        case .drive: return "drive"
        }
    }
}

/// Records the time of every screen frame on the main thread.
@MainActor
final class FrameMonitor: NSObject {
    private var link: CADisplayLink?
    private var times: [CFTimeInterval] = []

    func start() {
        let link = CADisplayLink(target: self, selector: #selector(tick(_:)))
        link.add(to: .main, forMode: .common)
        self.link = link
    }

    func stop() {
        link?.invalidate()
        link = nil
    }

    @objc private func tick(_ link: CADisplayLink) {
        times.append(CACurrentMediaTime())
        if times.count > 2000 { times.removeFirst(1000) }
    }

    /// Milliseconds from `mark` to the first frame after it.
    func nextFrame(after mark: CFTimeInterval) async -> Double {
        while true {
            if let first = times.first(where: { $0 > mark }) {
                return (first - mark) * 1000
            }
            await Task.yield()
            try? await Task.sleep(for: .milliseconds(4))
        }
    }

    /// The longest gap between frames since `mark` (counting from `mark` itself).
    func worstGap(since mark: CFTimeInterval) -> Double {
        var previous = mark
        var worst = 0.0
        for time in times where time > mark {
            worst = max(worst, time - previous)
            previous = time
        }
        return max(worst, CACurrentMediaTime() - previous)
    }
}
