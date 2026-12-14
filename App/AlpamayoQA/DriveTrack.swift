import CoreLocation
import Cosmos3EdgeMLX
import Foundation

/// The drive's GPS track: one line a second in `track.jsonl` (time, position, speed, course,
/// accuracy), kept apart from `log.jsonl` so the log stays readable. Also gives the Shadow
/// driver its ego history: the last 2 s of motion, rebuilt from speed and course.
@MainActor
final class DriveTrack {

    struct Point: Codable, Sendable {
        var time: Date
        var latitude: Double
        var longitude: Double
        /// m/s; nil when the phone doesn't know.
        var speed: Double?
        /// Degrees clockwise from north; nil when unknown.
        var course: Double?
        var accuracy: Double?
        var simulated: Bool?
    }

    static let fileName = "track.jsonl"
    private(set) var recent: [Point] = []
    private var folder: URL?
    private var lastWritten = Date.distantPast
    private let writer = DispatchQueue(label: "DriveTrack.writer")

    func begin(folder: URL?) {
        self.folder = folder
        recent = []
        lastWritten = .distantPast
    }

    func end() {
        folder = nil
        recent = []
    }

    func add(_ location: CLLocation, simulated: Bool = false) {
        let point = Point(
            time: location.timestamp,
            latitude: location.coordinate.latitude, longitude: location.coordinate.longitude,
            speed: location.speed >= 0 ? location.speed : nil,
            course: location.course >= 0 ? location.course : nil,
            accuracy: location.horizontalAccuracy >= 0 ? location.horizontalAccuracy : nil,
            simulated: simulated ? true : nil)
        recent.append(point)
        recent.removeAll { point.time.timeIntervalSince($0.time) > 10 }

        guard let folder, point.time.timeIntervalSince(lastWritten) >= 0.95 else { return }
        lastWritten = point.time
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        encoder.outputFormatting = [.sortedKeys]
        guard var line = try? encoder.encode(point) else { return }
        line.append(0x0A)
        let url = folder.appendingPathComponent(Self.fileName)
        writer.async {
            if let handle = try? FileHandle(forWritingTo: url) {
                handle.seekToEndOfFile()
                handle.write(line)
                try? handle.close()
            } else {
                try? line.write(to: url)
            }
        }
    }

    /// 20 poses, 0.1 s apart, oldest first, in the frame of the newest pose (x forward,
    /// y left): a constant-speed arc whose turn rate is the course change over the last
    /// ~2 s. GPS positions at 1 Hz are too coarse to use directly.
    func egoHistory(now: Date = Date()) -> [SIMD3<Double>] {
        guard let newest = recent.last, now.timeIntervalSince(newest.time) < 5 else {
            return AlpamayoDriving.straightHistory(speed: 0)
        }
        let speed = newest.speed ?? 0
        var yawRate = 0.0  // rad/s, positive = turning left
        if speed > 1, let course = newest.course,
            let older = recent.last(where: {
                newest.time.timeIntervalSince($0.time) >= 1.5 && $0.course != nil
            }), let olderCourse = older.course
        {
            var change = course - olderCourse
            change = (change + 540).truncatingRemainder(dividingBy: 360) - 180
            let seconds = newest.time.timeIntervalSince(older.time)
            yawRate = -change * .pi / 180 / seconds
            yawRate = max(-0.6, min(0.6, yawRate))
        }
        return Self.arc(speed: speed, yawRate: yawRate)
    }

    static func arc(speed: Double, yawRate: Double) -> [SIMD3<Double>] {
        let count = AlpamayoDriving.historyPoses
        var poses = [SIMD3<Double>](repeating: .zero, count: count)
        var position = SIMD3<Double>(0, 0, 0)
        for index in stride(from: count - 1, to: 0, by: -1) {
            // Heading at this pose relative to now; step back along it.
            let tau = -Double(count - 1 - index) * 0.1
            let heading = yawRate * tau
            position -= SIMD3(cos(heading), sin(heading), 0) * max(0, speed) * 0.1
            poses[index - 1] = position
        }
        return poses
    }
}
