import CoreGraphics
import CoreLocation
import Foundation
import UIKit
import os

/// One line of a drive log.
struct DriveLogEntry: Codable, Identifiable, Sendable {
    enum Kind: String, Codable, Sendable {
        case start
        case look
        case direction
        /// The drive's video starts: `time` is the wall-clock time of its first frame.
        case video
        case end
        /// A Shadow driver look: the model reasoning as if it were driving. Never spoken.
        case shadow
        /// The phone's heat, battery and free memory, every `DeviceMonitor.interval` seconds.
        case device
    }

    /// What happened to a look's answer.
    enum Outcome: String, Codable, Sendable {
        case spoken
        case nothing
        case late
        case repeated
        case command
        /// Mentioned a traffic light or its colour, which the model often gets wrong.
        case lightColour
        /// Named something the yes/no check did not confirm.
        case unconfirmed
        case heldForDirections
        case error
    }

    var id = UUID()
    var time: Date
    var kind: Kind
    var latitude: Double?
    var longitude: Double?
    /// Metres per second, when known.
    var speed: Double?
    /// The upcoming maneuver the model was told about.
    var route: String?
    /// For a look: the model's answer exactly as generated. Otherwise the spoken text.
    var text: String
    var outcome: Outcome?
    /// Seconds from the newest frame to the finished answer.
    var latency: Double?
    var tokensPerSecond: Double?
    /// The newest frame the model saw, relative to the log folder.
    var frame: String?
    /// Shadow driver: the direction on screen when it looked (`route` holds the
    /// instruction given to the model, e.g. "Turn left in 120m").
    var direction: String?
    /// Shadow driver: what started the look ("timer" or the spoken direction).
    var trigger: String?
    /// Shadow driver: the reasoning checked against the direction, from the text alone.
    var sync: String?
    /// Shadow driver: true when the reasoning contradicts the direction.
    var ignoresDirection: Bool?
    /// Mean log probability of the answer's first sentence (0 is certain; below about -1
    /// the model was guessing).
    var confidence: Double?
    /// What the answer named (person, cyclist, vehicle, bus, road works, traffic light).
    var category: String?
    /// The yes/no check's probability of "yes" for that thing being there.
    var checkYes: Double?
    /// The check's result in words, e.g. "confirmed (yes 0.62)".
    var confirmation: String?
    /// Shadow driver: shown as unsure (low confidence, or an unconfirmed claim).
    var unsure: Bool?
    /// The frame count and image size the look used, e.g. "2 frames, small".
    var setting: String?
    /// Device rows: ProcessInfo thermal state (nominal, fair, serious, critical).
    var thermal: String?
    /// Device rows: battery level 0...1 and whether it is charging.
    var battery: Double?
    var charging: Bool?
    /// Device rows: memory still available to the app, in GB.
    var memoryFree: Double?
}

/// Logs the phone's heat, battery and memory while driving, to see whether long drives
/// make it throttle (looks getting slower as the thermal state rises).
@MainActor
final class DeviceMonitor {
    static let interval: TimeInterval = 30
    private var task: Task<Void, Never>?

    static func thermalName(_ state: ProcessInfo.ThermalState) -> String {
        switch state {
        case .nominal: return "nominal"
        case .fair: return "fair"
        case .serious: return "serious"
        case .critical: return "critical"
        @unknown default: return "unknown"
        }
    }

    func start(log: DriveLog) {
        stop()
        UIDevice.current.isBatteryMonitoringEnabled = true
        task = Task { @MainActor [weak log] in
            var lastThermal: ProcessInfo.ThermalState?
            var lastLogged = Date.distantPast
            while !Task.isCancelled, let log {
                let thermal = ProcessInfo.processInfo.thermalState
                // Every interval, and at once when the thermal state changes.
                if thermal != lastThermal || Date().timeIntervalSince(lastLogged) >= Self.interval {
                    let device = UIDevice.current
                    var entry = DriveLogEntry(time: Date(), kind: .device, text: "")
                    entry.thermal = Self.thermalName(thermal)
                    entry.battery = device.batteryLevel >= 0 ? Double(device.batteryLevel) : nil
                    entry.charging = device.batteryState == .charging || device.batteryState == .full
                    entry.memoryFree = Double(os_proc_available_memory()) / 1_073_741_824
                    let percent = entry.battery.map { " · battery \(Int(($0 * 100).rounded()))%" } ?? ""
                    entry.text = "Phone \(entry.thermal ?? "")\(percent)"
                    log.add(entry, location: nil)
                    lastThermal = thermal
                    lastLogged = Date()
                }
                try? await Task.sleep(for: .seconds(5))
            }
        }
    }

    func stop() {
        task?.cancel()
        task = nil
    }
}

/// Records what drive mode saw, said and decided, one folder per drive under
/// `Documents/DriveLogs`. Each folder holds `log.jsonl` and the frames as JPEGs, so a drive
/// can be reviewed in the app or copied off the phone with Finder or the Files app.
@MainActor
final class DriveLog: ObservableObject {

    static let folderName = "DriveLogs"

    @Published private(set) var entries: [DriveLogEntry] = []
    @Published private(set) var folder: URL?

    private var frameCount = 0
    private let writer = DispatchQueue(label: "DriveLog.writer")

    static var root: URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
            .appendingPathComponent(folderName, isDirectory: true)
    }

    func begin(destination: String, location: CLLocation?) {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = "yyyy-MM-dd_HH-mm-ss"
        let folder = Self.root.appendingPathComponent(formatter.string(from: Date()), isDirectory: true)
        try? FileManager.default.createDirectory(
            at: folder.appendingPathComponent("frames", isDirectory: true),
            withIntermediateDirectories: true)
        self.folder = folder
        entries = []
        frameCount = 0
        add(DriveLogEntry(time: Date(), kind: .start, text: "Drive to \(destination)"), location: location)
    }

    func end(location: CLLocation?) {
        guard folder != nil else { return }
        add(DriveLogEntry(time: Date(), kind: .end, text: "Drive ended"), location: location)
        folder = nil
    }

    func add(_ entry: DriveLogEntry, location: CLLocation?, frame: CGImage? = nil) {
        guard let folder else { return }
        var entry = entry
        if let location {
            entry.latitude = location.coordinate.latitude
            entry.longitude = location.coordinate.longitude
            entry.speed = location.speed >= 0 ? location.speed : nil
        }
        var jpeg: Data?
        if let frame {
            frameCount += 1
            entry.frame = String(format: "frames/%04d.jpg", frameCount)
            jpeg = UIImage(cgImage: frame).jpegData(compressionQuality: 0.6)
        }
        entries.append(entry)

        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        encoder.outputFormatting = [.sortedKeys]
        guard var line = try? encoder.encode(entry) else { return }
        line.append(0x0A)
        let logURL = folder.appendingPathComponent("log.jsonl")
        let frameURL = entry.frame.map { folder.appendingPathComponent($0) }
        writer.async {
            if let jpeg, let frameURL {
                try? jpeg.write(to: frameURL)
            }
            if let handle = try? FileHandle(forWritingTo: logURL) {
                handle.seekToEndOfFile()
                handle.write(line)
                try? handle.close()
            } else {
                try? line.write(to: logURL)
            }
        }
    }

    // MARK: Reading past drives

    static func drives() -> [URL] {
        let folders =
            (try? FileManager.default.contentsOfDirectory(
                at: root, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles])) ?? []
        return folders.filter { $0.hasDirectoryPath }
            .sorted { $0.lastPathComponent > $1.lastPathComponent }
    }

    static func entries(in folder: URL) -> [DriveLogEntry] {
        guard let text = try? String(contentsOf: folder.appendingPathComponent("log.jsonl"), encoding: .utf8)
        else { return [] }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return text.split(separator: "\n").compactMap {
            try? decoder.decode(DriveLogEntry.self, from: Data($0.utf8))
        }
    }
}
