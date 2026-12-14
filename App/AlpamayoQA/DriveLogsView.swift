import AVKit
import SwiftUI
import UIKit

/// Past drives, newest first.
struct DriveLogsView: View {
    @State private var drives: [URL] = []

    var body: some View {
        List {
            if drives.isEmpty {
                Text("No drives logged yet.")
                    .foregroundStyle(.secondary)
            }
            ForEach(drives, id: \.self) { folder in
                NavigationLink(Self.title(of: folder)) {
                    DriveLogDetailView(folder: folder)
                }
            }
        }
        .navigationTitle("Drive logs")
        .onAppear { drives = DriveLog.drives() }
    }

    static func title(of folder: URL) -> String {
        // Folder names are yyyy-MM-dd_HH-mm-ss.
        let name = folder.lastPathComponent
        let parts = name.split(separator: "_")
        guard parts.count == 2 else { return name }
        return "\(parts[0]) \(parts[1].replacingOccurrences(of: "-", with: ":"))"
    }
}

/// Everything one drive saw, said and decided.
struct DriveLogDetailView: View {
    let folder: URL
    @State private var entries: [DriveLogEntry] = []
    @State private var spokenOnly = false
    @State private var player: AVPlayer?
    @State private var videoStart: Date?

    static let videoName = "drive.mov"

    private var videoURL: URL { folder.appendingPathComponent(Self.videoName) }

    private var shareItems: [URL] {
        var items = [folder.appendingPathComponent("log.jsonl")]
        if player != nil {
            items.append(videoURL)
        }
        return items
    }

    private var shown: [DriveLogEntry] {
        spokenOnly
            ? entries.filter { $0.kind != .shadow && ($0.kind != .look || $0.outcome == .spoken) }
            : entries
    }

    private var shadowSummary: String {
        let looks = entries.filter { $0.kind == .shadow }
        let ignored = looks.filter { $0.ignoresDirection == true }.count
        let unsure = looks.filter { $0.unsure == true }.count
        var parts = ["\(looks.count)"]
        if ignored > 0 { parts.append("\(ignored) ignore the direction") }
        if unsure > 0 { parts.append("\(unsure) unsure") }
        return parts.joined(separator: ", ")
    }

    var body: some View {
        List {
            if let player {
                Section {
                    VideoPlayer(player: player)
                        .frame(height: 230)
                        .listRowInsets(EdgeInsets())
                } footer: {
                    Text("Tap a look below to jump to the moment the model saw it.")
                }
            }
            Section {
                Toggle("Only what was spoken", isOn: $spokenOnly)
                LabeledContent("Looks", value: "\(entries.filter { $0.kind == .look }.count)")
                LabeledContent(
                    "Heads-ups spoken",
                    value: "\(entries.filter { $0.outcome == .spoken }.count)")
                LabeledContent(
                    "Unconfirmed, not spoken",
                    value: "\(entries.filter { $0.outcome == .unconfirmed }.count)")
                LabeledContent(
                    "Shadow driver looks",
                    value: shadowSummary)
            } footer: {
                Text("Also in the Files app: On My iPhone > Alpamayo QA > \(DriveLog.folderName) > \(folder.lastPathComponent)")
            }
            ForEach(shown) { entry in
                DriveLogRow(entry: entry, folder: folder, videoOffset: offset(of: entry))
                    .contentShape(Rectangle())
                    .onTapGesture { seek(to: entry) }
            }
        }
        .navigationTitle(DriveLogsView.title(of: folder))
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItem(placement: .topBarTrailing) {
                ShareLink(items: shareItems)
            }
        }
        .onAppear {
            entries = DriveLog.entries(in: folder)
            if player == nil, let start = entries.last(where: { $0.kind == .video })?.time,
                FileManager.default.fileExists(atPath: videoURL.path)
            {
                videoStart = start
                player = AVPlayer(url: videoURL)
            }
        }
        .onDisappear { player?.pause() }
    }

    /// Seconds into the video of the moment an entry describes. For a look, that is when its
    /// newest frame was captured, before the model answered.
    private func offset(of entry: DriveLogEntry) -> Double? {
        guard let videoStart, entry.kind != .video else { return nil }
        let moment = entry.time.addingTimeInterval(-(entry.latency ?? 0))
        let offset = moment.timeIntervalSince(videoStart)
        return offset >= 0 ? offset : nil
    }

    private func seek(to entry: DriveLogEntry) {
        guard let player, let offset = offset(of: entry) else { return }
        player.pause()
        player.seek(
            to: CMTime(seconds: offset, preferredTimescale: 600), toleranceBefore: .zero,
            toleranceAfter: .zero)
    }
}

struct DriveLogRow: View {
    let entry: DriveLogEntry
    let folder: URL
    var videoOffset: Double? = nil

    var body: some View {
        HStack(alignment: .top, spacing: 10) {
            if let frame = entry.frame,
                let image = UIImage(contentsOfFile: folder.appendingPathComponent(frame).path)
            {
                Image(uiImage: image)
                    .resizable()
                    .scaledToFit()
                    .frame(width: 110)
                    .clipShape(RoundedRectangle(cornerRadius: 6))
            }
            VStack(alignment: .leading, spacing: 3) {
                HStack {
                    Text(entry.time, format: .dateTime.hour().minute().second())
                    Text(label)
                        .foregroundStyle(color)
                }
                .font(.caption.weight(.semibold))
                Text(
                    entry.kind == .shadow
                        ? "Model would: \(ShadowSync.display(entry.text))"
                        : entry.text.isEmpty ? "(no answer)" : entry.text)
                    .font(.subheadline)
                if let confirmation = entry.confirmation {
                    Text(confirmation)
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(entry.unsure == true || entry.outcome == .unconfirmed ? .orange : .secondary)
                }
                if entry.kind == .shadow {
                    if let direction = entry.direction {
                        Text("Direction: \(direction)")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    if let sync = entry.sync {
                        Text(sync)
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(entry.ignoresDirection == true ? .red : entry.ignoresDirection == false ? .green : .secondary)
                    }
                }
                if let route = entry.route {
                    Text(entry.kind == .shadow ? "Model was told: \(route)" : "Route: \(route)")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                if let details {
                    Text(details)
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
            }
        }
    }

    private var label: String {
        switch entry.kind {
        case .start: return "Start"
        case .end: return "End"
        case .direction: return "Direction"
        case .video: return "Video starts"
        case .device: return "Phone"
        case .shadow:
            if entry.unsure == true { return "Shadow driver: unsure" }
            return entry.ignoresDirection == true ? "Shadow driver: ignores direction" : "Shadow driver (not spoken)"
        case .look:
            switch entry.outcome {
            case .spoken?: return "Spoken"
            case .nothing?: return "Nothing to report"
            case .late?: return "Too late, dropped"
            case .repeated?: return "Repeat, dropped"
            case .command?: return "Command, blocked"
            case .lightColour?: return "Light colour, not spoken"
            case .unconfirmed?: return "Unconfirmed, not spoken"
            case .heldForDirections?: return "Held for directions"
            case .error?: return "Error"
            case nil: return "Look"
            }
        }
    }

    private var color: Color {
        switch (entry.kind, entry.outcome) {
        case (.direction, _): return .blue
        case (.shadow, _):
            if entry.unsure == true { return .orange }
            return entry.ignoresDirection == true ? .red : .purple
        case (.look, .spoken?): return .green
        case (.look, .command?), (.look, .error?): return .red
        case (.look, .late?), (.look, .lightColour?), (.look, .unconfirmed?): return .orange
        default: return .secondary
        }
    }

    private var details: String? {
        var parts: [String] = []
        if let videoOffset {
            let seconds = Int(videoOffset)
            parts.append(String(format: "video %d:%02d", seconds / 60, seconds % 60))
        }
        if let latency = entry.latency {
            parts.append(String(format: "%.1f s after frame", latency))
        }
        if let confidence = entry.confidence {
            parts.append(String(format: "confidence %.2f", confidence))
        }
        if let setting = entry.setting {
            parts.append(setting)
        }
        if let rate = entry.tokensPerSecond {
            parts.append(String(format: "%.0f tok/s", rate))
        }
        if let speed = entry.speed {
            parts.append(String(format: "%.0f km/h", speed * 3.6))
        }
        if let latitude = entry.latitude, let longitude = entry.longitude {
            parts.append(String(format: "%.5f, %.5f", latitude, longitude))
        }
        return parts.isEmpty ? nil : parts.joined(separator: " · ")
    }
}
