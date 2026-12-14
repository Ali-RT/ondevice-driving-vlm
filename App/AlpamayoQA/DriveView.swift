import AVFoundation
import MapKit
import SwiftUI

/// Drive mode: spoken directions plus spoken scene heads-ups. Built to be used by ear, with
/// the phone mounted; the screen shows only large, glanceable text.
struct DriveSection: View {
    @EnvironmentObject private var model: AppModel
    @ObservedObject var navigator: DriveNavigator
    @ObservedObject var advisor: DriveAdvisor
    @ObservedObject var shadow: DriveShadow

    @AppStorage("driveNoticeAccepted") private var noticeAccepted = false
    @State private var query = ""
    @AppStorage(DriveSpeaker.voiceKey) private var voiceID = ""
    @AppStorage(AppModel.recordVideoKey) private var recordVideo = true
    @State private var voices: [AVSpeechSynthesisVoice] = []
    @FocusState private var queryFocused: Bool
    @Environment(\.dynamicTypeSize) private var dynamicTypeSize

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            if !noticeAccepted {
                notice
            } else if navigator.isActive || navigator.state == .arrived {
                driving
            } else {
                planning
            }
        }
    }

    // MARK: Notice

    private var notice: some View {
        VStack(alignment: .leading, spacing: 12) {
            Label("Before you drive", systemImage: "exclamationmark.triangle.fill")
                .font(.headline)
                .foregroundStyle(.orange)
            Text(
                """
                Drive mode speaks directions from Apple Maps, and short heads-ups about what \
                the camera sees. It is an experimental voice, not a driver assistance or \
                safety system, and it does not drive the car.

                • You are in control. Watch the road and decide when it is safe to act.
                • Heads-ups arrive a few seconds late and can be wrong or missing.
                • It never tells you when to turn, stop or go.
                • Mount the phone with the camera facing forward. Set the destination \
                before you start moving, and don't touch the phone while driving.
                • Try it first as a passenger, or with "Simulate drive".
                """
            )
            .font(.subheadline)
            Button("I understand") {
                noticeAccepted = true
            }
            .buttonStyle(.borderedProminent)
        }
        .padding()
        .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 12))
    }

    // MARK: Before driving

    private var planning: some View {
        VStack(alignment: .leading, spacing: 12) {
            if navigator.locationDenied {
                Text("Location access is off. Turn it on in Settings > Privacy > Location Services to get directions.")
                    .font(.subheadline)
                    .foregroundStyle(.red)
            }
            if case .failed(let message) = navigator.state {
                Label(message, systemImage: "exclamationmark.triangle.fill")
                    .font(.subheadline)
                    .foregroundStyle(.red)
            }

            let searchLayout =
                dynamicTypeSize.isAccessibilitySize
                ? AnyLayout(VStackLayout(alignment: .leading, spacing: 8))
                : AnyLayout(HStackLayout())
            searchLayout {
                TextField("Where to?", text: $query)
                    .textFieldStyle(.roundedBorder)
                    .submitLabel(.search)
                    .focused($queryFocused)
                    .onSubmit { navigator.search(query) }
                Button("Search") {
                    queryFocused = false
                    navigator.search(query)
                }
                .buttonStyle(.bordered)
                .disabled(query.trimmingCharacters(in: .whitespaces).isEmpty)
            }

            if navigator.isSearching {
                ProgressView()
            } else if !navigator.searchMessage.isEmpty {
                Text(navigator.searchMessage)
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            }

            ForEach(Array(navigator.results.enumerated()), id: \.offset) { _, item in
                Button {
                    queryFocused = false
                    model.startDriving(to: item)
                } label: {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(item.name ?? "Unnamed place")
                            .font(.body)
                        if let address = Self.address(of: item) {
                            Text(address)
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.vertical, 6)
                }
                .buttonStyle(.plain)
                Divider()
            }

            Toggle("Simulate drive (moves along the route, for testing at a desk)", isOn: $navigator.simulate)
                .font(.subheadline)
            Toggle("Spoken scene heads-ups", isOn: $advisor.enabled)
                .font(.subheadline)
            Toggle("Shadow driver: show what the model would do (never spoken)", isOn: $shadow.enabled)
                .font(.subheadline)
            Toggle("Record video of the drive (about 40 MB a minute)", isOn: $recordVideo)
                .font(.subheadline)
            voiceSettings
            if !model.isReady {
                Text("Load the model for scene heads-ups. Directions work without it.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            }
            NavigationLink {
                DriveLogsView()
            } label: {
                Label("Past drives: what the model saw", systemImage: "list.bullet.rectangle")
            }
            .font(.subheadline)
            Text("Each drive logs every look: the frame, position, next turn, the model's answer, and whether it was spoken or why not.")
                .font(.footnote)
                .foregroundStyle(.secondary)
            cameraPreview
                .frame(maxHeight: 180)
        }
    }

    // MARK: While driving

    private var driving: some View {
        VStack(alignment: .leading, spacing: 14) {
            VStack(alignment: .leading, spacing: 6) {
                if navigator.state == .routing {
                    ProgressView("Getting the route ...")
                } else {
                    HStack(alignment: .center, spacing: 14) {
                        Image(systemName: DriveNavigator.symbol(for: navigator.nextInstruction))
                            .font(.system(size: 44, weight: .bold))
                            .frame(width: 56)
                        VStack(alignment: .leading, spacing: 2) {
                            if let distance = navigator.distanceToManeuver {
                                Text(DriveNavigator.spoken(distance))
                                    .font(.system(size: 30, weight: .bold))
                                    .lineLimit(1)
                                    .minimumScaleFactor(0.6)
                            }
                            Text(navigator.nextInstruction)
                                .font(.system(size: 22, weight: .semibold))
                                .fixedSize(horizontal: false, vertical: true)
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)
                    }
                }
                Text("To \(navigator.destinationName)")
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
            }

            DriveMapView(navigator: navigator)
                .frame(height: 320)
                .clipShape(RoundedRectangle(cornerRadius: 12))

            if advisor.isRunning {
                VStack(alignment: .leading, spacing: 4) {
                    Label(
                        advisor.looks == 0 ? "Model: first look coming" : "Model saw (look \(advisor.looks))",
                        systemImage: "eye"
                    )
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    if !advisor.lastAnswer.isEmpty {
                        Text(advisor.lastAnswer)
                            .font(.title3)
                            .fixedSize(horizontal: false, vertical: true)
                        Text(advisor.lastOutcome)
                            .font(.caption)
                            .foregroundStyle(advisor.lastOutcome.hasPrefix("Spoken") ? .green : .secondary)
                    } else {
                        Text(advisor.status)
                            .font(.subheadline)
                            .foregroundStyle(.secondary)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(10)
                .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 10))
            } else if advisor.enabled {
                Label(
                    model.isReady
                        ? "Scene heads-ups are starting ..."
                        : "No model output: load the model (button at the top) to get scene heads-ups.",
                    systemImage: "exclamationmark.circle"
                )
                .font(.subheadline)
                .foregroundStyle(.orange)
                .fixedSize(horizontal: false, vertical: true)
            }

            if shadow.enabled {
                shadowPanel
            }

            Button(role: .destructive) {
                model.stopDriving()
            } label: {
                Text(navigator.state == .arrived ? "Done" : "End drive")
                    .font(.title2.weight(.semibold))
                    .frame(maxWidth: .infinity, minHeight: 56)
            }
            .buttonStyle(.borderedProminent)

            cameraPreview
                .frame(maxHeight: 160)

            VStack(alignment: .leading, spacing: 4) {
                if advisor.isRunning {
                    Text(advisor.status)
                } else if advisor.enabled {
                    Text("Scene heads-ups need the loaded model.")
                }
                if navigator.simulate {
                    Text("Simulated drive: position follows the route, not GPS.")
                }
                if recordVideo {
                    Label("Recording video", systemImage: "record.circle")
                        .foregroundStyle(.red)
                }
                Text("Advisory only. You are in control.")
            }
            .font(.caption)
            .foregroundStyle(.secondary)
        }
    }

    // MARK: Shadow driver

    private var shadowPanel: some View {
        TimelineView(.periodic(from: .now, by: 1)) { context in
            let age = shadow.lastFrameAt.map { context.date.timeIntervalSince($0) }
            let stale = age.map { $0 > DriveShadow.staleAfter } ?? true
            VStack(alignment: .leading, spacing: 4) {
                HStack {
                    Label("Shadow driver (advice only)", systemImage: "steeringwheel")
                        .font(.caption.weight(.semibold))
                    Spacer()
                    if let age {
                        Text("\(Int(age)) s ago")
                            .font(.caption.monospacedDigit())
                    }
                }
                .foregroundStyle(.purple)
                if shadow.lastShown.isEmpty {
                    Text(shadow.isRunning ? "First look coming ..." : "Starts when the model is loaded.")
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                } else {
                    Text("Model would: \(shadow.lastShown)")
                        .font(.title3)
                        .foregroundStyle(shadow.lastUnsure == nil ? .primary : .secondary)
                        .fixedSize(horizontal: false, vertical: true)
                    if let unsure = shadow.lastUnsure {
                        Label(unsure.prefix(1).uppercased() + unsure.dropFirst(), systemImage: "questionmark.circle")
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(.orange)
                    }
                    HStack(spacing: 6) {
                        Text("Told: \(shadow.lastNavigation)")
                        if let sync = shadow.lastSync {
                            Text("· \(sync.label)")
                                .foregroundStyle(
                                    sync.ignoresDirection == true
                                        ? .red : sync.ignoresDirection == false ? .green : .secondary)
                        }
                    }
                    .font(.caption)
                    .foregroundStyle(.secondary)
                }
            }
            .opacity(stale && !shadow.lastShown.isEmpty ? 0.4 : 1)
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(10)
            .background(Color.purple.opacity(0.08), in: RoundedRectangle(cornerRadius: 10))
        }
    }

    // MARK: Voice

    private var voiceSettings: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Voice")
                .font(.subheadline.weight(.semibold))
            Picker("Voice", selection: $voiceID) {
                Text(bestVoiceLabel).tag("")
                ForEach(voices, id: \.identifier) { voice in
                    Text("\(voice.name) (\(DriveSpeaker.qualityName(voice)), \(voice.language))")
                        .tag(voice.identifier)
                }
            }
            .pickerStyle(.menu)
            .frame(maxWidth: .infinity, alignment: .leading)
            Button {
                navigator.speaker.preview()
            } label: {
                Label("Preview voice", systemImage: "speaker.wave.2")
            }
            .buttonStyle(.bordered)
            if !voices.contains(where: { DriveSpeaker.rank($0) > 0 }) {
                Text(
                    "Only the basic, robotic-sounding voices are installed. For a natural voice, open Settings > Accessibility > Spoken Content > Voices, pick your language, download a voice marked Premium or Enhanced, then come back here."
                )
                .font(.footnote)
                .foregroundStyle(.orange)
                .fixedSize(horizontal: false, vertical: true)
            } else {
                Text("Premium voices sound most natural. More can be downloaded in Settings > Accessibility > Spoken Content > Voices.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            }
        }
        .task { voices = await DriveSpeaker.voices() }
    }

    private var bestVoiceLabel: String {
        guard let best = voices.first else { return "Best available" }
        return "Best available: \(best.name) (\(DriveSpeaker.qualityName(best)))"
    }

    private var cameraPreview: some View {
        ZStack {
            RoundedRectangle(cornerRadius: 12).fill(.black)
            switch model.camera.status {
            case .denied:
                Text("Camera access is off. Heads-ups need it; directions don't.")
                    .foregroundStyle(.white)
                    .font(.footnote)
                    .padding()
            case .unavailable(let message):
                Text("Camera unavailable: \(message)")
                    .foregroundStyle(.white)
                    .font(.footnote)
                    .padding()
            case .idle, .running:
                CameraPreview(camera: model.camera)
                    .clipShape(RoundedRectangle(cornerRadius: 12))
            }
        }
        .aspectRatio(16 / 9, contentMode: .fit)
    }

    private static func address(of item: MKMapItem) -> String? {
        let placemark = item.placemark
        let parts = [placemark.thoroughfare, placemark.locality].compactMap { $0 }
        return parts.isEmpty ? nil : parts.joined(separator: ", ")
    }
}
