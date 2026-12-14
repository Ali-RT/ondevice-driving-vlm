import Combine
import Cosmos3EdgeMLX
import MapKit
import SwiftUI
import UIKit
import os

/// App state: the loaded model, the current photo, question and answer.
@MainActor
final class AppModel: ObservableObject {

    enum LoadState: Equatable {
        case idle
        case loading(Double?)
        case ready
        case failed(String)
    }

    /// Put your converted checkpoint's Hugging Face repository here, or set it in the
    /// app's settings sheet.
    static let defaultRepository = ""
    /// A checkpoint copied into this folder of the app's Documents wins over the repository.
    static let localFolderName = "Model"

    /// Where the frames come from.
    enum Source: String, CaseIterable, Identifiable {
        case photo = "Photo"
        case live = "Live camera"
        case drive = "Drive"
        var id: String { rawValue }
    }

    @Published var loadState: LoadState = .idle
    @Published var source: Source = .photo {
        didSet { sourceChanged(from: oldValue) }
    }
    @Published var image: UIImage?
    /// Live mode: consecutive frames sent per question, half a second apart (NVIDIA tuned
    /// the model on 4 front-camera frames).
    @Published var liveFrameCount = 4
    /// Live mode: ask again this many seconds after each answer; 0 is off.
    @Published var autoInterval: Double = 0 {
        didSet { updateAutoAsk() }
    }
    /// The frames the last live answer saw, oldest first.
    @Published var sentFrames: [UIImage] = []
    @Published var question = "What hazards are visible ahead?"
    @Published var answer = ""
    @Published var stats = ""
    @Published var isAnswering = false
    @Published var isTesting = false
    @Published var selfTestSummary = ""
    @Published var repository: String {
        didSet { UserDefaults.standard.set(repository, forKey: "modelRepository") }
    }

    let presets = [
        "What hazards are visible ahead?",
        "Describe the scene.",
        "Is it safe to proceed? Explain.",
        "What are the other road users doing?",
        "What do the traffic signs and signals say?",
    ]

    let camera = LiveCamera()
    /// Drive mode: spoken directions, and spoken scene heads-ups from the model.
    let navigator = DriveNavigator(speaker: DriveSpeaker())
    let advisor = DriveAdvisor()
    /// The model reasoning as if it were driving: shown and logged, never spoken.
    let shadow = DriveShadow()
    /// Heads-ups and the Shadow driver take turns on the one engine.
    let engineGate = EngineGate()
    /// The drive's GPS track (track.jsonl) and the Shadow driver's ego history.
    let track = DriveTrack()
    /// What each drive saw, said and decided, under Documents/DriveLogs.
    let driveLog = DriveLog()
    /// UserDefaults key: record the camera as video during drives (on unless turned off).
    static let recordVideoKey = "driveRecordVideo"
    let autoIntervals: [Double] = [0, 2, 5, 10]

    private var engine: AlpamayoQAEngine?
    private var answerTask: Task<Void, Never>?
    private var autoTask: Task<Void, Never>?
    private var cameraChanges: AnyCancellable?
    private var locationChanges: AnyCancellable?

    init() {
        repository =
            UserDefaults.standard.string(forKey: "modelRepository") ?? Self.defaultRepository
        // Read the speech voices in the background now, not when Drive is opened.
        DriveSpeaker.preloadVoices()
        // Views read the camera's state through this model.
        cameraChanges = camera.objectWillChange.sink { [weak self] _ in
            self?.objectWillChange.send()
        }
        locationChanges = navigator.$lastLocation.sink { [weak self] location in
            guard let self, let location else { return }
            self.track.add(location, simulated: self.navigator.simulate)
        }
    }

    var isReady: Bool { loadState == .ready }

    /// `Documents/Model`, when a checkpoint has been copied there.
    var localModelFolder: URL? {
        guard
            let documents = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)
                .first
        else { return nil }
        let folder = documents.appendingPathComponent(Self.localFolderName, isDirectory: true)
        let config = folder.appendingPathComponent("config.json")
        return FileManager.default.fileExists(atPath: config.path) ? folder : nil
    }

    var modelSourceDescription: String {
        if localModelFolder != nil {
            return "Documents/\(Self.localFolderName) on this device"
        }
        let trimmed = repository.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? "not set" : trimmed
    }

    var availableMemoryDescription: String {
        let bytes = os_proc_available_memory()
        return String(format: "%.1f GB", Double(bytes) / 1_073_741_824)
    }

    // MARK: Loading

    func loadModel() {
        switch loadState {
        case .loading, .ready:
            return
        case .idle, .failed:
            break
        }

        let source: AlpamayoQASource
        if let folder = localModelFolder {
            source = .folder(folder)
        } else {
            let trimmed = repository.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else {
                loadState = .failed(
                    "No model yet. Enter your Hugging Face repository in Settings, or copy the "
                        + "converted checkpoint into this app's Documents/\(Self.localFolderName) folder.")
                return
            }
            source = .huggingFace(trimmed)
        }

        loadState = .loading(nil)
        Task {
            do {
                let engine = try await AlpamayoQAEngine.load(source) { fraction in
                    Task { @MainActor in
                        // Late download callbacks must not overwrite a finished load.
                        if case .loading = self.loadState {
                            self.loadState = .loading(fraction)
                        }
                    }
                }
                await self.applyVisionSetting(engine)
                await self.applyAdapterSetting(engine)
                self.engine = engine
                self.loadState = .ready
                self.startAdvisorIfPossible()
            } catch {
                self.loadState = .failed(error.localizedDescription)
            }
        }
    }

    /// UserDefaults key: run the vision tower on the Neural Engine when the checkpoint has a
    /// `vision.mlpackage` (from convert/export_vision_coreml.py). On unless turned off.
    static let neuralVisionKey = "visionOnNeuralEngine"

    /// The vision tower runs on the Neural Engine (Core ML) when the checkpoint has one.
    /// On the phone this took a heads-up from 1.3 s to 1.0 s after the newest frame, and the
    /// MLX vision weights (about 0.8 GB) are dropped while it is in use.
    @Published var visionOnNeuralEngine: Bool =
        UserDefaults.standard.object(forKey: AppModel.neuralVisionKey) as? Bool ?? true
    {
        didSet {
            UserDefaults.standard.set(visionOnNeuralEngine, forKey: Self.neuralVisionKey)
            if let engine {
                Task { await self.applyVisionSetting(engine) }
            }
        }
    }

    /// UserDefaults key: heads-ups use the fine-tuned adapter when the model folder has one.
    static let fineTunedKey = "fineTunedHeadsUps"
    static let adapterName = "headsup-adapter.safetensors"

    /// Heads-ups from the fine-tuned adapter (tools/drive-replay/finetune_headsup.py), which
    /// answers without the yes/no check. On the 11 Dec replays: precision 0.75, recall 0.50,
    /// against 0.89 and 0.39 for the original look with the check.
    @Published var fineTunedHeadsUps: Bool =
        UserDefaults.standard.object(forKey: AppModel.fineTunedKey) as? Bool ?? true
    {
        didSet {
            UserDefaults.standard.set(fineTunedHeadsUps, forKey: Self.fineTunedKey)
            if let engine {
                Task { await self.applyAdapterSetting(engine) }
            }
        }
    }

    /// "Fine-tuned", "Original" or why not fine-tuned.
    @Published private(set) var headsUpModel = "Original"

    private func applyAdapterSetting(_ engine: AlpamayoQAEngine) async {
        let url = localModelFolder?.appendingPathComponent(Self.adapterName)
        guard fineTunedHeadsUps else {
            try? await engine.loadAdapter(nil)
            advisor.fineTuned = false
            headsUpModel = "Original (with the yes/no check)"
            return
        }
        guard let url, FileManager.default.fileExists(atPath: url.path) else {
            advisor.fineTuned = false
            headsUpModel = "Original (no \(Self.adapterName) in the model folder)"
            return
        }
        do {
            try await engine.loadAdapter(url)
            advisor.fineTuned = true
            headsUpModel = "Fine-tuned (no yes/no check)"
        } catch {
            try? await engine.loadAdapter(nil)
            advisor.fineTuned = false
            headsUpModel = "Original (adapter failed: \(error.localizedDescription))"
        }
    }

    /// Where the vision tower ran last: "Neural Engine", "GPU" or why not the Neural Engine.
    @Published private(set) var visionPlacement = "GPU"

    /// The Core ML vision model next to the local checkpoint, if any.
    var coreMLVisionURL: URL? {
        guard let folder = localModelFolder else { return nil }
        for name in ["vision.mlmodelc", "vision.mlpackage"] {
            let url = folder.appendingPathComponent(name)
            if FileManager.default.fileExists(atPath: url.path) { return url }
        }
        return nil
    }

    private func applyVisionSetting(_ engine: AlpamayoQAEngine) async {
        guard visionOnNeuralEngine else {
            try? await engine.useCoreMLVision(nil)
            visionPlacement = "GPU"
            return
        }
        guard let url = coreMLVisionURL else {
            visionPlacement = "GPU (the model folder has no vision.mlpackage)"
            return
        }
        do {
            try await engine.useCoreMLVision(url, releasing: localModelFolder)
            visionPlacement = "Neural Engine"
        } catch {
            try? await engine.useCoreMLVision(nil)
            visionPlacement = "GPU (Neural Engine model failed: \(error.localizedDescription))"
        }
    }

    /// Drops the loaded model so that a changed source is picked up by the next load.
    func unloadModel() {
        answerTask?.cancel()
        engine = nil
        loadState = .idle
    }

    // MARK: Asking

    /// Asking is possible: the model is loaded and there is something to look at.
    var canAsk: Bool {
        guard isReady else { return false }
        switch source {
        case .photo: return image != nil
        case .live: return camera.status == .running
        case .drive: return false
        }
    }

    func ask() {
        guard let engine else { return }
        let text = self.question.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return }

        let frames: [CGImage]
        switch source {
        case .photo:
            guard let image, let prepared = Self.upright(image) else { return }
            frames = [prepared]
        case .live:
            frames = camera.recentFrames(liveFrameCount)
            guard !frames.isEmpty else {
                answer = "Waiting for the camera ..."
                return
            }
            sentFrames = frames.map { UIImage(cgImage: $0) }
        case .drive:
            return
        }

        answerTask?.cancel()
        answer = ""
        stats = ""
        isAnswering = true
        let started = Date()
        answerTask = Task {
            var lowestMemory = os_proc_available_memory()
            do {
                for try await event in engine.ask(text, images: frames, maxTokens: 256) {
                    lowestMemory = min(lowestMemory, os_proc_available_memory())
                    switch event {
                    case .text(let piece):
                        self.answer += piece
                    case .finished(let result):
                        self.stats = Self.describe(
                            result, frames: frames.count,
                            total: Date().timeIntervalSince(started), lowestMemory: lowestMemory)
                    }
                }
            } catch is CancellationError {
                // Stopped by the user.
            } catch {
                self.answer = "Could not answer: \(error.localizedDescription)"
            }
            self.isAnswering = false
        }
    }

    static func describe(
        _ result: AlpamayoQAStats, frames: Int, total: TimeInterval, lowestMemory: Int
    ) -> String {
        let frameText = frames == 1 ? "1 frame" : "\(frames) frames"
        return String(
            format: "%@: %d prompt tokens in %.1f s, %d answer tokens at %.1f tokens/s, "
                + "%.1f s in all. Memory free: %.1f GB",
            frameText, result.promptTokens, result.promptSeconds, result.generatedTokens,
            result.tokensPerSecond, total, Double(lowestMemory) / 1_073_741_824)
    }

    func stop() {
        answerTask?.cancel()
        autoInterval = 0
    }

    // MARK: Live camera

    /// Keeps the picker instant: the new tab is drawn first, the camera and location work
    /// runs right after. The camera keeps running between Live camera and Drive, and stops
    /// a few seconds after switching to Photo, so a quick switch back does not restart it.
    private func sourceChanged(from old: Source) {
        guard source != old else { return }
        if source != .live {
            autoInterval = 0
        }
        if source == .photo {
            sentFrames = []
        }
        let target = source
        DispatchQueue.main.async { [weak self] in
            guard let self, self.source == target else { return }
            if old == .drive {
                if self.isDriving {
                    self.stopDriving()
                }
                self.navigator.suspend()
            }
            switch target {
            case .live:
                self.camera.start()
            case .drive:
                self.answerTask?.cancel()
                self.camera.start()
                self.navigator.prepare()
            case .photo:
                self.camera.stop(after: .seconds(3))
            }
        }
    }

    /// While an interval is set, asks again that long after each answer ends.
    private func updateAutoAsk() {
        autoTask?.cancel()
        autoTask = nil
        guard autoInterval > 0 else { return }
        autoTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                if !self.isAnswering, self.canAsk, self.source == .live {
                    self.ask()
                }
                // Wait for the answer, then the interval.
                while self.isAnswering, !Task.isCancelled {
                    try? await Task.sleep(for: .milliseconds(100))
                }
                try? await Task.sleep(for: .seconds(self.autoInterval))
            }
        }
    }

    // MARK: Drive mode

    /// A drive was started and not yet ended.
    private(set) var isDriving = false
    private let deviceMonitor = DeviceMonitor()

    func startDriving(to destination: MKMapItem) {
        isDriving = true
        UIApplication.shared.isIdleTimerDisabled = true
        driveLog.begin(
            destination: destination.name ?? "destination", location: navigator.currentLocation)
        track.begin(folder: driveLog.folder)
        deviceMonitor.start(log: driveLog)
        navigator.speaker.onDirection = { [weak self] text in
            guard let self else { return }
            self.driveLog.add(
                DriveLogEntry(time: Date(), kind: .direction, text: text),
                location: self.navigator.currentLocation)
            // The Shadow driver looks each time a direction is spoken.
            self.shadow.trigger(text)
        }
        let recordVideo = UserDefaults.standard.object(forKey: Self.recordVideoKey) as? Bool ?? true
        if recordVideo, let folder = driveLog.folder {
            let log = driveLog
            camera.startRecording(to: folder.appendingPathComponent(DriveLogDetailView.videoName)) {
                start in
                Task { @MainActor in
                    log.add(
                        DriveLogEntry(time: start, kind: .video, text: DriveLogDetailView.videoName),
                        location: nil)
                }
            }
        }
        navigator.start(to: destination)
        // Heads-ups need the model: load it now if it isn't; they start when it is ready.
        if advisor.enabled || shadow.enabled {
            switch loadState {
            case .idle, .failed: loadModel()
            default: break
            }
        }
        startAdvisorIfPossible()
    }

    /// Starts the scene heads-ups for the current drive once the model is loaded, including
    /// when the model finishes loading after the drive has started.
    func startAdvisorIfPossible() {
        guard let engine, navigator.isActive else { return }
        if !shadow.isRunning {
            shadow.start(
                engine: engine, gate: engineGate, camera: camera, navigator: navigator,
                track: track, log: driveLog)
        }
        guard !advisor.isRunning else { return }
        advisor.start(
            engine: engine, gate: engineGate, camera: camera,
            navigator: navigator, speaker: navigator.speaker, log: driveLog)
    }

    func stopDriving() {
        isDriving = false
        camera.stopRecording()
        deviceMonitor.stop()
        driveLog.end(location: navigator.currentLocation)
        navigator.speaker.onDirection = nil
        advisor.stop()
        shadow.stop()
        track.end()
        navigator.stop()
        navigator.speaker.stop()
        UIApplication.shared.isIdleTimerDisabled = false
    }

    // MARK: Self-test

    func runSelfTest() {
        guard let engine, !isTesting else { return }
        isTesting = true
        selfTestSummary = "Running ..."
        Task {
            do {
                let report = try await engine.selfTest()
                var lines = [report.summary]
                if report.modelChecked {
                    lines.append("This app: \(report.producedText)")
                    lines.append("Reference: \(report.expectedText)")
                }
                self.selfTestSummary = lines.joined(separator: "\n")
            } catch {
                self.selfTestSummary = "Self-test failed to run: \(error.localizedDescription)"
            }
            self.isTesting = false
        }
    }

    /// Launch argument for checking a build without tapping through the UI:
    /// `-autoSelfTest` loads the model, runs the self-test and writes the summary to
    /// `Documents/selftest-result.txt` (and to the console).
    static let autoSelfTestArgument = "-autoSelfTest"

    func runAutoSelfTestIfRequested() async {
        guard ProcessInfo.processInfo.arguments.contains(Self.autoSelfTestArgument) else { return }
        loadModel()
        while case .loading = loadState {
            try? await Task.sleep(for: .milliseconds(200))
        }
        var result: String
        if case .failed(let message) = loadState {
            result = "Load failed: \(message)"
        } else {
            runSelfTest()
            while isTesting {
                try? await Task.sleep(for: .milliseconds(200))
            }
            result = selfTestSummary
        }
        result += "\nAvailable memory after test: \(availableMemoryDescription)"
        print("AUTO-SELFTEST:\n\(result)")
        if let documents = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)
            .first
        {
            try? result.write(
                to: documents.appendingPathComponent("selftest-result.txt"), atomically: true,
                encoding: .utf8)
        }
    }

    // MARK: Benchmark

    /// Launch argument: `-autoBenchmark` loads the model and times drive-mode looks for
    /// each frame count and image size, then writes a table to
    /// `Documents/benchmark-result.txt`. Frames come from `Documents/benchmark.jpg` when it
    /// exists, otherwise from a drawn test pattern. Each setting runs twice; the second
    /// (warm) run is reported.
    static let autoBenchmarkArgument = "-autoBenchmark"

    func runAutoBenchmarkIfRequested() async {
        guard ProcessInfo.processInfo.arguments.contains(Self.autoBenchmarkArgument) else { return }
        loadModel()
        while case .loading = loadState {
            try? await Task.sleep(for: .milliseconds(200))
        }
        var lines: [String] = ["Memory free after load: \(availableMemoryDescription)"]
        if case .failed(let message) = loadState {
            lines.append("Load failed: \(message)")
        } else if let engine {
            let documents = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
            let photo = UIImage(contentsOfFile: documents.appendingPathComponent("benchmark.jpg").path)
            let base = photo.flatMap { Self.upright($0, maxSide: LiveCamera.storedMaxSide) } ?? Self.testPattern()
            lines.append("Frame source: \(photo == nil ? "test pattern" : "benchmark.jpg") \(base.width)x\(base.height)")
            lines.append("kind     frames size     prompt  prefill_s  tokens  tok/s  total_s  answer")
            let question = DriveAdvisor.question(route: "In 300 meters, turn left onto Main Street")
            // The full sweep (4/3/2 frames x full/small/smaller/tiny) is in the README; this
            // times the drive settings in use and the old default.
            let variants: [(String, Int, String)] = [
                ("headsup", 4, "full"),
                ("headsup", DriveTuning.headsUpFrames, DriveTuning.headsUpSize),
                ("shadow", DriveTuning.shadowFrames, DriveTuning.shadowSize),
            ]
            for (kind, count, size) in variants {
                let frames = [CGImage](repeating: base, count: count)
                let bounds = AlpamayoLookOptions.pixelBounds[size]!
                var line = ""
                for attempt in 0 ..< 2 {
                    let started = Date()
                    do {
                        let look: AlpamayoLook
                        if kind == "shadow" {
                            look = try await engine.driveLook(
                                navigation: "Turn left in 300m",
                                historyTokens: AlpamayoDriving.historyTokens(
                                    poses: AlpamayoDriving.straightHistory(speed: 10)),
                                images: frames,
                                options: .init(
                                    maxTokens: DriveShadow.maxTokens, minPixels: bounds.min,
                                    maxPixels: bounds.max))
                        } else {
                            look = try await engine.look(
                                question, images: frames,
                                options: .init(
                                    maxTokens: DriveAdvisor.maxTokens, minPixels: bounds.min,
                                    maxPixels: bounds.max))
                        }
                        let total = Date().timeIntervalSince(started)
                        let s = look.stats
                        line = String(
                            format: "%-8@ %6d %-8@ %6d %9.2f %7d %6.1f %8.2f  %@",
                            kind as NSString, count, size as NSString, s.promptTokens,
                            s.promptSeconds, s.generatedTokens, s.tokensPerSecond, total,
                            String(look.text.prefix(70)) as NSString)
                    } catch {
                        line = "\(kind) \(count) \(size) failed: \(error.localizedDescription)"
                    }
                    if attempt == 1 { lines.append(line) }
                }
            }
            // Drive mode's heads-up path: the older frame is read before the newest arrives,
            // then the look and the check reuse both frames. "after newest" is what the
            // driver waits for once the newest frame is taken.
            lines.append("scene    older_s  newest_s  look_s  check_s  after_newest_s  answer")
            var visionModes: [(String, URL?)] = [("mlx", nil)]
            if let url = coreMLVisionURL { visionModes.append(("ane", url)) }
            for (mode, url) in visionModes {
            do {
                let loadStarted = Date()
                try await engine.useCoreMLVision(url, releasing: url == nil ? nil : localModelFolder)
                if url != nil {
                    lines.append(String(format: "vision   %@ loaded in %.1f s", mode as NSString, Date().timeIntervalSince(loadStarted)))
                }
                let bounds = AlpamayoLookOptions.pixelBounds[DriveTuning.headsUpSize]!
                let options = AlpamayoLookOptions(
                    maxTokens: DriveAdvisor.maxTokens, stopAtSentenceEnd: true,
                    minPixels: bounds.min, maxPixels: bounds.max)
                var line = ""
                for _ in 0 ..< 2 {
                    let scene = engine.scene(frames: DriveTuning.headsUpFrames, options: options)
                    var started = Date()
                    try await engine.read(
                        [CGImage](repeating: base, count: DriveTuning.headsUpFrames - 1), into: scene)
                    let older = Date().timeIntervalSince(started)
                    started = Date()
                    try await engine.read([base], into: scene)
                    let newest = Date().timeIntervalSince(started)
                    var lookStarted = Date()
                    let look = try await engine.look(question, scene: scene, options: options)
                    let lookSeconds = Date().timeIntervalSince(lookStarted)
                    lookStarted = Date()
                    _ = try await engine.yesProbability(
                        HeadsUpCategory.vehicle.checkQuestion, scene: scene)
                    let check = Date().timeIntervalSince(lookStarted)
                    line = String(
                        format: "%-8@ %7.2f %9.2f %7.2f %8.2f %15.2f  %@", "scene-\(mode)" as NSString, older, newest,
                        lookSeconds, check, newest + lookSeconds + check,
                        String(look.text.prefix(60)) as NSString)
                }
                lines.append(line)
            } catch {
                lines.append("scene \(mode) failed: \(error.localizedDescription)")
            }
            }
            await applyVisionSetting(engine)
            lines.append("Vision now on: \(visionPlacement); memory free: \(availableMemoryDescription)")
            // The fine-tuned heads-up on the same frames, to compare with the Python adapter
            // (tools/drive-replay/finetune_headsup.py) on benchmark.jpg.
            await applyAdapterSetting(engine)
            if advisor.fineTuned {
                do {
                    let bounds = AlpamayoLookOptions.pixelBounds[DriveTuning.headsUpSize]!
                    let options = AlpamayoLookOptions(
                        maxTokens: DriveAdvisor.maxTokens, stopAtSentenceEnd: true,
                        minPixels: bounds.min, maxPixels: bounds.max)
                    var line = ""
                    for active in [false, false, true, true] {
                        await engine.setAdapterActive(active)
                        let started = Date()
                        let scene = engine.scene(frames: DriveTuning.headsUpFrames, options: options)
                        try await engine.read(
                            [CGImage](repeating: base, count: DriveTuning.headsUpFrames), into: scene)
                        let look = try await engine.look(question, scene: scene, options: options)
                        line = String(
                            format: "%-12@ %6.2f s  %@", (active ? "fine-tuned" : "original") as NSString,
                            Date().timeIntervalSince(started), String(look.text.prefix(70)) as NSString)
                        lines.append(line)
                    }
                    await engine.setAdapterActive(false)
                } catch {
                    await engine.setAdapterActive(false)
                    lines.append("fine-tuned failed: \(error.localizedDescription)")
                }
            } else {
                lines.append("Heads-ups: \(headsUpModel)")
            }
            // The yes/no check: its cost per frame setting, and values to compare with
            // tools/drive-replay/verify_probe.py on the same picture.
            lines.append("check    frames size     seconds  yes(person, cyclist, vehicle)")
            for (count, size) in [(1, "full"), (2, "full"), (2, "small"), (4, "full")] {
                let frames = [CGImage](repeating: base, count: count)
                let bounds = AlpamayoLookOptions.pixelBounds[size]!
                let options = AlpamayoLookOptions(minPixels: bounds.min, maxPixels: bounds.max)
                var values: [Float] = []
                var seconds = 0.0
                for category in [HeadsUpCategory.person, .cyclist, .vehicle] {
                    let started = Date()
                    let yes = (try? await engine.yesProbability(
                        category.checkQuestion, images: frames, options: options))?.yes ?? -1
                    seconds = Date().timeIntervalSince(started)
                    values.append(yes)
                }
                lines.append(
                    String(
                        format: "check    %6d %-8@ %7.2f  %.3f %.3f %.3f", count, size as NSString,
                        seconds, values[0], values[1], values[2]))
            }
        }
        let result = lines.joined(separator: "\n")
        print("AUTO-BENCHMARK:\n\(result)")
        if let documents = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first {
            try? result.write(
                to: documents.appendingPathComponent("benchmark-result.txt"), atomically: true,
                encoding: .utf8)
        }
    }

    /// A 1280x720 drawn road-like picture, for timing without a photo.
    static func testPattern() -> CGImage {
        let size = CGSize(width: 1280, height: 720)
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        format.opaque = true
        return UIGraphicsImageRenderer(size: size, format: format).image { context in
            UIColor(red: 0.55, green: 0.75, blue: 0.95, alpha: 1).setFill()
            context.fill(CGRect(x: 0, y: 0, width: 1280, height: 360))
            UIColor.darkGray.setFill()
            context.fill(CGRect(x: 0, y: 360, width: 1280, height: 360))
            UIColor.white.setFill()
            for index in 0 ..< 6 {
                context.fill(CGRect(x: 610, y: 380 + index * 60, width: 60, height: 30))
            }
        }.cgImage!
    }

    // MARK: Images

    /// Redraws the photo upright (camera photos carry a rotation flag) and caps its size.
    /// The model looks at roughly 0.2 megapixels, so nothing is lost.
    static func upright(_ image: UIImage, maxSide: CGFloat = 1536) -> CGImage? {
        let size = image.size
        guard size.width > 0, size.height > 0 else { return nil }
        let scale = min(1, maxSide / max(size.width, size.height))
        let target = CGSize(
            width: max(1, (size.width * scale).rounded()),
            height: max(1, (size.height * scale).rounded()))
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        format.opaque = true
        let renderer = UIGraphicsImageRenderer(size: target, format: format)
        return renderer.image { _ in
            image.draw(in: CGRect(origin: .zero, size: target))
        }.cgImage
    }
}
