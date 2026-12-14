import CoreGraphics
import Cosmos3EdgeMLX
import Foundation

/// Spoken scene heads-ups from the model while driving.
///
/// Advisory only. Every few seconds it shows the model the newest camera frames and the
/// upcoming maneuver and asks for the one thing most worth noticing. A heads-up is spoken
/// only when it is fresh, says something, is not a repeat, and is not a command: timing
/// words ("turn now", "go") come from the directions, never from the model. It must also
/// name a road user or road works that a second, yes/no question about the same frames
/// confirms ("Is there a cyclist in front of the car right now?"): on replayed drives the
/// model's own token probabilities did not tell its made-up answers from its right ones,
/// and the yes/no check did.
@MainActor
final class DriveAdvisor: ObservableObject {

    @Published var enabled = true
    /// Use the fine-tuned adapter for the look and speak without the yes/no check. Set by
    /// AppModel once the adapter is loaded.
    @Published var fineTuned = false
    /// Seconds between the end of one look and the start of the next.
    @Published var interval: Double = 5
    @Published private(set) var lastHeadsUp = ""
    /// The model's latest answer word for word, spoken or not, and what became of it.
    @Published private(set) var lastAnswer = ""
    @Published private(set) var lastOutcome = ""
    @Published private(set) var looks = 0
    @Published private(set) var lastHeadsUpAt: Date?
    @Published private(set) var status = ""
    @Published private(set) var isRunning = false

    let intervals: [Double] = [3, 5, 10]

    /// A heads-up about frames older than this when it is ready is dropped, not spoken.
    static let maxAge: TimeInterval = 6
    static let maxTokens = 32
    /// Frames per look and image size. Kept apart from Live camera's setting.
    static var frameCount = DriveTuning.headsUpFrames
    static var pixelBounds = AlpamayoLookOptions.pixelBounds[DriveTuning.headsUpSize]!
    /// A heads-up this similar to one spoken in the last `repeatWindow` seconds is skipped.
    static let repeatSimilarity = 0.6
    static let repeatWindow: TimeInterval = 30

    private var task: Task<Void, Never>?
    private var recent: [(words: Set<String>, at: Date)] = []
    /// What the previous look named, for the two-in-a-row rule.
    private var previousCategory: HeadsUpCategory?

    func start(
        engine: AlpamayoQAEngine, gate: EngineGate, camera: LiveCamera,
        navigator: DriveNavigator, speaker: DriveSpeaker, log: DriveLog
    ) {
        stop()
        isRunning = true
        status = "Watching the road"
        task = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                try? await Task.sleep(for: .seconds(self.interval))
                guard !Task.isCancelled else { return }
                await self.look(
                    engine: engine, gate: gate, camera: camera, frameCount: Self.frameCount,
                    navigator: navigator, speaker: speaker, log: log)
            }
        }
    }

    func stop() {
        task?.cancel()
        task = nil
        isRunning = false
        status = ""
        recent = []
        previousCategory = nil
        lastAnswer = ""
        lastOutcome = ""
        lastHeadsUp = ""
        looks = 0
    }

    private func look(
        engine: AlpamayoQAEngine, gate: EngineGate, camera: LiveCamera, frameCount: Int,
        navigator: DriveNavigator, speaker: DriveSpeaker, log: DriveLog
    ) async {
        guard enabled else {
            status = "Heads-ups off"
            return
        }
        if ProcessInfo.processInfo.thermalState.rawValue
            >= ProcessInfo.ThermalState.serious.rawValue
        {
            status = "Paused: the phone is too warm. Directions continue."
            return
        }
        if navigator.maneuverIsImminent || speaker.isSpeaking {
            status = "Holding off: directions come first"
            return
        }
        // The Shadow driver shares the engine: wait for its look to finish.
        guard await gate.acquire() else { return }
        defer { gate.release() }
        status = "Looking at the road ..."

        let route = navigator.contextForModel
        let question = Self.question(route: route)
        let options = AlpamayoLookOptions(
            maxTokens: Self.maxTokens, stopAtSentenceEnd: true,
            minPixels: Self.pixelBounds.min, maxPixels: Self.pixelBounds.max)
        var answer: AlpamayoLook?
        var failure: String?
        var check: HeadsUpCheck?
        var verdict = Verdict.nothing
        var frames: [CGImage] = []
        // When the newest frame the model saw was captured.
        var capturedAt = Date()
        let fineTuned = self.fineTuned
        // The adapter covers this look only (scene and answer); the Shadow driver, which
        // shares the engine behind the same gate, runs without it.
        if fineTuned { await engine.setAdapterActive(true) }
        do {
            guard
                let read = try await DriveScene.read(
                    engine: engine, camera: camera, frameCount: frameCount, options: options)
            else {
                status = "Waiting for the camera"
                return
            }
            let scene = read.scene
            frames = read.frames
            capturedAt = read.capturedAt
            // The look and, when it has something to say, the yes/no check, both on the
            // frames already read: the check costs only its question.
            let look = try await engine.look(question, scene: scene, options: options)
            answer = look
            verdict = Self.verdict(on: look.text)
            // Something to say: ask the model whether that thing is really there.
            // (The fine-tuned look was trained to answer like look + check: no check.)
            if !fineTuned, case .speak(let sentence) = verdict {
                check = try await HeadsUpCheck.run(
                    sentence: sentence, previous: previousCategory, engine: engine, scene: scene)
            }
        } catch is CancellationError {
            if fineTuned { await engine.setAdapterActive(false) }
            return
        } catch {
            failure = error.localizedDescription
        }
        if fineTuned { await engine.setAdapterActive(false) }
        guard !Task.isCancelled else { return }
        let text = answer?.text ?? ""
        previousCategory = check?.category

        let age = Date().timeIntervalSince(capturedAt)
        let ageText = String(format: "%.1f s", age)
        let outcome: DriveLogEntry.Outcome
        var spoken: String?
        if let failure {
            outcome = .error
            status = "Model error: \(failure)"
        } else {
            switch verdict {
            case .nothing:
                outcome = .nothing
                status = "Nothing to report (\(ageText))"
            case .command:
                outcome = .command
                status = "Blocked an answer that read as a command (\(ageText))"
            case .lightColour:
                outcome = .lightColour
                status = "Not spoken: traffic-light colours are not trusted (\(ageText))"
            case .speak(let sentence):
                let words = Self.words(sentence)
                let now = Date()
                recent.removeAll { now.timeIntervalSince($0.at) > Self.repeatWindow }
                if !fineTuned, check?.confirmed != true {
                    outcome = .unconfirmed
                    status = "Not spoken: \(check?.summary ?? "not checked") (\(ageText))"
                } else if age > Self.maxAge {
                    outcome = .late
                    status = "Dropped a late heads-up (\(ageText) old)"
                } else if recent.contains(where: {
                    Self.similarity($0.words, words) >= Self.repeatSimilarity
                }) {
                    outcome = .repeated
                    status = "Same as before, not repeated (\(ageText))"
                } else if navigator.maneuverIsImminent {
                    outcome = .heldForDirections
                    status = "Holding off: directions come first"
                } else {
                    outcome = .spoken
                    recent.append((words, now))
                    lastHeadsUp = sentence
                    lastHeadsUpAt = now
                    status = "Spoke a heads-up (\(ageText) after the frame)"
                    spoken = sentence
                }
            }
        }
        looks += 1
        lastAnswer = failure.map { "Error: \($0)" } ?? text
        lastOutcome = Self.describe(outcome, age: ageText, check: check)
        var entry = DriveLogEntry(
            time: Date(), kind: .look, route: route,
            text: failure.map { "Error: \($0)" } ?? text,
            outcome: outcome, latency: age, tokensPerSecond: answer?.stats.tokensPerSecond)
        entry.confidence = answer?.sentenceMeanLogProbability.map(Double.init)
        entry.category = check?.category?.rawValue
        entry.checkYes = check?.yes.map(Double.init)
        entry.confirmation = check?.summary
        entry.setting = DriveTuning.describe(frames: frames.count, bounds: Self.pixelBounds)
            + (fineTuned ? ", fine-tuned" : "")
        log.add(entry, location: navigator.currentLocation, frame: frames.last)
        if let spoken {
            speaker.speak("Heads up: \(spoken)", as: .headsUp)
        }
    }

    static func describe(
        _ outcome: DriveLogEntry.Outcome, age: String, check: HeadsUpCheck? = nil
    ) -> String {
        switch outcome {
        case .spoken: return "Spoken, \(age) after the frame"
        case .nothing: return "Not spoken: nothing to report"
        case .late: return "Not spoken: too late (\(age) after the frame)"
        case .repeated: return "Not spoken: same as a recent heads-up"
        case .command: return "Not spoken: sounded like a driving command"
        case .lightColour: return "Not spoken: traffic-light colours are not trusted"
        case .unconfirmed: return "Not spoken: \(check?.summary ?? "not confirmed")"
        case .heldForDirections: return "Not spoken: a direction was being given"
        case .error: return "Model error"
        }
    }

    // MARK: Prompt and filters

    static func question(route: String?) -> String {
        var lines: [String] = []
        if let route {
            lines.append("Navigation: \(route).")
        }
        // No "answer only: clear" escape: with it the model answered "clear" to every look on
        // real drives, pedestrians and cones included. Quiet answers are filtered below. No
        // traffic-light example either: it made the model name light colours that were not there.
        lines.append(
            "In one short sentence of at most 12 words, name the single most important thing "
                + "the driver should notice right now, such as a person crossing, a cyclist, an "
                + "oncoming car, a stopped vehicle or road works. Describe it; do not tell the "
                + "driver when to turn, stop or go.")
        return lines.joined(separator: " ")
    }

    /// Openings that would make the model's sentence a driving command or a safety claim.
    static let blockedOpenings = [
        "turn", "go ", "go.", "go,", "going", "proceed", "stop", "merge",
        "change lane", "accelerate", "speed up", "overtake", "pass ", "pull out", "prepare to",
        "keep going", "you can", "you may", "you should go", "it is safe", "it's safe", "safe to",
    ]
    static let blockedPhrases = [
        "safe to", "it is safe", "it's safe", "you can go", "go now", "turn now",
        "stop to", "wait for", "should stop", "should wait", "should turn", "should go",
        "should proceed", "should yield", "should slow", "should brake", "safely",
    ]
    /// "No cyclist is visible ahead within 30 m." and other negations; "The route" and
    /// "The driver is not moving" are stock replies about the route or the car itself.
    static let nothingOpenings = [
        "clear", "nothing", "none", "no ", "no.", "n/a", "the route", "the driver is",
    ]
    /// "There are no hazards visible ahead." and similar ways of saying nothing, plus the
    /// model's stock non-answers seen when replaying real drives.
    static let nothingPhrases = [
        "no hazards", "no hazard ", "no visible hazard", "no immediate", "no obstacles",
        "nothing of note", "nothing notable", "nothing needs attention", "no notable",
        "road is clear", "road ahead is clear", "the way is clear", "all clear",
        "nothing stands out", "no pedestrians or vehicles", "no traffic light controls",
        "the premise does not hold", "pedestrian, cyclist",
    ]
    /// Lead-ins the model puts before the thing itself; removed so only the description is spoken.
    static let leadIns = [
        "the driver should be aware of ", "the driver should notice ", "driver should notice ",
        "notice ", "watch for ",
    ]
    /// Where a description turns into an instruction: "the pedestrian ahead and stop to wait".
    static let clauseBreaks = [" and ", ", so ", " so "]
    static let commandWords: Set<String> = [
        "stop", "stops", "stopping", "wait", "waiting", "turn", "turning", "go", "going", "proceed",
        "merge", "yield", "brake", "braking", "slow", "slowing", "accelerate", "pull",
    ]

    enum Verdict: Equatable {
        case speak(String)
        case nothing
        case command
        /// About a traffic light or its colour: never spoken, because on real drives the
        /// model named red or green lights that were not there.
        case lightColour
    }

    /// What drive mode does with an answer: speak a sentence (the description, with any
    /// trailing instruction cut off), say nothing, or drop it as a driving command.
    static func verdict(on answer: String) -> Verdict {
        var text = answer.trimmingCharacters(in: .whitespacesAndNewlines)
        text = text.trimmingCharacters(in: CharacterSet(charactersIn: "\"'*` "))
        if let leadIn = leadIns.first(where: { text.lowercased().hasPrefix($0) }) {
            text = String(text.dropFirst(leadIn.count))
            text = text.prefix(1).uppercased() + text.dropFirst()
        }
        if let end = text.firstIndex(where: { ".!?\n".contains($0) }) {
            text = String(text[...end]).trimmingCharacters(in: .whitespacesAndNewlines)
        }
        text = cutInstruction(from: text)
        let lower = text.lowercased()
        guard lower.count >= 4 else { return .nothing }
        if lower.contains("[") { return .nothing }  // bounding-box coordinates, not a sentence
        if nothingOpenings.contains(where: { lower.hasPrefix($0) }) { return .nothing }
        if nothingPhrases.contains(where: { lower.contains($0) }) { return .nothing }
        if mentionsLight(lower) { return .lightColour }
        if blockedOpenings.contains(where: { lower.hasPrefix($0) }) { return .command }
        if blockedPhrases.contains(where: { lower.contains($0) }) { return .command }
        let words = text.split(separator: " ")
        if words.count > 20 {
            text = words.prefix(20).joined(separator: " ")
        }
        return .speak(text.prefix(1).uppercased() + text.dropFirst())
    }

    /// The sentence to speak, or nil when the answer says nothing or reads as a command.
    static func headsUp(from answer: String) -> String? {
        if case .speak(let sentence) = verdict(on: answer) { return sentence }
        return nil
    }

    static let lightPhrases = ["traffic light", "traffic signal", "signal is", "light is", "light ahead"]
    /// A colour within three words of "light" or "signal", either way round.
    static let lightColourPattern = try! NSRegularExpression(
        pattern: #"\b(red|green|yellow|amber)\b(\W+\w+){0,3}?\W+(light|lights|signal|signals)\b"#
            + #"|\b(light|lights|signal|signals)\b(\W+\w+){0,3}?\W+(red|green|yellow|amber)\b"#)

    static func mentionsLight(_ lower: String) -> Bool {
        if lightPhrases.contains(where: { lower.contains($0) }) { return true }
        let range = NSRange(lower.startIndex..., in: lower)
        return lightColourPattern.firstMatch(in: lower, range: range) != nil
    }

    /// Cuts "X and stop to wait." / "X, so stop." back to "X." at the first break whose
    /// remainder contains a command word.
    static func cutInstruction(from text: String) -> String {
        let lower = text.lowercased()
        let breaks = clauseBreaks.compactMap { lower.range(of: $0) }.sorted { $0.lowerBound < $1.lowerBound }
        for range in breaks {
            let rest = lower[range.upperBound...]
                .components(separatedBy: CharacterSet.letters.inverted)
            if rest.contains(where: { commandWords.contains($0) }) {
                let head = String(text[..<range.lowerBound])
                    .trimmingCharacters(in: CharacterSet(charactersIn: " ,;"))
                return head + "."
            }
        }
        return text
    }

    static func words(_ text: String) -> Set<String> {
        Set(
            text.lowercased()
                .components(separatedBy: CharacterSet.alphanumerics.inverted)
                .filter { $0.count > 2 })
    }

    static func similarity(_ a: Set<String>, _ b: Set<String>) -> Double {
        let union = a.union(b).count
        return union == 0 ? 1 : Double(a.intersection(b).count) / Double(union)
    }
}

/// Reads a look's frames into a scene the way drive mode wants them: the older frames
/// first, while the camera takes the newest one, then the newest. After the newest frame
/// arrives only it, the question and the answer remain to compute. The frames stay 0.5 s
/// apart, as the model expects.
enum DriveScene {
    struct Read {
        let scene: AlpamayoScene
        /// Oldest first.
        let frames: [CGImage]
        /// When the newest frame was captured.
        let capturedAt: Date
    }

    /// Nil when the camera has no frame (or stops delivering them).
    @MainActor
    static func read(
        engine: AlpamayoQAEngine, camera: LiveCamera, frameCount: Int, options: AlpamayoLookOptions
    ) async throws -> Read? {
        guard let start = camera.newestFrame() else { return nil }
        let older = (0 ..< frameCount - 1).compactMap {
            camera.frame(number: start.number - (frameCount - 2) + $0)?.image
        }
        guard older.count == frameCount - 1 else {
            // Not enough frames held yet: read what there is in one go.
            let frames = camera.recentFrames(frameCount)
            let scene = engine.scene(frames: frames.count, options: options)
            try await engine.read(frames, into: scene)
            return Read(scene: scene, frames: frames, capturedAt: start.capturedAt)
        }
        let scene = engine.scene(frames: frameCount, options: options)
        try await engine.read(older, into: scene)
        guard let newest = await camera.waitForFrame(number: start.number + 1) else { return nil }
        try await engine.read([newest.image], into: scene)
        return Read(scene: scene, frames: older + [newest.image], capturedAt: newest.capturedAt)
    }
}
