import CoreGraphics
import CoreLocation
import Cosmos3EdgeMLX
import Foundation

/// One model at a time: the heads-up look and the Shadow driver look share the engine.
@MainActor
final class EngineGate {
    private(set) var busy = false

    /// Waits until the engine is free and takes it. False if the task was cancelled.
    func acquire() async -> Bool {
        while busy {
            if Task.isCancelled { return false }
            try? await Task.sleep(for: .milliseconds(100))
        }
        busy = true
        return true
    }

    func release() {
        busy = false
    }
}

/// The Shadow driver: the model reasons as if it were driving, with its native driving
/// prompt (frames, 2 s of ego history, the navigation instruction), on the same schedule as
/// the directions. Advice only: shown on screen and logged, never spoken.
@MainActor
final class DriveShadow: ObservableObject {

    static let enabledKey = "driveShadowEnabled"
    /// Seconds between looks when no direction is spoken.
    static let interval: TimeInterval = 8
    /// The panel greys out once the latest look's frame is older than this.
    static let staleAfter: TimeInterval = 6
    static let maxTokens = 64

    @Published var enabled: Bool {
        didSet { UserDefaults.standard.set(enabled, forKey: Self.enabledKey) }
    }
    @Published private(set) var isRunning = false
    @Published private(set) var looks = 0
    /// The reasoning as shown: "<NOMINAL>" becomes a plain sentence.
    @Published private(set) var lastShown = ""
    /// When the newest frame of the latest look was captured.
    @Published private(set) var lastFrameAt: Date?
    /// The navigation instruction the model was given.
    @Published private(set) var lastNavigation = ""
    @Published private(set) var lastSync: ShadowSync.Result?
    /// The latest reasoning is shown as unsure, and why.
    @Published private(set) var lastUnsure: String?
    @Published private(set) var status = ""

    private var task: Task<Void, Never>?
    private var pending: String?
    private var lastLookAt = Date.distantPast

    init() {
        enabled = UserDefaults.standard.object(forKey: Self.enabledKey) as? Bool ?? true
    }

    /// Asks for a look as soon as the engine is free, e.g. when a direction is spoken.
    func trigger(_ reason: String) {
        guard isRunning, enabled else { return }
        pending = reason
    }

    func start(
        engine: AlpamayoQAEngine, gate: EngineGate, camera: LiveCamera, navigator: DriveNavigator,
        track: DriveTrack, log: DriveLog
    ) {
        stop()
        isRunning = true
        status = "Shadow driver starting"
        lastLookAt = Date()  // first timed look after one interval; directions trigger sooner
        task = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(250))
                guard let self, !Task.isCancelled else { return }
                guard self.enabled else {
                    self.status = "Shadow driver off"
                    continue
                }
                let reason: String
                if let pending = self.pending {
                    reason = pending
                } else if Date().timeIntervalSince(self.lastLookAt) >= Self.interval {
                    reason = "timer"
                } else {
                    continue
                }
                self.pending = nil
                await self.look(
                    reason: reason, engine: engine, gate: gate, camera: camera,
                    navigator: navigator, track: track, log: log)
                self.lastLookAt = Date()
            }
        }
    }

    func stop() {
        task?.cancel()
        task = nil
        isRunning = false
        pending = nil
        looks = 0
        lastShown = ""
        lastFrameAt = nil
        lastNavigation = ""
        lastSync = nil
        lastUnsure = nil
        status = ""
    }

    private func look(
        reason: String, engine: AlpamayoQAEngine, gate: EngineGate, camera: LiveCamera,
        navigator: DriveNavigator, track: DriveTrack, log: DriveLog
    ) async {
        if ProcessInfo.processInfo.thermalState.rawValue
            >= ProcessInfo.ThermalState.serious.rawValue
        {
            status = "Paused: the phone is too warm"
            return
        }
        guard await gate.acquire() else { return }
        defer { gate.release() }

        guard camera.newestFrame() != nil else {
            status = "Waiting for the camera"
            return
        }
        var frames: [CGImage] = []
        var capturedAt = Date()
        let navigation = ShadowNavigation.modelText(navigator: navigator)
        let direction = navigator.nextInstruction
        let history = AlpamayoDriving.historyTokens(poses: track.egoHistory())
        status = "Shadow driver thinking ..."

        let bounds = AlpamayoLookOptions.pixelBounds[DriveTuning.shadowSize]!
        let options = AlpamayoLookOptions(
            maxTokens: Self.maxTokens, minPixels: bounds.min, maxPixels: bounds.max)
        var answer: AlpamayoLook?
        var failure: String?
        var unsure: ShadowUnsure?
        do {
            // The older frames are read while the camera takes the newest; the yes/no check
            // then reuses all four frames (see AlpamayoScene).
            guard
                let read = try await DriveScene.read(
                    engine: engine, camera: camera, frameCount: DriveTuning.shadowFrames,
                    options: options)
            else {
                status = "Waiting for the camera"
                return
            }
            frames = read.frames
            capturedAt = read.capturedAt
            let look = try await engine.driveLook(
                navigation: navigation, historyTokens: history, scene: read.scene, options: options)
            answer = look
            unsure = try await ShadowUnsure.judge(look, engine: engine, scene: read.scene)
        } catch is CancellationError {
            return
        } catch {
            failure = error.localizedDescription
        }
        guard !Task.isCancelled else { return }

        let age = Date().timeIntervalSince(capturedAt)
        let reasoning =
            failure.map { "Error: \($0)" } ?? AlpamayoDriving.reasoning(from: answer?.text ?? "")
        let sync = failure == nil ? ShadowSync.check(navigation: navigation, reasoning: reasoning) : nil
        looks += 1
        lastShown = ShadowSync.display(reasoning)
        lastFrameAt = capturedAt
        lastNavigation = navigation
        lastSync = sync
        lastUnsure = unsure?.isUnsure == true ? unsure?.summary : nil
        status = String(format: "Look %d ready %.1f s after the frame", looks, age)

        var entry = DriveLogEntry(
            time: Date(), kind: .shadow, route: navigation, text: reasoning,
            latency: age, tokensPerSecond: answer?.stats.tokensPerSecond)
        entry.direction = direction.isEmpty ? nil : direction
        entry.trigger = reason
        entry.sync = sync?.label
        entry.ignoresDirection = sync?.ignoresDirection
        entry.confidence = unsure?.confidence.map(Double.init)
        entry.category = unsure?.category?.rawValue
        entry.checkYes = unsure?.yes.map(Double.init)
        entry.confirmation = unsure?.summary
        entry.unsure = unsure?.isUnsure
        entry.setting = DriveTuning.describe(frames: frames.count, bounds: bounds)
        log.add(entry, location: navigator.currentLocation, frame: frames.last)
    }
}

/// Whether a Shadow driver sentence is shown as "unsure": the model was guessing (low token
/// confidence), or it claims a traffic light or a road user that a yes/no question about the
/// same frames does not confirm. On the replayed drives the model said "The traffic light
/// has turned green" with high confidence while the phone filmed the dashboard, so
/// confidence alone does not catch these stock phrases.
struct ShadowUnsure: Sendable {
    var confidence: Float?
    var category: HeadsUpCategory?
    var yes: Float?
    var isUnsure: Bool
    var summary: String

    /// `scene` holds the look's frames, already read: the check asks about them.
    static func judge(
        _ look: AlpamayoLook, engine: AlpamayoQAEngine, scene: AlpamayoScene
    ) async throws -> ShadowUnsure {
        let reasoning = AlpamayoDriving.reasoning(from: look.text)
        let confidence = look.sentenceMeanLogProbability
        // "<NOMINAL>": nothing to reason about, nothing to doubt.
        if reasoning.isEmpty || reasoning.hasPrefix("<N") {
            return ShadowUnsure(
                confidence: confidence, category: nil, yes: nil, isUnsure: false,
                summary: "nothing unusual")
        }
        let category = HeadsUpCategory.ofReasoning(reasoning)
        var yes: Float?
        if let category {
            yes = try await engine.yesProbability(category.checkQuestion, scene: scene).yes
        }
        var reasons: [String] = []
        if let confidence, confidence < DriveTuning.shadowMinConfidence {
            reasons.append(String(format: "low confidence %.2f", confidence))
        }
        if let category, let yes, yes < DriveTuning.shadowCheckThreshold {
            reasons.append(String(format: "%@ not confirmed (yes %.2f)", category.rawValue, yes))
        }
        var summary: String
        if reasons.isEmpty {
            summary = confidence.map { String(format: "confidence %.2f", $0) } ?? "confident"
            if let category, let yes {
                summary += String(format: ", %@ confirmed (yes %.2f)", category.rawValue, yes)
            }
        } else {
            summary = "unsure: " + reasons.joined(separator: ", ")
        }
        return ShadowUnsure(
            confidence: confidence, category: category, yes: yes, isUnsure: !reasons.isEmpty,
            summary: summary)
    }
}

/// The navigation instruction in the form the model was trained on ("Turn left in 120m"),
/// counted down from the live distance to the next maneuver.
@MainActor
enum ShadowNavigation {

    static func modelText(navigator: DriveNavigator) -> String {
        if navigator.state == .arrived { return "Stop" }
        guard navigator.state == .navigating else { return "Continue straight" }
        let instruction = navigator.nextInstruction
        if instruction.hasPrefix("Arriving at") {
            if let distance = navigator.distanceToManeuver, distance < 60 { return "Pull over" }
            return "Continue straight"
        }
        return modelText(instruction: instruction, distance: navigator.distanceToManeuver)
    }

    static func modelText(instruction: String, distance: Double?) -> String {
        let lower = instruction.lowercased()
        let side = lower.contains("left") ? "left" : lower.contains("right") ? "right" : nil
        let verb: String
        if lower.contains("u-turn") {
            verb = "Make a U-turn"
        } else if let side {
            let keep = ["keep", "bear", "exit", "merge", "ramp", "fork"].contains { lower.contains($0) }
            verb = keep ? "Keep \(side)" : "Turn \(side)"
        } else {
            return "Continue straight"
        }
        guard let distance, distance > 20 else { return verb }
        if distance > 1000 { return "Continue straight" }
        return "\(verb) in \(Int((distance / 10).rounded()) * 10)m"
    }
}

/// Checks the reasoning text against the direction, from the words alone: the direction
/// says turn left soon, and the model reasons about turning right or going straight.
enum ShadowSync {

    struct Result: Equatable, Sendable {
        var label: String
        /// True: the model ignores the direction. False: it agrees. Nil: can't tell.
        var ignoresDirection: Bool?
    }

    /// A turn this close (metres) is due now; farther, going straight is expected.
    static let dueDistance = 60

    static func display(_ reasoning: String) -> String {
        let trimmed = reasoning.trimmingCharacters(in: .whitespacesAndNewlines)
        // "<NOMINAL>", or a garbled start of it ("<N1000, as ..."): nothing needs reasoning.
        if trimmed.isEmpty || trimmed.hasPrefix("<N") {
            return "Carry on as normal (nothing unusual)."
        }
        return trimmed
    }

    enum Says: Equatable { case left, right, straight, stop, unknown }

    static func says(_ reasoning: String) -> Says {
        let r = reasoning.lowercased()
        let left = ["turn left", "left turn", "steer left", "turning left", "merge left", "keep left"]
            .contains { r.contains($0) }
        let right = ["turn right", "right turn", "steer right", "turning right", "merge right", "keep right"]
            .contains { r.contains($0) }
        if left != right { return left ? .left : .right }
        if left && right { return .unknown }
        if ["straight", "continue forward", "keep going"].contains(where: { r.contains($0) }) {
            return .straight
        }
        if ["stop", "remain stationary", "remain stopped", "wait", "yield"].contains(where: { r.contains($0) }) {
            return .stop
        }
        return .unknown
    }

    static func check(navigation: String, reasoning: String) -> Result {
        let shown = reasoning.trimmingCharacters(in: .whitespacesAndNewlines)
        if shown.isEmpty || shown.hasPrefix("<N") {
            return Result(label: "nothing unusual: follows the route", ignoresDirection: nil)
        }
        let said = says(shown)
        let nav = navigation.lowercased()
        let side: String? = nav.contains("left") ? "left" : nav.contains("right") ? "right" : nil
        let distance = nav.range(of: #"in (\d+)m"#, options: .regularExpression)
            .flatMap { Int(nav[$0].filter(\.isNumber)) }
        if let side, nav.hasPrefix("turn") || nav.hasPrefix("keep") {
            let due = distance == nil || distance! <= dueDistance
            let other = side == "left" ? Says.right : Says.left
            let same = side == "left" ? Says.left : Says.right
            if said == same {
                return Result(label: due ? "agrees: turn \(side)" : "agrees: preparing to turn \(side)", ignoresDirection: false)
            }
            if said == other {
                return Result(label: "model ignores direction: says \(side == "left" ? "right" : "left"), direction says \(side)", ignoresDirection: true)
            }
            switch said {
            case .straight where due:
                return Result(label: "model ignores direction: says straight, direction says turn \(side)", ignoresDirection: true)
            case .straight:
                return Result(label: "agrees: straight until the \(side) turn", ignoresDirection: false)
            case .stop:
                return Result(label: "stopping or waiting", ignoresDirection: nil)
            default:
                return Result(label: "no turn mentioned", ignoresDirection: nil)
            }
        }
        if nav.hasPrefix("continue straight") {
            switch said {
            case .left, .right:
                return Result(label: "model ignores direction: says turn \(said == .left ? "left" : "right"), route goes straight", ignoresDirection: true)
            case .straight:
                return Result(label: "agrees: straight", ignoresDirection: false)
            case .stop:
                return Result(label: "stopping or waiting", ignoresDirection: nil)
            default:
                return Result(label: "no direction mentioned", ignoresDirection: nil)
            }
        }
        return Result(label: "can't tell from the text", ignoresDirection: nil)
    }
}
