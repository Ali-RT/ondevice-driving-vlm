import AVFoundation

/// Speaks drive mode's directions and heads-ups, ducking other audio while it talks.
///
/// Directions always win: a direction interrupts a heads-up, never the other way round.
@MainActor
final class DriveSpeaker: NSObject, AVSpeechSynthesizerDelegate {

    enum Kind {
        case direction
        case headsUp
    }

    private let synthesizer = AVSpeechSynthesizer()
    private var currentKind: Kind?
    /// When the last direction finished or was started, so heads-ups can keep clear of it.
    private(set) var lastDirectionAt: Date = .distantPast

    override init() {
        super.init()
        synthesizer.delegate = self
    }

    var isSpeaking: Bool { synthesizer.isSpeaking }

    // MARK: Voices

    /// UserDefaults key of the chosen voice's identifier; empty means the best installed one.
    static let voiceKey = "driveVoiceIdentifier"

    /// The voice list, read once. `AVSpeechSynthesisVoice.speechVoices()` asks the speech
    /// service and can take hundreds of milliseconds, so it never runs on the main thread
    /// after launch: `preloadVoices()` reads it in the background.
    private static var cachedVoices: [AVSpeechSynthesisVoice]?
    private static var loadingVoices: Task<[AVSpeechSynthesisVoice], Never>?
    /// The voice utterances use, resolved when the choice changes rather than per utterance.
    private static var resolvedVoice: (id: String, voice: AVSpeechSynthesisVoice?)?

    /// Starts reading the voice list in the background (call at launch).
    static func preloadVoices() {
        _ = voicesTask()
    }

    private static func voicesTask() -> Task<[AVSpeechSynthesisVoice], Never> {
        if let loadingVoices { return loadingVoices }
        let task = Task.detached(priority: .utility) { readVoices() }
        loadingVoices = task
        return task
    }

    /// Installed voices for the phone's language, best first. Waits for the background read.
    static func voices() async -> [AVSpeechSynthesisVoice] {
        if let cachedVoices { return cachedVoices }
        let list = await voicesTask().value
        cachedVoices = list
        return list
    }

    /// Installed voices for the phone's language, best first: Premium, then Enhanced, then
    /// the compact default voices that sound robotic.
    nonisolated static func readVoices() -> [AVSpeechSynthesisVoice] {
        let language = AVSpeechSynthesisVoice.currentLanguageCode()
        let prefix = String(language.prefix(2))
        return AVSpeechSynthesisVoice.speechVoices()
            .filter { $0.language.hasPrefix(prefix) && !$0.voiceTraits.contains(.isNoveltyVoice) }
            .sorted { a, b in
                if rank(a) != rank(b) { return rank(a) > rank(b) }
                let aLocal = a.language == language
                let bLocal = b.language == language
                if aLocal != bLocal { return aLocal }
                return a.name < b.name
            }
    }

    nonisolated static func rank(_ voice: AVSpeechSynthesisVoice) -> Int {
        switch voice.quality {
        case .premium: return 2
        case .enhanced: return 1
        default: return 0
        }
    }

    static func qualityName(_ voice: AVSpeechSynthesisVoice) -> String {
        switch voice.quality {
        case .premium: return "Premium"
        case .enhanced: return "Enhanced"
        default: return "Default"
        }
    }

    /// The chosen voice, or the best installed one. Cached until the choice changes.
    static var selectedVoice: AVSpeechSynthesisVoice? {
        let identifier = UserDefaults.standard.string(forKey: voiceKey) ?? ""
        if let resolvedVoice, resolvedVoice.id == identifier { return resolvedVoice.voice }
        var voice: AVSpeechSynthesisVoice?
        if !identifier.isEmpty {
            voice = AVSpeechSynthesisVoice(identifier: identifier)
        }
        if voice == nil {
            // Before the list has loaded, the language's default voice stands in (not cached).
            guard let best = cachedVoices?.first else {
                return AVSpeechSynthesisVoice(language: AVSpeechSynthesisVoice.currentLanguageCode())
            }
            voice = best
        }
        resolvedVoice = (identifier, voice)
        return voice
    }

    /// Speaks a sample direction in the selected voice.
    func preview() {
        speak(
            DriveNavigator.prompt("Turn left onto Main Street", at: 300)
                + ". Heads up: cyclist on the right shoulder.", as: .headsUp)
    }

    /// Called with each direction that is spoken, for the drive log.
    var onDirection: (@MainActor (String) -> Void)?

    func speak(_ text: String, as kind: Kind) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        if synthesizer.isSpeaking {
            switch (kind, currentKind) {
            case (.headsUp, .direction?):
                // Never talk over directions.
                return
            default:
                synthesizer.stopSpeaking(at: .immediate)
            }
        }
        activateSession()
        let utterance = AVSpeechUtterance(string: trimmed)
        utterance.voice = Self.selectedVoice
        utterance.rate = AVSpeechUtteranceDefaultSpeechRate
        currentKind = kind
        if kind == .direction {
            lastDirectionAt = Date()
            onDirection?(trimmed)
        }
        synthesizer.speak(utterance)
    }

    func stop() {
        synthesizer.stopSpeaking(at: .immediate)
        currentKind = nil
        deactivateSession()
    }

    /// The audio session is active, so leaving drive mode only deactivates it when needed:
    /// deactivating is a synchronous call that can block for a moment.
    private var sessionActive = false

    private func activateSession() {
        sessionActive = true
        let session = AVAudioSession.sharedInstance()
        try? session.setCategory(
            .playback, mode: .voicePrompt,
            options: [.duckOthers, .interruptSpokenAudioAndMixWithOthers])
        try? session.setActive(true)
    }

    private func deactivateSession() {
        guard sessionActive else { return }
        sessionActive = false
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    }

    nonisolated func speechSynthesizer(
        _ synthesizer: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance
    ) {
        Task { @MainActor in self.finished() }
    }

    nonisolated func speechSynthesizer(
        _ synthesizer: AVSpeechSynthesizer, didCancel utterance: AVSpeechUtterance
    ) {
        Task { @MainActor in self.finished() }
    }

    private func finished() {
        guard !synthesizer.isSpeaking else { return }
        if currentKind == .direction {
            lastDirectionAt = Date()
        }
        currentKind = nil
        // Lets music and podcasts come back up to full volume.
        deactivateSession()
    }
}
