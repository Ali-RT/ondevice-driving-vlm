import CoreGraphics
import CoreImage
import Foundation
import MLX
import MLXLMCommon
import MLXVLM

/// Timing of one answer.
public struct AlpamayoQAStats: Sendable {
    public let promptTokens: Int
    public let generatedTokens: Int
    public let promptSeconds: Double
    public let generateSeconds: Double

    public var tokensPerSecond: Double {
        generateSeconds > 0 ? Double(generatedTokens) / generateSeconds : 0
    }
}

public enum AlpamayoQAEvent: Sendable {
    /// The next piece of the answer.
    case text(String)
    /// The answer is complete.
    case finished(AlpamayoQAStats)
}

/// How a look is run: answer length and image size.
public struct AlpamayoLookOptions: Sendable {
    /// The most answer tokens.
    public var maxTokens: Int
    /// Stop at the end of the first sentence (drive mode keeps only that much).
    public var stopAtSentenceEnd: Bool
    /// Image size bounds in pixels; nil uses the checkpoint's own (about 0.2 megapixels).
    public var minPixels: Int?
    public var maxPixels: Int?

    public init(
        maxTokens: Int = 32, stopAtSentenceEnd: Bool = false, minPixels: Int? = nil,
        maxPixels: Int? = nil
    ) {
        self.maxTokens = maxTokens
        self.stopAtSentenceEnd = stopAtSentenceEnd
        self.minPixels = minPixels
        self.maxPixels = maxPixels
    }

    /// The image size bounds the drive-mode evaluation tried, by name. "full" is the
    /// checkpoint's own (320x576 for a 16:9 frame, 180 tokens), "small" 256x480 (120 tokens),
    /// "smaller" 224x416 (91 tokens), "tiny" 192x320 (60 tokens).
    public static let pixelBounds: [String: (min: Int, max: Int)] = [
        "full": (163_840, 196_608),
        "small": (98_304, 131_072),
        "smaller": (65_536, 98_304),
        "tiny": (49_152, 65_536),
    ]
}

/// One complete answer with the probability the model gave each of its tokens.
public struct AlpamayoLook: Sendable {
    /// The answer, with the empty think block removed.
    public let text: String
    /// The answer's tokens (think-block tokens excluded) and the natural-log probability of
    /// each under greedy decoding.
    public let tokens: [Int]
    public let logProbabilities: [Float]
    /// Each token's text, for finding where the first sentence ends.
    public let pieces: [String]
    public let stats: AlpamayoQAStats

    /// Mean log probability of the tokens of the first sentence (up to and including the
    /// first ".", "!", "?" or line break), or of all tokens if there is no such end.
    public var sentenceMeanLogProbability: Float? {
        let span = sentenceSpan
        guard span > 0 else { return nil }
        return logProbabilities.prefix(span).reduce(0, +) / Float(span)
    }

    /// Probability of the first answer token.
    public var firstTokenProbability: Float? {
        logProbabilities.first.map { Float(exp(Double($0))) }
    }

    /// Number of tokens up to the end of the first sentence.
    public var sentenceSpan: Int {
        for (index, piece) in pieces.enumerated() where piece.contains(where: { ".!?\n".contains($0) }) {
            return index + 1
        }
        return pieces.count
    }
}

/// Result of comparing this port with the Python reference on a fixed input.
public struct AlpamayoSelfTestReport: Sendable {
    /// The prompt assembled on device equals the one the converter recorded.
    public let promptMatches: Bool
    /// The checkpoint carries reference tokens, so the model itself was compared.
    public let modelChecked: Bool
    public let matchingTokens: Int
    public let expectedTokens: Int
    public let producedText: String
    public let expectedText: String
    public let passed: Bool
    public let summary: String
}

/// Scene question answering with a converted Alpamayo 2 Edge checkpoint.
///
/// ```swift
/// let engine = try await AlpamayoQAEngine.load(.huggingFace("yourname/Alpamayo2-Edge-QA-MLX-q4"))
/// for try await event in engine.ask("What hazards are visible ahead?", images: [photo]) {
///     if case .text(let piece) = event { print(piece, terminator: "") }
/// }
/// ```
public final class AlpamayoQAEngine: @unchecked Sendable {

    let container: ModelContainer

    private init(container: ModelContainer) {
        self.container = container
    }

    /// Loads the checkpoint. `progress` reports the download, from 0 to 1.
    public static func load(
        _ source: AlpamayoQASource,
        progress: @escaping @Sendable (Double) -> Void = { _ in }
    ) async throws -> AlpamayoQAEngine {
        let container = try await Cosmos3EdgeLoader.load(source, progress: progress)
        return AlpamayoQAEngine(container: container)
    }

    /// Answers a question about one or more images.
    ///
    /// Several images are read as consecutive front-camera frames, oldest first, half a
    /// second apart. Decoding is greedy, as in NVIDIA's reference Q&A code.
    public func ask(
        _ question: String, images: [CGImage], maxTokens: Int = 256
    ) -> AsyncThrowingStream<AlpamayoQAEvent, Error> {
        let input = UserInput(
            prompt: question,
            images: images.map { UserInput.Image.ciImage(CIImage(cgImage: $0)) })
        return run(input, maxTokens: maxTokens)
    }

    /// Asks the model to reason as the driver, with its native driving prompt: the frames
    /// (oldest first, 0.5 s apart), the navigation instruction ("Turn left in 120m") and
    /// 2 s of ego history (see `AlpamayoDriving.historyTokens(poses:)`). Streams the
    /// chain-of-causation sentence; generation ends at the trajectory anchor. Pass the text
    /// through `AlpamayoDriving.reasoning(from:)`.
    public func drive(
        navigation: String, historyTokens: [Int], images: [CGImage], maxTokens: Int = 64
    ) -> AsyncThrowingStream<AlpamayoQAEvent, Error> {
        var input = UserInput(
            prompt: navigation,
            images: images.map { UserInput.Image.ciImage(CIImage(cgImage: $0)) })
        input.additionalContext = [
            AlpamayoDriving.contextKey: AlpamayoDriving.Request(
                navigation: navigation, historyTokens: historyTokens)
        ]
        return run(input, maxTokens: maxTokens)
    }

    /// Answers a question about consecutive frames in one go, recording the probability of
    /// every token. Greedy, like `ask`; drive mode uses it to judge how sure the model is.
    public func look(
        _ question: String, images: [CGImage], options: AlpamayoLookOptions = .init()
    ) async throws -> AlpamayoLook {
        var input = UserInput(
            prompt: question,
            images: images.map { UserInput.Image.ciImage(CIImage(cgImage: $0)) })
        input.processing.minPixels = options.minPixels
        input.processing.maxPixels = options.maxPixels
        return try await runLook(input, options: options)
    }

    /// `drive(navigation:historyTokens:images:)` in one go, with token probabilities. The
    /// text is the raw answer: pass it through `AlpamayoDriving.reasoning(from:)`.
    public func driveLook(
        navigation: String, historyTokens: [Int], images: [CGImage],
        options: AlpamayoLookOptions = .init(maxTokens: 64)
    ) async throws -> AlpamayoLook {
        var input = UserInput(
            prompt: navigation,
            images: images.map { UserInput.Image.ciImage(CIImage(cgImage: $0)) })
        input.additionalContext = [
            AlpamayoDriving.contextKey: AlpamayoDriving.Request(
                navigation: navigation, historyTokens: historyTokens)
        ]
        input.processing.minPixels = options.minPixels
        input.processing.maxPixels = options.maxPixels
        return try await runLook(input, options: options)
    }

    /// Asks a yes/no question about the frames and returns the probability the model gives
    /// "yes" and "no" as the first word of its answer (summed over spellings such as "Yes",
    /// " yes"). One prompt pass, no decoding: about the cost of reading the frames.
    public func yesProbability(
        _ question: String, images: [CGImage], options: AlpamayoLookOptions = .init()
    ) async throws -> (yes: Float, no: Float) {
        var input = UserInput(
            prompt: question,
            images: images.map { UserInput.Image.ciImage(CIImage(cgImage: $0)) })
        input.additionalContext = [Cosmos3EdgeProcessor.answerPrefixKey: "<think></think>"]
        input.processing.minPixels = options.minPixels
        input.processing.maxPixels = options.maxPixels
        let prepared = try await container.prepare(input: input)
        let box = SendableLMInput(input: prepared)
        return try await container.perform { (context: ModelContext) -> (yes: Float, no: Float) in
            try Self.firstWordYesNo(context, input: box.input)
        }
    }

    /// P("yes") and P("no") for the first token after `input`, from its 40 most likely.
    static func firstWordYesNo(
        _ context: ModelContext, input: LMInput, cache: [KVCache]? = nil,
        state: LMOutput.State? = nil
    ) throws -> (yes: Float, no: Float) {
        var iterator = try TokenIterator(
            input: input, model: context.model, cache: cache, state: state,
            parameters: GenerateParameters(maxTokens: 1, temperature: 0, logProbabilities: 40))
        guard iterator.next() != nil,
            let top = iterator.lastLogProbabilities?.materialize().topLogProbabilities
        else { return (0, 0) }
        var yes: Float = 0
        var no: Float = 0
        for entry in top {
            let word = context.tokenizer.decode(tokenIds: [entry.token], skipSpecialTokens: false)
                .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            let probability = Float(exp(Double(entry.logProbability)))
            if word == "yes" { yes += probability }
            if word == "no" { no += probability }
        }
        return (yes, no)
    }

    private func runLook(_ input: UserInput, options: AlpamayoLookOptions) async throws -> AlpamayoLook {
        let prepared = try await container.prepare(input: input)
        let box = SendableLMInput(input: prepared)
        return try await container.perform { (context: ModelContext) -> AlpamayoLook in
            try Self.generateLook(context, input: box.input, options: options)
        }
    }

    static func generateLook(
        _ context: ModelContext, input: LMInput, options: AlpamayoLookOptions,
        cache: [KVCache]? = nil, state: LMOutput.State? = nil, promptTokens: Int? = nil
    ) throws -> AlpamayoLook {
        let tokenizer = context.tokenizer
        var stops = context.configuration.eosTokenIds
        if let eos = tokenizer.eosTokenId { stops.insert(eos) }
        for token in context.configuration.extraEOSTokens {
            if let id = tokenizer.convertTokenToId(token) { stops.insert(id) }
        }
        stops.insert(AlpamayoDriving.futureStartId)
        let think = Set(["<think>", "</think>"].compactMap { tokenizer.convertTokenToId($0) })

        let started = Date.timeIntervalSinceReferenceDate
        var firstAt: TimeInterval?
        var iterator = try TokenIterator(
            input: input, model: context.model, cache: cache, state: state,
            parameters: GenerateParameters(
                maxTokens: options.maxTokens, temperature: 0, logProbabilities: 0))
        var tokens: [Int] = []
        var logProbabilities: [Float] = []
        var pieces: [String] = []
        var generated = 0
        while !Task.isCancelled, let token = iterator.next() {
            if firstAt == nil { firstAt = Date.timeIntervalSinceReferenceDate }
            if stops.contains(token) || token == tokenizer.unknownTokenId { break }
            generated += 1
            // The leading empty think block is not part of the answer.
            if tokens.isEmpty, think.contains(token) { continue }
            let piece = tokenizer.decode(tokenIds: [token], skipSpecialTokens: false)
            if tokens.isEmpty, piece.allSatisfy(\.isWhitespace) { continue }
            tokens.append(token)
            pieces.append(piece)
            let logProbability = iterator.lastLogProbabilities?.materialize().chosen.logProbability
            logProbabilities.append(logProbability ?? 0)
            if options.stopAtSentenceEnd, piece.contains(where: { ".!?\n".contains($0) }) { break }
        }
        if Task.isCancelled { throw CancellationError() }
        let finished = Date.timeIntervalSinceReferenceDate
        let first = firstAt ?? finished
        let text = tokenizer.decode(tokenIds: tokens, skipSpecialTokens: false)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return AlpamayoLook(
            text: text, tokens: tokens, logProbabilities: logProbabilities, pieces: pieces,
            stats: AlpamayoQAStats(
                promptTokens: promptTokens ?? input.text.tokens.size, generatedTokens: generated,
                promptSeconds: first - started, generateSeconds: finished - first))
    }

    private func run(_ input: UserInput, maxTokens: Int) -> AsyncThrowingStream<AlpamayoQAEvent, Error> {
        let container = self.container
        return AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    let prepared = try await container.prepare(input: input)
                    let parameters = GenerateParameters(maxTokens: maxTokens, temperature: 0)
                    let stream = try await container.generate(
                        input: prepared, parameters: parameters)

                    var filter = LeadingThinkFilter()
                    for await item in stream {
                        switch item {
                        case .chunk(let text):
                            if let visible = filter.push(text) {
                                continuation.yield(.text(visible))
                            }
                        case .info(let info):
                            if let rest = filter.finish() {
                                continuation.yield(.text(rest))
                            }
                            continuation.yield(
                                .finished(
                                    AlpamayoQAStats(
                                        promptTokens: info.promptTokenCount,
                                        generatedTokens: info.generationTokenCount,
                                        promptSeconds: info.promptTime,
                                        generateSeconds: info.generateTime)))
                        default:
                            break
                        }
                    }
                    if let rest = filter.finish() {
                        continuation.yield(.text(rest))
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in
                task.cancel()
            }
        }
    }

    /// Runs the fixed self-test input and compares with the Python reference.
    public func selfTest() async throws -> AlpamayoSelfTestReport {
        try await container.perform { (context: ModelContext) -> AlpamayoSelfTestReport in
            try Cosmos3EdgeSelfTest.run(context)
        }
    }
}

/// Carries a prepared input into the model container.
struct SendableLMInput: @unchecked Sendable {
    let input: LMInput
}

/// The model may open its answer with an empty think block. The reference code strips it.
struct LeadingThinkFilter {
    private static let marker = "<think></think>"
    private var buffer = ""
    private var resolved = false

    /// Returns the text that can be shown, if any.
    mutating func push(_ text: String) -> String? {
        if resolved {
            return text
        }
        buffer += text
        let candidate = String(buffer.drop(while: { $0.isWhitespace }))
        if candidate.hasPrefix(Self.marker) {
            resolved = true
            let rest = String(
                candidate.dropFirst(Self.marker.count).drop(while: { $0.isWhitespace }))
            buffer = ""
            return rest.isEmpty ? nil : rest
        }
        if Self.marker.hasPrefix(candidate) {
            // Could still turn into the marker; wait for more text.
            return nil
        }
        resolved = true
        let visible = buffer
        buffer = ""
        return visible
    }

    /// Call when the stream ends: returns anything still held back.
    mutating func finish() -> String? {
        if resolved {
            return nil
        }
        resolved = true
        let rest = buffer
        buffer = ""
        return rest.isEmpty ? nil : rest
    }
}

enum Cosmos3EdgeSelfTest {

    /// The deterministic patch tensor of `selftest_pixels()` in the converter.
    static func pixels(patchCount: Int, patchDim: Int, shift: Int) -> [Float] {
        var values = [Float](repeating: 0, count: patchCount * patchDim)
        for patch in 0 ..< patchCount {
            for element in 0 ..< patchDim {
                let step = (patch * 31 + element * 17 + shift) % 255
                values[patch * patchDim + element] = Float(Double(step) / 127.5 - 1.0)
            }
        }
        return values
    }

    /// Greedy tokens for a prompt and `frames` deterministic frames.
    static func generate(
        _ context: ModelContext, inputIds: [Int], gridH: Int, gridW: Int, frames: Int,
        frameStep: Int, count: Int
    ) throws -> [Int] {
        let configuration = (context.processor as! Cosmos3EdgeProcessor).configuration
        let patchDim = configuration.patchSize * configuration.patchSize * 3
        let patchCount = gridH * gridW
        var values: [Float] = []
        values.reserveCapacity(frames * patchCount * patchDim)
        for frame in 0 ..< frames {
            values += pixels(patchCount: patchCount, patchDim: patchDim, shift: frame * frameStep)
        }
        let pixels = MLXArray(values, [frames * patchCount, patchDim])
        let tokens = MLXArray(inputIds.map { Int32($0) }).expandedDimensions(axis: 0)
        let input = LMInput(
            text: .init(tokens: tokens),
            image: .init(
                pixels: pixels, frames: [THW](repeating: THW(1, gridH, gridW), count: frames)))
        var iterator = try TokenIterator(
            input: input, model: context.model,
            parameters: GenerateParameters(maxTokens: count, temperature: 0))
        var produced: [Int] = []
        while produced.count < count, let token = iterator.next() {
            produced.append(token)
        }
        return produced
    }

    static func matchingPrefix(_ a: [Int], _ b: [Int]) -> Int {
        var matching = 0
        while matching < a.count, matching < b.count, a[matching] == b[matching] {
            matching += 1
        }
        return matching
    }

    static func run(_ context: ModelContext) throws -> AlpamayoSelfTestReport {
        guard let processor = context.processor as? Cosmos3EdgeProcessor,
            let spec = processor.configuration.selfTest,
            spec.grid.count == 3
        else {
            return AlpamayoSelfTestReport(
                promptMatches: false, modelChecked: false, matchingTokens: 0, expectedTokens: 0,
                producedText: "", expectedText: "", passed: false,
                summary: "This checkpoint has no self-test data. Convert it with the script in this repository.")
        }

        let configuration = processor.configuration
        let gridH = spec.grid[1]
        let gridW = spec.grid[2]
        let imageTokens = (gridH * gridW) / (configuration.mergeSize * configuration.mergeSize)

        // 1. The prompt assembled here must equal the one the reference tokenizer produced.
        var promptMatches =
            try processor.promptTokens(question: spec.question, imageTokenCounts: [imageTokens])
            == spec.inputIds
        if let multi = spec.multiframe {
            let counts = [Int](repeating: imageTokens, count: multi.frames)
            let multiPrompt = try processor.promptTokens(
                question: multi.question, imageTokenCounts: counts)
            promptMatches = promptMatches && multiPrompt == multi.inputIds
        }

        guard let expected = spec.expectedTokens, !expected.isEmpty else {
            return AlpamayoSelfTestReport(
                promptMatches: promptMatches, modelChecked: false, matchingTokens: 0,
                expectedTokens: 0, producedText: "", expectedText: "", passed: false,
                summary: promptMatches
                    ? "Prompt matches. The checkpoint has no reference tokens, so the model was not compared."
                    : "The prompt differs from the reference tokenization.")
        }

        // 2. Greedy decoding on deterministic pixels, compared token by token: one frame,
        // then (when the checkpoint has it) several consecutive frames.
        var produced = try generate(
            context, inputIds: spec.inputIds, gridH: gridH, gridW: gridW, frames: 1,
            frameStep: 0, count: expected.count)
        var matching = matchingPrefix(produced, expected)
        var total = expected.count
        var producedText = context.tokenizer.decode(tokenIds: produced, skipSpecialTokens: true)
        var expectedText = spec.expectedText ?? ""
        var frameNote = "1 frame"

        if let multi = spec.multiframe, let multiExpected = multi.expectedTokens,
            !multiExpected.isEmpty
        {
            let multiProduced = try generate(
                context, inputIds: multi.inputIds, gridH: gridH, gridW: gridW,
                frames: multi.frames, frameStep: multi.frameStep, count: multiExpected.count)
            matching += matchingPrefix(multiProduced, multiExpected)
            total += multiExpected.count
            produced += multiProduced
            producedText +=
                " | "
                + context.tokenizer.decode(tokenIds: multiProduced, skipSpecialTokens: true)
            expectedText += " | " + (multi.expectedText ?? "")
            frameNote = "1 frame and \(multi.frames) frames"
        }

        let passed = promptMatches && matching == total
        let summary: String
        if passed {
            summary =
                "Passed: prompt and all \(total) tokens match the Python reference (\(frameNote))."
        } else if !promptMatches {
            summary =
                "The prompt differs from the reference tokenization; \(matching) of \(total) tokens match."
        } else {
            summary =
                "\(matching) of \(total) tokens match the Python reference (\(frameNote)). A late "
                + "mismatch can be rounding; an early one means the port and the reference disagree."
        }
        return AlpamayoSelfTestReport(
            promptMatches: promptMatches, modelChecked: true, matchingTokens: matching,
            expectedTokens: total, producedText: producedText,
            expectedText: expectedText, passed: passed, summary: summary)
    }
}
