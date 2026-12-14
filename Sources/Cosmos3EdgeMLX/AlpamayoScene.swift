import CoreGraphics
import Foundation
import MLX
import MLXLMCommon

/// Frames the model has already read, kept so that questions about them skip re-reading.
///
/// A Q&A prompt is the system prompt, the frames, then the question. Everything up to the
/// end of the frames does not depend on the question, so the model's key-value cache at
/// that point can answer several questions: a heads-up look, then its yes/no check, each
/// costs only its own question tokens. Frames can also be read one at a time as they
/// arrive (oldest first), so the older frames are read before the newest one exists.
///
/// ```swift
/// let scene = engine.scene(frames: 2, options: options)
/// try await engine.read([older], into: scene)   // while waiting for the next frame
/// try await engine.read([newest], into: scene)
/// let look = try await engine.look(question, scene: scene, options: options)
/// let check = try await engine.yesProbability(checkQuestion, scene: scene)
/// ```
///
/// The answers equal those of `look(_:images:options:)` and
/// `yesProbability(_:images:options:)` on the same frames and size: the prompt tokens and
/// positions are the same, only computed in pieces.
public final class AlpamayoScene: @unchecked Sendable {
    /// Frames the scene holds when complete.
    public let frameCount: Int
    public let minPixels: Int?
    public let maxPixels: Int?
    /// Frames read so far.
    public fileprivate(set) var framesRead = 0
    /// Prompt tokens read so far (system prompt, labels and image tokens).
    public fileprivate(set) var promptTokens = 0
    /// Seconds spent reading frames, summed over `read` calls.
    public fileprivate(set) var readSeconds: Double = 0

    fileprivate var cache: [KVCache] = []
    fileprivate var state: LMOutput.State?

    public var isComplete: Bool { framesRead == frameCount }

    fileprivate init(frameCount: Int, minPixels: Int?, maxPixels: Int?) {
        self.frameCount = frameCount
        self.minPixels = minPixels
        self.maxPixels = maxPixels
    }

    /// Cache positions held: the end of the frames.
    fileprivate var offset: Int { cache.first?.offset ?? 0 }

    /// Drops whatever a question added after the frames.
    fileprivate func rewind(to offset: Int) {
        for layer in cache {
            let extra = layer.offset - offset
            if extra > 0 { _ = layer.trim(extra) }
        }
    }
}

public enum AlpamayoSceneError: LocalizedError {
    case incomplete(read: Int, of: Int)
    case tooManyFrames(Int)

    public var errorDescription: String? {
        switch self {
        case .incomplete(let read, let total):
            return "The scene has \(read) of its \(total) frames; read the rest first."
        case .tooManyFrames(let total):
            return "The scene holds only \(total) frames."
        }
    }
}

extension AlpamayoQAEngine {

    /// An empty scene of `frames` frames at the image size of `options`.
    public func scene(frames: Int, options: AlpamayoLookOptions = .init()) -> AlpamayoScene {
        AlpamayoScene(frameCount: frames, minPixels: options.minPixels, maxPixels: options.maxPixels)
    }

    /// Reads the next frames of the scene (oldest first) into its cache.
    public func read(_ images: [CGImage], into scene: AlpamayoScene) async throws {
        guard scene.framesRead + images.count <= scene.frameCount else {
            throw AlpamayoSceneError.tooManyFrames(scene.frameCount)
        }
        guard !images.isEmpty else { return }
        let box = SendableImages(images: images)
        try await container.perform { (context: ModelContext) in
            guard let processor = context.processor as? Cosmos3EdgeProcessor else {
                throw Cosmos3EdgeError.unsupportedInput("not a Cosmos 3 Edge checkpoint")
            }
            let started = Date.timeIntervalSinceReferenceDate
            let patches = try processor.framePatches(
                box.images, minPixels: scene.minPixels, maxPixels: scene.maxPixels)
            if scene.cache.isEmpty {
                scene.cache = try context.model.newCache(parameters: nil)
            }
            let merge = processor.configuration.mergeSize * processor.configuration.mergeSize
            for (pixels, grid) in patches {
                let ids = try processor.sceneSegment(
                    index: scene.framesRead, total: scene.frameCount,
                    count: grid.h * grid.w / merge)
                let input = LMInput(
                    text: .init(tokens: MLXArray(ids.map { Int32($0) }).expandedDimensions(axis: 0)),
                    image: .init(pixels: pixels, frames: [grid]))
                switch try context.model.prepare(
                    input, cache: scene.cache, state: scene.state, prefill: PrefillParameters())
                {
                case .logits(let output):
                    scene.state = output.state
                case .tokens:
                    throw Cosmos3EdgeError.unsupportedInput("the model left part of a frame unread")
                }
                eval(scene.cache.flatMap { $0.innerState() })
                scene.framesRead += 1
                scene.promptTokens += ids.count
            }
            scene.readSeconds += Date.timeIntervalSinceReferenceDate - started
        }
    }

    /// `look(_:images:options:)` on a complete scene. Its stats count only the question:
    /// add `scene.promptTokens` and `scene.readSeconds` for the whole look.
    public func look(
        _ question: String, scene: AlpamayoScene, options: AlpamayoLookOptions = .init()
    ) async throws -> AlpamayoLook {
        try await container.perform { (context: ModelContext) -> AlpamayoLook in
            let input = try Self.sceneQuestion(context, scene: scene, question: question, prefix: nil)
            let base = scene.offset
            defer { scene.rewind(to: base) }
            return try Self.generateLook(
                context, input: input, options: options, cache: scene.cache, state: scene.state)
        }
    }

    /// `driveLook(navigation:historyTokens:images:options:)` on a complete scene. The driving
    /// prompt has the same frames part as a Q&A prompt, so the same scene also serves
    /// yes/no checks afterwards.
    public func driveLook(
        navigation: String, historyTokens: [Int], scene: AlpamayoScene,
        options: AlpamayoLookOptions = .init(maxTokens: 64)
    ) async throws -> AlpamayoLook {
        try await container.perform { (context: ModelContext) -> AlpamayoLook in
            guard scene.isComplete else {
                throw AlpamayoSceneError.incomplete(read: scene.framesRead, of: scene.frameCount)
            }
            guard let processor = context.processor as? Cosmos3EdgeProcessor else {
                throw Cosmos3EdgeError.unsupportedInput("not a Cosmos 3 Edge checkpoint")
            }
            let ids = try processor.drivingQuestionTokens(
                AlpamayoDriving.Request(navigation: navigation, historyTokens: historyTokens))
            let input = LMInput(
                text: .init(tokens: MLXArray(ids.map { Int32($0) }).expandedDimensions(axis: 0)))
            let base = scene.offset
            defer { scene.rewind(to: base) }
            return try Self.generateLook(
                context, input: input, options: options, cache: scene.cache, state: scene.state)
        }
    }

    /// `yesProbability(_:images:options:)` on a complete scene: only the question is read.
    public func yesProbability(
        _ question: String, scene: AlpamayoScene
    ) async throws -> (yes: Float, no: Float) {
        try await container.perform { (context: ModelContext) -> (yes: Float, no: Float) in
            let input = try Self.sceneQuestion(
                context, scene: scene, question: question, prefix: "<think></think>")
            let base = scene.offset
            defer { scene.rewind(to: base) }
            return try Self.firstWordYesNo(
                context, input: input, cache: scene.cache, state: scene.state)
        }
    }

    private static func sceneQuestion(
        _ context: ModelContext, scene: AlpamayoScene, question: String, prefix: String?
    ) throws -> LMInput {
        guard scene.isComplete else {
            throw AlpamayoSceneError.incomplete(read: scene.framesRead, of: scene.frameCount)
        }
        guard let processor = context.processor as? Cosmos3EdgeProcessor else {
            throw Cosmos3EdgeError.unsupportedInput("not a Cosmos 3 Edge checkpoint")
        }
        let ids = try processor.sceneQuestionTokens(question, answerPrefix: prefix)
        return LMInput(
            text: .init(tokens: MLXArray(ids.map { Int32($0) }).expandedDimensions(axis: 0)))
    }
}

struct SendableImages: @unchecked Sendable {
    let images: [CGImage]
}
