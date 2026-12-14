import CoreGraphics
import CoreImage
import Foundation
import MLX
import MLXLMCommon
import MLXVLM

// MARK: - Configuration

/// Image and prompt settings, read from `preprocessor_config.json`.
public struct Cosmos3EdgeProcessorConfiguration: Decodable, Sendable {

    /// The Q&A prompt, tokenized ahead of time by the converter with the reference
    /// tokenizer. Only the question text is tokenized on device.
    public struct QAPrompt: Decodable, Sendable {
        public let maxImages: Int
        public let imageTokenId: Int
        /// Tokens up to the first image; index = number of images - 1.
        public let firstIds: [[Int]]
        /// Tokens between two images; index = how many frames back the following image is.
        public let betweenIds: [[Int]]
        public let questionPrefixIds: [Int]
        public let questionPrefixText: String
        public let questionSuffixText: String
        public let tailIds: [Int]

        enum CodingKeys: String, CodingKey {
            case maxImages = "max_images"
            case imageTokenId = "image_token_id"
            case firstIds = "first_ids"
            case betweenIds = "between_ids"
            case questionPrefixIds = "question_prefix_ids"
            case questionPrefixText = "question_prefix_text"
            case questionSuffixText = "question_suffix_text"
            case tailIds = "tail_ids"
        }
    }

    /// A fixed input with the tokens the Python reference generates for it.
    public struct SelfTest: Decodable, Sendable {
        public let grid: [Int]
        public let question: String
        public let inputIds: [Int]
        public let expectedTokens: [Int]?
        public let expectedText: String?
        /// The same check with several consecutive frames, as the live camera sends them.
        public let multiframe: MultiFrame?

        enum CodingKeys: String, CodingKey {
            case grid
            case question
            case inputIds = "input_ids"
            case expectedTokens = "expected_tokens"
            case expectedText = "expected_text"
            case multiframe
        }
    }

    public struct MultiFrame: Decodable, Sendable {
        public let question: String
        public let frames: Int
        /// Frame `f` shifts the deterministic pattern by `f * frameStep`.
        public let frameStep: Int
        public let inputIds: [Int]
        public let expectedTokens: [Int]?
        public let expectedText: String?

        enum CodingKeys: String, CodingKey {
            case question
            case frames
            case frameStep = "frame_step"
            case inputIds = "input_ids"
            case expectedTokens = "expected_tokens"
            case expectedText = "expected_text"
        }
    }

    public var imageMean: [Float] = [0.5, 0.5, 0.5]
    public var imageStd: [Float] = [0.5, 0.5, 0.5]
    public var patchSize = 16
    public var mergeSize = 2
    public var minPixels = 163_840
    public var maxPixels = 196_608
    public var qaPrompt: QAPrompt?
    public var selfTest: SelfTest?

    public init() {}

    private struct Size: Decodable {
        let shortestEdge: Int?
        let longestEdge: Int?

        enum CodingKeys: String, CodingKey {
            case shortestEdge = "shortest_edge"
            case longestEdge = "longest_edge"
        }
    }

    enum CodingKeys: String, CodingKey {
        case imageMean = "image_mean"
        case imageStd = "image_std"
        case patchSize = "patch_size"
        case mergeSize = "merge_size"
        case minPixels = "min_pixels"
        case maxPixels = "max_pixels"
        case size
        case imageProcessor = "image_processor"
        case qaPrompt = "qa_prompt"
        case selfTest = "selftest"
    }

    public init(from decoder: Decoder) throws {
        let root = try decoder.container(keyedBy: CodingKeys.self)
        try read(root)
        // Checkpoints saved by Python tooling nest the image settings.
        if root.contains(.imageProcessor) {
            try read(try root.nestedContainer(keyedBy: CodingKeys.self, forKey: .imageProcessor))
        }
        qaPrompt = try root.decodeIfPresent(QAPrompt.self, forKey: .qaPrompt)
        selfTest = try root.decodeIfPresent(SelfTest.self, forKey: .selfTest)
    }

    private mutating func read(_ values: KeyedDecodingContainer<CodingKeys>) throws {
        if let mean = try values.decodeIfPresent([Float].self, forKey: .imageMean), mean.count == 3 {
            imageMean = mean
        }
        if let std = try values.decodeIfPresent([Float].self, forKey: .imageStd), std.count == 3 {
            imageStd = std
        }
        patchSize = try values.decodeIfPresent(Int.self, forKey: .patchSize) ?? patchSize
        mergeSize = try values.decodeIfPresent(Int.self, forKey: .mergeSize) ?? mergeSize
        let size = try values.decodeIfPresent(Size.self, forKey: .size)
        minPixels =
            try values.decodeIfPresent(Int.self, forKey: .minPixels)
            ?? size?.shortestEdge ?? minPixels
        maxPixels =
            try values.decodeIfPresent(Int.self, forKey: .maxPixels)
            ?? size?.longestEdge ?? maxPixels
    }
}

// MARK: - Image preprocessing

enum Cosmos3EdgeImage {

    /// Target size: multiples of `factor` with an area between the pixel bounds.
    static func smartResize(
        height: Int, width: Int, factor: Int, minPixels: Int, maxPixels: Int
    ) throws -> (height: Int, width: Int) {
        guard height > 0, width > 0 else {
            throw Cosmos3EdgeError.imageProcessing("the image is empty")
        }
        var height = Double(height)
        var width = Double(width)
        let factor = Double(factor)
        if height < factor || width < factor {
            let scale = max(factor / height, factor / width)
            height = (height * scale).rounded(.towardZero)
            width = (width * scale).rounded(.towardZero)
        }
        guard max(height, width) / min(height, width) <= 200 else {
            throw Cosmos3EdgeError.imageProcessing("the image is too elongated")
        }
        var targetHeight = (height / factor).rounded(.toNearestOrEven) * factor
        var targetWidth = (width / factor).rounded(.toNearestOrEven) * factor
        if targetHeight * targetWidth > Double(maxPixels) {
            let beta = (height * width / Double(maxPixels)).squareRoot()
            targetHeight = max(factor, (height / beta / factor).rounded(.down) * factor)
            targetWidth = max(factor, (width / beta / factor).rounded(.down) * factor)
        } else if targetHeight * targetWidth < Double(minPixels) {
            let beta = (Double(minPixels) / (height * width)).squareRoot()
            targetHeight = (height * beta / factor).rounded(.up) * factor
            targetWidth = (width * beta / factor).rounded(.up) * factor
        }
        return (Int(targetHeight), Int(targetWidth))
    }

    static func cgImage(from image: CIImage) throws -> CGImage {
        let extent = image.extent
        guard !extent.isInfinite, !extent.isEmpty,
            let rendered = CIContext().createCGImage(image, from: extent)
        else {
            throw Cosmos3EdgeError.imageProcessing("could not render the image")
        }
        return rendered
    }

    /// Resizes, normalizes and cuts an image into patches.
    ///
    /// Returns `(gridH * gridW, patch * patch * 3)` values. Patches are ordered by 2x2
    /// block (block row, block column, then the row and column inside the block); values
    /// inside a patch are ordered row, column, channel.
    static func patches(
        from image: CGImage,
        configuration: Cosmos3EdgeProcessorConfiguration,
        minPixels: Int,
        maxPixels: Int
    ) throws -> (pixels: MLXArray, grid: THW) {
        let patch = configuration.patchSize
        let merge = configuration.mergeSize
        let target = try smartResize(
            height: image.height, width: image.width, factor: patch * merge,
            minPixels: minPixels, maxPixels: maxPixels)
        let width = target.width
        let height = target.height

        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        guard
            let context = CGContext(
                data: nil, width: width, height: height, bitsPerComponent: 8,
                bytesPerRow: width * 4, space: colorSpace,
                bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
        else {
            throw Cosmos3EdgeError.imageProcessing("could not create a drawing context")
        }
        context.interpolationQuality = .high
        context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        guard let data = context.data else {
            throw Cosmos3EdgeError.imageProcessing("could not read the resized image")
        }
        let bytesPerRow = context.bytesPerRow
        let bytes = data.bindMemory(to: UInt8.self, capacity: bytesPerRow * height)

        let gridH = height / patch
        let gridW = width / patch
        let patchDim = patch * patch * 3
        let mean = configuration.imageMean
        let std = configuration.imageStd
        let rescale: Float = 1.0 / 255.0

        var values = [Float](repeating: 0, count: gridH * gridW * patchDim)
        var cursor = 0
        for blockRow in 0 ..< (gridH / merge) {
            for blockColumn in 0 ..< (gridW / merge) {
                for innerRow in 0 ..< merge {
                    for innerColumn in 0 ..< merge {
                        let top = (blockRow * merge + innerRow) * patch
                        let left = (blockColumn * merge + innerColumn) * patch
                        for y in 0 ..< patch {
                            let rowStart = (top + y) * bytesPerRow
                            for x in 0 ..< patch {
                                let pixel = rowStart + (left + x) * 4
                                for channel in 0 ..< 3 {
                                    let value = Float(bytes[pixel + channel]) * rescale
                                    values[cursor] = (value - mean[channel]) / std[channel]
                                    cursor += 1
                                }
                            }
                        }
                    }
                }
            }
        }
        return (MLXArray(values, [gridH * gridW, patchDim]), THW(1, gridH, gridW))
    }
}

// MARK: - Processor

/// Turns a question and one or more images into model input.
///
/// Several images are treated as consecutive front-camera frames, oldest first, half a
/// second apart.
public struct Cosmos3EdgeProcessor: UserInputProcessor {

    public let configuration: Cosmos3EdgeProcessorConfiguration
    private let tokenizer: any Tokenizer

    public init(_ configuration: Cosmos3EdgeProcessorConfiguration, tokenizer: any Tokenizer) {
        self.configuration = configuration
        self.tokenizer = tokenizer
    }

    public func prepare(input: UserInput) async throws -> LMInput {
        guard !input.images.isEmpty else {
            throw VLMError.imageRequired
        }
        guard input.videos.isEmpty else {
            throw Cosmos3EdgeError.unsupportedInput("video input is not supported; pass frames as images")
        }

        var patchArrays: [MLXArray] = []
        var grids: [THW] = []
        for image in input.images {
            let rendered = try Cosmos3EdgeImage.cgImage(from: try image.asCIImage())
            let result = try Cosmos3EdgeImage.patches(
                from: rendered,
                configuration: configuration,
                minPixels: input.processing.minPixels ?? configuration.minPixels,
                maxPixels: input.processing.maxPixels ?? configuration.maxPixels)
            patchArrays.append(result.pixels)
            grids.append(result.grid)
        }

        let tokensPerMerge = configuration.mergeSize * configuration.mergeSize
        let counts = grids.map { ($0.h * $0.w) / tokensPerMerge }
        let ids: [Int]
        if let driving = input.additionalContext?[AlpamayoDriving.contextKey] as? AlpamayoDriving.Request {
            ids = try drivingPromptTokens(driving, imageTokenCounts: counts)
        } else {
            ids = try promptTokens(question: Self.question(in: input), imageTokenCounts: counts)
                + answerPrefix(input)
        }

        let tokens = MLXArray(ids.map { Int32($0) }).expandedDimensions(axis: 0)
        let pixels = patchArrays.count == 1 ? patchArrays[0] : concatenated(patchArrays, axis: 0)
        return LMInput(
            text: .init(tokens: tokens),
            image: .init(pixels: pixels, frames: grids))
    }

    /// Context key: text appended after the prompt, as the start of the model's answer.
    static let answerPrefixKey = "alpamayo_answer_prefix"

    private func answerPrefix(_ input: UserInput) -> [Int] {
        guard let prefix = input.additionalContext?[Self.answerPrefixKey] as? String, !prefix.isEmpty
        else { return [] }
        return tokenizer.encode(text: prefix, addSpecialTokens: false)
    }

    /// The full prompt for a question about images that take `imageTokenCounts` tokens each.
    public func promptTokens(question: String, imageTokenCounts counts: [Int]) throws -> [Int] {
        let question = question.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !question.isEmpty else {
            throw Cosmos3EdgeError.prompt("the question is empty")
        }
        guard !counts.isEmpty else {
            throw Cosmos3EdgeError.prompt("at least one image is required")
        }
        if let prompt = configuration.qaPrompt {
            return try assemble(prompt, question: question, counts: counts)
        }
        return try renderTemplate(question: question, counts: counts)
    }

    // MARK: Scenes (a prompt split at the end of its frames)

    /// Resizes and patches frames for the vision tower.
    func framePatches(
        _ images: [CGImage], minPixels: Int?, maxPixels: Int?
    ) throws -> [(pixels: MLXArray, grid: THW)] {
        // The same Core Image round trip as `prepare(input:)`, so pixels match exactly.
        try images.map {
            try Cosmos3EdgeImage.patches(
                from: try Cosmos3EdgeImage.cgImage(from: CIImage(cgImage: $0)),
                configuration: configuration,
                minPixels: minPixels ?? configuration.minPixels,
                maxPixels: maxPixels ?? configuration.maxPixels)
        }
    }

    /// The prompt tokens for frame `index` of a scene of `total` frames: the text before
    /// the frame (the system prompt and "Front camera:" for the first, the frame's time
    /// label for the others), then its `count` placeholders. Joined in order, the segments
    /// equal the start of `promptTokens(question:imageTokenCounts:)`.
    func sceneSegment(index: Int, total: Int, count: Int) throws -> [Int] {
        guard let prompt = configuration.qaPrompt else {
            throw Cosmos3EdgeError.prompt("this checkpoint has no pre-tokenized prompt")
        }
        guard total >= 1, total <= prompt.maxImages, total <= prompt.firstIds.count,
            total - 1 <= prompt.betweenIds.count, index >= 0, index < total
        else {
            throw Cosmos3EdgeError.prompt("at most \(prompt.maxImages) images are supported")
        }
        var ids = index == 0 ? prompt.firstIds[total - 1] : prompt.betweenIds[total - 1 - index]
        ids.append(contentsOf: [Int](repeating: prompt.imageTokenId, count: count))
        return ids
    }

    /// The tokens that follow a scene's frames for a question: the rest of
    /// `promptTokens(question:imageTokenCounts:)`, then `answerPrefix` if given.
    func sceneQuestionTokens(_ question: String, answerPrefix: String? = nil) throws -> [Int] {
        guard let prompt = configuration.qaPrompt else {
            throw Cosmos3EdgeError.prompt("this checkpoint has no pre-tokenized prompt")
        }
        let question = question.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !question.isEmpty else {
            throw Cosmos3EdgeError.prompt("the question is empty")
        }
        var ids = prompt.questionPrefixIds
        let text = prompt.questionPrefixText + question + prompt.questionSuffixText
        ids.append(contentsOf: tokenizer.encode(text: text, addSpecialTokens: false))
        ids.append(contentsOf: prompt.tailIds)
        if let answerPrefix, !answerPrefix.isEmpty {
            ids.append(contentsOf: tokenizer.encode(text: answerPrefix, addSpecialTokens: false))
        }
        return ids
    }

    /// The model's native driving prompt: the frames, the ego-history trajectory tokens, the
    /// navigation instruction and the chain-of-causation task, ending in an empty think block.
    /// Built from the same pre-tokenized pieces as the Q&A prompt; the piecewise tokens equal
    /// a whole-prompt tokenization (checked against the reference tokenizer).
    public func drivingPromptTokens(
        _ request: AlpamayoDriving.Request, imageTokenCounts counts: [Int]
    ) throws -> [Int] {
        guard let prompt = configuration.qaPrompt else {
            throw Cosmos3EdgeError.prompt("this checkpoint has no pre-tokenized prompt")
        }
        guard request.historyTokens.count == AlpamayoDriving.historyTokenCount else {
            throw Cosmos3EdgeError.prompt(
                "ego history must be \(AlpamayoDriving.historyTokenCount) tokens")
        }
        let images = counts.count
        guard images >= 1, images <= prompt.maxImages, images <= prompt.firstIds.count,
            images - 1 <= prompt.betweenIds.count
        else {
            throw Cosmos3EdgeError.prompt("at most \(prompt.maxImages) images are supported")
        }
        var ids = prompt.firstIds[images - 1]
        ids.append(contentsOf: [Int](repeating: prompt.imageTokenId, count: counts[0]))
        if images > 1 {
            for index in 1 ..< images {
                ids.append(contentsOf: prompt.betweenIds[images - 1 - index])
                ids.append(contentsOf: [Int](repeating: prompt.imageTokenId, count: counts[index]))
            }
        }
        ids.append(contentsOf: try drivingQuestionTokens(request))
        return ids
    }

    /// The part of the driving prompt after the frames: ego history, navigation, the task
    /// and the empty think block.
    func drivingQuestionTokens(_ request: AlpamayoDriving.Request) throws -> [Int] {
        guard let prompt = configuration.qaPrompt else {
            throw Cosmos3EdgeError.prompt("this checkpoint has no pre-tokenized prompt")
        }
        guard request.historyTokens.count == AlpamayoDriving.historyTokenCount else {
            throw Cosmos3EdgeError.prompt(
                "ego history must be \(AlpamayoDriving.historyTokenCount) tokens")
        }
        var ids = prompt.questionPrefixIds
        ids.append(contentsOf: tokenizer.encode(text: "\n", addSpecialTokens: false))
        ids.append(AlpamayoDriving.historyStartId)
        ids.append(contentsOf: request.historyTokens)
        ids.append(AlpamayoDriving.historyEndId)
        let navigation = request.navigation.trimmingCharacters(in: .whitespacesAndNewlines)
        let text =
            "\nNavigation input is: \(navigation.isEmpty ? "Continue straight" : navigation)\n"
            + AlpamayoDriving.task
        ids.append(contentsOf: tokenizer.encode(text: text, addSpecialTokens: false))
        ids.append(contentsOf: prompt.tailIds)
        ids.append(contentsOf: tokenizer.encode(text: "<think></think>", addSpecialTokens: false))
        return ids
    }

    /// Joins the converter's pre-tokenized pieces around the image placeholders and the
    /// question. Mirrors `assemble_prompt_ids` in the converter.
    private func assemble(
        _ prompt: Cosmos3EdgeProcessorConfiguration.QAPrompt, question: String, counts: [Int]
    ) throws -> [Int] {
        let images = counts.count
        guard images <= prompt.maxImages, images <= prompt.firstIds.count,
            images - 1 <= prompt.betweenIds.count
        else {
            throw Cosmos3EdgeError.prompt("at most \(prompt.maxImages) images are supported")
        }
        var ids = prompt.firstIds[images - 1]
        ids.append(contentsOf: [Int](repeating: prompt.imageTokenId, count: counts[0]))
        if images > 1 {
            for index in 1 ..< images {
                ids.append(contentsOf: prompt.betweenIds[images - 1 - index])
                ids.append(contentsOf: [Int](repeating: prompt.imageTokenId, count: counts[index]))
            }
        }
        ids.append(contentsOf: prompt.questionPrefixIds)
        let text = prompt.questionPrefixText + question + prompt.questionSuffixText
        ids.append(contentsOf: tokenizer.encode(text: text, addSpecialTokens: false))
        ids.append(contentsOf: prompt.tailIds)
        return ids
    }

    /// Fallback for checkpoints without a pre-tokenized prompt: render the chat template.
    private func renderTemplate(question: String, counts: [Int]) throws -> [Int] {
        guard let imageTokenId = tokenizer.convertTokenToId("<|image_pad|>") else {
            throw Cosmos3EdgeError.prompt("the tokenizer has no image placeholder token")
        }
        var content: [[String: any Sendable]] = [["type": "text", "text": "Front camera: "]]
        for index in 0 ..< counts.count {
            let framesBack = counts.count - 1 - index
            let label =
                framesBack == 0
                ? "<t=0.0s>" : String(format: "<t=-%.1fs>", Double(framesBack) * 0.5)
            content.append(["type": "text", "text": label])
            content.append(["type": "image"])
        }
        content.append(["type": "text", "text": "\n"])
        content.append(["type": "text", "text": question])
        let system: [[String: any Sendable]] = [
            [
                "type": "text",
                "text": "You are a driving assistant that generates safe and accurate actions.",
            ]
        ]
        let messages: [[String: any Sendable]] = [
            ["role": "system", "content": system],
            ["role": "user", "content": content],
        ]
        var rendered = try tokenizer.applyChatTemplate(
            messages: messages, tools: nil, additionalContext: ["enable_thinking": false])

        // Scene Q&A omits the empty think block the driving prompt ends with.
        let closedThinking = tokenizer.encode(text: "<think></think>", addSpecialTokens: false)
        if !closedThinking.isEmpty, rendered.count >= closedThinking.count,
            Array(rendered.suffix(closedThinking.count)) == closedThinking
        {
            rendered.removeLast(closedThinking.count)
        }

        var ids: [Int] = []
        var imageIndex = 0
        for token in rendered {
            if token == imageTokenId {
                guard imageIndex < counts.count else {
                    throw Cosmos3EdgeError.prompt("the chat template added an unexpected image")
                }
                ids.append(contentsOf: [Int](repeating: imageTokenId, count: counts[imageIndex]))
                imageIndex += 1
            } else {
                ids.append(token)
            }
        }
        guard imageIndex == counts.count else {
            throw Cosmos3EdgeError.prompt("the chat template dropped an image")
        }
        return ids
    }

    /// The question: the last user message of the input.
    static func question(in input: UserInput) -> String {
        switch input.prompt {
        case .text(let text):
            return text
        case .chat(let messages):
            return messages.last(where: { $0.role == .user })?.content ?? ""
        case .messages(let messages):
            for message in messages.reversed() {
                if (message["role"] as? String) == "user", let content = message["content"] as? String {
                    return content
                }
            }
            return ""
        }
    }
}
