import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM

public enum Cosmos3EdgeError: LocalizedError {
    case unsupportedInput(String)
    case imageTokenMismatch(features: Int, placeholders: Int)
    case gridMismatch(String)
    case missingContinuationState
    case imageProcessing(String)
    case prompt(String)

    public var errorDescription: String? {
        switch self {
        case .unsupportedInput(let detail):
            return "Unsupported input: \(detail)"
        case .imageTokenMismatch(let features, let placeholders):
            return
                "The image produced \(features) tokens but the prompt reserves \(placeholders)."
        case .gridMismatch(let detail):
            return "Image grid mismatch: \(detail)"
        case .missingContinuationState:
            return "Cannot continue a conversation without the state of the previous turn."
        case .imageProcessing(let detail):
            return "Could not prepare the image: \(detail)"
        case .prompt(let detail):
            return "Could not build the prompt: \(detail)"
        }
    }
}

/// How far positions run ahead of the token count. An image takes fewer positions than
/// tokens, so the token after the prompt sits at `cache offset + delta`.
private let positionDeltaKey = LMOutput.Key<MLXArray>("cosmos3edge.positionDelta")

/// Position ids for a prompt: three rows (time, height, width).
enum Cosmos3EdgePositions {

    /// Text tokens advance all three ids together. An image occupies a `rows x cols`
    /// grid: its time id stays at the image's start, the height and width ids count rows
    /// and columns from it, and the next token continues after `max(rows, cols)`.
    static func compute(
        tokens: [Int], grids: [THW], imageTokenId: Int, merge: Int, start: Int
    ) throws -> (positions: [[Int32]], next: Int) {
        var time = [Int32](repeating: 0, count: tokens.count)
        var height = [Int32](repeating: 0, count: tokens.count)
        var width = [Int32](repeating: 0, count: tokens.count)

        var current = start
        var index = 0
        var gridIndex = 0
        while index < tokens.count {
            if tokens[index] != imageTokenId {
                time[index] = Int32(current)
                height[index] = Int32(current)
                width[index] = Int32(current)
                current += 1
                index += 1
                continue
            }

            var end = index
            while end < tokens.count, tokens[end] == imageTokenId {
                end += 1
            }
            guard gridIndex < grids.count else {
                throw Cosmos3EdgeError.gridMismatch("more image placeholders than images")
            }
            let grid = grids[gridIndex]
            gridIndex += 1
            let rows = grid.h / merge
            let columns = grid.w / merge
            guard rows * columns == end - index else {
                throw Cosmos3EdgeError.imageTokenMismatch(
                    features: rows * columns, placeholders: end - index)
            }
            for row in 0 ..< rows {
                for column in 0 ..< columns {
                    let slot = index + row * columns + column
                    time[slot] = Int32(current)
                    height[slot] = Int32(current + row)
                    width[slot] = Int32(current + column)
                }
            }
            current += max(rows, columns)
            index = end
        }
        guard gridIndex == grids.count else {
            throw Cosmos3EdgeError.gridMismatch("more images than image placeholders")
        }
        return ([time, height, width], current)
    }
}

/// Holds the additive logit mask outside the module tree, so it is not treated as a weight.
private final class Cosmos3EdgeSuppression {
    let mask: MLXArray?

    init(vocabSize: Int, ranges: [[Int]]) {
        guard !ranges.isEmpty else {
            mask = nil
            return
        }
        var values = [Float](repeating: 0, count: vocabSize)
        for range in ranges where range.count == 2 {
            let lower = max(0, range[0])
            let upper = min(vocabSize, range[1])
            if lower < upper {
                for token in lower ..< upper {
                    values[token] = -1e9
                }
            }
        }
        mask = MLXArray(values, [vocabSize])
    }
}

/// The Cosmos 3 Edge vision-language backbone of NVIDIA Alpamayo 2 Edge, for scene Q&A.
///
/// Images and a question go in, text comes out. The action expert that turns reasoning
/// into trajectories is not part of this port.
public final class Cosmos3Edge: Module, VLMModel, KVCacheDimensionProvider {

    @ModuleInfo(key: "vision_tower") private var visionTower: Cosmos3EdgeVisionTower
    @ModuleInfo(key: "projector") private var projector: Cosmos3EdgeProjector
    @ModuleInfo(key: "language_model") private var languageModel: Cosmos3EdgeLanguageModel

    public let config: Cosmos3EdgeConfiguration
    private let suppression: Cosmos3EdgeSuppression
    /// The vision tower on Core ML, when the engine was given one.
    var coreMLVision: Cosmos3EdgeCoreMLVision?
    /// Set while the MLX vision tower and projector weights are dropped (Core ML does their
    /// work): the checkpoint folder to read them back from when an image needs them.
    private var releasedVisionFolder: URL?

    /// Drops the MLX vision tower and projector weights (about 0.8 GB for the BF16 tower).
    /// They are read back from `folder` the first time an image needs the MLX path.
    func releaseVisionWeights(restoreFrom folder: URL) {
        guard releasedVisionFolder == nil else { return }
        let placeholder = MLXArray.zeros([1], dtype: .bfloat16)
        // The position table stays: Core ML gets the positions as an input.
        for module in [visionTower, projector] as [Module] {
            let dropped = module.parameters().flattened().map { key, value in
                (key, key.contains("position_embedding") ? value : placeholder)
            }
            module.update(parameters: ModuleParameters.unflattened(dropped))
        }
        releasedVisionFolder = folder
        MLX.Memory.clearCache()
    }

    /// Reads the vision tower and projector weights back, if they were dropped.
    func restoreVisionWeights() throws {
        guard let folder = releasedVisionFolder else { return }
        let files = try FileManager.default.contentsOfDirectory(
            at: folder, includingPropertiesForKeys: nil
        ).filter { $0.pathExtension == "safetensors" }
        var weights: [String: MLXArray] = [:]
        for file in files {
            for (key, value) in try loadArrays(url: file)
            where key.hasPrefix("vision_tower.") || key.hasPrefix("projector.") {
                weights[key] = value
            }
        }
        guard !weights.isEmpty else {
            throw Cosmos3EdgeError.unsupportedInput("no vision weights in \(folder.lastPathComponent)")
        }
        // No shape check: the dropped weights are 1-element placeholders.
        try update(parameters: ModuleParameters.unflattened(weights), verify: .none)
        eval(visionTower, projector)
        releasedVisionFolder = nil
    }

    // MARK: Adapter

    /// Loads a LoRA adapter written by tools/drive-replay/finetune_headsup.py (keys
    /// `layers.N.q_proj.lora_a` and so on, with rank and alpha in the .json next to it),
    /// inactive until `setAdapterActive(true)`. nil removes it.
    func loadAdapter(_ url: URL?) throws {
        let layers = languageModel.model.layers
        for layer in layers {
            layer.attention.adapter.pairs = [:]
            layer.attention.adapter.active = false
        }
        guard let url else { return }
        let meta = try JSONSerialization.jsonObject(
            with: Data(contentsOf: url.deletingPathExtension().appendingPathExtension("json")))
            as? [String: Any]
        guard let rank = (meta?["rank"] as? NSNumber)?.floatValue,
            let alpha = (meta?["alpha"] as? NSNumber)?.floatValue
        else {
            throw Cosmos3EdgeError.unsupportedInput("adapter has no rank and alpha")
        }
        let arrays = try loadArrays(url: url)
        var loaded = 0
        for (index, layer) in layers.enumerated() {
            layer.attention.adapter.scale = alpha / rank
            for name in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                guard let a = arrays["layers.\(index).\(name).lora_a"],
                    let b = arrays["layers.\(index).\(name).lora_b"]
                else { continue }
                layer.attention.adapter.pairs[name] = (a.asType(.bfloat16), b.asType(.bfloat16))
                loaded += 1
            }
        }
        guard loaded > 0 else {
            throw Cosmos3EdgeError.unsupportedInput("no adapter layers in \(url.lastPathComponent)")
        }
        eval(layers.flatMap { $0.attention.adapter.pairs.values.flatMap { [$0.a, $0.b] } })
    }

    var hasAdapter: Bool {
        !(languageModel.model.layers.first?.attention.adapter.pairs.isEmpty ?? true)
    }

    func setAdapterActive(_ active: Bool) {
        for layer in languageModel.model.layers {
            layer.attention.adapter.active = active
        }
    }

    public init(_ config: Cosmos3EdgeConfiguration) {
        self.config = config
        self.suppression = Cosmos3EdgeSuppression(
            vocabSize: config.text.vocabSize, ranges: config.suppressTokenRanges)
        _visionTower.wrappedValue = Cosmos3EdgeVisionTower(config.vision)
        _projector.wrappedValue = Cosmos3EdgeProjector(config)
        _languageModel.wrappedValue = Cosmos3EdgeLanguageModel(config.text)
    }

    public var vocabularySize: Int { config.text.vocabSize }

    public var kvHeads: [Int] {
        Array(repeating: config.text.kvHeads, count: config.text.hiddenLayers)
    }

    public var kvCacheStart: KVCacheStart { .deferred }

    public var loraLayers: [Module] {
        languageModel.model.layers
    }

    // MARK: Vision

    /// Language-model tokens for every image, concatenated: `(tokens, hidden)`.
    private func imageFeatures(_ pixels: MLXArray, grids: [THW]) throws -> MLXArray {
        var features: [MLXArray] = []
        var offset = 0
        for grid in grids {
            let count = grid.h * grid.w
            guard offset + count <= pixels.dim(0) else {
                throw Cosmos3EdgeError.gridMismatch("fewer patches than the image grids describe")
            }
            let patches = pixels[offset ..< (offset + count), 0...]
            if let coreML = coreMLVision, coreML.patchCount == count,
                let projected = try coreML.features(
                    patches: patches,
                    positions: visionTower.embeddings.positions(gridH: grid.h, gridW: grid.w))
            {
                features.append(projected)
                offset += count
                continue
            }
            try restoreVisionWeights()
            let hidden = visionTower(patches, gridH: grid.h, gridW: grid.w)
            let projected = projector(hidden)
            // Evaluate per image so the vision tower's intermediates are released
            // before the language model runs.
            eval(projected)
            features.append(projected)
            offset += count
        }
        guard offset == pixels.dim(0) else {
            throw Cosmos3EdgeError.gridMismatch("more patches than the image grids describe")
        }
        return features.count == 1 ? features[0] : concatenated(features, axis: 0)
    }

    private func logits(_ hidden: MLXArray) -> MLXArray {
        let logits = languageModel.lmHead(hidden).asType(.float32)
        if let mask = suppression.mask {
            return logits + mask
        }
        return logits
    }

    // MARK: LanguageModel

    public func prepare(
        _ input: LMInput,
        cache: [KVCache],
        state: LMOutput.State?,
        prefill: PrefillParameters
    ) throws -> PrepareResult {
        let tokens = input.text.tokens
        let inputIds = tokens.ndim == 1 ? tokens.expandedDimensions(axis: 0) : tokens
        guard inputIds.ndim == 2, inputIds.dim(0) == 1, inputIds.dim(1) > 0 else {
            throw Cosmos3EdgeError.unsupportedInput("expected one non-empty prompt")
        }
        guard input.video == nil else {
            throw Cosmos3EdgeError.unsupportedInput("video input is not supported; pass frames as images")
        }
        let ids = inputIds.asType(.int32).asArray(Int32.self).map { Int($0) }

        // A warm cache (a later turn of a conversation) continues at the position the
        // previous turn ended on.
        let offset = cache.first?.offset ?? 0
        var delta = 0
        if offset > 0 {
            guard let carried = state?[positionDeltaKey] else {
                throw Cosmos3EdgeError.missingContinuationState
            }
            delta = Int(carried.asType(.int32).item(Int32.self))
        }

        let grids = input.image?.frames ?? []
        var embeddings = languageModel.model.embedTokens(inputIds)

        if let image = input.image, !grids.isEmpty {
            let features = try imageFeatures(image.pixels, grids: grids).asType(embeddings.dtype)
            let slots = ids.indices.filter { ids[$0] == config.imageTokenId }
            guard slots.count == features.dim(0) else {
                throw Cosmos3EdgeError.imageTokenMismatch(
                    features: features.dim(0), placeholders: slots.count)
            }
            // Write each image token's feature over its placeholder embedding.
            let hiddenSize = embeddings.dim(-1)
            let flat = embeddings.reshaped(-1, hiddenSize)
            flat[MLXArray(slots.map { Int32($0) }), 0...] = features
            embeddings = flat.reshaped(1, ids.count, hiddenSize)
        }

        let (positions, next) = try Cosmos3EdgePositions.compute(
            tokens: ids,
            grids: grids,
            imageTokenId: config.imageTokenId,
            merge: config.vision.spatialMergeSize,
            start: offset + delta)

        let hidden = languageModel.hidden(
            embeddings, positions: positions, cache: cache.isEmpty ? nil : cache)
        // Only the last position decides the next token.
        let last = hidden[0..., (ids.count - 1)..., 0...]

        var newState = LMOutput.State()
        newState[positionDeltaKey] = MLXArray(Int32(next - (offset + ids.count)))

        prefill.progress?(ids.count, ids.count)
        return .logits(LMOutput(logits: logits(last), state: newState))
    }

    public func callAsFunction(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        let tokens = input.tokens
        let inputIds = tokens.ndim == 1 ? tokens.expandedDimensions(axis: 0) : tokens
        let length = inputIds.dim(1)

        let offset = cache?.first?.offset ?? 0
        var delta = 0
        if let carried = state?[positionDeltaKey] {
            delta = Int(carried.asType(.int32).item(Int32.self))
        }
        let start = Int32(offset + delta)
        let row = (0 ..< length).map { start + Int32($0) }

        let embeddings = languageModel.model.embedTokens(inputIds)
        let hidden = languageModel.hidden(embeddings, positions: [row, row, row], cache: cache)
        return LMOutput(logits: logits(hidden), state: state)
    }

    /// Checkpoints of the full Alpamayo 2 Edge model also carry the action expert.
    /// This port does not use it.
    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        weights.filter { !$0.key.hasPrefix("expert.") }
    }
}
