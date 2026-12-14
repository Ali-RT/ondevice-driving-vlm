import Foundation

/// Configuration of the Cosmos 3 Edge vision-language backbone, read from `config.json`.
///
/// The converter writes every field. Defaults match NVIDIA's released model, so a
/// checkpoint that nests the backbone under `vlm_config` (the Alpamayo 2 Edge layout)
/// decodes too.
public struct Cosmos3EdgeConfiguration: Decodable, Sendable {

    public struct Text: Decodable, Sendable {
        public var vocabSize = 135_168
        public var hiddenSize = 2048
        public var intermediateSize = 9216
        public var hiddenLayers = 28
        public var attentionHeads = 16
        public var kvHeads = 8
        public var headDim = 128
        public var rmsNormEps: Float = 1e-5
        public var ropeTheta: Double = 100_000_000
        public var mropeSection = [24, 20, 20]

        public init() {}

        private struct RopeParameters: Decodable {
            let ropeTheta: Double?
            let mropeSection: [Int]?

            enum CodingKeys: String, CodingKey {
                case ropeTheta = "rope_theta"
                case mropeSection = "mrope_section"
            }
        }

        enum CodingKeys: String, CodingKey {
            case vocabSize = "vocab_size"
            case hiddenSize = "hidden_size"
            case intermediateSize = "intermediate_size"
            case hiddenLayers = "num_hidden_layers"
            case attentionHeads = "num_attention_heads"
            case kvHeads = "num_key_value_heads"
            case headDim = "head_dim"
            case rmsNormEps = "rms_norm_eps"
            case ropeTheta = "rope_theta"
            case mropeSection = "mrope_section"
            case ropeParameters = "rope_parameters"
        }

        public init(from decoder: Decoder) throws {
            let values = try decoder.container(keyedBy: CodingKeys.self)
            vocabSize = try values.decodeIfPresent(Int.self, forKey: .vocabSize) ?? vocabSize
            hiddenSize = try values.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? hiddenSize
            intermediateSize =
                try values.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? intermediateSize
            hiddenLayers = try values.decodeIfPresent(Int.self, forKey: .hiddenLayers) ?? hiddenLayers
            attentionHeads =
                try values.decodeIfPresent(Int.self, forKey: .attentionHeads) ?? attentionHeads
            kvHeads = try values.decodeIfPresent(Int.self, forKey: .kvHeads) ?? attentionHeads / 2
            headDim = try values.decodeIfPresent(Int.self, forKey: .headDim) ?? headDim
            rmsNormEps = try values.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? rmsNormEps

            let rope = try values.decodeIfPresent(RopeParameters.self, forKey: .ropeParameters)
            ropeTheta =
                try values.decodeIfPresent(Double.self, forKey: .ropeTheta)
                ?? rope?.ropeTheta ?? ropeTheta
            mropeSection =
                try values.decodeIfPresent([Int].self, forKey: .mropeSection)
                ?? rope?.mropeSection ?? mropeSection
        }
    }

    public struct Vision: Decodable, Sendable {
        public var hiddenSize = 1152
        public var intermediateSize = 4304
        public var hiddenLayers = 27
        public var attentionHeads = 16
        public var channels = 3
        public var numPatches = 256
        public var patchSize = 16
        public var spatialMergeSize = 2
        public var layerNormEps: Float = 1e-6

        public init() {}

        enum CodingKeys: String, CodingKey {
            case hiddenSize = "hidden_size"
            case intermediateSize = "intermediate_size"
            case hiddenLayers = "num_hidden_layers"
            case attentionHeads = "num_attention_heads"
            case channels = "num_channels"
            case numPatches = "num_patches"
            case patchSize = "patch_size"
            case spatialMergeSize = "spatial_merge_size"
            case layerNormEps = "layer_norm_eps"
        }

        public init(from decoder: Decoder) throws {
            let values = try decoder.container(keyedBy: CodingKeys.self)
            hiddenSize = try values.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? hiddenSize
            intermediateSize =
                try values.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? intermediateSize
            hiddenLayers = try values.decodeIfPresent(Int.self, forKey: .hiddenLayers) ?? hiddenLayers
            attentionHeads =
                try values.decodeIfPresent(Int.self, forKey: .attentionHeads) ?? attentionHeads
            channels = try values.decodeIfPresent(Int.self, forKey: .channels) ?? channels
            numPatches = try values.decodeIfPresent(Int.self, forKey: .numPatches) ?? numPatches
            patchSize = try values.decodeIfPresent(Int.self, forKey: .patchSize) ?? patchSize
            spatialMergeSize =
                try values.decodeIfPresent(Int.self, forKey: .spatialMergeSize) ?? spatialMergeSize
            layerNormEps =
                try values.decodeIfPresent(Float.self, forKey: .layerNormEps) ?? layerNormEps
        }
    }

    public var text = Text()
    public var vision = Vision()
    public var projectorHiddenSize = 11_520
    public var imageTokenId = 19

    /// Half-open token id ranges that must never be generated: the discrete trajectory
    /// tokens, which only mean something to the action expert this port leaves out.
    public var suppressTokenRanges: [[Int]] = [[131_072, 132_072], [132_072, 135_072]]

    public init() {}

    private struct TrajectoryIds: Decodable {
        let historyId0: Int?
        let futureId0: Int?

        enum CodingKeys: String, CodingKey {
            case historyId0 = "history_id0"
            case futureId0 = "future_id0"
        }
    }

    enum CodingKeys: String, CodingKey {
        case text = "text_config"
        case vision = "vision_config"
        case backbone = "vlm_config"
        case projectorHiddenSize = "projector_hidden_size"
        case imageTokenId = "image_token_id"
        case suppressTokenRanges = "suppress_token_ranges"
        case trajectoryIds = "traj_ids"
        case historyVocabSize = "history_vocab_size"
        case futureVocabSize = "future_vocab_size"
    }

    public init(from decoder: Decoder) throws {
        let root = try decoder.container(keyedBy: CodingKeys.self)
        // Alpamayo 2 Edge checkpoints nest the backbone; converted checkpoints do not.
        let backbone: KeyedDecodingContainer<CodingKeys>
        if root.contains(.backbone) {
            backbone = try root.nestedContainer(keyedBy: CodingKeys.self, forKey: .backbone)
        } else {
            backbone = root
        }

        text =
            try backbone.decodeIfPresent(Text.self, forKey: .text)
            ?? root.decodeIfPresent(Text.self, forKey: .text) ?? text
        vision =
            try backbone.decodeIfPresent(Vision.self, forKey: .vision)
            ?? root.decodeIfPresent(Vision.self, forKey: .vision) ?? vision
        projectorHiddenSize =
            try backbone.decodeIfPresent(Int.self, forKey: .projectorHiddenSize)
            ?? root.decodeIfPresent(Int.self, forKey: .projectorHiddenSize) ?? projectorHiddenSize
        imageTokenId =
            try backbone.decodeIfPresent(Int.self, forKey: .imageTokenId)
            ?? root.decodeIfPresent(Int.self, forKey: .imageTokenId) ?? imageTokenId

        if let ranges = try root.decodeIfPresent([[Int]].self, forKey: .suppressTokenRanges) {
            suppressTokenRanges = ranges
        } else {
            let ids = try root.decodeIfPresent(TrajectoryIds.self, forKey: .trajectoryIds)
            let history = ids?.historyId0 ?? 131_072
            let future = ids?.futureId0 ?? 132_072
            let historySize = try root.decodeIfPresent(Int.self, forKey: .historyVocabSize) ?? 1000
            let futureSize = try root.decodeIfPresent(Int.self, forKey: .futureVocabSize) ?? 3000
            suppressTokenRanges = [[history, history + historySize], [future, future + futureSize]]
        }
        suppressTokenRanges = suppressTokenRanges.filter {
            $0.count == 2 && $0[0] >= 0 && $0[0] < $0[1] && $0[1] <= text.vocabSize
        }
    }
}
