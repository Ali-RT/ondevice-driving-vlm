import Foundation
import MLX
import MLXLMCommon
import MLXNN

// Language model of Cosmos 3 Edge: a decoder with grouped-query attention, a
// ReLU-squared MLP, and rotary position embeddings that read three position ids
// (time, height, width) per token.
//
// Module keys match the checkpoint:
//   language_model.model.{embed_tokens,layers.N.*,norm}
//   language_model.lm_head

/// Rotary angles. Each frequency channel reads one of the three position ids, in an
/// interleaved pattern: time, height, width, time, height, width, ...
final class Cosmos3EdgeRotary {
    private let inverseFrequencies: [Float]
    private let axis: [Int]

    init(_ config: Cosmos3EdgeConfiguration.Text) {
        let dim = config.headDim
        let half = dim / 2
        var frequencies = [Float](repeating: 0, count: half)
        for channel in 0 ..< half {
            let exponent = Double(2 * channel) / Double(dim)
            frequencies[channel] = Float(1.0 / Foundation.pow(config.ropeTheta, exponent))
        }
        self.inverseFrequencies = frequencies

        var axis = [Int](repeating: 0, count: half)
        let sections = config.mropeSection
        if sections.count == 3 {
            for (which, offset) in [(1, 1), (2, 2)] {
                let end = min(sections[which] * 3, half)
                var channel = offset
                while channel < end {
                    axis[channel] = which
                    channel += 3
                }
            }
        }
        self.axis = axis
    }

    /// - Parameter positions: three rows (time, height, width) of equal length.
    /// - Returns: cosine and sine of shape `(1, length, headDim)`.
    func angles(_ positions: [[Int32]], dtype: DType) -> (cosine: MLXArray, sine: MLXArray) {
        let length = positions[0].count
        let half = axis.count
        let width = half * 2
        var cosines = [Float](repeating: 0, count: length * width)
        var sines = [Float](repeating: 0, count: length * width)
        for index in 0 ..< length {
            let base = index * width
            for channel in 0 ..< half {
                let angle = Float(positions[axis[channel]][index]) * inverseFrequencies[channel]
                let cosine = cosf(angle)
                let sine = sinf(angle)
                cosines[base + channel] = cosine
                cosines[base + half + channel] = cosine
                sines[base + channel] = sine
                sines[base + half + channel] = sine
            }
        }
        return (
            MLXArray(cosines, [1, length, width]).asType(dtype),
            MLXArray(sines, [1, length, width]).asType(dtype)
        )
    }
}

private func rotateHalf(_ x: MLXArray) -> MLXArray {
    let half = x.dim(-1) / 2
    let first = x[.ellipsis, 0 ..< half]
    let second = x[.ellipsis, half...]
    return concatenated([-second, first], axis: -1)
}

/// A LoRA adapter for one attention layer: `x A B * scale` added to each projection it
/// covers. Not a Module, so its arrays stay out of the checkpoint's parameters.
final class Cosmos3EdgeAttentionAdapter {
    var pairs: [String: (a: MLXArray, b: MLXArray)] = [:]
    var scale: Float = 1
    var active = false

    func delta(_ name: String, _ x: MLXArray) -> MLXArray? {
        guard active, let pair = pairs[name] else { return nil }
        // In the activations' dtype (bfloat16): float32 here cost about 0.9 s per look.
        return matmul(matmul(x, pair.a), pair.b * scale)
    }
}

final class Cosmos3EdgeAttention: Module {
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear

    let adapter = Cosmos3EdgeAttentionAdapter()
    let heads: Int
    let kvHeads: Int
    let headDim: Int
    let scale: Float

    init(_ config: Cosmos3EdgeConfiguration.Text) {
        let dim = config.hiddenSize
        self.heads = config.attentionHeads
        self.kvHeads = config.kvHeads
        self.headDim = config.headDim
        self.scale = 1.0 / Float(config.headDim).squareRoot()
        _qProj.wrappedValue = Linear(dim, config.attentionHeads * config.headDim, bias: false)
        _kProj.wrappedValue = Linear(dim, config.kvHeads * config.headDim, bias: false)
        _vProj.wrappedValue = Linear(dim, config.kvHeads * config.headDim, bias: false)
        _oProj.wrappedValue = Linear(config.attentionHeads * config.headDim, dim, bias: false)
    }

    func callAsFunction(
        _ x: MLXArray,
        cosine: MLXArray,
        sine: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?
    ) -> MLXArray {
        let batch = x.dim(0)
        let length = x.dim(1)

        func project(_ layer: Linear, _ name: String, _ x: MLXArray) -> MLXArray {
            let y = layer(x)
            return adapter.delta(name, x).map { y + $0 } ?? y
        }
        var queries = project(qProj, "q_proj", x).reshaped(batch, length, heads, headDim).transposed(0, 2, 1, 3)
        var keys = project(kProj, "k_proj", x).reshaped(batch, length, kvHeads, headDim).transposed(0, 2, 1, 3)
        let values = project(vProj, "v_proj", x).reshaped(batch, length, kvHeads, headDim).transposed(0, 2, 1, 3)

        // (1, length, headDim) -> (1, 1, length, headDim), shared by every head.
        let cosine = cosine.expandedDimensions(axis: 1)
        let sine = sine.expandedDimensions(axis: 1)
        queries = (queries * cosine) + (rotateHalf(queries) * sine)
        keys = (keys * cosine) + (rotateHalf(keys) * sine)

        let attended = attentionWithCacheUpdate(
            queries: queries, keys: keys, values: values, cache: cache, scale: scale, mask: mask
        )
        .transposed(0, 2, 1, 3)
        .reshaped(batch, length, -1)
        return project(oProj, "o_proj", attended)
    }
}

final class Cosmos3EdgeMLP: Module {
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear

    init(_ config: Cosmos3EdgeConfiguration.Text) {
        _fc1.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: false)
        _fc2.wrappedValue = Linear(config.intermediateSize, config.hiddenSize, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        // ReLU squared.
        let activated = relu(fc1(x))
        return fc2(activated * activated)
    }
}

final class Cosmos3EdgeDecoderLayer: Module {
    @ModuleInfo(key: "self_attn") var attention: Cosmos3EdgeAttention
    @ModuleInfo(key: "mlp") var mlp: Cosmos3EdgeMLP
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm

    init(_ config: Cosmos3EdgeConfiguration.Text) {
        _attention.wrappedValue = Cosmos3EdgeAttention(config)
        _mlp.wrappedValue = Cosmos3EdgeMLP(config)
        _inputLayerNorm.wrappedValue = RMSNorm(
            dimensions: config.hiddenSize, eps: config.rmsNormEps)
        _postAttentionLayerNorm.wrappedValue = RMSNorm(
            dimensions: config.hiddenSize, eps: config.rmsNormEps)
    }

    func callAsFunction(
        _ x: MLXArray,
        cosine: MLXArray,
        sine: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?
    ) -> MLXArray {
        let attended =
            x + attention(inputLayerNorm(x), cosine: cosine, sine: sine, mask: mask, cache: cache)
        return attended + mlp(postAttentionLayerNorm(attended))
    }
}

final class Cosmos3EdgeTextModel: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [Cosmos3EdgeDecoderLayer]
    @ModuleInfo(key: "norm") var norm: RMSNorm

    init(_ config: Cosmos3EdgeConfiguration.Text) {
        _embedTokens.wrappedValue = Embedding(
            embeddingCount: config.vocabSize, dimensions: config.hiddenSize)
        _layers.wrappedValue = (0 ..< config.hiddenLayers).map { _ in
            Cosmos3EdgeDecoderLayer(config)
        }
        _norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
    }
}

final class Cosmos3EdgeLanguageModel: Module {
    @ModuleInfo(key: "model") var model: Cosmos3EdgeTextModel
    @ModuleInfo(key: "lm_head") var lmHead: Linear

    let rotary: Cosmos3EdgeRotary

    init(_ config: Cosmos3EdgeConfiguration.Text) {
        self.rotary = Cosmos3EdgeRotary(config)
        _model.wrappedValue = Cosmos3EdgeTextModel(config)
        _lmHead.wrappedValue = Linear(config.hiddenSize, config.vocabSize, bias: false)
    }

    /// Runs the decoder over `embeddings` of shape `(batch, length, hidden)` and returns
    /// the final normalized hidden states. `positions` holds the three position-id rows
    /// for these `length` tokens.
    func hidden(_ embeddings: MLXArray, positions: [[Int32]], cache: [KVCache]?) -> MLXArray {
        let (cosine, sine) = rotary.angles(positions, dtype: embeddings.dtype)
        let mask = createAttentionMask(h: embeddings, cache: cache?.first)
        var hidden = embeddings
        for (index, layer) in model.layers.enumerated() {
            hidden = layer(hidden, cosine: cosine, sine: sine, mask: mask, cache: cache?[index])
        }
        return model.norm(hidden)
    }
}
