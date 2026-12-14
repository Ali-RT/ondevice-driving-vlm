import Foundation
import MLX
import MLXNN

// SigLIP2 vision tower and projector of Cosmos 3 Edge.
//
// Module keys match the checkpoint names exactly, so weights load without renaming:
//   vision_tower.embeddings.{patch_embedding,position_embedding}
//   vision_tower.encoder.layers.N.{layer_norm1,self_attn,layer_norm2,mlp}
//   vision_tower.post_layernorm
//   projector.{norm,linear_fc1,linear_fc2}

/// Rows of a `(target, source)` matrix that resizes one axis bilinearly with
/// antialiasing, the way PyTorch's `interpolate(..., antialias: true)` does.
func cosmos3EdgeResizeWeights(source: Int, target: Int) -> MLXArray {
    let scale = Double(source) / Double(target)
    let support = max(1.0, scale)
    var values = [Float](repeating: 0, count: target * source)
    var taps = [Double](repeating: 0, count: source)
    for row in 0 ..< target {
        let center = (Double(row) + 0.5) * scale
        var sum = 0.0
        for column in 0 ..< source {
            let distance = abs(Double(column) + 0.5 - center) / support
            let weight = max(0.0, 1.0 - distance)
            taps[column] = weight
            sum += weight
        }
        for column in 0 ..< source {
            values[row * source + column] = Float(taps[column] / sum)
        }
    }
    return MLXArray(values, [target, source])
}

final class Cosmos3EdgeVisionEmbeddings: Module {
    @ModuleInfo(key: "patch_embedding") var patchEmbedding: Linear
    @ModuleInfo(key: "position_embedding") var positionEmbedding: Embedding

    let side: Int
    let merge: Int

    init(_ config: Cosmos3EdgeConfiguration.Vision) {
        self.side = Int(Double(config.numPatches).squareRoot().rounded())
        self.merge = config.spatialMergeSize
        _patchEmbedding.wrappedValue = Linear(
            config.channels * config.patchSize * config.patchSize, config.hiddenSize, bias: true)
        _positionEmbedding.wrappedValue = Embedding(
            embeddingCount: config.numPatches, dimensions: config.hiddenSize)
    }

    /// The learned square position grid, resized to this image's patch grid and put in
    /// the same 2x2-block order as the patches.
    func positions(gridH: Int, gridW: Int) -> MLXArray {
        let table = positionEmbedding.weight
        let dim = table.dim(-1)
        let grid = table.asType(.float32).reshaped(side, side, dim)
        let heightWeights = cosmos3EdgeResizeWeights(source: side, target: gridH)
        let widthWeights = cosmos3EdgeResizeWeights(source: side, target: gridW)

        // Resize rows, then columns: (gridH, side, dim) -> (gridH, gridW, dim).
        let rows = matmul(heightWeights, grid.reshaped(side, side * dim))
            .reshaped(gridH, side, dim)
        var resized = matmul(widthWeights, rows)

        resized = resized.reshaped(gridH / merge, merge, gridW / merge, merge, dim)
            .transposed(0, 2, 1, 3, 4)
        return resized.reshaped(gridH * gridW, dim).asType(table.dtype)
    }

    func callAsFunction(_ patches: MLXArray, gridH: Int, gridW: Int) -> MLXArray {
        let dtype = positionEmbedding.weight.dtype
        return patchEmbedding(patches.asType(dtype)) + positions(gridH: gridH, gridW: gridW)
    }
}

final class Cosmos3EdgeVisionAttention: Module {
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "out_proj") var outProj: Linear

    let heads: Int
    let scale: Float

    init(_ config: Cosmos3EdgeConfiguration.Vision) {
        let dim = config.hiddenSize
        self.heads = config.attentionHeads
        self.scale = 1.0 / Float(dim / config.attentionHeads).squareRoot()
        _kProj.wrappedValue = Linear(dim, dim, bias: true)
        _vProj.wrappedValue = Linear(dim, dim, bias: true)
        _qProj.wrappedValue = Linear(dim, dim, bias: true)
        _outProj.wrappedValue = Linear(dim, dim, bias: true)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let batch = x.dim(0)
        let length = x.dim(1)
        let dim = x.dim(2)
        let headDim = dim / heads

        let queries = qProj(x).reshaped(batch, length, heads, headDim).transposed(0, 2, 1, 3)
        let keys = kProj(x).reshaped(batch, length, heads, headDim).transposed(0, 2, 1, 3)
        let values = vProj(x).reshaped(batch, length, heads, headDim).transposed(0, 2, 1, 3)

        let attended = MLXFast.scaledDotProductAttention(
            queries: queries, keys: keys, values: values, scale: scale, mask: .none)
        return outProj(attended.transposed(0, 2, 1, 3).reshaped(batch, length, dim))
    }
}

final class Cosmos3EdgeVisionMLP: Module {
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear

    init(_ config: Cosmos3EdgeConfiguration.Vision) {
        _fc1.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: true)
        _fc2.wrappedValue = Linear(config.intermediateSize, config.hiddenSize, bias: true)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        // "gelu_pytorch_tanh" in the reference implementation.
        fc2(geluApproximate(fc1(x)))
    }
}

final class Cosmos3EdgeVisionLayer: Module {
    @ModuleInfo(key: "layer_norm1") var layerNorm1: LayerNorm
    @ModuleInfo(key: "self_attn") var attention: Cosmos3EdgeVisionAttention
    @ModuleInfo(key: "layer_norm2") var layerNorm2: LayerNorm
    @ModuleInfo(key: "mlp") var mlp: Cosmos3EdgeVisionMLP

    init(_ config: Cosmos3EdgeConfiguration.Vision) {
        _layerNorm1.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
        _attention.wrappedValue = Cosmos3EdgeVisionAttention(config)
        _layerNorm2.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
        _mlp.wrappedValue = Cosmos3EdgeVisionMLP(config)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let attended = x + attention(layerNorm1(x))
        return attended + mlp(layerNorm2(attended))
    }
}

final class Cosmos3EdgeVisionEncoder: Module {
    @ModuleInfo(key: "layers") var layers: [Cosmos3EdgeVisionLayer]

    init(_ config: Cosmos3EdgeConfiguration.Vision) {
        _layers.wrappedValue = (0 ..< config.hiddenLayers).map { _ in
            Cosmos3EdgeVisionLayer(config)
        }
    }
}

final class Cosmos3EdgeVisionTower: Module {
    @ModuleInfo(key: "embeddings") var embeddings: Cosmos3EdgeVisionEmbeddings
    @ModuleInfo(key: "encoder") var encoder: Cosmos3EdgeVisionEncoder
    @ModuleInfo(key: "post_layernorm") var postLayerNorm: LayerNorm

    init(_ config: Cosmos3EdgeConfiguration.Vision) {
        _embeddings.wrappedValue = Cosmos3EdgeVisionEmbeddings(config)
        _encoder.wrappedValue = Cosmos3EdgeVisionEncoder(config)
        _postLayerNorm.wrappedValue = LayerNorm(
            dimensions: config.hiddenSize, eps: config.layerNormEps)
    }

    /// One image: `(gridH * gridW, patchDim)` patches in, `(1, gridH * gridW, hidden)` out.
    func callAsFunction(_ patches: MLXArray, gridH: Int, gridW: Int) -> MLXArray {
        var hidden = embeddings(patches, gridH: gridH, gridW: gridW).expandedDimensions(axis: 0)
        for layer in encoder.layers {
            hidden = layer(hidden)
        }
        return postLayerNorm(hidden)
    }
}

/// Merges each 2x2 block of patch features into one language-model token.
final class Cosmos3EdgeProjector: Module {
    @ModuleInfo(key: "norm") var norm: LayerNorm
    @ModuleInfo(key: "linear_fc1") var linear1: Linear
    @ModuleInfo(key: "linear_fc2") var linear2: Linear

    let group: Int
    let width: Int

    init(_ config: Cosmos3EdgeConfiguration) {
        self.group = config.vision.spatialMergeSize * config.vision.spatialMergeSize
        self.width = config.vision.hiddenSize
        _norm.wrappedValue = LayerNorm(dimensions: config.vision.hiddenSize, eps: 1e-6)
        _linear1.wrappedValue = Linear(
            config.vision.hiddenSize * group, config.projectorHiddenSize, bias: true)
        _linear2.wrappedValue = Linear(
            config.projectorHiddenSize, config.text.hiddenSize, bias: true)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let grouped = norm(x.reshaped(-1, group, width)).reshaped(-1, group * width)
        return linear2(gelu(linear1(grouped)))
    }
}
