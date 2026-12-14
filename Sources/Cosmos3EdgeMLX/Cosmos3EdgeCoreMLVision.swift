import CoreML
import Foundation
import MLX
import MLXLMCommon

/// The vision tower and projector as a Core ML model, made by `convert/export_vision_coreml.py`.
///
/// Core ML can run it on the Neural Engine, which leaves the GPU to the language model.
/// The model has one fixed patch count (720: the 320x576 or 576x320 "full" frame); other
/// image sizes stay on the MLX path.
///
/// The Neural Engine computes in float16. Its features differ from the MLX path by about
/// 6% (relative), against about 3% between MLX's bfloat16 and float32: check answers on
/// replays before relying on it.
final class Cosmos3EdgeCoreMLVision: @unchecked Sendable {
    let model: MLModel
    let patchCount: Int

    init(url: URL, computeUnits: MLComputeUnits) throws {
        var compiled = url
        if url.pathExtension == "mlpackage" {
            compiled = try Self.compiled(url)
        }
        let configuration = MLModelConfiguration()
        configuration.computeUnits = computeUnits
        model = try MLModel(contentsOf: compiled, configuration: configuration)
        guard
            let shape = model.modelDescription.inputDescriptionsByName["patches"]?
                .multiArrayConstraint?.shape.first?.intValue
        else {
            throw Cosmos3EdgeError.unsupportedInput("the Core ML vision model has no patches input")
        }
        patchCount = shape
    }

    /// Compiles the package once and keeps the result next to it (`vision.mlmodelc`),
    /// recompiling when the package is newer.
    private static func compiled(_ package: URL) throws -> URL {
        let target = package.deletingPathExtension().appendingPathExtension("mlmodelc")
        let manager = FileManager.default
        let packageDate =
            (try? manager.attributesOfItem(atPath: package.path)[.modificationDate] as? Date)
            ?? .distantPast
        if let targetDate = try? manager.attributesOfItem(atPath: target.path)[.modificationDate]
            as? Date, targetDate >= packageDate
        {
            return target
        }
        let temporary = try MLModel.compileModel(at: package)
        try? manager.removeItem(at: target)
        try manager.moveItem(at: temporary, to: target)
        return target
    }

    /// Features for one image, or nil when its patch count is not the model's.
    func features(patches: MLXArray, positions: MLXArray) throws -> MLXArray? {
        guard patches.dim(0) == patchCount else { return nil }
        let input = try MLDictionaryFeatureProvider(dictionary: [
            "patches": MLFeatureValue(multiArray: try Self.multiArray(patches)),
            "positions": MLFeatureValue(multiArray: try Self.multiArray(positions)),
        ])
        let output = try model.prediction(from: input)
        guard let features = output.featureValue(for: "features")?.multiArrayValue else {
            throw Cosmos3EdgeError.unsupportedInput("the Core ML vision model gave no features")
        }
        return Self.mlxArray(features)
    }

    private static func multiArray(_ array: MLXArray) throws -> MLMultiArray {
        let values = array.asType(.float16).asArray(Float16.self)
        let result = try MLMultiArray(
            shape: array.shape.map { NSNumber(value: $0) }, dataType: .float16)
        // A new MLMultiArray is contiguous.
        let pointer = result.dataPointer.bindMemory(to: Float16.self, capacity: values.count)
        values.withUnsafeBufferPointer { source in
            pointer.update(from: source.baseAddress!, count: values.count)
        }
        return result
    }

    private static func mlxArray(_ array: MLMultiArray) -> MLXArray {
        let shape = array.shape.map { $0.intValue }
        let count = shape.reduce(1, *)
        var values = [Float16](repeating: 0, count: count)
        // Strides can pad rows: copy element by element when they do.
        let strides = array.strides.map { $0.intValue }
        let total = shape.isEmpty ? 0 : shape[0] * strides[0]
        let buffer = array.dataPointer.bindMemory(to: Float16.self, capacity: max(total, count))
        if shape.count == 2, strides[1] == 1 {
            for row in 0 ..< shape[0] {
                for column in 0 ..< shape[1] {
                    values[row * shape[1] + column] = buffer[row * strides[0] + column]
                }
            }
        } else {
            for index in 0 ..< count { values[index] = buffer[index] }
        }
        return MLXArray(values, shape)
    }
}

extension AlpamayoQAEngine {

    /// Runs the vision tower with the Core ML model at `url` (a `vision.mlpackage` or
    /// compiled `vision.mlmodelc` from `convert/export_vision_coreml.py`), or with MLX again
    /// when `url` is nil. Frames of another patch count keep using MLX.
    /// `neuralEngine` false runs Core ML on the GPU instead (for comparisons).
    ///
    /// `releasing` is the checkpoint folder: when given, the MLX vision weights (about
    /// 0.8 GB) are dropped while Core ML is in use and read back from there when an image
    /// of another size needs them, or when Core ML is turned off again.
    public func useCoreMLVision(
        _ url: URL?, neuralEngine: Bool = true, releasing folder: URL? = nil
    ) async throws {
        let encoder = try url.map {
            try Cosmos3EdgeCoreMLVision(
                url: $0, computeUnits: neuralEngine ? .cpuAndNeuralEngine : .cpuAndGPU)
        }
        let box = SendableEncoder(encoder: encoder)
        try await container.perform { (context: ModelContext) in
            guard let model = context.model as? Cosmos3Edge else { return }
            model.coreMLVision = box.encoder
            if box.encoder == nil {
                try model.restoreVisionWeights()
            } else if let folder {
                model.releaseVisionWeights(restoreFrom: folder)
            }
        }
    }
}

extension AlpamayoQAEngine {
    /// Loads a fine-tuning adapter (see Cosmos3Edge.loadAdapter), or removes it with nil.
    /// It is off until `setAdapterActive(true)`.
    public func loadAdapter(_ url: URL?) async throws {
        try await container.perform { (context: ModelContext) in
            guard let model = context.model as? Cosmos3Edge else { return }
            try model.loadAdapter(url)
        }
    }

    /// Turns the loaded adapter on or off for the calls that follow. Callers that share
    /// the engine must hold it for the whole stretch (drive mode's engine gate does).
    public func setAdapterActive(_ active: Bool) async {
        try? await container.perform { (context: ModelContext) in
            (context.model as? Cosmos3Edge)?.setAdapterActive(active)
        }
    }
}

struct SendableEncoder: @unchecked Sendable {
    let encoder: Cosmos3EdgeCoreMLVision?
}
