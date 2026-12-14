import Foundation
import MLXLMCommon
import MLXVLM

/// Teaches MLX Swift's model factory about the Cosmos 3 Edge backbone.
public enum Cosmos3EdgeRegistration {

    /// Call once before loading a checkpoint. Calling it again is harmless.
    public static func register() async {
        let createModel: @Sendable (Data) throws -> any LanguageModel = { data in
            let configuration = try JSONDecoder().decode(Cosmos3EdgeConfiguration.self, from: data)
            return Cosmos3Edge(configuration)
        }
        // Converted Q&A checkpoints, and full Alpamayo 2 Edge MLX checkpoints
        // (their action expert is ignored).
        await VLMTypeRegistry.shared.registerModelType("cosmos3_edge", creator: createModel)
        await VLMTypeRegistry.shared.registerModelType("alpamayo2_edge", creator: createModel)

        await VLMProcessorTypeRegistry.shared.registerProcessorType("Cosmos3EdgeProcessor") {
            data, tokenizer in
            let configuration = try JSONDecoder().decode(
                Cosmos3EdgeProcessorConfiguration.self, from: data)
            return Cosmos3EdgeProcessor(configuration, tokenizer: tokenizer)
        }
    }
}
