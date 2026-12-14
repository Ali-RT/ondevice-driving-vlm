import Foundation
import HuggingFace
import MLX
import MLXHuggingFace
import MLXLMCommon
import MLXVLM
import Tokenizers

// This file only loads checkpoints. It is kept apart because the Hugging Face macros
// need the `HuggingFace` and `Tokenizers` modules in scope.

/// Where the converted checkpoint comes from.
public enum AlpamayoQASource: Sendable {
    /// A folder on the device that holds `config.json`, `model.safetensors`, the
    /// tokenizer files and `preprocessor_config.json`.
    case folder(URL)
    /// A Hugging Face repository id such as `yourname/Alpamayo2-Edge-QA-MLX-q4`. The files
    /// are downloaded on first use and cached.
    case huggingFace(String)
}

enum Cosmos3EdgeLoader {

    static func load(
        _ source: AlpamayoQASource,
        progress: @escaping @Sendable (Double) -> Void
    ) async throws -> ModelContainer {
        await Cosmos3EdgeRegistration.register()

        // On a phone memory is scarcer than allocation time: keep MLX's buffer cache small.
        MLX.Memory.cacheLimit = 32 * 1024 * 1024

        let tokenizerLoader = #huggingFaceTokenizerLoader()
        switch source {
        case .folder(let directory):
            return try await VLMModelFactory.shared.loadContainer(
                from: directory, using: tokenizerLoader)
        case .huggingFace(let repository):
            return try await VLMModelFactory.shared.loadContainer(
                from: #hubDownloader(),
                using: tokenizerLoader,
                configuration: ModelConfiguration(id: repository),
                progress: .download { value in
                    progress(value.fractionCompleted)
                })
        }
    }
}
