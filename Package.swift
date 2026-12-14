// swift-tools-version: 6.0

import PackageDescription

let package = Package(
    name: "Cosmos3EdgeMLX",
    platforms: [
        .macOS(.v14),
        .iOS(.v17),
    ],
    products: [
        .library(name: "Cosmos3EdgeMLX", targets: ["Cosmos3EdgeMLX"])
    ],
    dependencies: [
        // Pinned to the commit this port was written against. mlx-swift-lm changes its
        // model-facing API often; move the pin deliberately and rebuild.
        .package(
            url: "https://github.com/ml-explore/mlx-swift-lm",
            revision: "2c84bb2bc07407503ed805578b3b47e311875483"),
        .package(url: "https://github.com/huggingface/swift-huggingface", from: "0.9.0"),
        .package(url: "https://github.com/huggingface/swift-transformers", from: "1.3.0"),
    ],
    targets: [
        .target(
            name: "Cosmos3EdgeMLX",
            dependencies: [
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "MLXVLM", package: "mlx-swift-lm"),
                .product(name: "MLXHuggingFace", package: "mlx-swift-lm"),
                .product(name: "HuggingFace", package: "swift-huggingface"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ],
            swiftSettings: [
                .swiftLanguageMode(.v5)
            ]
        )
    ]
)
