// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "MistralMultimodalEmbed",
    platforms: [.macOS("27.0")],
    products: [
        .library(
            name: "MistralMultimodalEmbed",
            targets: ["MistralMultimodalEmbed"]
        ),
        .executable(
            name: "clipstral",
            targets: ["clipstral"]
        ),
    ],
    dependencies: [
        .package(url: "https://github.com/apple/swift-argument-parser", from: "1.5.0"),
    ],
    targets: [
        .target(
            name: "MistralMultimodalEmbed",
            dependencies: [],
            linkerSettings: [
                // Direct link ensures Xcode's Core AI Debug Gauge and Instruments attach cleanly.
                .linkedFramework("CoreAI"),
                .linkedFramework("Metal"),
                .linkedFramework("Accelerate"),
                .linkedFramework("AVFoundation"),
                .linkedFramework("CoreGraphics"),
                .linkedFramework("ImageIO"),
            ]
        ),
        .executableTarget(
            name: "clipstral",
            dependencies: [
                "MistralMultimodalEmbed",
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
            ]
        ),
        .testTarget(
            name: "MistralMultimodalEmbedTests",
            dependencies: ["MistralMultimodalEmbed"]
        ),
    ]
)
