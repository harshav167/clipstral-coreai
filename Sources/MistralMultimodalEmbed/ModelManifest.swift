import Foundation

/// Compute target a compiled artifact was authored and verified for.
public enum ArtifactTarget: String, Sendable, Codable, CaseIterable {
    /// Standard `(B, S, D)` GPU layout (`nn.Linear`, composite `SDPA`).
    case gpu
    /// Static `BC1S` `(1, C, 1, S)` Neural Engine layout (`1x1 Conv2d`, fp16-only, LUT palettized).
    case neuralEngine = "ane"
}

/// Precision / quantization variant identifier (GGUF-style multi-variant release matrix).
public struct ModelVariantSpec: Sendable, Codable, Hashable, Identifiable {
    public let id: String                 // e.g. "gpu-fp16", "gpu-int8-block32", "ane-pal8"
    public let target: ArtifactTarget
    public let precision: String          // e.g. "fp16", "int8-block32", "int8-km", "fp8-e4m3", "pal8", "pal6"
    public let textAsset: String          // relative path inside release root, e.g. "gpu-fp16/text.aimodel"
    public let visionAsset: String        // relative path inside release root, e.g. "gpu-fp16/vision.aimodel"
    public let temporalAsset: String      // relative path inside release root, e.g. "gpu-fp16/temporal.aimodel"
    public let textIsDynamic: Bool
    public let visionIsDynamic: Bool
    public let temporalIsDynamic: Bool
    public let textBuckets: [Int]?
    public let visionBuckets: [[Int]]?    // [[H, W], ...] for static ANE buckets
    public let temporalBuckets: [Int]?
    public let totalSizeMB: Double
    public let sha256: [String: String]?  // asset path -> sha256
    public let metrics: VariantMetrics?
}

public struct VariantMetrics: Sendable, Codable, Hashable {
    public let textMedianCosine: Double?
    public let visionMedianCosine: Double?
    public let videoMedianCosine: Double?
    public let retrievalNDCG10Delta: Double?
    public let text128MedianMs: Double?
    public let vision448MedianMs: Double?
    public let video16f224MedianMs: Double?
    public let aneRegionsText: Int?
    public let aneRegionsVision: Int?
    public let aneRegionsTemporal: Int?
}

/// Root release manifest (`manifest.json`) stored in the HF repo & local artifacts folder.
public struct ClipstralManifest: Sendable, Codable {
    public let schemaVersion: Int
    public let upstreamRepo: String
    public let upstreamRevision: String
    public let upstreamSafetensorsSHA256: String
    public let projectionDim: Int
    public let eosTokenID: Int32
    public let logitScale: Float
    public let tokenizerPath: String
    public let defaultVariant: String
    public let variants: [ModelVariantSpec]

    public func variant(id: String) -> ModelVariantSpec? {
        variants.first { $0.id == id }
    }
}
