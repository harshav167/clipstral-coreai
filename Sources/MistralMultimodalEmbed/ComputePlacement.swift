import CoreAI
import Foundation

/// Per-modality compute placement preference for macOS 27+ Core AI execution.
public enum ClipstralComputeUnit: String, Sendable, Codable, CaseIterable {
    case gpu
    case neuralEngine = "ane"
    case cpuOnly = "cpu"
    case automatic = "auto"

    public func specializationOptions(expectFrequentReshapes: Bool) -> SpecializationOptions {
        var opts: SpecializationOptions
        switch self {
        case .gpu:
            opts = SpecializationOptions(preferredComputeUnitKind: .gpu)
        case .neuralEngine:
            opts = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
        case .cpuOnly:
            opts = .cpuOnly
        case .automatic:
            opts = .default
        }
        // Never set expectFrequentReshapes on fixed-shape graphs (SIGSEGVs on static graphs).
        if expectFrequentReshapes && self != .cpuOnly {
            opts.expectFrequentReshapes = true
        }
        return opts
    }
}

/// Independent per-modality placement & variant selection.
///
/// Allows any caller to mix-and-match compute units AND precision variants per tower
/// (e.g., text on ANE `ane-pal8` while vision runs on GPU `gpu-fp16`, or all-GPU `gpu-fp16`).
public struct ClipstralPlacement: Sendable, Hashable {
    public var text: ClipstralComputeUnit
    public var vision: ClipstralComputeUnit
    public var temporal: ClipstralComputeUnit

    /// Optional per-modality variant overrides (nil = use the session's primary variant).
    public var textVariantID: String?
    public var visionVariantID: String?
    public var temporalVariantID: String?

    public init(
        text: ClipstralComputeUnit = .gpu,
        vision: ClipstralComputeUnit = .gpu,
        temporal: ClipstralComputeUnit = .gpu,
        textVariantID: String? = nil,
        visionVariantID: String? = nil,
        temporalVariantID: String? = nil
    ) {
        self.text = text
        self.vision = vision
        self.temporal = temporal
        self.textVariantID = textVariantID
        self.visionVariantID = visionVariantID
        self.temporalVariantID = temporalVariantID
    }

    public static let recommended = ClipstralPlacement(text: .gpu, vision: .gpu, temporal: .gpu)
    public static let cpuReference = ClipstralPlacement(text: .cpuOnly, vision: .cpuOnly, temporal: .cpuOnly)
    public static let neuralEngine = ClipstralPlacement(text: .neuralEngine, vision: .neuralEngine, temporal: .neuralEngine)
}
