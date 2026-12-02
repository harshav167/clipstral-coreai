import Accelerate
import CoreAI
import CoreGraphics
import Foundation
import Metal

/// Alias for ergonomics with downstream apps referring to the model as Clipstral.
public typealias Clipstral = MistralMultimodalEmbed

public enum ClipstralError: Error, LocalizedError, Sendable {
    case variantNotFound(String)
    case missingAsset(String)
    case missingFunction(String)
    case missingOutput(String)
    case unsupportedScalarType(String)
    case visionNotLoaded
    case temporalNotLoaded
    case emptyInput(String)
    case invalidShape(String)

    public var errorDescription: String? {
        switch self {
        case .variantNotFound(let id): return "Variant '\(id)' not found in manifest.json"
        case .missingAsset(let p): return "Model asset missing at \(p)"
        case .missingFunction(let f): return "InferenceFunction '\(f)' not found in model"
        case .missingOutput(let o): return "Expected output '\(o)' missing from inference result"
        case .unsupportedScalarType(let t): return "Unsupported NDArray scalarType: \(t)"
        case .visionNotLoaded: return "Vision tower was not loaded (pass loadVision: true)"
        case .temporalNotLoaded: return "Temporal tower was not loaded (pass loadTemporal: true)"
        case .emptyInput(let msg): return "Empty input: \(msg)"
        case .invalidShape(let msg): return "Invalid shape: \(msg)"
        }
    }
}

/// Holds one loaded Core AI tower along with its FIFO `AsyncMutex` and `ComputeStream`.
final class LoadedTower: @unchecked Sendable {
    let model: AIModel
    let variant: ModelVariantSpec
    let computeUnit: ClipstralComputeUnit
    let mutex = AsyncMutex()
    let stream: ComputeStream
    let functions: [String: InferenceFunction]

    init(
        modelURL: URL,
        variant: ModelVariantSpec,
        computeUnit: ClipstralComputeUnit,
        isDynamic: Bool,
        functionNames: [String]
    ) async throws {
        // Resolve symlinks because Swift AIModel(contentsOf:) does not follow symlinks.
        let resolvedURL = modelURL.resolvingSymlinksInPath()
        guard FileManager.default.fileExists(atPath: resolvedURL.path) else {
            throw ClipstralError.missingAsset(resolvedURL.path)
        }
        let options = computeUnit.specializationOptions(expectFrequentReshapes: isDynamic)
        let loaded = try await AIModel(contentsOf: resolvedURL, options: options)
        var fns: [String: InferenceFunction] = [:]
        for name in functionNames {
            guard let fn = try loaded.loadFunction(named: name) else {
                throw ClipstralError.missingFunction("\(name) in \(resolvedURL.lastPathComponent)")
            }
            fns[name] = fn
        }
        self.model = loaded
        self.variant = variant
        self.computeUnit = computeUnit
        self.functions = fns
        self.stream = ComputeStream()
    }
}

/// Native macOS 27+ Apple Core AI runtime for `mistralai/Mistral-Multimodal-Embed-1B` (Clipstral-1B).
///
/// Features:
/// - Independent per-modality compute placement & precision variants (GPU, ANE, CPU)
/// - Per-tower FIFO `AsyncMutex` preventing Core AI GPU concurrent-`run()` buffer tearing
/// - `ComputeStream` pipelining across multi-frame videos and batches to eliminate inter-call GPU idle
/// - Exact Float32 host L2 normalization and trained `logitScale` cosine scaling
public actor MistralMultimodalEmbed {
    public let manifest: ClipstralManifest
    public let tokenizer: ClipstralTokenizer
    public let placement: ClipstralPlacement
    public let variantID: String
    public var logitScale: Float { manifest.logitScale }
    public var projectionDim: Int { manifest.projectionDim }

    private let textTower: LoadedTower
    private let visionTower: LoadedTower?
    private let temporalTower: LoadedTower?

    public init(
        bundleURL: URL,
        variant: String? = nil,
        placement: ClipstralPlacement = .recommended,
        loadVision: Bool = true,
        loadTemporal: Bool = true
    ) async throws {
        let resolvedRoot = bundleURL.resolvingSymlinksInPath()
        let manifest = try ClipstralModelStore.loadManifest(at: resolvedRoot)
        let primaryID = variant ?? manifest.defaultVariant
        guard let primarySpec = manifest.variant(id: primaryID) else {
            throw ClipstralError.variantNotFound(primaryID)
        }

        let textSpec = try Self.resolveSpec(id: placement.textVariantID ?? primaryID, manifest: manifest)
        let tokURL = resolvedRoot.appendingPathComponent(manifest.tokenizerPath).resolvingSymlinksInPath()
        let tokenizer = try ClipstralTokenizer(tokenizerJSONURL: tokURL)

        let textFnNames: [String] = textSpec.textIsDynamic
            ? ["main"]
            : (textSpec.textBuckets ?? [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]).map { "text_\($0)" }
        let textTower = try await LoadedTower(
            modelURL: resolvedRoot.appendingPathComponent(textSpec.textAsset),
            variant: textSpec,
            computeUnit: placement.text,
            isDynamic: textSpec.textIsDynamic,
            functionNames: textFnNames
        )

        var visionTower: LoadedTower? = nil
        if loadVision {
            let visSpec = try Self.resolveSpec(id: placement.visionVariantID ?? primaryID, manifest: manifest)
            let visFnNames: [String]
            if visSpec.visionIsDynamic {
                visFnNames = ["encode_image", "encode_patches"]
            } else {
                let buckets = visSpec.visionBuckets ?? [[224, 224], [336, 336], [448, 448]]
                visFnNames = buckets.flatMap { ["encode_image_\($0[0])x\($0[1])", "encode_patches_\($0[0])x\($0[1])"] }
            }
            visionTower = try await LoadedTower(
                modelURL: resolvedRoot.appendingPathComponent(visSpec.visionAsset),
                variant: visSpec,
                computeUnit: placement.vision,
                isDynamic: visSpec.visionIsDynamic,
                functionNames: visFnNames
            )
        }

        var temporalTower: LoadedTower? = nil
        if loadTemporal {
            let tempSpec = try Self.resolveSpec(id: placement.temporalVariantID ?? primaryID, manifest: manifest)
            let tempFnNames: [String] = tempSpec.temporalIsDynamic
                ? ["main"]
                : (tempSpec.temporalBuckets ?? [1024, 2048, 4096]).map { "temporal_\($0)" }
            temporalTower = try await LoadedTower(
                modelURL: resolvedRoot.appendingPathComponent(tempSpec.temporalAsset),
                variant: tempSpec,
                computeUnit: placement.temporal,
                isDynamic: tempSpec.temporalIsDynamic,
                functionNames: tempFnNames
            )
        }

        self.manifest = manifest
        self.tokenizer = tokenizer
        self.placement = placement
        self.variantID = primarySpec.id
        self.textTower = textTower
        self.visionTower = visionTower
        self.temporalTower = temporalTower
    }

    private static func resolveSpec(id: String, manifest: ClipstralManifest) throws -> ModelVariantSpec {
        guard let spec = manifest.variant(id: id) else {
            throw ClipstralError.variantNotFound(id)
        }
        return spec
    }

    // MARK: - Text Embeddings

    public func embed(text: String, maxTokens: Int = 8192) async throws -> [Float] {
        let tokenIDs = tokenizer.encode(text, maxTokens: maxTokens, addSpecialTokens: true)
        return try await embed(tokenIDs: tokenIDs)
    }

    public func embed(tokenIDs: [Int32]) async throws -> [Float] {
        guard !tokenIDs.isEmpty else {
            throw ClipstralError.emptyInput("tokenIDs must not be empty")
        }
        let eosPos = tokenIDs.firstIndex(of: manifest.eosTokenID) ?? (tokenIDs.count - 1)
        let raw = try await runText(tokenIDs: tokenIDs, eosIndex: Int32(eosPos))
        return Self.l2Normalize(raw)
    }

    /// Pipelined batch text embedding via `ComputeStream` on the text tower.
    public func embed(texts: [String], maxTokens: Int = 8192) async throws -> [[Float]] {
        guard !texts.isEmpty else { return [] }
        let encoded = texts.map { tokenizer.encode($0, maxTokens: maxTokens, addSpecialTokens: true) }
        let tower = textTower
        let eosID = manifest.eosTokenID

        return try await tower.mutex.withLock {
            var pending: [InferenceFunction.AsyncValue] = []
            pending.reserveCapacity(encoded.count)

            for ids in encoded {
                let eosIdx = Int32(ids.firstIndex(of: eosID) ?? (ids.count - 1))
                let (fn, paddedIDs) = try Self.selectTextFunction(tower: tower, tokenIDs: ids, padID: 11)
                let idsArr = NDArray(scalars: paddedIDs, shape: [1, paddedIDs.count])
                let eosArr = NDArray(scalars: [eosIdx], shape: [1])
                let outs = try fn.encode(
                    inputs: [
                        "input_ids": .init(idsArr),
                        "eos_index": .init(eosArr),
                    ],
                    to: tower.stream
                )
                guard let embVal = outs["embedding"] else {
                    throw ClipstralError.missingOutput("embedding")
                }
                pending.append(embVal)
            }

            var results: [[Float]] = []
            results.reserveCapacity(pending.count)
            for asyncVal in pending {
                guard let nd = try await asyncVal.ndArray else {
                    throw ClipstralError.missingOutput("embedding")
                }
                results.append(Self.l2Normalize(try Self.readFloats(from: nd)))
            }
            return results
        }
    }

    private func runText(tokenIDs: [Int32], eosIndex: Int32) async throws -> [Float] {
        let tower = textTower
        let padID = tokenizer.padTokenID
        return try await tower.mutex.withLock {
            let (fn, paddedIDs) = try Self.selectTextFunction(tower: tower, tokenIDs: tokenIDs, padID: padID)
            let idsArr = NDArray(scalars: paddedIDs, shape: [1, paddedIDs.count])
            let eosArr = NDArray(scalars: [eosIndex], shape: [1])
            let outs = try fn.encode(
                inputs: [
                    "input_ids": .init(idsArr),
                    "eos_index": .init(eosArr),
                ],
                to: tower.stream
            )
            guard let asyncVal = outs["embedding"], let nd = try await asyncVal.ndArray else {
                throw ClipstralError.missingOutput("embedding")
            }
            return try Self.readFloats(from: nd)
        }
    }

    private static func selectTextFunction(
        tower: LoadedTower,
        tokenIDs: [Int32],
        padID: Int32
    ) throws -> (InferenceFunction, [Int32]) {
        if tower.variant.textIsDynamic {
            guard let fn = tower.functions["main"] else {
                throw ClipstralError.missingFunction("main")
            }
            // Dynamic dim has min=2
            var ids = tokenIDs
            if ids.count < 2 { ids.append(padID) }
            return (fn, ids)
        } else {
            let buckets = (tower.variant.textBuckets ?? [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]).sorted()
            let target = buckets.first { $0 >= tokenIDs.count } ?? buckets.last!
            guard let fn = tower.functions["text_\(target)"] else {
                throw ClipstralError.missingFunction("text_\(target)")
            }
            var padded = Array(tokenIDs.prefix(target))
            if padded.count < target {
                padded.append(contentsOf: repeatElement(padID, count: target - padded.count))
            }
            return (fn, padded)
        }
    }

    // MARK: - Image Embeddings

    public func embed(
        image: CGImage,
        size: Int = 448,
        transform: ClipstralTransform = .keepRatio,
        resampler: ClipstralResampler = .area
    ) async throws -> [Float] {
        let prep = try ImagePreprocessor.preprocess(image: image, size: size, transform: transform, resampler: resampler)
        return try await embed(preprocessedImage: prep)
    }

    public func embed(preprocessedImage prep: PreprocessedImage) async throws -> [Float] {
        guard let tower = visionTower else { throw ClipstralError.visionNotLoaded }
        let raw = try await tower.mutex.withLock {
            let (fn, inputs) = try Self.makeVisionInputs(tower: tower, prep: prep, returnPatches: false)
            let outs = try fn.encode(inputs: inputs, to: tower.stream)
            guard let asyncVal = outs["embedding"], let nd = try await asyncVal.ndArray else {
                throw ClipstralError.missingOutput("embedding")
            }
            return try Self.readFloats(from: nd)
        }
        return Self.l2Normalize(raw)
    }

    /// Pipelined batch image embedding via `ComputeStream` on the vision tower.
    public func embed(
        images: [CGImage],
        size: Int = 448,
        transform: ClipstralTransform = .keepRatio,
        resampler: ClipstralResampler = .area
    ) async throws -> [[Float]] {
        guard !images.isEmpty else { return [] }
        guard let tower = visionTower else { throw ClipstralError.visionNotLoaded }
        let preps = try images.map {
            try ImagePreprocessor.preprocess(image: $0, size: size, transform: transform, resampler: resampler)
        }
        return try await tower.mutex.withLock {
            var pending: [InferenceFunction.AsyncValue] = []
            pending.reserveCapacity(preps.count)
            for prep in preps {
                let (fn, inputs) = try Self.makeVisionInputs(tower: tower, prep: prep, returnPatches: false)
                let outs = try fn.encode(inputs: inputs, to: tower.stream)
                guard let asyncVal = outs["embedding"] else {
                    throw ClipstralError.missingOutput("embedding")
                }
                pending.append(asyncVal)
            }
            var results: [[Float]] = []
            results.reserveCapacity(pending.count)
            for asyncVal in pending {
                guard let nd = try await asyncVal.ndArray else {
                    throw ClipstralError.missingOutput("embedding")
                }
                results.append(Self.l2Normalize(try Self.readFloats(from: nd)))
            }
            return results
        }
    }

    // MARK: - Video Embeddings (ComputeStream-pipelined across all frames!)

    /// Embed a sequence of video frames. Defaults match upstream `processor_config.json` (`size = 224`, `keep_ratio`, `area`).
    public func embed(
        videoFrames: [CGImage],
        size: Int = 224,
        transform: ClipstralTransform = .keepRatio,
        resampler: ClipstralResampler = .area
    ) async throws -> [Float] {
        guard !videoFrames.isEmpty else {
            throw ClipstralError.emptyInput("videoFrames must not be empty")
        }
        let preps = try videoFrames.map {
            try ImagePreprocessor.preprocess(image: $0, size: size, transform: transform, resampler: resampler)
        }
        return try await embed(preprocessedVideoFrames: preps)
    }

    public func embed(preprocessedVideoFrames preps: [PreprocessedImage]) async throws -> [Float] {
        guard !preps.isEmpty else {
            throw ClipstralError.emptyInput("preprocessedVideoFrames must not be empty")
        }
        guard let vTower = visionTower else { throw ClipstralError.visionNotLoaded }
        guard let tTower = temporalTower else { throw ClipstralError.temporalNotLoaded }

        let mergedH = preps[0].mergedH
        let mergedW = preps[0].mergedW
        let nMergedPerFrame = preps[0].nMerged
        for p in preps {
            guard p.mergedH == mergedH && p.mergedW == mergedW else {
                throw ClipstralError.invalidShape("All video frames must share identical preprocessed grid dimensions")
            }
        }

        // Stage 1: Single batched ViT pass when `encode_patches` supports dynamic batch B > 1,
        // otherwise pipeline T B=1 frames back-to-back on visionTower's ComputeStream.
        let frameTokens: [Float] = try await vTower.mutex.withLock {
            if vTower.variant.visionIsDynamic,
               preps.count > 1,
               let fn = vTower.functions["encode_patches"],
               case .ndArray(let patchDesc) = fn.descriptor.inputDescriptor(of: "patches"),
               (patchDesc.shape.first ?? 1) != 1 {
                let inputs = Self.makeBatchedVisionInputs(fn: fn, preps: preps)
                let outs = try fn.encode(inputs: inputs, to: vTower.stream)
                guard let asyncVal = outs["patch_tokens"], let nd = try await asyncVal.ndArray else {
                    throw ClipstralError.missingOutput("patch_tokens")
                }
                return try Self.readFloats(from: nd)
            }

            var pending: [InferenceFunction.AsyncValue] = []
            pending.reserveCapacity(preps.count)
            for prep in preps {
                let (fn, inputs) = try Self.makeVisionInputs(tower: vTower, prep: prep, returnPatches: true)
                let outs = try fn.encode(inputs: inputs, to: vTower.stream)
                guard let asyncVal = outs["patch_tokens"] else {
                    throw ClipstralError.missingOutput("patch_tokens")
                }
                pending.append(asyncVal)
            }
            var flat = [Float]()
            flat.reserveCapacity(preps.count * nMergedPerFrame * 1024)
            for asyncVal in pending {
                guard let nd = try await asyncVal.ndArray else {
                    throw ClipstralError.missingOutput("patch_tokens")
                }
                flat.append(contentsOf: try Self.readFloats(from: nd))
            }
            return flat
        }

        // Stage 2: Run 4-layer TemporalTokenEncoder + contrastive_pre_norm + amax + visual_projection
        let totalTokens = preps.count * nMergedPerFrame
        let (cos3D, sin3D) = ClipstralRoPE.temporal3D(nFrames: preps.count, mergedH: mergedH, mergedW: mergedW)

        let raw = try await tTower.mutex.withLock {
            guard let fn = tTower.functions["main"] else {
                throw ClipstralError.missingFunction("main")
            }
            let ftArr = NDArray(scalars: frameTokens, shape: [1, totalTokens, 1024])
            let cosArr = NDArray(scalars: cos3D, shape: [1, totalTokens, 64])
            let sinArr = NDArray(scalars: sin3D, shape: [1, totalTokens, 64])
            let outs = try fn.encode(
                inputs: [
                    "frame_tokens": .init(ftArr),
                    "rope_cos": .init(cosArr),
                    "rope_sin": .init(sinArr),
                ],
                to: tTower.stream
            )
            guard let asyncVal = outs["embedding"], let nd = try await asyncVal.ndArray else {
                throw ClipstralError.missingOutput("embedding")
            }
            return try Self.readFloats(from: nd)
        }
        return Self.l2Normalize(raw)
    }

    public func embed(
        videoURL: URL,
        frameCount: Int = 16,
        size: Int = 224,
        transform: ClipstralTransform = .keepRatio,
        resampler: ClipstralResampler = .area
    ) async throws -> [Float] {
        let frames = try await VideoDecoder.decodeFrames(from: videoURL, frameCount: frameCount)
        return try await embed(videoFrames: frames, size: size, transform: transform, resampler: resampler)
    }

    // MARK: - Similarity

    public static func cosineSimilarity(_ a: [Float], _ b: [Float]) -> Float {
        precondition(a.count == b.count)
        var dot: Float = 0
        vDSP_dotpr(a, 1, b, 1, &dot, vDSP_Length(a.count))
        return dot
    }

    public func scaledLogit(_ a: [Float], _ b: [Float]) -> Float {
        expf(manifest.logitScale) * Self.cosineSimilarity(a, b)
    }

    // MARK: - Helpers

    private static func makeVisionInputs(
        tower: LoadedTower,
        prep: PreprocessedImage,
        returnPatches: Bool
    ) throws -> (InferenceFunction, [String: InferenceFunction.AsyncValue]) {
        let fnName: String
        if tower.variant.visionIsDynamic {
            fnName = returnPatches ? "encode_patches" : "encode_image"
        } else {
            let prefix = returnPatches ? "encode_patches" : "encode_image"
            fnName = "\(prefix)_\(prep.height)x\(prep.width)"
        }
        guard let fn = tower.functions[fnName] else {
            throw ClipstralError.missingFunction(fnName)
        }

        let (cos2D, sin2D) = ClipstralRoPE.vision2DBlocked(gridH: prep.gridH, gridW: prep.gridW)
        let nm = prep.nMerged

        // Detect whether the function expects float16 or float32 patches from its descriptor
        let patchScalarType: NDArray.ScalarType
        if case .ndArray(let desc) = fn.descriptor.inputDescriptor(of: "patches") {
            patchScalarType = desc.scalarType
        } else {
            patchScalarType = .float16
        }

        let patchArr: NDArray
        if patchScalarType == .float16 {
            patchArr = NDArray(scalars: prep.toBlockedPatchesFloat16(), shape: [1, nm, 4, 588])
        } else {
            patchArr = NDArray(scalars: prep.toBlockedPatchesFloat32(), shape: [1, nm, 4, 588])
        }
        let ropeScalarType: NDArray.ScalarType
        if case .ndArray(let desc) = fn.descriptor.inputDescriptor(of: "rope_cos") {
            ropeScalarType = desc.scalarType
        } else {
            ropeScalarType = .float32
        }
        let cosArr: NDArray
        let sinArr: NDArray
        if ropeScalarType == .float16 {
            cosArr = NDArray(scalars: cos2D.map(Float16.init), shape: [1, nm, 4, 64])
            sinArr = NDArray(scalars: sin2D.map(Float16.init), shape: [1, nm, 4, 64])
        } else {
            cosArr = NDArray(scalars: cos2D, shape: [1, nm, 4, 64])
            sinArr = NDArray(scalars: sin2D, shape: [1, nm, 4, 64])
        }
        return (fn, [
            "patches": .init(patchArr),
            "rope_cos": .init(cosArr),
            "rope_sin": .init(sinArr),
        ])
    }

    private static func makeBatchedVisionInputs(
        fn: InferenceFunction,
        preps: [PreprocessedImage]
    ) -> [String: InferenceFunction.AsyncValue] {
        let b = preps.count
        let nm = preps[0].nMerged
        let (cos2D, sin2D) = ClipstralRoPE.vision2DBlocked(gridH: preps[0].gridH, gridW: preps[0].gridW)

        let patchScalarType: NDArray.ScalarType
        if case .ndArray(let desc) = fn.descriptor.inputDescriptor(of: "patches") {
            patchScalarType = desc.scalarType
        } else {
            patchScalarType = .float16
        }

        let patchArr: NDArray
        if patchScalarType == .float16 {
            var all = [Float16]()
            all.reserveCapacity(b * nm * 4 * 588)
            for p in preps { all.append(contentsOf: p.toBlockedPatchesFloat16()) }
            patchArr = NDArray(scalars: all, shape: [b, nm, 4, 588])
        } else {
            var all = [Float]()
            all.reserveCapacity(b * nm * 4 * 588)
            for p in preps { all.append(contentsOf: p.toBlockedPatchesFloat32()) }
            patchArr = NDArray(scalars: all, shape: [b, nm, 4, 588])
        }

        let ropeScalarType: NDArray.ScalarType
        if case .ndArray(let desc) = fn.descriptor.inputDescriptor(of: "rope_cos") {
            ropeScalarType = desc.scalarType
        } else {
            ropeScalarType = .float32
        }
        let cosArr: NDArray
        let sinArr: NDArray
        if ropeScalarType == .float16 {
            cosArr = NDArray(scalars: cos2D.map(Float16.init), shape: [1, nm, 4, 64])
            sinArr = NDArray(scalars: sin2D.map(Float16.init), shape: [1, nm, 4, 64])
        } else {
            cosArr = NDArray(scalars: cos2D, shape: [1, nm, 4, 64])
            sinArr = NDArray(scalars: sin2D, shape: [1, nm, 4, 64])
        }
        return [
            "patches": .init(patchArr),
            "rope_cos": .init(cosArr),
            "rope_sin": .init(sinArr),
        ]
    }

    private static func readFloats(from nd: NDArray) throws -> [Float] {
        let total = nd.shape.reduce(1, *)
        switch nd.scalarType {
        case .float32:
            return nd.view(as: Float.self).withUnsafePointer { ptr, _, _ in
                Array(UnsafeBufferPointer(start: ptr, count: total))
            }
        case .float16:
            return nd.view(as: Float16.self).withUnsafePointer { ptr, _, _ in
                (0..<total).map { Float(ptr[$0]) }
            }
        default:
            throw ClipstralError.unsupportedScalarType(String(describing: nd.scalarType))
        }
    }

    public static func l2Normalize(_ v: [Float]) -> [Float] {
        var sumSq: Float = 0
        vDSP_svesq(v, 1, &sumSq, vDSP_Length(v.count))
        let norm = max(sqrtf(sumSq), 1e-12)
        var invNorm = 1.0 / norm
        var out = [Float](repeating: 0, count: v.count)
        vDSP_vsmul(v, 1, &invNorm, &out, 1, vDSP_Length(v.count))
        return out
    }
}
