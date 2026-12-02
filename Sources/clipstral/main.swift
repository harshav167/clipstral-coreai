import ArgumentParser
import CoreGraphics
import Foundation
import ImageIO
import MistralMultimodalEmbed

@main
struct ClipstralCLI: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "clipstral",
        abstract: "macOS 27+ Apple Core AI CLI for Mistral-Multimodal-Embed-1B (Clipstral-1B)",
        subcommands: [
            Models.self,
            Embed.self,
            TokCheck.self,
            PixCheck.self,
            RefCheck.self,
            Latency.self,
            Stress.self,
            RetrievalBench.self,
        ]
    )
}

// MARK: - Shared Options

struct BundleOptions: ParsableArguments {
    @Option(name: .long, help: "Path to release bundle directory containing manifest.json.")
    var bundle: String = "artifacts"

    @Option(name: .long, help: "Variant ID from manifest.json (defaults to manifest default).")
    var variant: String?

    @Option(name: .long, help: "Text compute unit: gpu | ane | cpu | auto.")
    var textUnit: String = "gpu"

    @Option(name: .long, help: "Vision compute unit: gpu | ane | cpu | auto.")
    var visionUnit: String = "gpu"

    @Option(name: .long, help: "Temporal compute unit: gpu | ane | cpu | auto.")
    var temporalUnit: String = "gpu"

    @Option(name: .long, help: "Optional per-modality text variant ID override.")
    var textVariant: String?

    @Option(name: .long, help: "Optional per-modality vision variant ID override.")
    var visionVariant: String?

    @Option(name: .long, help: "Optional per-modality temporal variant ID override.")
    var temporalVariant: String?

    func makePlacement() throws -> ClipstralPlacement {
        func parse(_ s: String) throws -> ClipstralComputeUnit {
            guard let u = ClipstralComputeUnit(rawValue: s.lowercased()) else {
                throw ValidationError("Invalid compute unit '\(s)'; expected gpu | ane | cpu | auto")
            }
            return u
        }
        return ClipstralPlacement(
            text: try parse(textUnit),
            vision: try parse(visionUnit),
            temporal: try parse(temporalUnit),
            textVariantID: textVariant,
            visionVariantID: visionVariant,
            temporalVariantID: temporalVariant
        )
    }
}

func loadCGImage(at path: String) throws -> CGImage {
    let url = URL(fileURLWithPath: path)
    guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
          let img = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
        throw ValidationError("Could not decode image at \(path)")
    }
    return img
}

// MARK: - Subcommands

extension ClipstralCLI {
    struct Models: AsyncParsableCommand {
        static let configuration = CommandConfiguration(abstract: "List variants in manifest.json.")
        @Option(name: .long) var bundle: String = "artifacts"

        func run() async throws {
            let manifest = try ClipstralModelStore.loadManifest(at: URL(fileURLWithPath: bundle))
            print("Upstream: \(manifest.upstreamRepo) @ \(manifest.upstreamRevision.prefix(12))")
            print("Default variant: \(manifest.defaultVariant)")
            print("\("ID".padded(20)) \("Target".padded(6)) \("Precision".padded(14)) \("Size(MB)".paddedLeft(9))  Status")
            for v in manifest.variants {
                let mark = v.id == manifest.defaultVariant ? "*" : ""
                let sz = String(format: "%9.1f", v.totalSizeMB)
                print("\(v.id.padded(20)) \(v.target.rawValue.padded(6)) \(v.precision.padded(14)) \(sz)  \(mark)")
            }
        }
    }

    struct Embed: AsyncParsableCommand {
        static let configuration = CommandConfiguration(abstract: "Embed text, an image, or a video and print JSON vector.")
        @OptionGroup var opts: BundleOptions
        @Option(name: .long) var text: String?
        @Option(name: .long) var image: String?
        @Option(name: .long) var video: String?
        @Option(name: .long) var size: Int?
        @Option(name: .long) var frames: Int = 16
        @Option(name: .long) var transform: String = "keep_ratio"
        @Option(name: .long) var resampler: String = "area"

        func run() async throws {
            guard let t = ClipstralTransform(rawValue: transform) else {
                throw ValidationError("Invalid transform: \(transform)")
            }
            guard let r = ClipstralResampler(rawValue: resampler) else {
                throw ValidationError("Invalid resampler: \(resampler)")
            }
            let placement = try opts.makePlacement()
            let needVision = (image != nil || video != nil)
            let needTemporal = (video != nil)
            let model = try await MistralMultimodalEmbed(
                bundleURL: URL(fileURLWithPath: opts.bundle),
                variant: opts.variant,
                placement: placement,
                loadVision: needVision,
                loadTemporal: needTemporal
            )
            let vec: [Float]
            if let txt = text {
                vec = try await model.embed(text: txt)
            } else if let imgPath = image {
                vec = try await model.embed(image: try loadCGImage(at: imgPath), size: size ?? 448, transform: t, resampler: r)
            } else if let vidPath = video {
                vec = try await model.embed(videoURL: URL(fileURLWithPath: vidPath), frameCount: frames, size: size ?? 224, transform: t, resampler: r)
            } else {
                throw ValidationError("Provide one of --text, --image, or --video")
            }
            let data = try JSONEncoder().encode(vec)
            print(String(decoding: data, as: UTF8.self))
        }
    }

    struct TokCheck: AsyncParsableCommand {
        static let configuration = CommandConfiguration(commandName: "tokcheck", abstract: "Verify 100% exact tokenizer parity against frozen HF fixture.")
        @Option(name: .long) var tokenizer: String
        @Option(name: .long) var fixture: String

        struct CaseRow: Decodable {
            let text: String
            let ids: [Int32]
        }

        func run() async throws {
            let tok = try ClipstralTokenizer(tokenizerJSONURL: URL(fileURLWithPath: tokenizer))
            let rows = try JSONDecoder().decode([CaseRow].self, from: Data(contentsOf: URL(fileURLWithPath: fixture)))
            var mismatches = 0
            for (idx, row) in rows.enumerated() {
                let got = tok.encode(row.text, maxTokens: 8192, addSpecialTokens: true)
                if got != row.ids {
                    if mismatches < 10 {
                        print("MISMATCH #\(idx): text=\(row.text.debugDescription)")
                        print("  expected(\(row.ids.count)): \(row.ids.prefix(20))")
                        print("  got(\(got.count)):      \(got.prefix(20))")
                    }
                    mismatches += 1
                }
            }
            let matched = rows.count - mismatches
            print("tokcheck: \(matched)/\(rows.count) exact matches (\(mismatches) mismatches)")
            if mismatches > 0 { throw ExitCode(1) }
        }
    }

    struct PixCheck: AsyncParsableCommand {
        static let configuration = CommandConfiguration(commandName: "pixcheck", abstract: "Verify float-first pixel preprocessing parity (<= 1e-5) against upstream fixture.")
        @Option(name: .long) var fixture: String
        @Option(name: .long) var tolerance: Float = 1e-5

        struct CaseRow: Decodable {
            let name: String
            let width: Int
            let height: Int
            let size: Int
            let transform: String
            let resampler: String
            let rgbFile: String
            let expectedFile: String
            let expectedH: Int
            let expectedW: Int
        }

        func run() async throws {
            let fixtureURL = URL(fileURLWithPath: fixture)
            let baseDir = fixtureURL.deletingLastPathComponent()
            let rows = try JSONDecoder().decode([CaseRow].self, from: Data(contentsOf: fixtureURL))
            var worst: Float = 0
            var failures = 0
            for row in rows {
                let rgbData = try Data(contentsOf: baseDir.appendingPathComponent(row.rgbFile))
                let expData = try Data(contentsOf: baseDir.appendingPathComponent(row.expectedFile))
                let expFloats: [Float] = expData.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
                let prep = ImagePreprocessor.preprocess(
                    rgbBytes: Array(rgbData),
                    width: row.width,
                    height: row.height,
                    size: row.size,
                    transform: ClipstralTransform(rawValue: row.transform)!,
                    resampler: ClipstralResampler(rawValue: row.resampler)!
                )
                guard prep.height == row.expectedH && prep.width == row.expectedW else {
                    print("FAIL \(row.name): shape (\(prep.height),\(prep.width)) != (\(row.expectedH),\(row.expectedW))")
                    failures += 1
                    continue
                }
                var maxAbs: Float = 0
                for i in 0..<expFloats.count {
                    let d = abs(prep.chw[i] - expFloats[i])
                    if d > maxAbs { maxAbs = d }
                }
                worst = max(worst, maxAbs)
                let ok = maxAbs <= tolerance
                print("\(ok ? "PASS" : "FAIL") \(row.name.padded(36)) shape=\(prep.height)x\(prep.width) max_abs=\(String(format: "%.2e", maxAbs))")
                if !ok { failures += 1 }
            }
            print(String(format: "pixcheck: %d/%d passed (worst max_abs=%.2e, tol=%.2e)", rows.count - failures, rows.count, worst, tolerance))
            if failures > 0 { throw ExitCode(1) }
        }
    }

    struct RefCheck: AsyncParsableCommand {
        static let configuration = CommandConfiguration(commandName: "refcheck", abstract: "Verify Swift Core AI vector parity against frozen upstream fp32 CPU oracle.")
        @OptionGroup var opts: BundleOptions
        @Option(name: .long) var fixture: String
        @Option(name: .long) var minTextCos: Float = 0.999
        @Option(name: .long) var minVisionCos: Float = 0.999
        @Option(name: .long) var minVideoCos: Float = 0.9985

        struct TextCase: Decodable {
            let name: String
            let text: String
            let expected: [Float]
        }
        struct ImageCase: Decodable {
            let name: String
            let width: Int
            let height: Int
            let size: Int
            let transform: String
            let resampler: String
            let rgbFile: String
            let expected: [Float]
        }
        struct VideoCase: Decodable {
            let name: String
            let numFrames: Int
            let width: Int
            let height: Int
            let size: Int
            let transform: String
            let resampler: String
            let framesRGBFile: String
            let expected: [Float]
        }
        struct FixtureFile: Decodable {
            let texts: [TextCase]
            let images: [ImageCase]
            let videos: [VideoCase]
        }

        func run() async throws {
            let fixtureURL = URL(fileURLWithPath: fixture)
            let baseDir = fixtureURL.deletingLastPathComponent()
            let fx = try JSONDecoder().decode(FixtureFile.self, from: Data(contentsOf: fixtureURL))
            let placement = try opts.makePlacement()
            let model = try await MistralMultimodalEmbed(
                bundleURL: URL(fileURLWithPath: opts.bundle),
                variant: opts.variant,
                placement: placement,
                loadVision: !fx.images.isEmpty || !fx.videos.isEmpty,
                loadTemporal: !fx.videos.isEmpty
            )

            var textCoses: [Float] = []
            for tc in fx.texts {
                let got = try await model.embed(text: tc.text)
                let c = MistralMultimodalEmbed.cosineSimilarity(got, tc.expected)
                textCoses.append(c)
            }
            var imgCoses: [Float] = []
            for ic in fx.images {
                let rgb = Array(try Data(contentsOf: baseDir.appendingPathComponent(ic.rgbFile)))
                let prep = ImagePreprocessor.preprocess(
                    rgbBytes: rgb, width: ic.width, height: ic.height, size: ic.size,
                    transform: ClipstralTransform(rawValue: ic.transform)!,
                    resampler: ClipstralResampler(rawValue: ic.resampler)!
                )
                let got = try await model.embed(preprocessedImage: prep)
                imgCoses.append(MistralMultimodalEmbed.cosineSimilarity(got, ic.expected))
            }
            var vidCoses: [Float] = []
            for vc in fx.videos {
                let raw = Array(try Data(contentsOf: baseDir.appendingPathComponent(vc.framesRGBFile)))
                let frameBytes = vc.width * vc.height * 3
                var preps: [PreprocessedImage] = []
                for f in 0..<vc.numFrames {
                    let slice = Array(raw[(f * frameBytes)..<((f + 1) * frameBytes)])
                    preps.append(ImagePreprocessor.preprocess(
                        rgbBytes: slice, width: vc.width, height: vc.height, size: vc.size,
                        transform: ClipstralTransform(rawValue: vc.transform)!,
                        resampler: ClipstralResampler(rawValue: vc.resampler)!
                    ))
                }
                let got = try await model.embed(preprocessedVideoFrames: preps)
                vidCoses.append(MistralMultimodalEmbed.cosineSimilarity(got, vc.expected))
            }

            func summarize(_ label: String, _ xs: [Float], _ minBar: Float) -> Bool {
                guard !xs.isEmpty else { return true }
                let s = xs.sorted()
                let med = s[s.count / 2]
                let mn = s.first!
                let ok = mn >= minBar
                print("\(ok ? "PASS" : "FAIL") \(label.padded(8)) n=\(String(format: "%2d", xs.count))  median=\(String(format: "%.6f", med))  min=\(String(format: "%.6f", mn))  (bar>=\(String(format: "%.4f", minBar)))")
                return ok
            }
            let ok1 = summarize("text", textCoses, minTextCos)
            let ok2 = summarize("vision", imgCoses, minVisionCos)
            let ok3 = summarize("video", vidCoses, minVideoCos)
            if !(ok1 && ok2 && ok3) { throw ExitCode(1) }
        }
    }

    struct Latency: AsyncParsableCommand {
        static let configuration = CommandConfiguration(abstract: "Benchmark Swift Core AI cold load and warm median latency across text, vision, and video.")
        @OptionGroup var opts: BundleOptions
        @Option(name: .long) var reps: Int = 10

        func run() async throws {
            let placement = try opts.makePlacement()
            let tLoad0 = SuspendingClock.now
            let model = try await MistralMultimodalEmbed(
                bundleURL: URL(fileURLWithPath: opts.bundle),
                variant: opts.variant,
                placement: placement,
                loadVision: true,
                loadTemporal: true
            )
            let loadSec = durationMs(from: tLoad0) / 1000.0
            print("Variant=\(await model.variantID) (text=\(placement.text.rawValue) vision=\(placement.vision.rawValue) temporal=\(placement.temporal.rawValue)) load=\(String(format: "%.2f", loadSec))s")

            // Text timings
            for len in [16, 32, 128, 512, 2048] {
                let ids: [Int32] = [1] + [Int32](repeating: 1000, count: len - 2) + [2]
                let _ = try await model.embed(tokenIDs: ids)
                var ts: [Double] = []
                for _ in 0..<reps {
                    let t0 = SuspendingClock.now
                    let _ = try await model.embed(tokenIDs: ids)
                    ts.append(durationMs(from: t0))
                }
                ts.sort()
                print(String(format: "  Text   S=%4d: median=%7.2f ms (min=%7.2f ms)", len, ts[ts.count / 2], ts.first!))
            }

            // Vision timings
            let defaultID = await model.variantID
            let visSpecID = placement.visionVariantID ?? defaultID
            let visBuckets = await model.manifest.variant(id: visSpecID)?.visionBuckets
            let visShapes: [(Int, Int)] = visBuckets.map { $0.map { ($0[0], $0[1]) } }
                ?? [(224, 224), (336, 336), (448, 448), (392, 672), (672, 672)]
            for (h, w) in visShapes {
                let prep = PreprocessedImage(chw: [Float](repeating: 0.1, count: 3 * h * w), height: h, width: w)
                let _ = try await model.embed(preprocessedImage: prep)
                var ts: [Double] = []
                for _ in 0..<reps {
                    let t0 = SuspendingClock.now
                    let _ = try await model.embed(preprocessedImage: prep)
                    ts.append(durationMs(from: t0))
                }
                ts.sort()
                print(String(format: "  Vision %3dx%3d: median=%7.2f ms (min=%7.2f ms)", h, w, ts[ts.count / 2], ts.first!))
            }

            // Video timings (pipelined ComputeStream!)
            for (nf, sz) in [(8, 224), (16, 224), (16, 336)] {
                let frames = (0..<nf).map { _ in PreprocessedImage(chw: [Float](repeating: 0.1, count: 3 * sz * sz), height: sz, width: sz) }
                let _ = try await model.embed(preprocessedVideoFrames: frames)
                var ts: [Double] = []
                for _ in 0..<max(4, reps / 2) {
                    let t0 = SuspendingClock.now
                    let _ = try await model.embed(preprocessedVideoFrames: frames)
                    ts.append(durationMs(from: t0))
                }
                ts.sort()
                print(String(format: "  Video  %2df@%3d: median=%7.2f ms (min=%7.2f ms)", nf, sz, ts[ts.count / 2], ts.first!))
            }
        }
    }

    struct Stress: AsyncParsableCommand {
        static let configuration = CommandConfiguration(abstract: "Verify 0 GPU buffer tearing across 100 concurrent async embed() calls.")
        @OptionGroup var opts: BundleOptions
        @Option(name: .long) var count: Int = 100

        func run() async throws {
            let placement = try opts.makePlacement()
            let model = try await MistralMultimodalEmbed(
                bundleURL: URL(fileURLWithPath: opts.bundle),
                variant: opts.variant,
                placement: placement,
                loadVision: true,
                loadTemporal: false
            )

            let samples = [
                "A sleek red sports car parked along an alpine pass at sunrise.",
                "Minimalist Scandinavian interior design with warm oak furniture.",
                "京都の古い寺院と紅葉の風景、静かな朝。",
                "Underwater coral reef teeming with bioluminescent jellyfish.",
            ]
            // Sequential golden baseline
            var seqResults: [[Float]] = []
            for s in samples {
                seqResults.append(try await model.embed(text: s))
            }

            let prepA = PreprocessedImage(chw: [Float](repeating: 0.25, count: 3 * 224 * 224), height: 224, width: 224)
            let prepB = PreprocessedImage(chw: [Float](repeating: -0.35, count: 3 * 224 * 224), height: 224, width: 224)
            let imgRefA = try await model.embed(preprocessedImage: prepA)
            let imgRefB = try await model.embed(preprocessedImage: prepB)

            // Fire `count` concurrent tasks across BOTH text and vision!
            let mismatches = try await withThrowingTaskGroup(of: Int.self) { group in
                for i in 0..<count {
                    let sIdx = i % samples.count
                    let text = samples[sIdx]
                    let expectedText = seqResults[sIdx]
                    group.addTask {
                        let got = try await model.embed(text: text)
                        return got == expectedText ? 0 : 1
                    }
                    if i < count / 2 {
                        let isA = (i % 2 == 0)
                        let p = isA ? prepA : prepB
                        let expectedImg = isA ? imgRefA : imgRefB
                        group.addTask {
                            let got = try await model.embed(preprocessedImage: p)
                            return got == expectedImg ? 0 : 1
                        }
                    }
                }
                var bad = 0
                for try await m in group { bad += m }
                return bad
            }
            let total = count + count / 2
            print("stress: \(total - mismatches)/\(total) bit-exact concurrent calls (\(mismatches) torn/mismatched)")
            if mismatches > 0 { throw ExitCode(1) }
        }
    }

    struct RetrievalBench: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "retrieval-bench",
            abstract: "Embed all text/image pairs in a retrieval benchmark fixture in one load and write JSON embeddings."
        )
        @OptionGroup var opts: BundleOptions
        @Option(name: .long) var fixture: String
        @Option(name: .long) var out: String

        struct Item: Decodable {
            let id: Int
            let caption: String
            let imageFile: String
        }
        struct Output: Encodable {
            let textEmbeds: [[Float]]
            let imageEmbeds: [[Float]]
        }

        func run() async throws {
            let fxURL = URL(fileURLWithPath: fixture)
            let baseDir = fxURL.deletingLastPathComponent()
            let items = try JSONDecoder().decode([Item].self, from: Data(contentsOf: fxURL))
            let placement = try opts.makePlacement()
            let model = try await MistralMultimodalEmbed(
                bundleURL: URL(fileURLWithPath: opts.bundle),
                variant: opts.variant,
                placement: placement,
                loadVision: true,
                loadTemporal: false
            )
            let captions = items.map(\.caption)
            let imgs = try items.map { try loadCGImage(at: baseDir.appendingPathComponent($0.imageFile).path) }
            let tVecs = try await model.embed(texts: captions)
            let iVecs = try await model.embed(images: imgs, size: 448, transform: .keepRatio, resampler: .area)
            let payload = Output(textEmbeds: tVecs, imageEmbeds: iVecs)
            try JSONEncoder().encode(payload).write(to: URL(fileURLWithPath: out))
            print("retrieval-bench: embedded \(items.count) text+image pairs -> \(out)")
        }
    }
}

private func durationMs(from start: SuspendingClock.Instant) -> Double {
    let d = SuspendingClock.now - start
    return Double(d.components.seconds) * 1000.0 + Double(d.components.attoseconds) / 1e15
}

private extension String {
    func padded(_ width: Int) -> String {
        count >= width ? self : self + String(repeating: " ", count: width - count)
    }
    func paddedLeft(_ width: Int) -> String {
        count >= width ? self : String(repeating: " ", count: width - count) + self
    }
}
