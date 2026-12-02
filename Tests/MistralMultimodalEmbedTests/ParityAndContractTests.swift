import Foundation
import Testing
@testable import MistralMultimodalEmbed

@Suite("MistralMultimodalEmbed Unit Contracts")
struct ParityAndContractTests {
    @Test("keep_ratio rounds up to multiples of 28 matching upstream")
    func keepRatioRounding() {
        #expect(ImagePreprocessor.keepRatioSize(height: 200, width: 900, maxSize: 672) == (168, 672))
        #expect(ImagePreprocessor.keepRatioSize(height: 1000, width: 1000, maxSize: 448) == (448, 448))
        #expect(ImagePreprocessor.keepRatioSize(height: 720, width: 1280, maxSize: 448) == (252, 448))
        #expect(ImagePreprocessor.keepRatioSize(height: 1080, width: 1920, maxSize: 224) == (140, 224))
    }

    @Test("VideoDecoder linspace frame sampling matches np.linspace().round()")
    func videoSampling() {
        #expect(VideoDecoder.sampleFrameIndices(totalFrames: 1, count: 4) == [0, 0, 0, 0])
        #expect(VideoDecoder.sampleFrameIndices(totalFrames: 16, count: 16) == Array(0..<16))
        #expect(VideoDecoder.sampleFrameIndices(totalFrames: 100, count: 5) == [0, 25, 50, 74, 99])
    }

    @Test("L2 normalization returns unit-norm vector")
    func l2Norm() {
        let v = MistralMultimodalEmbed.l2Normalize([3.0, 4.0])
        #expect(abs(v[0] - 0.6) < 1e-6)
        #expect(abs(v[1] - 0.8) < 1e-6)
    }

    @Test("2D blocked RoPE and 3D temporal RoPE produce expected lengths and finite values")
    func ropeShapes() {
        let (c2, s2) = ClipstralRoPE.vision2DBlocked(gridH: 16, gridW: 16)
        #expect(c2.count == 16 * 16 * 64)
        #expect(s2.count == 16 * 16 * 64)
        let ok2 = c2.allSatisfy(\.isFinite)
        #expect(ok2)

        let (c3, s3) = ClipstralRoPE.temporal3D(nFrames: 16, mergedH: 8, mergedW: 8)
        #expect(c3.count == 16 * 64 * 64)
        #expect(s3.count == 16 * 64 * 64)
        let ok3 = c3.allSatisfy(\.isFinite)
        #expect(ok3)
    }
}
