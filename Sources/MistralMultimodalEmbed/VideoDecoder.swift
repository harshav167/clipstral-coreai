import AVFoundation
import CoreGraphics
import Foundation

/// Video frame extractor matching upstream `MistralContrastiveVideoProcessor.sample_frames`:
/// `np.linspace(0, total_num_frames - 1, count).round().astype(int)`.
public enum VideoDecoder {
    public static func sampleFrameIndices(totalFrames: Int, count: Int) -> [Int] {
        precondition(totalFrames > 0 && count > 0, "Video sampling requires at least one frame")
        if count == 1 { return [0] }
        let last = Double(totalFrames - 1)
        let denom = Double(count - 1)
        return (0..<count).map { i in
            let pos = (Double(i) * last) / denom
            return min(max(Int(pos.rounded(.toNearestOrEven)), 0), totalFrames - 1)
        }
    }

    /// Extract `frameCount` evenly spaced frames from a video file using AVFoundation.
    public static func decodeFrames(from url: URL, frameCount: Int = 16) async throws -> [CGImage] {
        let asset = AVURLAsset(url: url)
        let tracks = try await asset.loadTracks(withMediaType: .video)
        guard let track = tracks.first else {
            throw NSError(
                domain: "VideoDecoder",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "No video track found in \(url.path)"]
            )
        }
        let duration = try await asset.load(.duration)
        let nominalFPS = try await track.load(.nominalFrameRate)
        let durationSec = CMTimeGetSeconds(duration)
        guard durationSec > 0 else {
            throw NSError(
                domain: "VideoDecoder",
                code: 2,
                userInfo: [NSLocalizedDescriptionKey: "Video has zero duration: \(url.path)"]
            )
        }
        let fps = nominalFPS > 0 ? Double(nominalFPS) : 30.0
        let estFrames = max(1, Int((durationSec * fps).rounded()))
        let indices = sampleFrameIndices(totalFrames: estFrames, count: frameCount)

        let generator = AVAssetImageGenerator(asset: asset)
        generator.appliesPreferredTrackTransform = true
        generator.requestedTimeToleranceBefore = .zero
        generator.requestedTimeToleranceAfter = .zero

        var frames: [CGImage] = []
        frames.reserveCapacity(frameCount)
        for idx in indices {
            let sec = min(max(Double(idx) / fps, 0.0), max(0.0, durationSec - 1e-4))
            let cmTime = CMTime(seconds: sec, preferredTimescale: 600)
            let (cgImg, _) = try await generator.image(at: cmTime)
            frames.append(cgImg)
        }
        return frames
    }
}
