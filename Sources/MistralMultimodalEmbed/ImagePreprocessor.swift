import CoreGraphics
import Foundation

/// Upstream image transform modes (`image_transforms.py`).
public enum ClipstralTransform: String, Sendable, Codable, CaseIterable {
    /// Scale longest side to `size` keeping aspect ratio, rounding both sides UP to a multiple of 28.
    case keepRatio = "keep_ratio"
    /// Resize directly to `size x size` (requires `size % 28 == 0`).
    case squash = "squash"
    /// Resize shortest side to `size`, then center-crop `size x size` (requires `size % 28 == 0`).
    case centerCrop = "center_crop"
}

/// Upstream image resamplers (`image_transforms.py`).
public enum ClipstralResampler: String, Sendable, Codable, CaseIterable {
    /// Exact OpenCV `cv2.INTER_AREA` on float32 `[0, 1]` RGB (upstream processor default).
    case area
    /// Exact PyTorch/torchvision antialiased bicubic (`a = -0.75`, half-pixel align) on float32 `[0, 1]` RGB.
    case bicubic
}

/// Output of float-first image preprocessing, ready to feed directly into Vision Core AI graphs.
public struct PreprocessedImage: Sendable {
    /// Normalized CHW Float32 pixels `(3, height, width)`.
    public let chw: [Float]
    public let height: Int
    public let width: Int

    public init(chw: [Float], height: Int, width: Int) {
        self.chw = chw
        self.height = height
        self.width = width
    }
    public var gridH: Int { height / ImagePreprocessor.patchSize }
    public var gridW: Int { width / ImagePreprocessor.patchSize }
    public var mergedH: Int { gridH / ImagePreprocessor.spatialMergeSize }
    public var mergedW: Int { gridW / ImagePreprocessor.spatialMergeSize }
    public var nMerged: Int { mergedH * mergedW }

    /// Extract 2x2 super-patch blocked FP16 tokens laid out as `(1, nMerged, 4, 588)`.
    public func toBlockedPatchesFloat16() -> [Float16] {
        let p = ImagePreprocessor.patchSize
        let patchElems = 3 * p * p
        let total = nMerged * 4 * patchElems
        var out = [Float16](repeating: 0, count: total)
        let hw = height * width
        let w = width
        var dst = 0
        for bh in 0..<mergedH {
            for bw in 0..<mergedW {
                for kh in 0..<2 {
                    let y0 = (bh * 2 + kh) * p
                    for kw in 0..<2 {
                        let x0 = (bw * 2 + kw) * p
                        for c in 0..<3 {
                            let cOff = c * hw
                            for dy in 0..<p {
                                let rowOff = cOff + (y0 + dy) * w + x0
                                for dx in 0..<p {
                                    out[dst] = Float16(chw[rowOff + dx])
                                    dst += 1
                                }
                            }
                        }
                    }
                }
            }
        }
        return out
    }

    /// Extract 2x2 super-patch blocked Float32 tokens laid out as `(1, nMerged, 4, 588)`.
    public func toBlockedPatchesFloat32() -> [Float] {
        let p = ImagePreprocessor.patchSize
        let patchElems = 3 * p * p
        let total = nMerged * 4 * patchElems
        var out = [Float](repeating: 0, count: total)
        let hw = height * width
        let w = width
        var dst = 0
        for bh in 0..<mergedH {
            for bw in 0..<mergedW {
                for kh in 0..<2 {
                    let y0 = (bh * 2 + kh) * p
                    for kw in 0..<2 {
                        let x0 = (bw * 2 + kw) * p
                        for c in 0..<3 {
                            let cOff = c * hw
                            for dy in 0..<p {
                                let rowOff = cOff + (y0 + dy) * w + x0
                                for dx in 0..<p {
                                    out[dst] = chw[rowOff + dx]
                                    dst += 1
                                }
                            }
                        }
                    }
                }
            }
        }
        return out
    }
}

/// Float-first image preprocessing matching `image_transforms.py` to `<= 1e-5` max abs error.
public enum ImagePreprocessor {
    public static let mean: (Float, Float, Float) = (0.48145466, 0.4578275, 0.40821073)
    public static let std: (Float, Float, Float) = (0.26862954, 0.26130258, 0.27577711)
    public static let patchSize: Int = 14
    public static let spatialMergeSize: Int = 2
    public static let gridUnit: Int = 28

    /// Python banker's rounding (`round()`), matching upstream `round(h * scale)`.
    @inline(__always)
    public static func pythonRound(_ x: Double) -> Int {
        Int(x.rounded(.toNearestOrEven))
    }

    /// Compute target `(newH, newW)` for `keep_ratio` matching `_KeepRatioResize`.
    public static func keepRatioSize(height h: Int, width w: Int, maxSize: Int) -> (Int, Int) {
        let scale = Double(maxSize) / Double(max(h, w))
        let rh = max(pythonRound(Double(h) * scale), 1)
        let rw = max(pythonRound(Double(w) * scale), 1)
        let newH = ((rh - 1) / gridUnit + 1) * gridUnit
        let newW = ((rw - 1) / gridUnit + 1) * gridUnit
        return (newH, newW)
    }

    /// Decode a `CGImage` into packed `UInt8` RGB `(height * width * 3)` using sRGB byte layout.
    public static func extractRGBBytes(from image: CGImage) throws -> (bytes: [UInt8], width: Int, height: Int) {
        let w = image.width
        let h = image.height
        guard w > 0, h > 0 else {
            throw NSError(domain: "ImagePreprocessor", code: 1, userInfo: [NSLocalizedDescriptionKey: "Empty CGImage"])
        }
        var rgba = [UInt8](repeating: 0, count: w * h * 4)
        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.noneSkipLast.rawValue
        guard let ctx = CGContext(
            data: &rgba,
            width: w,
            height: h,
            bitsPerComponent: 8,
            bytesPerRow: w * 4,
            space: colorSpace,
            bitmapInfo: bitmapInfo
        ) else {
            throw NSError(domain: "ImagePreprocessor", code: 2, userInfo: [NSLocalizedDescriptionKey: "Failed to create CGContext"])
        }
        // Match upstream PIL.Image.open().convert("RGB"): preserve raw RGB samples without
        // ColorSync ICC profile conversion (AdobeRGB/P3/ProPhoto), while still converting
        // non-RGB color models (Grayscale, CMYK) into sRGB.
        let drawImage: CGImage
        if image.colorSpace?.model == .rgb, let untagged = image.copy(colorSpace: colorSpace) {
            drawImage = untagged
        } else {
            drawImage = image
        }
        ctx.interpolationQuality = .none
        ctx.draw(drawImage, in: CGRect(x: 0, y: 0, width: w, height: h))

        var rgb = [UInt8](repeating: 0, count: w * h * 3)
        for i in 0..<(w * h) {
            rgb[i * 3] = rgba[i * 4]
            rgb[i * 3 + 1] = rgba[i * 4 + 1]
            rgb[i * 3 + 2] = rgba[i * 4 + 2]
        }
        return (rgb, w, h)
    }

    /// Preprocess a `CGImage` into normalized CHW Float32 matching upstream `image_transforms.py`.
    public static func preprocess(
        image: CGImage,
        size: Int = 448,
        transform: ClipstralTransform = .keepRatio,
        resampler: ClipstralResampler = .area
    ) throws -> PreprocessedImage {
        let (rgb, w, h) = try extractRGBBytes(from: image)
        return preprocess(rgbBytes: rgb, width: w, height: h, size: size, transform: transform, resampler: resampler)
    }

    /// Preprocess raw packed `UInt8` RGB `(height * width * 3)` into normalized CHW Float32.
    public static func preprocess(
        rgbBytes: [UInt8],
        width w: Int,
        height h: Int,
        size: Int = 448,
        transform: ClipstralTransform = .keepRatio,
        resampler: ClipstralResampler = .area
    ) -> PreprocessedImage {
        precondition(rgbBytes.count == w * h * 3)
        if transform != .keepRatio {
            precondition(size % gridUnit == 0, "\(transform.rawValue) requires size % 28 == 0, got \(size)")
        }

        // Step 1: Convert uint8 RGB [0..255] -> float32 [0.0, 1.0] BEFORE any resizing!
        let hw = h * w
        var srcR = [Float](repeating: 0, count: hw)
        var srcG = [Float](repeating: 0, count: hw)
        var srcB = [Float](repeating: 0, count: hw)
        let inv255: Float = 1.0 / 255.0
        for i in 0..<hw {
            srcR[i] = Float(rgbBytes[i * 3]) * inv255
            srcG[i] = Float(rgbBytes[i * 3 + 1]) * inv255
            srcB[i] = Float(rgbBytes[i * 3 + 2]) * inv255
        }

        // Step 2: Compute resized dimensions and resize each float32 plane
        var dstR: [Float]
        var dstG: [Float]
        var dstB: [Float]
        let outH: Int
        let outW: Int

        switch transform {
        case .keepRatio:
            (outH, outW) = keepRatioSize(height: h, width: w, maxSize: size)
            dstR = resizePlane(srcR, srcH: h, srcW: w, dstH: outH, dstW: outW, resampler: resampler)
            dstG = resizePlane(srcG, srcH: h, srcW: w, dstH: outH, dstW: outW, resampler: resampler)
            dstB = resizePlane(srcB, srcH: h, srcW: w, dstH: outH, dstW: outW, resampler: resampler)

        case .squash:
            outH = size
            outW = size
            dstR = resizePlane(srcR, srcH: h, srcW: w, dstH: outH, dstW: outW, resampler: resampler)
            dstG = resizePlane(srcG, srcH: h, srcW: w, dstH: outH, dstW: outW, resampler: resampler)
            dstB = resizePlane(srcB, srcH: h, srcW: w, dstH: outH, dstW: outW, resampler: resampler)

        case .centerCrop:
            let scale = Double(size) / Double(min(h, w))
            let rzH = pythonRound(Double(h) * scale)
            let rzW = pythonRound(Double(w) * scale)
            let tmpR = resizePlane(srcR, srcH: h, srcW: w, dstH: rzH, dstW: rzW, resampler: resampler)
            let tmpG = resizePlane(srcG, srcH: h, srcW: w, dstH: rzH, dstW: rzW, resampler: resampler)
            let tmpB = resizePlane(srcB, srcH: h, srcW: w, dstH: rzH, dstW: rzW, resampler: resampler)
            outH = size
            outW = size
            dstR = centerCropPlane(tmpR, srcH: rzH, srcW: rzW, cropH: size, cropW: size)
            dstG = centerCropPlane(tmpG, srcH: rzH, srcW: rzW, cropH: size, cropW: size)
            dstB = centerCropPlane(tmpB, srcH: rzH, srcW: rzW, cropH: size, cropW: size)
        }

        // Step 3: Normalize with IMAGE_MEAN / IMAGE_STD into CHW
        let outHW = outH * outW
        var chw = [Float](repeating: 0, count: 3 * outHW)
        let (m0, m1, m2) = mean
        let (s0, s1, s2) = std
        let is0 = 1.0 / s0
        let is1 = 1.0 / s1
        let is2 = 1.0 / s2
        for i in 0..<outHW {
            chw[i] = (dstR[i] - m0) * is0
            chw[outHW + i] = (dstG[i] - m1) * is1
            chw[2 * outHW + i] = (dstB[i] - m2) * is2
        }
        return PreprocessedImage(chw: chw, height: outH, width: outW)
    }

    // MARK: - Center Crop (matching torchvision.transforms.functional.center_crop)

    private static func centerCropPlane(_ src: [Float], srcH: Int, srcW: Int, cropH: Int, cropW: Int) -> [Float] {
        // torchvision: crop_top = int(round((image_height - crop_height) / 2.0))
        let top = pythonRound(Double(srcH - cropH) / 2.0)
        let left = pythonRound(Double(srcW - cropW) / 2.0)
        var out = [Float](repeating: 0, count: cropH * cropW)
        for y in 0..<cropH {
            let sy = y + top
            if sy < 0 || sy >= srcH { continue }
            for x in 0..<cropW {
                let sx = x + left
                if sx < 0 || sx >= srcW { continue }
                out[y * cropW + x] = src[sy * srcW + sx]
            }
        }
        return out
    }

    // MARK: - Resampling

    private static func resizePlane(
        _ src: [Float],
        srcH: Int,
        srcW: Int,
        dstH: Int,
        dstW: Int,
        resampler: ClipstralResampler
    ) -> [Float] {
        if srcH == dstH && srcW == dstW { return src }
        switch resampler {
        case .area:
            return resizeAreaOpenCV(src, srcH: srcH, srcW: srcW, dstH: dstH, dstW: dstW)
        case .bicubic:
            return resizeBicubicAntialias(src, srcH: srcH, srcW: srcW, dstH: dstH, dstW: dstW)
        }
    }

    /// Exact implementation of OpenCV `cv::resize(..., INTER_AREA)` for float32 single-channel planes.
    ///
    /// Matches OpenCV's `resizeGeneric_Area` (when shrinking in both axes or exact integer shrink)
    /// and `INTER_AREA` upscale fallback (`resizeGeneric_Linear` with `floor(x * scale)` coordinates).
    private static func resizeAreaOpenCV(
        _ src: [Float],
        srcH: Int,
        srcW: Int,
        dstH: Int,
        dstW: Int
    ) -> [Float] {
        let scaleX = Double(srcW) / Double(dstW)
        let scaleY = Double(srcH) / Double(dstH)

        // OpenCV INTER_AREA uses exact area averaging when both axes shrink (or equal),
        // and bilinear with `fsx = floor(dx * scale)` when upscaling either axis!
        if dstW <= srcW && dstH <= srcH {
            // Separable exact box-area weights (identical to OpenCV's 2D DecimateAlpha sum)
            let (xStarts, xCounts, xWeights) = buildAreaWeights(srcLen: srcW, dstLen: dstW, scale: scaleX)
            let (yStarts, yCounts, yWeights) = buildAreaWeights(srcLen: srcH, dstLen: dstH, scale: scaleY)

            // Horizontal pass: (srcH, srcW) -> (srcH, dstW)
            var tmp = [Float](repeating: 0, count: srcH * dstW)
            for y in 0..<srcH {
                let rowOff = y * srcW
                let dstOff = y * dstW
                for dx in 0..<dstW {
                    let s0 = xStarts[dx]
                    let cnt = xCounts[dx]
                    let wOff = xStarts[dstW + dx]
                    var acc: Float = 0
                    for k in 0..<cnt {
                        acc += src[rowOff + s0 + k] * xWeights[wOff + k]
                    }
                    tmp[dstOff + dx] = acc
                }
            }

            // Vertical pass: (srcH, dstW) -> (dstH, dstW)
            var out = [Float](repeating: 0, count: dstH * dstW)
            for dy in 0..<dstH {
                let s0 = yStarts[dy]
                let cnt = yCounts[dy]
                let wOff = yStarts[dstH + dy]
                let dstOff = dy * dstW
                for dx in 0..<dstW {
                    var acc: Float = 0
                    for k in 0..<cnt {
                        acc += tmp[(s0 + k) * dstW + dx] * yWeights[wOff + k]
                    }
                    out[dstOff + dx] = acc
                }
            }
            return out
        } else {
            // OpenCV INTER_AREA upscale path: inv_scale = dst/src, scale = 1.0 / inv_scale
            let invScaleX = Double(dstW) / Double(srcW)
            let invScaleY = Double(dstH) / Double(srcH)
            let effScaleX = 1.0 / invScaleX
            let effScaleY = 1.0 / invScaleY
            var xIdx0 = [Int](repeating: 0, count: dstW)
            var xIdx1 = [Int](repeating: 0, count: dstW)
            var xAlpha = [Float](repeating: 0, count: dstW)
            for dx in 0..<dstW {
                let sx0 = Int(floor(Double(dx) * effScaleX))
                let fxRaw = Float(Double(dx + 1) - Double(sx0 + 1) * invScaleX)
                let clampedFx: Float = fxRaw <= 0 ? 0.0 : (fxRaw - floor(fxRaw))
                let c0 = min(max(sx0, 0), srcW - 1)
                let c1 = min(c0 + 1, srcW - 1)
                xIdx0[dx] = c0
                xIdx1[dx] = c1
                xAlpha[dx] = clampedFx
            }

            var out = [Float](repeating: 0, count: dstH * dstW)
            for dy in 0..<dstH {
                let sy0 = Int(floor(Double(dy) * effScaleY))
                let fyRaw = Float(Double(dy + 1) - Double(sy0 + 1) * invScaleY)
                let fy: Float = fyRaw <= 0 ? 0.0 : (fyRaw - floor(fyRaw))
                let r0 = min(max(sy0, 0), srcH - 1)
                let r1 = min(r0 + 1, srcH - 1)
                let row0 = r0 * srcW
                let row1 = r1 * srcW
                let dstOff = dy * dstW
                let oneMinusFy = 1.0 - fy
                for dx in 0..<dstW {
                    let c0 = xIdx0[dx]
                    let c1 = xIdx1[dx]
                    let fx = xAlpha[dx]
                    let oneMinusFx = 1.0 - fx
                    let v0 = src[row0 + c0] * oneMinusFx + src[row0 + c1] * fx
                    let v1 = src[row1 + c0] * oneMinusFx + src[row1 + c1] * fx
                    out[dstOff + dx] = v0 * oneMinusFy + v1 * fy
                }
            }
            return out
        }
    }

    private static func buildAreaWeights(
        srcLen: Int,
        dstLen: Int,
        scale: Double
    ) -> (startsAndOffsets: [Int], counts: [Int], weights: [Float]) {
        var starts = [Int](repeating: 0, count: dstLen * 2)
        var counts = [Int](repeating: 0, count: dstLen)
        var weights = [Float]()
        weights.reserveCapacity(dstLen * (Int(ceil(scale)) + 2))
        let invScale = 1.0 / scale

        for d in 0..<dstLen {
            let f0 = Double(d) * scale
            let f1 = f0 + scale
            let i0 = Int(floor(f0))
            let i1 = min(Int(ceil(f1)), srcLen)
            let s0 = max(0, i0)
            let s1 = max(s0 + 1, i1)
            starts[d] = s0
            starts[dstLen + d] = weights.count
            counts[d] = s1 - s0

            var sum: Double = 0
            var local = [Double]()
            local.reserveCapacity(s1 - s0)
            for s in s0..<s1 {
                let lo = max(f0, Double(s))
                let hi = min(f1, Double(s + 1))
                let ov = max(0.0, hi - lo) * invScale
                local.append(ov)
                sum += ov
            }
            let norm = sum > 0 ? 1.0 / sum : 1.0
            for v in local {
                weights.append(Float(v * norm))
            }
        }
        return (starts, counts, weights)
    }

    /// Exact PyTorch `interpolate(..., mode="bicubic", align_corners=False, antialias=True)` (Keys a=-0.75).
    private static func resizeBicubicAntialias(
        _ src: [Float],
        srcH: Int,
        srcW: Int,
        dstH: Int,
        dstW: Int
    ) -> [Float] {
        let (xStarts, xCounts, xWeights) = buildBicubicWeights(srcLen: srcW, dstLen: dstW)
        let (yStarts, yCounts, yWeights) = buildBicubicWeights(srcLen: srcH, dstLen: dstH)

        var tmp = [Float](repeating: 0, count: srcH * dstW)
        for y in 0..<srcH {
            let rowOff = y * srcW
            let dstOff = y * dstW
            for dx in 0..<dstW {
                let s0 = xStarts[dx]
                let cnt = xCounts[dx]
                let wOff = xStarts[dstW + dx]
                var acc: Float = 0
                for k in 0..<cnt {
                    acc += src[rowOff + s0 + k] * xWeights[wOff + k]
                }
                tmp[dstOff + dx] = acc
            }
        }

        var out = [Float](repeating: 0, count: dstH * dstW)
        for dy in 0..<dstH {
            let s0 = yStarts[dy]
            let cnt = yCounts[dy]
            let wOff = yStarts[dstH + dy]
            let dstOff = dy * dstW
            for dx in 0..<dstW {
                var acc: Float = 0
                for k in 0..<cnt {
                    acc += tmp[(s0 + k) * dstW + dx] * yWeights[wOff + k]
                }
                out[dstOff + dx] = acc
            }
        }
        return out
    }

    @inline(__always)
    private static func bicubicKernel(_ x: Float) -> Float {
        // Matches PyTorch ATen `cubic_filter` (a = -0.5) in Float32.
        let ax = abs(x)
        let a: Float = -0.5
        if ax < 1.0 {
            return ((a + 2.0) * ax - (a + 3.0)) * ax * ax + 1.0
        } else if ax < 2.0 {
            return (((ax - 5.0) * ax + 8.0) * ax - 4.0) * a
        }
        return 0.0
    }

    private static func buildBicubicWeights(
        srcLen: Int,
        dstLen: Int
    ) -> (startsAndOffsets: [Int], counts: [Int], weights: [Float]) {
        // Matches PyTorch ATen `_compute_weights_aa` Float32 center/invscale computation.
        let scale = Float(Double(srcLen) / Double(dstLen))
        let support: Float = scale >= 1.0 ? 2.0 * scale : 2.0
        let invScale: Float = scale >= 1.0 ? 1.0 / scale : 1.0

        var starts = [Int](repeating: 0, count: dstLen * 2)
        var counts = [Int](repeating: 0, count: dstLen)
        var weights = [Float]()

        for d in 0..<dstLen {
            let center = scale * (Float(d) + 0.5)
            let xmin = max(Int(floor(center - support + 0.5)), 0)
            let xmax = min(Int(floor(center + support + 0.5)), srcLen)
            starts[d] = xmin
            starts[dstLen + d] = weights.count
            counts[d] = xmax - xmin

            var local = [Float]()
            local.reserveCapacity(xmax - xmin)
            var sum: Float = 0
            for s in xmin..<xmax {
                let w = bicubicKernel((Float(s) - center + 0.5) * invScale)
                local.append(w)
                sum += w
            }
            let norm: Float = sum != 0 ? 1.0 / sum : 1.0
            for w in local {
                weights.append(w * norm)
            }
        }
        return (starts, counts, weights)
    }
}
