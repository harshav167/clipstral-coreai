import Foundation

/// Exact Float32 RoPE generators matching upstream `modeling_mistral_contrastive.py`.
public enum ClipstralRoPE {
    /// Precomputes 2D interleaved RoPE `(cos, sin)` in 2x2 super-patch block order.
    ///
    /// Returns two flat Float32 arrays of length `gridH * gridW * (headDim / 2)` laid out as
    /// `(1, nMerged, 4, headDim / 2)` where `nMerged = (gridH / 2) * (gridW / 2)`.
    public static func vision2DBlocked(
        gridH: Int,
        gridW: Int,
        headDim: Int = 128,
        theta: Float = 10_000.0
    ) -> (cos: [Float], sin: [Float]) {
        precondition(gridH > 0 && gridH % 2 == 0, "gridH must be positive and even")
        precondition(gridW > 0 && gridW % 2 == 0, "gridW must be positive and even")
        let half = headDim / 2          // 64
        let quarter = half / 2          // 32

        // Base 1D frequencies: 1.0 / (theta ** (arange(0, headDim, 2) / headDim))
        var freqsH = [Float](repeating: 0, count: quarter)
        var freqsW = [Float](repeating: 0, count: quarter)
        let thetaD = Double(theta)
        let dimD = Double(headDim)
        for i in 0..<quarter {
            // Even slots (0, 2, 4, ...) -> indices 0, 4, 8, ... in arange(0, headDim, 2)
            let expH = Double(4 * i) / dimD
            let expW = Double(4 * i + 2) / dimD
            freqsH[i] = Float(1.0 / pow(thetaD, expH))
            freqsW[i] = Float(1.0 / pow(thetaD, expW))
        }

        let totalTokens = gridH * gridW
        var cosOut = [Float](repeating: 0, count: totalTokens * half)
        var sinOut = [Float](repeating: 0, count: totalTokens * half)

        let mh = gridH / 2
        let mw = gridW / 2
        var tokenIdx = 0
        for bh in 0..<mh {
            for bw in 0..<mw {
                for kh in 0..<2 {
                    let y = Float(bh * 2 + kh)
                    for kw in 0..<2 {
                        let x = Float(bw * 2 + kw)
                        let base = tokenIdx * half
                        for f in 0..<quarter {
                            let ah = y * freqsH[f]
                            cosOut[base + f] = cosf(ah)
                            sinOut[base + f] = sinf(ah)
                        }
                        for f in 0..<quarter {
                            let aw = x * freqsW[f]
                            cosOut[base + quarter + f] = cosf(aw)
                            sinOut[base + quarter + f] = sinf(aw)
                        }
                        tokenIdx += 1
                    }
                }
            }
        }
        return (cosOut, sinOut)
    }

    /// Precomputes 3D rotate-half RoPE `(cos, sin)` with `(22, 21, 21)` axis split for
    /// `TemporalTokenEncoder` over `nFrames` frames of post-merge grid `(mergedH, mergedW)`.
    ///
    /// Returns two flat Float32 arrays of length `nFrames * mergedH * mergedW * (headDim / 2)`.
    public static func temporal3D(
        nFrames: Int,
        mergedH: Int,
        mergedW: Int,
        headDim: Int = 128,
        theta: Float = 10_000.0
    ) -> (cos: [Float], sin: [Float]) {
        precondition(nFrames > 0 && mergedH > 0 && mergedW > 0)
        let half = headDim / 2          // 64
        let nH = half / 3               // 21
        let nW = half / 3               // 21
        let nT = half - nH - nW         // 22

        func makeFreqs(_ count: Int) -> [Float] {
            let thetaD = Double(theta)
            let denom = Double(max(count, 1))
            return (0..<count).map { i in Float(pow(thetaD, -Double(i) / denom)) }
        }

        let freqsT = makeFreqs(nT)
        let freqsH = makeFreqs(nH)
        let freqsW = makeFreqs(nW)

        let nPatches = mergedH * mergedW
        let total = nFrames * nPatches
        var cosOut = [Float](repeating: 0, count: total * half)
        var sinOut = [Float](repeating: 0, count: total * half)

        var idx = 0
        for t in 0..<nFrames {
            let tf = Float(t)
            for h in 0..<mergedH {
                let hf = Float(h)
                for w in 0..<mergedW {
                    let wf = Float(w)
                    let base = idx * half
                    for i in 0..<nT {
                        let a = tf * freqsT[i]
                        cosOut[base + i] = cosf(a)
                        sinOut[base + i] = sinf(a)
                    }
                    for i in 0..<nH {
                        let a = hf * freqsH[i]
                        cosOut[base + nT + i] = cosf(a)
                        sinOut[base + nT + i] = sinf(a)
                    }
                    for i in 0..<nW {
                        let a = wf * freqsW[i]
                        cosOut[base + nT + nH + i] = cosf(a)
                        sinOut[base + nT + nH + i] = sinf(a)
                    }
                    idx += 1
                }
            }
        }
        return (cosOut, sinOut)
    }
}
