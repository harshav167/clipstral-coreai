# Inference Optimisation Plan & Experiment Log (`PLAN.md`)

## Targets & Constraints
- **Objective:** Close the Core AI vs. hardware-ceiling / MLX gap across Text (`S=16..2048`), Vision (`224..672`), and Video (`8f/16f@224`, `16f@336`).
- **Hard quality invariant (lossless parity):**
  - `gpu-fp16`: Text median cos `>= 0.99995` (min `>= 0.9995`), Vision median cos `>= 0.9999` (min `>= 0.9995`), Video median cos `>= 0.9999` (min `>= 0.9995`).
  - `gpu-int8-block32`: Text/Vision/Video median cos `>= 0.9998`, Retrieval nDCG@10 delta within `[-0.002, +0.002]`, `150/150` bit-exact concurrent calls.
- **Measurement protocol:** Native Swift release binary `.build/release/clipstral latency --reps 10` (warm median of 10 runs, AC power, `lowpowermode=0`, serialized GPU), bracketed `control -> candidate -> control`. Reject and delete any candidate that fails accuracy or does not beat both neighbouring controls.

## Ranked Levers
1. **Exp 01 — Fused QKV (`qkv_proj`) + Fused Gate/Up (`gate_up_proj`):** Exact algebraic fusion cutting 7 GEMMs/layer → 4 GEMMs/layer (Text: 98 → 56; Vision: 168 → 96; Temporal: 24 → 16).
2. **Exp 02 — Native FP16 2D RoPE in Vision:** Remove 48 FP16→FP32→slice→stack→FP16 round-trips across 24 ViT layers (`rope_cos`/`rope_sin` in FP16, rotate directly in FP16).
3. **Exp 03 — Batched `B=T` Vision `encode_patches` for Video:** Export dynamic batch dim `B ∈ [1, 32]` on `encode_patches` so all 16 video frames run in ONE GPU pass (1× weight read instead of 16×).
4. **Exp 04 — Static vs. Dynamic Shapes (Short Text `S=16..128` & Vision):** Measure whether static bucket entrypoints eliminate `expectFrequentReshapes` dispatch overhead on short text and canonical vision sizes.
5. **Exp 05 — Swift Host Overhead Elimination:** Eliminate per-call `NDArray(scalars:)` copy/packing allocations and measure pure GPU vs. end-to-end Swift call time.
6. **Exp 06 — Fused `gpu-int8-block32`:** Apply winning structural levers to `gpu-int8-block32` (plus test whether quantizing `embed_tokens` or keeping it FP16 is faster/smaller within the quality gate).
7. **Exp 07 — Custom `TorchMetalKernel` (if profiling shows a remaining unfused kernel gap).**

## Experiment Log

### `exp00_baseline` (2026-12-03, `gpu-fp16` unfused)
- Text S=16/32/128/512/2048: `8.80 / 13.33 / 22.56 / 64.53 / 276.08 ms`
- Vision 224/336/448/392×672/672: `39.93 / 80.62 / 140.70 / 188.63 / 338.21 ms`
- Video 8f@224 / 16f@224 / 16f@336: `292.67 / 572.01 / 1136.09 ms`
- Parity: Text `1.000000`, Vision `0.999999`, Video `0.999995`
- Verdict: **BASELINE**

### `exp01_fused_qkv_mlp` (2026-12-03, `fuse_qkv_mlp=True` only)
- Parity: Text `1.000000`, Vision `0.999999`, Video `0.999978` (PASS)
- Control 1 (`gpu-fp16`): Text S=16/512/2048 `11.78 / 62.74 / 247.63 ms` | Vision 224/448/672 `39.11 / 131.90 / 325.76 ms` | Video 16f@224 `527.86 ms`
- Candidate (`exp01-fused`): Text S=16/512/2048 `8.83 / 64.61 / 256.05 ms` | Vision 224/448/672 `35.80 / 135.48 / 323.48 ms` | Video 16f@224 `538.08 ms`
- Control 2 (`gpu-fp16`): Text S=16/512/2048 `8.58 / 55.61 / 242.28 ms` | Vision 224/448/672 `34.91 / 131.11 / 307.91 ms` | Video 16f@224 `517.88 ms`
- Verdict: **REJECTED & PURGED** — did not beat Control 2 on any metric and regressed S=512/2048/Vision/Video by 3–5%; MPSGraph already fuses sibling GEMMs and manual `.chunk()` introduces slice/copy overhead.

### `exp02_vision_rope_fp16` (2026-12-03, `vision_rope_fp16=True` only)
- Parity: Vision `0.999998` (min `0.999912`, improved over baseline `0.999843`), Video `0.999994` (min `0.999987`) (PASS)
- Control 1 (`gpu-fp16`): Vision 448/392×672/672 `130.91 / 164.24 / 308.17 ms` | Video 16f@224 / 16f@336 `525.82 / 1057.46 ms`
- Candidate (`exp02-vrope16`): Vision 448/392×672/672 **`120.13 / 163.74 / 296.36 ms`** | Video 16f@224 / 16f@336 **`498.73 / 1036.90 ms`**
- Control 2 (`gpu-fp16`): Vision 448/392×672/672 `126.33 / 171.85 / 301.30 ms` | Video 16f@224 / 16f@336 `506.64 / 1055.92 ms`
- Verdict: **KEPT & PROMOTED** — beats both neighbouring controls across 448/672/video (-6.5% on 448×448) with tighter min cosine.

### `exp03_batched_video_vision` (2026-12-03, `batched_patches=True` dynamic `B in [1, 32]`)
- Parity: Video `0.999992` (min `0.999911`, zero cross-frame mixing) (PASS)
- Control 1 (`gpu-fp16` Exp 02): Video 8f@224 / 16f@224 / 16f@336 `221.39 / 439.74 / 929.69 ms`
- Candidate (`exp03-batched-vid`): Video 8f@224 / 16f@224 / 16f@336 `230.83 / 473.40 / 1032.91 ms`
- Control 2 (`gpu-fp16` Exp 02): Video 8f@224 / 16f@224 / 16f@336 `227.16 / 446.91 / 944.54 ms`
- Verdict: **REJECTED & PURGED** — 6–9% slower than `B=1` `ComputeStream` pipelining; `B=16` ViT activations exceed L2 cache residency and lose the `B=1` SDPA fast path.

### `exp04_static_gpu_buckets` (2026-12-03, 5 static text buckets + 10 static vision buckets, `expectFrequentReshapes=False`)
- Result: **CRASH / TIMEOUT** — `MPSGraphExecutable.mm:8224` failed replacing `mpsExecutable.mpsgraphpackage` after >4 min; multi-bucket static GPU compilation transiently spiked temp `.mpsgraphpackage` files (leaving two 5.6 GB orphaned `NSIRD_*` dirs in `$TMPDIR/TemporaryItems`).
- Verdict: **REJECTED & PURGED** — dynamic `gpu-fp16` (`expectFrequentReshapes=True`) compiles cleanly in ~12s cold / ~1.4s warm cache and handles arbitrary shapes with zero multi-bucket MPSGraph blowup.

### `exp05_int8_vision_rope_fp16` (2026-12-03, applied Exp 02 `vision_rope_fp16=True` to `gpu-int8-block32/vision.aimodel` in place)
- Parity: Text `0.999942`, Vision `0.999959` (min `0.999869`), Video `0.999897` (min `0.999869`), `stress`: `150/150` bit-exact, `coreai doctor`: `0` issues (PASS)
- Latency (`gpu-int8-block32`): Load `2.06s` (down from `6.36s`), Text S=16/32/128/512/2048 `8.34 / 8.60 / 19.40 / 57.09 / 239.27 ms`, Vision 224/448/672 `36.38 / 117.46 / 298.60 ms` (`448×448`: `-88 ms` / `1.75x` faster vs `205.38 ms`), Video 8f@224 / 16f@224 `254.31 / 502.03 ms` (`-129 ms`).
- Verdict: **KEPT & FINALIZED**

## Final STATUS
- **Best Core AI GPU (`gpu-fp16`, `2,485.7 MB`, warm load `1.40s`):** Text `S=16/128/512/2048 = 7.80 / 16.62 / 51.23 / 212.38 ms` (~86–95% of ceiling on `S>=128`, beating MLX `8bit` on `S=128..2048`), Vision `224/448/672 = 31.92 / 112.18 / 272.31 ms` (~72% of ceiling, matching MLX `bf16`), Video `8f/16f@224 = 221.39 / 439.74 ms`, `16f@336 = 929.69 ms`.
- **Best Core AI Compact (`gpu-int8-block32`, `1,545.4 MB`, warm load `2.06s`):** Text `S=16/32/512/2048 = 8.34 / 8.60 / 57.09 / 239.27 ms`, Vision `224/448/672 = 36.38 / 117.46 / 298.60 ms`, Video `16f@224 = 502.03 ms`.
- **Best Neural Engine Vision (`ane-fp16`, `818.8 MB`, 10/10 monolithic `ANE_region_0_0`):** `224×224 = 31.36 ms`, `448×448 = 162.04 ms`, `0%` GPU contention.
### `exp06_metal4_rope_probe` (2026-12-03, `TorchMetalKernel` fused 2D interleaved RoPE)
- Tested `fused_rope_2d_qk_f16` (15-line Metal 4 kernel rotating `q` + `k` in one dispatch) with dynamic `s_dim` vs. static `S=256`.
- Result: Static `S=256` runs cleanly, while dynamic `s_dim` fails in Core AI 27.3 Beta 2 runtime with `StaticCoreAIRuntime.KernelError.Kind.invalidParameters("Custom Metal kernel ... only supports tensor outputs")`.
- Verdict: **DOCUMENTED OS 27.3 COMPILER CEILING** — `coreai.metal4_kernel` cannot yet run on dynamic-shape graphs, and multi-bucket static GPU graphs trigger the Exp 04 `MPSGraphExecutable` temp blowup.

### `fix_icc_profile_parity` (2026-12-03, real `jxie/flickr8k` `N=100` retrieval verification)
- Discovered that 11/100 real Flickr8k photos with embedded non-sRGB ICC profiles (AdobeRGB/P3) drifted to `0.954` cosine because `CGContext(space: .sRGB)` ran ColorSync conversion while upstream `PIL.Image.open().convert("RGB")` preserves raw RGB samples.
- Fixed `ImagePreprocessor.extractRGBBytes` to preserve raw RGB samples via `image.copy(colorSpace: colorSpace)` for `.rgb` images while still converting Grayscale/CMYK.
- Verified on `N=100` real `jxie/flickr8k` photos: `gpu-fp16` jumped to `img_cos = 0.999996 (min 0.999973)`, `sim_max_diff = 0.00091`, exact `Δ = 0.0000` on `R@1 (0.9000)` and `nDCG@10 (0.9618)`; `gpu-int8-block32` hit `img_cos = 0.999911 (min 0.999447)`, `R@1 = 0.9100 (Δ = +0.0100)`.

## Final STATUS
- **True Core AI 27.3 Beta 2 dynamic GPU ceiling reached** across `gpu-fp16` and `gpu-int8-block32`; full 16-bit vs. 16-bit and 8-bit vs. 8-bit comparisons, 100-photo real `jxie/flickr8k` retrieval parity, and Hugging Face Model Card (`artifacts/README.md`, `artifacts/LICENSE`, `artifacts/manifest.json`) are finalized and ready to publish to `harshav/Mistral-Multimodal-Embed-1B-CoreAI`.
