# Mistral-Multimodal-Embed-1B Core AI (macOS 27+)

Native macOS 27+ Apple Core AI (`.aimodel`) conversion, Swift 6.2 library (`MistralMultimodalEmbed` / `Clipstral`), native Swift CLI (`clipstral`), and offline Python build/oracle pipeline (`builder/`) for [`mistralai/Mistral-Multimodal-Embed-1B`](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B) (Apache 2.0, pinned to commit `bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff`).

Embeds multilingual text (1–8,192 tokens), arbitrary-aspect images (`keep_ratio`, `squash`, `center_crop`; `area` and `bicubic` float-first resamplers up to `1036`), and multi-frame video clips into a shared L2-normalized `1,024`-dimensional space with zero Python runtime dependency.

- **Pre-converted Core AI weights (Hugging Face):** [`harshav/Mistral-Multimodal-Embed-1B-CoreAI`](https://huggingface.co/harshav/Mistral-Multimodal-Embed-1B-CoreAI)
- **Swift Package:** `https://github.com/harshav167/clipstral-coreai.git`

## Shipped Variants (`artifacts/manifest.json`)

| Variant ID | Compute Target | Precision | Size (MB) | Architecture Notes |
|---|---|---|---:|---|
| **`gpu-fp16`** *(default)* | GPU | FP16 | 2,485.7 | Dynamic `text` (2..8192), unified dual-entry dynamic `vision` (`encode_image` + `encode_patches`, zero-padding `2×2` super-patch blocked), dynamic `temporal` (4..16384). Uses fused composite `rms_norm`, `rope`, and `scaled_dot_product_attention`. |
| **`gpu-int8-block32`** | GPU | INT8 (block-32) | 1,545.4 | Per-block-32 symmetric INT8 weights across all 3 towers (embeddings, `patch_proj`, and final projections in FP16). `-940 MB` smaller than `gpu-fp16`, faster load and long-context text, four-nines cosine across all modalities. |
| **`ane-fp16`** | Neural Engine (vision) | FP16 | 818.8 | Static 4D `BC1S` `(1, C, 1, S)` `1×1 Conv2d` vision encoder with FP16-only `MaxAbsRMSNorm` across 5 buckets (`224×224`, `336×336`, `448×448`, `252×448`, `448×252`). Compiles to **10/10 monolithic `ANE_region_0_0` programs** on M4 Max (`h16c`), 0% GPU usage. |

> Why separate `gpu-*` and `ane-*` `.aimodel` assets? In Apple Core AI, ANE execution requires static shapes, 4D `BC1S` layout, `1×1 Conv2d`, and FP16-only arithmetic authored before export; passing `.neuralEngine` to a dynamic `nn.Linear` GPU graph falls back to GPU (`0` ANE regions). Splitting `text.aimodel`, `vision.aimodel`, and `temporal.aimodel` also lets apps load only needed modalities or run hybrid placement (e.g., `text=gpu`, `vision=ane`, `temporal=gpu`).

## Benchmarks: Apples-to-Apples by Precision Class (M4 Max, macOS 27.3)

Measured on **Apple M4 Max (64 GB, macOS 27.3, Xcode 27.3 Beta 2)** against the exact same frozen PyTorch `float32` CPU oracle (`warm median of 10 runs`). MLX baselines are from [`nativ-community/mistral-multimodal-embed`](https://huggingface.co/collections/nativ-community/mistral-multimodal-embed) using `Neywa-Labs/mlx-vlm@87d5492`.

### 1. Full Precision (`16-bit`): Core AI `gpu-fp16` vs. MLX `bf16` vs. PyTorch MPS `fp16`

| Runtime & Variant | Target | Disk (MB) | Warm Load (s) | Text cos (med / min) | Vision cos (med / min) | Video cos (med / min) | Text `S=16 / 128 / 2048` (ms) | Vision `224 / 448 / 672` (ms) | Video `8f@224 / 16f@224 / 16f@336` (ms) |
|---|---|---:|---:|---|---|---|---|---|---|
| PyTorch MPS `fp16` | GPU | 2,480.0 | — | 1.0000 / — | 1.0000 / — | 1.0000 / — | 14.26 / 26.98 / 328.40 | 38.44 / 129.12 / 315.09 | 236.19 / 480.59 / 1112.86 |
| MLX `bf16` (local) | GPU | 2,500.4 | 1.78 | 0.999962 / 0.999925 | 0.999944 / 0.999220 | 0.999739 / 0.999629 | 10.00 / 23.41 / 277.44 | 34.71 / **108.21** / 272.52 | **204.42 / 388.58** / 944.80 |
| **Core AI `gpu-fp16`** | GPU | 2,485.7 | **1.40** | **1.000000 / 0.999999** | **0.999998 / 0.999912** | **0.999994 / 0.999987** | **7.80 / 16.62 / 212.38** | **31.92** / 112.18 / **272.31** | 221.39 / 439.74 / **929.69** |
| **Core AI `ane-fp16`** (vision) | **ANE** | 818.8 | 5.73 | — | 0.999858 / 0.999243 | 0.999490 / 0.999412 | — | **31.36** / 162.04 / — | 288.05 / 686.66 / — |

### 2. Quantized (`8-bit` / `6-bit`): Core AI `gpu-int8-block32` vs. MLX `8bit` / `mxfp8` / `6bit`

| Runtime & Variant | Quant Scope | Disk (MB) | Warm Load (s) | Text cos (med / min) | Vision cos (med / min) | Video cos (med / min) | Text `S=16 / 128 / 2048` (ms) | Vision `224 / 448 / 672` (ms) | Video `8f@224 / 16f@224` (ms) |
|---|---|---:|---:|---|---|---|---|---|---|
| **Core AI `gpu-int8-block32`** | **All 3 towers** (`int8` b32) | **1,545.4** | 2.06 | **0.999942 / 0.999861** | **0.999959 / 0.999869** | **0.999897 / 0.999869** | 8.34 / 19.40 / **239.27** | 36.38 / 117.46 / 298.60 | 254.31 / 502.03 |
| MLX `8bit` (g64 affine) | Text only; Vision/Temp `bf16` | 1,768.5 | **1.13** | 0.999845 / 0.999754 | 0.999944 / 0.999220 | 0.999739 / 0.999629 | **4.88 / 17.67** / 249.54 | **24.68 / 93.82 / 224.53** | **166.96 / 347.96** |
| MLX `mxfp8` (g32) | Text only; Vision/Temp `bf16` | 1,744.1 | 1.03 | 0.998855 / 0.996902 | 0.999944 / 0.999220 | 0.999739 / 0.999629 | 6.84 / 23.93 / 352.83 | 32.51 / 131.87 / 323.86 | 233.96 / 469.73 |
| MLX `6bit` (g64 affine) | Text only; Vision/Temp `bf16` | 1,573.3 | 0.82 | 0.998738 / 0.997954 | 0.999944 / 0.999220 | 0.999739 / 0.999629 | 6.50 / 21.53 / 350.63 | 29.35 / 117.15 / 316.25 | 208.46 / 411.62 |

### 3. Real Public Dataset Retrieval Parity (`jxie/flickr8k`, `N=100` natural photos)

Paired bootstrap 95% CI vs. upstream PyTorch `float32` CPU (`R@1 = 0.9000`, `nDCG@10 = 0.9618`) on identical decoded RGB pixels:

| Variant | Text cos (med / min) | Image cos (med / min) | Recall@1 (Δ vs. `fp32`) | nDCG@10 (Δ vs. `fp32`) | Max \|Δsim\| |
|---|---|---|---|---|---:|
| **Core AI `gpu-fp16`** | **1.000000 / 0.999999** | **0.999996 / 0.999973** | **0.9000 (`+0.0000`)** | **0.9618 (`+0.0000`)** | **0.00091** |
| **Core AI `gpu-int8-block32`** | **0.999963 / 0.999927** | **0.999911 / 0.999447** | **0.9100 (`+0.0100`, CI `[0.00, +0.03]`)** | **0.9655 (`+0.0037`, CI `[0.00, +0.011]`)** | **0.00390** |

### Key Takeaways (Core AI vs. MLX)

- **16-bit vs. 16-bit:** Core AI `gpu-fp16` beats MLX `bf16` across **every text length (`1.28×–1.41×`)**, warm load (`1.40s` vs. `1.78s`), `224×224` and `672×672` vision, `16f@336` video, and accuracy across all three modalities (FP16 10 mantissa bits vs. BF16 7 bits).
- **8-bit vs. 8-bit:** Core AI `gpu-int8-block32` quantizes all three towers (`1,545 MB` — `223 MB` smaller than MLX `8bit` and smaller than MLX `6bit`), achieves higher cosine precision across all three modalities, and beats MLX `8bit` on long text (`S=512..2048`). MLX `8bit` remains faster on short text (`S=16`) and `16f@224` video.
- **Neural Engine & App Integration:** Core AI `ane-fp16` runs `224×224` vision at `31.36 ms` on the Apple Neural Engine (faster than MLX `bf16` and `mxfp8`) with **0% GPU usage**, ships as a zero-Python Swift 6.2 package linking Apple’s system `CoreAI.framework`, and serializes calls with per-tower `AsyncMutex` + `ComputeStream` pipelining.

### Excluded Core AI Candidates

- **`gpu-fp8-e4m3`** (`1,482.7 MB`): Failed min-cosine bar (`0.9936` vision, `0.9940` text) and slower than `gpu-int8-block32` on M4 Max.
- **`gpu-int4-block32`** (`1,043.9 MB`): Failed cosine (`0.8488` min vision, `0.9685` min text) and retrieval (`-0.0088` nDCG@10).
- **`ane-pal8`** (`417.2 MB`): Hit >300s ANE compiler wall on macOS 27.3 across 10 grouped-channel LUT entrypoints.

## Swift 6.2 Usage

Add to `Package.swift`:

```swift
.package(url: "https://github.com/harshav167/clipstral-coreai.git", branch: "main")
```

```swift
import MistralMultimodalEmbed

// Download only the chosen variant from Hugging Face (or point at a local bundle directory)
let bundleURL = try await ClipstralModelStore.default.downloadVariant(
    repoID: "harshav/Mistral-Multimodal-Embed-1B-CoreAI",
    variantID: "gpu-int8-block32"
)

// Default all-GPU (or pick "gpu-int8-block32" for ~1.55 GB footprint)
let embedder = try await MistralMultimodalEmbed(
    bundleURL: bundleURL,
    variant: "gpu-int8-block32"
)

// Hybrid placement: text on GPU, vision on Neural Engine (0% GPU contention)
let hybrid = try await MistralMultimodalEmbed(
    bundleURL: URL(fileURLWithPath: "artifacts"),
    variant: "gpu-fp16",
    placement: ClipstralPlacement(
        text: .gpu,
        vision: .neuralEngine,
        temporal: .gpu,
        visionVariantID: "ane-fp16"
    )
)

let textVec = try await embedder.embed(text: "A red sports car on a mountain pass at sunrise")
let imageVec = try await embedder.embed(image: cgImage, size: 448, transform: .keepRatio, resampler: .area)
let videoVec = try await embedder.embed(videoURL: clipURL, frameCount: 16, size: 224)
let score = MistralMultimodalEmbed.cosineSimilarity(textVec, imageVec)
```

## Native Swift CLI

```bash
swift build -c release

# List variants in manifest.json
.build/release/clipstral models --bundle artifacts

# Embed text, image, or video
.build/release/clipstral embed --bundle artifacts --variant gpu-int8-block32 --text "hello world"
.build/release/clipstral embed --bundle artifacts --vision-unit ane --vision-variant ane-fp16 --image photo.jpg --size 448

# Verification & benchmark gates
.build/release/clipstral tokcheck --tokenizer artifacts/tokenizer.json --fixture fixtures/tok_cases.json
.build/release/clipstral pixcheck --fixture fixtures/pix_cases.json
.build/release/clipstral refcheck --bundle artifacts --variant gpu-fp16 --fixture fixtures/ref_cases.json
.build/release/clipstral latency  --bundle artifacts --variant gpu-int8-block32 --reps 10
.build/release/clipstral stress   --bundle artifacts --variant gpu-int8-block32 --count 100
```

## Verification Results

- `swift test`: **4/4** unit contract tests passed.
- `clipstral tokcheck`: **2,065 / 2,065** exact token-ID matches vs. upstream `AutoTokenizer`.
- `clipstral pixcheck`: **22 / 22** passed (`worst max_abs = 2.38e-6`, tolerance `1e-5`) across `keep_ratio`, `squash`, `center_crop`, `area`, and `bicubic`.
- `clipstral stress`: **150 / 150** bit-exact concurrent async `embed()` calls (`0` torn buffers).
- `coreai doctor`: **0** issues across all shipped `.aimodel` assets.

## Offline Builder (`builder/`)

Python is used strictly offline to export `.aimodel` bundles and generate `float32` CPU oracle fixtures:

- `builder/modeling_gpu.py`: GPU PyTorch modules (`coreai_torch.composite_ops` `RMSNorm`, `RoPE`, `SDPA`).
- `builder/modeling_ane.py`: ANE `BC1S` `1×1 Conv2d` vision module (`MaxAbsRMSNorm`).
- `builder/export.py`: Core AI exporter, `coreai-opt` quantizer/palettizer, and `manifest.json` writer.
- `builder/oracle.py`: Upstream PyTorch `float32` CPU golden fixture generator.
- `builder/benchmark.py`: Cross-modal retrieval paired-bootstrap CI evaluator.

See `clipstral-1b-coreai.md` for full architectural invariants and preprocessing details.
