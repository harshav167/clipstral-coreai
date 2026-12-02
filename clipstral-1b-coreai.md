# Mistral-Multimodal-Embed-1B Core AI Specification (macOS 27+)

Standalone macOS 27+ Apple Core AI (`.aimodel` / `.aimodelc`) conversion, Swift 6.2 runtime library (`MistralMultimodalEmbed`, aliased as `Clipstral`), native Swift CLI (`clipstral`), and offline Python build/oracle pipeline (`builder/`) for [`mistralai/Mistral-Multimodal-Embed-1B`](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B) (Apache 2.0).

## 1. Upstream Architecture and Dimensions

`MistralContrastiveModel` embeds multilingual text, variable-aspect images, and multi-frame video clips into a shared L2-normalized `1,024`-dimensional space. Dimensions and trained constants from `config.json`, `modeling_mistral_contrastive.py`, and `model.safetensors`:

- **Shared projection and scaling**: `projection_dim = 1024`, `eos_token_id = 2`, `bos_token_id = 1`, `pad_token_id = 11`, trained `logit_scale = 4.593750` (`exp(logit_scale) ≈ 98.8645`, `config.json` init `2.659260036932778`).
- **Text encoder (`MistralContrastiveTextModel`, 782.68M parameters)**:
  - `text_vocab_size = 131072`, `text_dim = 1792`, `text_num_hidden_layers = 14`, `text_num_attention_heads = 14`, `text_head_dim = 128`, `text_intermediate_size = 4864`, `text_norm_eps = 1e-5`, `text_rope_theta = 1000000.0`.
  - Forward pass: `embed_tokens` (`131072 × 1792`) → 14 causal `TransformerBlock`s (`RMSNorm` in `fp32`, bias-free `q/k/v/o_proj`, SwiGLU MLP `down(silu(gate(x)) * up(x))`) → final `RMSNorm` → gather hidden state at `eos_index` (first index where `input_ids == 2`) → `text_projection` (`1792 → 1024`, bias-free) → host `Float32` L2 normalization.
- **Vision encoder (`MistralContrastiveVisionModel`, 408.55M parameters)**:
  - `num_channels = 3`, `vision_dim = 1024`, `vision_num_hidden_layers = 24`, `vision_num_attention_heads = 8`, `vision_head_dim = 128`, `vision_intermediate_size = 4096`, `vision_norm_eps = 1e-5`, `vision_rope_theta = 10000.0`, `patch_size = 14`, `spatial_merge_size = 2` (`GRID_UNIT = 28`), `ln_pre = True`.
  - Forward pass: `patch_conv` (`Conv2d(3, 1024, kernel_size=14, stride=14, bias=False)`) → `ln_pre` (`RMSNorm`) → 24 bidirectional `TransformerBlock`s with 2D axial RoPE → `pre_mm_projector_norm` (`RMSNorm`) → `PatchMerger` (`2×2` spatial unfold + `Linear(4096, 1024, bias=False)`) → `contrastive_pre_norm` (`RMSNorm`) → `amax` over merged spatial tokens → `visual_projection` (`1024 → 1024`, bias-free) → host `Float32` L2 normalization.
- **Temporal video encoder (`TemporalTokenEncoder`, 50.39M parameters)**:
  - `temporal_num_hidden_layers = 4`, `temporal_num_attention_heads = 8` (`head_dim = 128`), `temporal_mlp_ratio = 4.0` (`mlp_dim = 4096`), `temporal_rope_theta = 10000.0`.
  - Forward pass: Per-frame `vision_model.encode_patches` → `(1, T * merged_patches, 1024)` → 4 bidirectional `TemporalAttentionBlock`s (`nn.LayerNorm(1024)` with bias, `q/k/v/out_proj` with bias, GELU MLP `c_fc` / `c_proj` with bias) → `temporal_encoder.norm` (`LayerNorm`) → `vision_model.contrastive_pre_norm` (`RMSNorm`) → `amax` across all `T * merged_patches` tokens → `vision_model.visual_projection` → host `Float32` L2 normalization.

## 2. Numerical Invariants

### 2.1 RoPE Conventions

1. **Text 1D and Vision 2D (interleaved adjacent pairs)**:
   - Even slots `x[..., 0::2]` and odd slots `x[..., 1::2]` rotate in `float32`:
     ```python
     out_even = x_even * cos - x_odd * sin
     out_odd  = x_even * sin + x_odd * cos
     ```
   - Vision 2D (`grid_h = H // 14`, `grid_w = W // 14`, `head_dim = 128`):
     - `freqs = 1.0 / (10000.0 ** (arange(0, 128, 2) / 128.0))` in `float32` (length 64).
     - Height uses `freqs[0::2]` (32 values); width uses `freqs[1::2]` (32 values).
     - Concatenate `[freqs_h[:, None, :].expand(gh, gw, 32), freqs_w[None, :, :].expand(gh, gw, 32)]` along the last axis.
2. **Temporal 3D (rotate-half, `22 / 21 / 21` split)**:
   - `half = 64`, `n_t = 22`, `n_h = 21`, `n_w = 21`.
   - `angles(pos, n_freqs) = pos[:, None] * (10000.0 ** (-arange(n_freqs) / n_freqs))` in `float32`.
   - Over post-merge `(merged_h, merged_w)` (`n_patches = merged_h * merged_w`) for `T` frames:
     - `t_pos = arange(T).repeat_interleave(n_patches)`
     - `h_pos = (arange(n_patches) // merged_w).repeat(T)`
     - `w_pos = (arange(n_patches) % merged_w).repeat(T)`
   - Rotate `first = x[..., :64]`, `second = x[..., 64:]` via `cat([first * cos - second * sin, first * sin + second * cos], dim=-1)`.

### 2.2 Patch Ordering and `2×2` Spatial Merge

Upstream `PatchMerger` calls `F.unfold(img_bchw, kernel_size=2, stride=2).transpose(1, 2)`, which flattens each `2×2` block in `(C, kh, kw)` order (`4096` channels).

Extracting `14×14` RGB patches on the host in `2×2` super-patch block order `(1, n_merged, 4, 588)` with matching block-ordered 2D RoPE `(1, n_merged, 4, 64)` makes `patch_conv` algebraically identical to `Linear(588, 1024, bias=False)` and reduces `PatchMerger` to a pure reshape-permute (`(1, n_merged, 4, 1024) → permute(0, 1, 3, 2) → (1, n_merged, 4096)`) with no `(grid_h, grid_w)` graph dependency. Because ViT self-attention is bidirectional, reordering patch tokens alongside their RoPE angles is mathematically invariant and allows one shared weight set to serve both `encode_image` and `encode_patches` across any `(H, W)` divisible by `28` with zero padding.

### 2.3 Image and Video Preprocessing

- **Float-first conversion**: Convert `uint8` RGB `[0..255]` to `float32` `[0.0, 1.0]` (`/ 255.0`) prior to resizing; never round back to 8-bit between resize and normalization.
- **Normalization**: `IMAGE_MEAN = (0.48145466, 0.4578275, 0.40821073)`, `IMAGE_STD = (0.26862954, 0.26130258, 0.27577711)`.
- **Transforms** (all three supported up to `size = 1036`):
  - `keep_ratio` (default `size = 448` for images, `224` for video): scale longest edge to `size`, banker's round (`round`), round both dimensions up to multiples of `28`.
  - `squash`: resize directly to `(size, size)` (`size % 28 == 0`).
  - `center_crop`: resize shortest edge to `size`, then center-crop `(size, size)`.
- **Resamplers**: `area` (exact `cv2.INTER_AREA` on float32 planes, upstream processor default) and `bicubic` (exact PyTorch/torchvision antialiased bicubic).
- **Video defaults**: `num_frames = 16`, `size = 224`, `transform = keep_ratio`, `resampler = area`, matching upstream `processor_config.json`, with arbitrary frame counts (`T >= 1`) and resolutions supported via parameters. Frame indices use `np.linspace(0, total_frames - 1, count).round()`.

## 3. Repository Layout and Hugging Face Distribution

Weights are separated from source code:

- **Code repository (`mistral-multimodal-embed-1b-coreai/`)**:
  - `Package.swift`, `Sources/MistralMultimodalEmbed/`, `Sources/clipstral/`, `Tests/`: Swift 6.2 library and native macOS 27+ CLI. Zero Python dependency at runtime; downloads and caches selected Hugging Face variants on demand into `~/Library/Application Support/MistralMultimodalEmbed/Models/`.
  - `builder/`: Offline Python (`uv`) compiler, quantizer, roofline/benchmark harness, and PyTorch `float32` CPU oracle fixture generator.
  - `fixtures/`: Frozen oracle fixtures (`tok_cases.json`, `pix_cases.json`, `ref_cases.json`) used directly by Swift verification commands.
- **Hugging Face model repository (`Mistral-Multimodal-Embed-1B-CoreAI`)**:
  - Metadata links `base_model: mistralai/Mistral-Multimodal-Embed-1B` with `clipstral` tags.
  - Root `manifest.json` records pinned upstream commit SHA, `model.safetensors` SHA-256, `logitScale`, `tokenizer.json` path, and the list of shipped variant subfolders with per-asset SHA-256 checksums, disk sizes, measured latencies, oracle cosines, and retrieval metrics.
  - Each variant subfolder contains three decoupled `.aimodel` (and optional chip-specific AOT `.aimodelc`) assets: `text.aimodel`, `vision.aimodel` (dual entrypoint: `encode_image` + `encode_patches` sharing one weight set), and `temporal.aimodel`.

## 4. Compute Targets, Graph Shapes, and Precision Matrix

### 4.1 Per-Modality Compute Placement

`text` (783M), `vision` (409M), and `temporal` (50M) are independent assets so applications can place each modality on GPU, ANE, or CPU independently (and mix variants across modalities).

- **GPU-authored graphs (`target: "gpu"`)**:
  - Standard `(B, S, D)` / `(B, H, S, D)` layouts, `nn.Linear`, `coreai_torch.composite_ops` (`RMSNorm`, `RoPE`, `SDPA` with `is_causal=True` on text and `is_causal=False` on vision/temporal), explicit `erf`-based GELU in `TemporalTokenEncoder`, and `B = 1` per call.
  - Dynamic shapes vs. static buckets are selected per tower strictly from measured macOS 27.3 runtime latency and specialization overhead (no blind bucket duplication; no dynamic graphs shipped where static buckets are materially faster).
- **ANE-authored graphs (`target: "ane"`)**:
  - Separate `BC1S` `(1, C, 1, S)` architecture using `1×1 Conv2d`, fp16-only arithmetic (no fp32 literals), scaled fp16 RMSNorm, explicit `erf`-GELU, static bucket shapes, and LUT palettization (`pal8` / `pal6`).
  - Every ANE variant is audited with `xcrun coreai-build inspect --ops --compute` and `xctrace` / Instruments. Any tower that fails ANE residency or hits an OS 27 compiler ceiling is documented and excluded from the ANE release matrix rather than falling back silently to GPU.

### 4.2 Roofline and Pareto Precision Sweep

Before selecting release variants:

1. Measure M4 Max memory bandwidth and FP16 GEMM throughput to compute per-tower roofline floors across sequence/image/video sizes.
2. Benchmark PyTorch MPS and MLX baselines on identical inputs.
3. Sweep candidate precisions (`fp16`, `fp8-e4m3`, `int8-block32`, `int8-km`, `pal8`, `pal6`, `pal4` where supported by `coreai-opt` and hardware), recording disk size, cold specialization time, warm median latency (≥10 runs), peak RSS, `fp32` oracle cosine, and retrieval nDCG@10.
4. Ship only Pareto-optimal variants that pass all accuracy and residency gates.

## 5. Swift 6.2 Runtime and CLI

- **Library (`MistralMultimodalEmbed`, typealias `Clipstral`)**:
  - `ClipstralPlacement`: independent `text`, `vision`, `temporal` compute units (`.gpu`, `.neuralEngine`, `.cpuOnly`, `.automatic`) and optional per-modality variant overrides.
  - Per-tower FIFO `AsyncMutex`: serializes calls to each loaded `AIModel` across Swift actor suspension points to prevent concurrent GPU buffer tearing.
  - `ComputeStream` pipelining: queues multi-frame video `encode_patches` calls and batched text/image calls back-to-back on the tower's `ComputeStream` before awaiting `AsyncValue.ndArray`.
  - Native zero-dependency `ClipstralTokenizer` (ByteLevel BPE directly from `tokenizer.json`), `ImagePreprocessor` (float-first `area` and `bicubic`), `VideoDecoder` (`AVFoundation`), `ClipstralRoPE`, and `ClipstralModelStore` (HF Hub download/cache + symlink resolution).
- **CLI (`clipstral`)**:
  - `models`, `embed` (`--text` / `--image` / `--video`), `tokcheck`, `pixcheck`, `refcheck`, `latency`, and `stress`.

## 6. Verification Gates

Every variant included in `manifest.json` must pass all gates against the frozen upstream PyTorch `float32` CPU oracle:

1. **Tokenizer parity (`clipstral tokcheck`)**: 100.0% exact token-ID match (including `<s>=1`, `</s>=2`, and 8,192-token truncation) across ≥2,000 multilingual, CJK, emoji, code, whitespace, and special-token strings.
2. **Pixel parity (`clipstral pixcheck`)**: Max absolute error `≤ 1e-5` between Swift float-first resamplers and upstream `image_transforms.py` across `keep_ratio`, `squash`, and `center_crop`, both `area` and `bicubic`, sizes `224..1036` (upscale and downscale).
3. **Vector parity (`clipstral refcheck`)**: Median cosine `≥ 0.9999` (`fp16`) / `≥ 0.999` (quantized) across text (`1..8192` tokens), multi-aspect images (`224..1036`), and multi-frame videos (`4..32` frames).
4. **Retrieval quality**: Paired bootstrap 95% CI within `[-0.002, +0.002]` nDCG@10 and Recall@1 of upstream `fp32` on image-text and video-text retrieval benchmarks.
5. **Concurrency and static checks**: 100 concurrent async Swift `embed()` calls produce bit-identical results to sequential calls (`clipstral stress`, 0 torn buffers); `xcrun coreai-build inspect` and `coreai doctor` report zero fatal op/dtype traps.
