# Hardware Ceilings (`THEORY.md`)

## Machine Inventory
- **Chip:** Apple M4 Max (40 GPU cores, 16-core ANE, 12P+4E CPU), 64 GB unified memory, Metal 4.
- **OS / Toolchain:** macOS 27.3 (26C5056a), Xcode 27.3 Beta 2, `coreai-core 1.0.0`, `coreai-torch 0.4.4`, `coreai-opt 0.5.0`, `mlx 0.32.5`.
- **Power / Thermal:** AC Power, `lowpowermode = 0`.
- **Measured sustained ceilings (Metal/MLX):**
  - Memory triad bandwidth: **322–393 GB/s** (use **350 GB/s** working ceiling).
  - FP16 / BF16 large GEMM (`2048..8192`): **10.3 TFLOPS** (sustained steady-state under host load).

## Per-Tower Parameter & FLOP Counts
- **Text active body:** 14 layers × (`4 × 1792² + 3 × 1792 × 4864`) + `text_projection` (`1792 × 1024`) = **547.8M active params** (FP16: `1,095.6 MB`; INT8: `547.8 MB`; plus `embed_tokens` gather of `S × 1792 × 2 B`).
- **Vision body:** `patch_proj` (`588 × 1024`) + 24 layers × (`4 × 1024² + 3 × 1024 × 4096`) + `merging_layer` (`4096 × 1024`) + `visual_projection` (`1024²`) = **408.5M params** (FP16: `817.0 MB`; INT8: `408.5 MB`).
- **Temporal body:** 4 layers × (`4 × 1024² + 2 × 1024 × 4096`) + `visual_projection` (`1024²`) = **50.4M params** (FP16: `100.8 MB`; INT8: `50.4 MB`).

## Theoretical Floors vs. Baseline (`exp00_baseline` = `gpu-fp16`)

| Workload | FLOPs | Weight Read (FP16 / INT8) | Floor FP16 / INT8 (ms) | Baseline Core AI `gpu-fp16` (ms) | MLX `8bit` ref (ms) | Baseline % of Floor | Primary Bottleneck |
|---|---:|---:|---:|---:|---:|---:|---|
| Text `S=16` | 17.5 G | 1.10 GB / 0.55 GB | **3.1 / 1.7** | 8.80 | 4.88 | 35% | Dispatch / unfused GEMMs / dynamic reshapes |
| Text `S=32` | 35.1 G | 1.10 GB / 0.55 GB | **3.4 / 3.4** | 13.33 | 7.77 | 26% | Dispatch / unfused GEMMs / dynamic reshapes |
| Text `S=128` | 140.2 G | 1.10 GB / 0.55 GB | **13.6 / 13.6** | 22.56 | 17.67 | 60% | Unfused QKV/MLP GEMMs + dynamic overhead |
| Text `S=512` | 573 G | 1.10 GB / 0.55 GB | **55.6 / 55.6** | 64.53 | 60.27 | 86% | Near compute ceiling |
| Text `S=2048` | 2.43 T | 1.10 GB / 0.55 GB | **236.0 / 236.0** | 276.08 | 249.54 | 85% | Near compute ceiling |
| Vision `224×224` (256p) | 209 G | 0.82 GB / 0.41 GB | **20.3 / 20.3** | 39.93 (ANE: 31.36) | 24.68 | 51% | Unfused QKV/MLP + 48 FP32 2D RoPE round-trips |
| Vision `448×448` (1024p) | 836 G | 0.82 GB / 0.41 GB | **81.2 / 81.2** | 140.70 | 93.82 | 58% | Unfused QKV/MLP + 48 FP32 2D RoPE round-trips |
| Vision `672×672` (2304p) | 1.88 T | 0.82 GB / 0.41 GB | **182.7 / 182.7** | 338.21 | 224.53 | 54% | Unfused QKV/MLP + 48 FP32 2D RoPE round-trips |
| Video `16f@224` | 3.45 T | 0.82 GB (batched) vs 13.1 GB (`B=1`×16) | **335.0** | 572.01 | 347.96 | 59% | 16 separate `B=1` ViT calls instead of `B=16` |
