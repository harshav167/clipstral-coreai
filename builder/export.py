"""Core AI model exporter, coreai-opt quantizer/palettizer, and manifest builder."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import coreai.runtime as rt
import coreai_torch
import torch
from safetensors.torch import load_file

from builder.config import (
    ARTIFACTS_DIR,
    PINNED_SAFETENSORS_SHA256,
    PINNED_UPSTREAM_REVISION,
    UPSTREAM_REPO_ID,
    find_checkpoint_dir,
    load_upstream_config,
)
from builder.modeling_ane import ClipstralVisionANE, load_vision_ane_weights
from builder.modeling_gpu import (
    EXTERNALIZE_SPECS,
    ClipstralTemporalGPU,
    ClipstralTextGPU,
    ClipstralVisionBackboneGPU,
    ClipstralVisionImageEntryGPU,
    ClipstralVisionPatchesEntryGPU,
    load_temporal_weights,
    load_text_weights,
    load_vision_weights,
)


def dir_size_mb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6


def asset_sha256(path: Path) -> str:
    h = hashlib.sha256()
    if path.is_file():
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    else:
        for f in sorted(p for p in path.rglob("*") if p.is_file()):
            rel = f.relative_to(path).as_posix().encode()
            h.update(rel)
            with f.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
    return h.hexdigest()


def inspect_asset(path: Path) -> dict[str, Any]:
    proc = subprocess.run(
        ["xcrun", "coreai-build", "inspect", str(path), "--ops", "--compute", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip().startswith("{"):
        return json.loads(proc.stdout)
    proc_txt = subprocess.run(
        ["xcrun", "coreai-build", "inspect", str(path), "--ops", "--compute"],
        capture_output=True,
        text=True,
        check=False,
    )
    return {
        "raw": proc_txt.stdout,
        "stderr": proc_txt.stderr,
        "rc": proc_txt.returncode,
    }


def _apply_coreai_opt_weight_quant(
    model: Any,
    precision: str,
    exclude_names: tuple[str, ...],
    example_inputs: tuple[torch.Tensor, ...],
) -> Any:
    """Apply eager weight-only quantization/palettization via coreai-opt."""
    from coreai_opt.base_model_compressor import ExportBackend

    if precision == "fp16":
        return model

    composite_exclusions: dict[str, Any] = {
        "coreai_torch.composite_ops._sdpa.SDPA": None,
        "coreai_torch.composite_ops._rope.RoPE": None,
        "coreai_torch.composite_ops._rms_norm.RMSNorm": None,
        "coreai_torch.composite_ops._rms_norm.RMSNormImpl": None,
        "torch.nn.modules.sparse.Embedding": None,
        "torch.nn.modules.normalization.LayerNorm": None,
    }
    module_name_configs: dict[str, Any] = {name: None for name in exclude_names}

    if precision in ("int8-block32", "int4-block32", "fp8-e4m3"):
        from coreai_opt.quantization import Quantizer, QuantizerConfig

        if precision == "int8-block32":
            weight_spec: dict[str, Any] = {
                "weight": {
                    "dtype": "int8",
                    "qscheme": "symmetric_with_clipping",
                    "granularity": {"type": "per_block", "block_size": 32, "axis": 1},
                }
            }
        elif precision == "int4-block32":
            weight_spec = {
                "weight": {
                    "dtype": "int4",
                    "qscheme": "symmetric_with_clipping",
                    "granularity": {"type": "per_block", "block_size": 32, "axis": 1},
                }
            }
        else:  # fp8-e4m3
            weight_spec = {
                "weight": {
                    "dtype": "float8_e4m3fn",
                    "qscheme": "symmetric",
                    "granularity": {"type": "per_tensor"},
                }
            }

        inner = {
            "execution_mode": "eager",
            "global_config": {
                "op_state_spec": weight_spec,
                "op_input_spec": None,
                "op_output_spec": None,
            },
            "module_type_configs": composite_exclusions,
            "module_name_configs": module_name_configs,
        }
        qcfg: Any = QuantizerConfig.from_dict({"quantization_config": inner})
        q = Quantizer(model, qcfg)
        prepared = q.prepare(example_inputs=example_inputs)
        finalized = q.finalize(prepared, backend=ExportBackend.CoreAI)
        finalized.eval()
        return finalized

    if precision in ("int8-km", "pal8", "pal6"):
        from coreai_opt.palettization.config.palettization_config import (
            KMeansPalettizerConfig,
        )
        from coreai_opt.palettization.kmeans import KMeansPalettizer

        n_bits = 6 if precision == "pal6" else 8
        inner = {
            "global_config": {
                "op_state_spec": {
                    "weight": {
                        "n_bits": n_bits,
                        "granularity": {
                            "type": "per_grouped_channel",
                            "axis": 0,
                            "group_size": 32,
                        },
                    }
                }
            },
            "module_type_configs": composite_exclusions,
            "module_name_configs": module_name_configs,
        }
        pcfg: Any = KMeansPalettizerConfig.from_dict(
            {"kmeans_palettization_config": inner}
        )
        p = KMeansPalettizer(model, pcfg)
        prepared = p.prepare(example_inputs=example_inputs, num_workers=16)
        finalized = p.finalize(prepared, backend=ExportBackend.CoreAI)
        finalized.eval()
        return finalized

    raise ValueError(f"Unsupported precision: {precision}")


def export_gpu_variant(
    variant_id: str,
    precision: str,
    out_root: Path | None = None,
    ckpt_dir: Path | None = None,
    *,
    fuse_qkv_mlp: bool = False,
    vision_rope_fp16: bool = True,
    batched_patches: bool = False,
) -> dict[str, Any]:
    ckpt = ckpt_dir or find_checkpoint_dir()
    cfg = load_upstream_config(ckpt)
    root = out_root or ARTIFACTS_DIR
    variant_dir = root / variant_id
    variant_dir.mkdir(parents=True, exist_ok=True)

    # Ensure tokenizer.json is available at root
    tok_dst = root / "tokenizer.json"
    if not tok_dst.exists():
        shutil.copy2(ckpt / "tokenizer.json", tok_dst)

    raw_state = load_file(str(ckpt / "model.safetensors"), device="cpu")
    state_f16 = {k: v.half() for k, v in raw_state.items()}
    logit_scale = float(raw_state["logit_scale"].float().item())

    t_all = time.perf_counter()

    # 1. Text tower (dynamic seq_len 2..8192)
    t0 = time.perf_counter()
    seq_dim = torch.export.Dim("seq_len", min=2, max=8192)
    ex_ids = torch.ones((1, 32), dtype=torch.int32)
    ex_eos = torch.tensor([31], dtype=torch.int32)
    text_m = ClipstralTextGPU(cfg, fuse_qkv_mlp=fuse_qkv_mlp).half().eval()
    load_text_weights(text_m, state_f16)
    text_m = _apply_coreai_opt_weight_quant(
        text_m,
        precision,
        exclude_names=("embed_tokens", "text_projection"),
        example_inputs=(ex_ids, ex_eos),
    )
    conv_t = coreai_torch.TorchConverter(mode=coreai_torch.TorchConverter.Mode.RELEASE)
    conv_t.add_pytorch_module(
        text_m,
        export_fn=lambda m: torch.export.export(
            m,
            (ex_ids, ex_eos),
            dynamic_shapes={"input_ids": {1: seq_dim}, "eos_index": None},
        ).run_decompositions(coreai_torch.get_decomp_table()),
        externalize_modules=EXTERNALIZE_SPECS,
        input_names=["input_ids", "eos_index"],
        output_names=["embedding"],
        entrypoint_name="main",
    )
    text_path = variant_dir / "text.aimodel"
    if text_path.exists():
        shutil.rmtree(text_path)
    conv_t.to_coreai().save_asset(text_path, rt.AIModelAssetMetadata())
    del text_m, conv_t
    print(
        f"[{variant_id}] text.aimodel exported in {time.perf_counter() - t0:.1f}s ({dir_size_mb(text_path):.1f} MB)"
    )

    # 2. Vision tower (dynamic n_merged 2..1400, dual entrypoint sharing one weight set)
    t0 = time.perf_counter()
    nm_dim = torch.export.Dim("n_merged", min=2, max=1400)
    rope_dtype = torch.float16 if vision_rope_fp16 else torch.float32
    ex_p4 = torch.zeros((1, 64, 4, 588), dtype=torch.float16)
    ex_c4 = torch.ones((1, 64, 4, 64), dtype=rope_dtype)
    ex_s4 = torch.zeros((1, 64, 4, 64), dtype=rope_dtype)
    vis_bb = (
        ClipstralVisionBackboneGPU(
            cfg, fuse_qkv_mlp=fuse_qkv_mlp, vision_rope_fp16=vision_rope_fp16
        )
        .half()
        .eval()
    )
    load_vision_weights(vis_bb, state_f16)
    vis_img_raw = ClipstralVisionImageEntryGPU(vis_bb).eval()
    if precision != "fp16":
        vis_img_raw = _apply_coreai_opt_weight_quant(
            vis_img_raw,
            precision,
            exclude_names=("backbone.patch_proj", "backbone.visual_projection"),
            example_inputs=(ex_p4, ex_c4, ex_s4),
        )
    vis_img = vis_img_raw
    vis_pat = ClipstralVisionPatchesEntryGPU(vis_img.backbone).eval()
    conv_v = coreai_torch.TorchConverter(mode=coreai_torch.TorchConverter.Mode.RELEASE)
    conv_v.add_pytorch_module(
        vis_img,
        export_fn=lambda m: torch.export.export(
            m,
            (ex_p4, ex_c4, ex_s4),
            dynamic_shapes={
                "patches": {1: nm_dim},
                "rope_cos": {1: nm_dim},
                "rope_sin": {1: nm_dim},
            },
        ).run_decompositions(coreai_torch.get_decomp_table()),
        externalize_modules=EXTERNALIZE_SPECS,
        input_names=["patches", "rope_cos", "rope_sin"],
        output_names=["embedding"],
        entrypoint_name="encode_image",
    )
    if batched_patches:
        b_dim = torch.export.Dim("batch", min=1, max=32)
        ex_p4_b = torch.zeros((4, 64, 4, 588), dtype=torch.float16)
        pat_dyn: Any = {
            "patches": {0: b_dim, 1: nm_dim},
            "rope_cos": {1: nm_dim},
            "rope_sin": {1: nm_dim},
        }
    else:
        ex_p4_b = ex_p4
        pat_dyn = {
            "patches": {1: nm_dim},
            "rope_cos": {1: nm_dim},
            "rope_sin": {1: nm_dim},
        }
    conv_v.add_pytorch_module(
        vis_pat,
        export_fn=lambda m: torch.export.export(
            m,
            (ex_p4_b, ex_c4, ex_s4),
            dynamic_shapes=pat_dyn,
        ).run_decompositions(coreai_torch.get_decomp_table()),
        externalize_modules=EXTERNALIZE_SPECS,
        input_names=["patches", "rope_cos", "rope_sin"],
        output_names=["patch_tokens"],
        entrypoint_name="encode_patches",
    )
    vis_path = variant_dir / "vision.aimodel"
    if vis_path.exists():
        shutil.rmtree(vis_path)
    conv_v.to_coreai().save_asset(vis_path, rt.AIModelAssetMetadata())
    del vis_bb, vis_img, vis_pat, conv_v
    print(
        f"[{variant_id}] vision.aimodel exported in {time.perf_counter() - t0:.1f}s ({dir_size_mb(vis_path):.1f} MB)"
    )

    # 3. Temporal tower (dynamic n_tokens 4..16384; keep tiny 50M temporal in fp16 or match quant)
    t0 = time.perf_counter()
    nt_dim = torch.export.Dim("n_tokens", min=4, max=16384)
    ex_ft = torch.zeros((1, 256, 1024), dtype=torch.float32)
    ex_tc = torch.ones((1, 256, 64), dtype=torch.float32)
    ex_ts = torch.zeros((1, 256, 64), dtype=torch.float32)
    temp_m = ClipstralTemporalGPU(cfg, fuse_qkv_mlp=fuse_qkv_mlp).half().eval()
    load_temporal_weights(temp_m, state_f16)
    if precision != "fp16":
        temp_m = _apply_coreai_opt_weight_quant(
            temp_m,
            precision,
            exclude_names=("visual_projection",),
            example_inputs=(ex_ft, ex_tc, ex_ts),
        )
    conv_tp = coreai_torch.TorchConverter(mode=coreai_torch.TorchConverter.Mode.RELEASE)
    conv_tp.add_pytorch_module(
        temp_m,
        export_fn=lambda m: torch.export.export(
            m,
            (ex_ft, ex_tc, ex_ts),
            dynamic_shapes={
                "frame_tokens": {1: nt_dim},
                "rope_cos": {1: nt_dim},
                "rope_sin": {1: nt_dim},
            },
        ).run_decompositions(coreai_torch.get_decomp_table()),
        externalize_modules=EXTERNALIZE_SPECS,
        input_names=["frame_tokens", "rope_cos", "rope_sin"],
        output_names=["embedding"],
        entrypoint_name="main",
    )
    temp_path = variant_dir / "temporal.aimodel"
    if temp_path.exists():
        shutil.rmtree(temp_path)
    conv_tp.to_coreai().save_asset(temp_path, rt.AIModelAssetMetadata())
    del temp_m, conv_tp
    print(
        f"[{variant_id}] temporal.aimodel exported in {time.perf_counter() - t0:.1f}s ({dir_size_mb(temp_path):.1f} MB)"
    )

    total_mb = dir_size_mb(text_path) + dir_size_mb(vis_path) + dir_size_mb(temp_path)
    print(
        f"[{variant_id}] Total exported in {time.perf_counter() - t_all:.1f}s: {total_mb:.1f} MB"
    )

    spec = {
        "id": variant_id,
        "target": "gpu",
        "precision": precision,
        "textAsset": f"{variant_id}/text.aimodel",
        "visionAsset": f"{variant_id}/vision.aimodel",
        "temporalAsset": f"{variant_id}/temporal.aimodel",
        "textIsDynamic": True,
        "visionIsDynamic": True,
        "temporalIsDynamic": True,
        "textBuckets": None,
        "visionBuckets": None,
        "temporalBuckets": None,
        "totalSizeMB": round(total_mb, 2),
        "sha256": {
            f"{variant_id}/text.aimodel": asset_sha256(text_path),
            f"{variant_id}/vision.aimodel": asset_sha256(vis_path),
            f"{variant_id}/temporal.aimodel": asset_sha256(temp_path),
        },
        "metrics": None,
    }
    upsert_manifest(root, spec, logit_scale=logit_scale)
    return spec


def export_ane_vision_variant(
    variant_id: str,
    precision: str = "fp16",
    buckets: tuple[tuple[int, int], ...] = (
        (224, 224),
        (336, 336),
        (448, 448),
        (252, 448),
        (448, 252),
    ),
    out_root: Path | None = None,
    ckpt_dir: Path | None = None,
) -> dict[str, Any]:
    """Export static BC1S 1x1-Conv2d ANE vision asset sharing one weight set across buckets."""
    ckpt = ckpt_dir or find_checkpoint_dir()
    cfg = load_upstream_config(ckpt)
    root = out_root or ARTIFACTS_DIR
    variant_dir = root / variant_id
    variant_dir.mkdir(parents=True, exist_ok=True)

    raw_state = load_file(str(ckpt / "model.safetensors"), device="cpu")
    state_f16 = {k: v.half() for k, v in raw_state.items()}
    logit_scale = float(raw_state["logit_scale"].float().item())

    class _ANEImageEntry(torch.nn.Module):
        def __init__(self, bb: ClipstralVisionANE) -> None:
            super().__init__()
            self.bb = bb

        def forward(
            self, patches: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor
        ) -> torch.Tensor:
            return self.bb.encode_image(patches, rope_cos, rope_sin)

    class _ANEPatchesEntry(torch.nn.Module):
        def __init__(self, bb: ClipstralVisionANE) -> None:
            super().__init__()
            self.bb = bb

        def forward(
            self, patches: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor
        ) -> torch.Tensor:
            # Output (1, N_merged, 1024) matching GPU temporal input contract
            bc1s = self.bb.encode_patches_bc1s(patches, rope_cos, rope_sin)
            return bc1s.squeeze(2).transpose(1, 2)

    bb = ClipstralVisionANE(cfg).half().eval()
    load_vision_ane_weights(bb, state_f16)
    img_entry = _ANEImageEntry(bb).eval()
    if precision != "fp16":
        ex_p = torch.zeros((1, 64, 4, 588), dtype=torch.float16)
        ex_c = torch.ones((1, 64, 4, 64), dtype=torch.float16)
        ex_s = torch.zeros((1, 64, 4, 64), dtype=torch.float16)
        img_entry = _apply_coreai_opt_weight_quant(
            img_entry,
            precision,
            exclude_names=("bb.patch_proj", "bb.visual_projection"),
            example_inputs=(ex_p, ex_c, ex_s),
        )
    pat_entry = _ANEPatchesEntry(img_entry.bb).eval()

    t0 = time.perf_counter()
    conv = coreai_torch.TorchConverter(mode=coreai_torch.TorchConverter.Mode.RELEASE)
    for h, w in buckets:
        nm = (h // 28) * (w // 28)
        ex_p = torch.zeros((1, nm, 4, 588), dtype=torch.float16)
        ex_c = torch.ones((1, nm, 4, 64), dtype=torch.float16)
        ex_s = torch.zeros((1, nm, 4, 64), dtype=torch.float16)
        ep_img = torch.export.export(img_entry, (ex_p, ex_c, ex_s)).run_decompositions(
            coreai_torch.get_decomp_table()
        )
        ep_pat = torch.export.export(pat_entry, (ex_p, ex_c, ex_s)).run_decompositions(
            coreai_torch.get_decomp_table()
        )
        conv.add_exported_program(
            ep_img,
            input_names=["patches", "rope_cos", "rope_sin"],
            output_names=["embedding"],
            entrypoint_name=f"encode_image_{h}x{w}",
        )
        conv.add_exported_program(
            ep_pat,
            input_names=["patches", "rope_cos", "rope_sin"],
            output_names=["patch_tokens"],
            entrypoint_name=f"encode_patches_{h}x{w}",
        )

    vis_path = variant_dir / "vision.aimodel"
    if vis_path.exists():
        shutil.rmtree(vis_path)
    conv.to_coreai().save_asset(vis_path, rt.AIModelAssetMetadata())
    vis_mb = dir_size_mb(vis_path)
    print(
        f"[{variant_id}] ANE BC1S vision.aimodel exported in {time.perf_counter() - t0:.1f}s ({vis_mb:.1f} MB)"
    )

    # Reuse gpu-fp16 text & temporal paths for hybrid manifest entry (vision-only ANE variant)
    spec = {
        "id": variant_id,
        "target": "ane",
        "precision": precision,
        "textAsset": "gpu-fp16/text.aimodel",
        "visionAsset": f"{variant_id}/vision.aimodel",
        "temporalAsset": "gpu-fp16/temporal.aimodel",
        "textIsDynamic": True,
        "visionIsDynamic": False,
        "temporalIsDynamic": True,
        "textBuckets": None,
        "visionBuckets": [[h, w] for h, w in buckets],
        "temporalBuckets": None,
        "totalSizeMB": round(vis_mb, 2),
        "sha256": {f"{variant_id}/vision.aimodel": asset_sha256(vis_path)},
        "metrics": None,
    }
    upsert_manifest(root, spec, logit_scale=logit_scale)
    return spec


def upsert_manifest(
    root: Path,
    variant_spec: dict[str, Any],
    *,
    logit_scale: float = 4.59375,
    default_variant: str | None = None,
) -> Path:
    manifest_path = root / "manifest.json"
    manifest: dict[str, Any]
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
    else:
        manifest = {
            "schemaVersion": 1,
            "upstreamRepo": UPSTREAM_REPO_ID,
            "upstreamRevision": PINNED_UPSTREAM_REVISION,
            "upstreamSafetensorsSHA256": PINNED_SAFETENSORS_SHA256,
            "projectionDim": 1024,
            "eosTokenID": 2,
            "logitScale": logit_scale,
            "tokenizerPath": "tokenizer.json",
            "defaultVariant": default_variant or variant_spec["id"],
            "variants": [],
        }

    variants = [v for v in manifest["variants"] if v["id"] != variant_spec["id"]]
    variants.append(variant_spec)
    manifest["variants"] = variants
    if default_variant is not None:
        manifest["defaultVariant"] = default_variant
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest_path
