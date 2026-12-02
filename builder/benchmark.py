"""Retrieval paired-bootstrap evaluation (nDCG@10 & Recall@1) and Pareto matrix harness."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import AutoModel, AutoTokenizer

from builder.config import ARTIFACTS_DIR, FIXTURES_DIR, REPO_ROOT, find_checkpoint_dir


def _build_semantic_visual_benchmark(out_dir: Path) -> Path:
    """Build a 48-pair discriminative text-image visual concept retrieval benchmark."""
    img_dir = out_dir / "retrieval_imgs"
    img_dir.mkdir(parents=True, exist_ok=True)

    colors = [
        ("bright red", (220, 35, 35)),
        ("deep blue", (30, 80, 220)),
        ("vibrant green", (35, 185, 60)),
        ("golden yellow", (240, 200, 30)),
        ("royal purple", (145, 50, 200)),
        ("bright orange", (245, 125, 25)),
        ("clean white", (245, 245, 245)),
        ("dark black", (20, 20, 22)),
    ]
    backgrounds = [
        ("white background", (248, 248, 248)),
        ("black background", (18, 18, 20)),
    ]
    shapes = ["circle", "square", "triangle"]

    items = []
    idx = 0
    for cname, rgb in colors:
        for bname, brgb in backgrounds:
            if (cname == "clean white" and bname == "white background") or (
                cname == "dark black" and bname == "black background"
            ):
                continue
            for shape in shapes:
                img = Image.new("RGB", (448, 448), brgb)
                draw = ImageDraw.Draw(img)
                if shape == "circle":
                    draw.ellipse([104, 104, 344, 344], fill=rgb)
                elif shape == "square":
                    draw.rectangle([104, 104, 344, 344], fill=rgb)
                else:
                    draw.polygon([(224, 88), (88, 352), (360, 352)], fill=rgb)
                rel = f"retrieval_imgs/item_{idx:03d}.png"
                img.save(out_dir / rel)
                caption = f"A {cname} {shape} centered on a solid {bname}"
                items.append({"id": idx, "caption": caption, "imageFile": rel})
                idx += 1

    out_path = out_dir / "retrieval_bench.json"
    out_path.write_text(json.dumps(items, indent=2))
    return out_path


def compute_retrieval_metrics(sim_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Given (N, N) query-by-candidate similarity with diagonal ground truth, return per-query (R@1, nDCG@10)."""
    n = sim_matrix.shape[0]
    order = np.argsort(-sim_matrix, axis=1)
    ranks = np.array([int(np.where(order[i] == i)[0][0]) for i in range(n)])
    r1 = (ranks == 0).astype(np.float64)
    ndcg10 = np.where(ranks < 10, 1.0 / np.log2(ranks + 2.0), 0.0)
    return r1, ndcg10


def paired_bootstrap_ci(
    base_scores: np.ndarray,
    cand_scores: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return (mean_delta, ci_low, ci_high) at 95% confidence."""
    rng = np.random.default_rng(seed)
    n = len(base_scores)
    diff = cand_scores - base_scores
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    return (
        float(diff.mean()),
        float(np.percentile(boot_means, 2.5)),
        float(np.percentile(boot_means, 97.5)),
    )


def evaluate_retrieval_parity(
    variant_id: str,
    bundle_dir: Path = ARTIFACTS_DIR,
    fixtures_dir: Path = FIXTURES_DIR,
) -> dict[str, Any]:
    """Compare a Swift Core AI variant against upstream fp32 CPU on the retrieval benchmark."""
    bench_path = fixtures_dir / "retrieval_bench.json"
    if not bench_path.exists():
        _build_semantic_visual_benchmark(fixtures_dir)
    items = json.loads(bench_path.read_text())

    # Cache upstream fp32 similarity matrix
    fp32_cache = fixtures_dir / "retrieval_fp32_sim.npy"
    if fp32_cache.exists():
        sim_fp32 = np.load(fp32_cache)
    else:
        ckpt = find_checkpoint_dir()
        import sys

        if str(ckpt) not in sys.path:
            sys.path.insert(0, str(ckpt))
        import importlib

        it: Any = importlib.import_module("image_transforms")
        tok: Any = AutoTokenizer.from_pretrained(str(ckpt))
        model = AutoModel.from_pretrained(
            str(ckpt), trust_remote_code=True, dtype=torch.float32
        ).eval()
        tf = it.build_transform("keep_ratio", size=448, use_cv2_resize=True)
        t_vecs, i_vecs = [], []
        with torch.no_grad():
            for row in items:
                ids = torch.tensor(
                    [tok.encode(row["caption"], add_special_tokens=True)],
                    dtype=torch.long,
                )
                t_vecs.append(model.get_text_features(ids)[0].numpy())
                px = tf(
                    Image.open(fixtures_dir / row["imageFile"]).convert("RGB")
                ).unsqueeze(0)
                i_vecs.append(model.get_image_features(px)[0].numpy())
        sim_fp32 = np.stack(t_vecs) @ np.stack(i_vecs).T
        np.save(fp32_cache, sim_fp32)
        del model

    # Embed all text & image pairs in one model load via native Swift `clipstral retrieval-bench`
    cli = str(REPO_ROOT / ".build/release/clipstral")
    out_json = fixtures_dir / f"retrieval_{variant_id}.json"
    subprocess.run(
        [
            cli,
            "retrieval-bench",
            "--bundle",
            str(bundle_dir),
            "--variant",
            variant_id,
            "--fixture",
            str(bench_path),
            "--out",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(out_json.read_text())
    t_arr = np.asarray(payload["textEmbeds"], dtype=np.float32)
    i_arr = np.asarray(payload["imageEmbeds"], dtype=np.float32)
    sim_cand = t_arr @ i_arr.T

    r1_base, ndcg_base = compute_retrieval_metrics(sim_fp32)
    r1_cand, ndcg_cand = compute_retrieval_metrics(sim_cand)
    r1_d, r1_lo, r1_hi = paired_bootstrap_ci(r1_base, r1_cand)
    nd_d, nd_lo, nd_hi = paired_bootstrap_ci(ndcg_base, ndcg_cand)
    return {
        "variant": variant_id,
        "n_pairs": len(items),
        "fp32_r1": float(r1_base.mean()),
        "cand_r1": float(r1_cand.mean()),
        "r1_delta_ci": [r1_d, r1_lo, r1_hi],
        "fp32_ndcg10": float(ndcg_base.mean()),
        "cand_ndcg10": float(ndcg_cand.mean()),
        "ndcg10_delta_ci": [nd_d, nd_lo, nd_hi],
        "sim_max_abs_diff": float(np.abs(sim_fp32 - sim_cand).max()),
    }
