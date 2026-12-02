"""Canonical configuration and checkpoint discovery for Mistral-Multimodal-Embed-1B Core AI."""

from __future__ import annotations

import json
import os
from pathlib import Path

UPSTREAM_REPO_ID = "mistralai/Mistral-Multimodal-Embed-1B"
HF_RELEASE_REPO_ID = "harshav/Mistral-Multimodal-Embed-1B-CoreAI"
PINNED_UPSTREAM_REVISION = "bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff"
PINNED_SAFETENSORS_SHA256 = (
    "e1ce98fbbe92b6110f5ce54a6e3dcc80d045f0b85409c63fae2358eb36e00641"
)

IMAGE_MEAN = (0.48145466, 0.4578275, 0.40821073)
IMAGE_STD = (0.26862954, 0.26130258, 0.27577711)
PATCH_SIZE = 14
SPATIAL_MERGE_SIZE = 2
GRID_UNIT = PATCH_SIZE * SPATIAL_MERGE_SIZE  # 28

REPO_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
FIXTURES_DIR = REPO_ROOT / "fixtures"


def find_checkpoint_dir() -> Path:
    """Locate the downloaded Mistral-Multimodal-Embed-1B snapshot without re-downloading."""
    env_override = os.environ.get("CLIPSTRAL_CHECKPOINT_DIR")
    if env_override:
        p = Path(env_override).expanduser().resolve()
        if (p / "model.safetensors").exists():
            return p

    hub_roots = []
    if os.environ.get("HF_HUB_CACHE"):
        hub_roots.append(Path(os.environ["HF_HUB_CACHE"]).expanduser())
    if os.environ.get("HF_HOME"):
        hub_roots.append(Path(os.environ["HF_HOME"]).expanduser() / "hub")
    hub_roots.extend(
        [
            Path("/Users/harsha/models/huggingface/hub"),
            Path.home() / ".cache/huggingface/hub",
        ]
    )

    for root in hub_roots:
        snap_root = (
            root / "models--mistralai--Mistral-Multimodal-Embed-1B" / "snapshots"
        )
        pinned = snap_root / PINNED_UPSTREAM_REVISION
        if (pinned / "model.safetensors").exists():
            return pinned
        if snap_root.is_dir():
            for child in sorted(snap_root.iterdir(), reverse=True):
                if (child / "model.safetensors").exists():
                    return child

    raise FileNotFoundError(
        "Could not locate downloaded mistralai/Mistral-Multimodal-Embed-1B snapshot. "
        "Set CLIPSTRAL_CHECKPOINT_DIR or HF_HUB_CACHE."
    )


def load_upstream_config(ckpt_dir: Path | None = None) -> dict:
    ckpt = ckpt_dir or find_checkpoint_dir()
    return json.loads((ckpt / "config.json").read_text())
