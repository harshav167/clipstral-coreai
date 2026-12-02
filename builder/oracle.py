"""Frozen PyTorch float32 CPU oracle & golden fixture generator for Mistral-Multimodal-Embed-1B.

Generates deterministic, self-contained fixtures in `fixtures/`:
- `tok_cases.json`: 2,000+ multilingual, CJK, emoji, code, whitespace, special-token, and long-sequence cases
- `pix_cases.json` + raw `.rgb`/`.f32` binaries: all 3 transforms x both resamplers x sizes 224..1036 (up + downscale)
- `ref_cases.json` + raw `.rgb` binaries: upstream fp32 CPU reference embeddings for text, images, and multi-frame videos
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import AutoModel, AutoTokenizer

from builder.config import FIXTURES_DIR, find_checkpoint_dir


def _load_upstream_image_transforms(ckpt_dir: Path):
    if str(ckpt_dir) not in sys.path:
        sys.path.insert(0, str(ckpt_dir))
    import image_transforms  # type: ignore[import-not-found]

    return image_transforms


def generate_tokenizer_fixture(ckpt_dir: Path, out_dir: Path) -> Path:
    tok = AutoTokenizer.from_pretrained(str(ckpt_dir))
    cases: list[str] = [
        "",
        " ",
        "  ",
        "\t",
        "\n",
        "\r\n",
        "a",
        "A",
        "0",
        "hello world",
        "Hello, world!",
        "The quick brown fox jumps over the lazy dog.",
        "   leading and trailing spaces   ",
        "line1\nline2\n\nline3\r\nline4",
        "camelCase snake_case kebab-case PascalCase UPPER_CASE",
        "1234567890 3.141592653589793 -42 +1e-5 0xDEADBEEF",
        "def fib(n: int) -> int:\n    return n if n < 2 else fib(n-1) + fib(n-2)\n",
        "SELECT u.id, COUNT(*) FROM users u WHERE u.active = TRUE GROUP BY 1;",
        '{"key": "value", "nums": [1, 2.5, -3], "nested": {"ok": true, "nil": null}}',
        "https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B?tab=readme#usage",
        "email@example.com +1-415-555-0199 $1,234.56 €99.90 ¥12,000 £45.00",
        # Special / added tokens mixed with normal text
        "[INST] Describe this image. [/INST]",
        "<s> already wrapped </s>",
        "<pad><pad>hello<unk>",
        "[IMG][IMG_BREAK][IMG_END]",
        "[THINK] step 1: check parity [/THINK] done",
        # Multilingual
        "Café naïve résumé jalapeño über Straße façade",
        "日本語のテスト：東京タワーと桜の風景、美しい春の朝。",
        "中文测试：北京故宫博物院的红墙金瓦在阳光下熠熠生辉。",
        "한국어 테스트: 서울 남산타워에서 바라본 한강의 야경.",
        "Русский текст: Красная площадь и собор Василия Блаженного.",
        "العربية: مرحبا بكم في اختبار تضمين النصوص متعدد اللغات.",
        "हिन्दी परीक्षण: हिमालय की बर्फीली चोटियाँ और सूर्योदय।",
        "ภาษาไทย: ทดสอบการตัดคำภาษาไทยและยูนิโค้ด",
        "Ελληνικά: Η Ακρόπολη των Αθηνών στον ήλιο.",
        "עברית: שלום עולם, בדיקת קידוד טקסט.",
        # Emoji, ZWJ, skin tones, flags, combining marks
        "🚀🔥✨🎉🤖🧠📸🎬",
        "👨‍👩‍👧‍👦 👩‍💻 🏳️‍🌈 🇺🇸 🇯🇵 🇮🇳",
        "e\u0301 a\u0308 n\u0303 o\u0302 u\u0300",
        "Zero\u200bwidth\u200djoiner and non\u00a0breaking space",
        "Punctuation: !@#$%^&*()_+-=[]{}|;':\",./<>?`~«»—–…“”‘’",
    ]

    # Programmatically expand to >2,050 diverse deterministic strings
    rng = np.random.default_rng(20261203)
    vocab_chunks = [
        "apple",
        "silicon",
        "CoreAI",
        "Metal4",
        "NeuralEngine",
        "embedding",
        "multimodal",
        "1024",
        "448x448",
        "0.9999",
        "  ",
        "\n",
        "\t",
        "—",
        "…",
        "🚀",
        "🎨",
        "東京",
        "北京",
        "서울",
        "Москва",
        "مرحبا",
        "नमस्ते",
        "café",
        "naïve",
        "über",
        "def ",
        "return ",
        "struct ",
        "async ",
        "throws ",
        "->",
        "::",
        "==",
        "!=",
        "<=",
        ">=",
        "//",
        "/*",
        "*/",
        "[IMG]",
        "[INST]",
        "</s>",
        "<s>",
        "A",
        "z",
        "9",
        "?",
        "!",
        ".",
        ",",
        ":",
        ";",
        "a\u0301",
        "👨‍💻",
        "🇺🇸",
        "\r\n",
        "   ",
        "foo_bar",
        "FooBar",
        "kebab-case",
    ]
    for i in range(2020):
        k = int(rng.integers(1, 18))
        parts = [
            vocab_chunks[int(idx)] for idx in rng.integers(0, len(vocab_chunks), size=k)
        ]
        sep = ["", " ", "  ", "\n", "-", "/", ", "][i % 7]
        cases.append(sep.join(parts))

    # Add long sequences (256..9000+ chars/tokens to verify truncation + trailing EOS)
    cases.append(("The quick brown fox jumps over the lazy dog. " * 40).strip())
    cases.append(
        ("Mistral Multimodal Embed Core AI benchmark sentence 12345. " * 200).strip()
    )
    cases.append(("日本語とEnglishと🚀の混在テスト。" * 150).strip())
    cases.append(
        ("token " * 8500).strip()
    )  # exceeds 8192 -> tests max_tokens=8192 truncation!

    rows = []
    for text in cases:
        ids = tok.encode(text, add_special_tokens=True)
        if len(ids) > 8192:
            ids = ids[:8191] + [tok.eos_token_id]
        rows.append({"text": text, "ids": [int(x) for x in ids]})

    out_path = out_dir / "tok_cases.json"
    out_path.write_text(json.dumps(rows, ensure_ascii=False))
    print(f"Wrote {len(rows)} tokenizer cases to {out_path}")
    return out_path


def _make_rich_image(width: int, height: int, seed: int) -> np.ndarray:
    """Create a deterministic, high-frequency natural-style RGB uint8 image (gradients + shapes + noise)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    r = (
        128.0
        + 70.0 * np.sin(xx * (0.03 + 0.01 * (seed % 5)) + seed)
        + 40.0 * np.cos(yy * 0.025)
    )
    g = 120.0 + 60.0 * np.cos((xx + yy) * 0.02 + seed * 1.7) + 45.0 * np.sin(yy * 0.04)
    b = 135.0 + 65.0 * np.sin((xx - yy) * 0.018 + seed * 0.9)
    noise = rng.normal(0.0, 12.0, size=(height, width, 3)).astype(np.float32)
    arr = np.stack([r, g, b], axis=-1) + noise
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)
    for k in range(6):
        x0 = int(rng.integers(0, max(1, width - 10)))
        y0 = int(rng.integers(0, max(1, height - 10)))
        x1 = int(rng.integers(x0 + 4, width))
        y1 = int(rng.integers(y0 + 4, height))
        col = tuple(int(c) for c in rng.integers(0, 256, size=3))
        if k % 2 == 0:
            draw.rectangle([x0, y0, x1, y1], fill=col)
        else:
            draw.ellipse([x0, y0, x1, y1], fill=col)
    return np.array(img, dtype=np.uint8, copy=True)


def generate_pixel_fixture(ckpt_dir: Path, out_dir: Path) -> Path:
    it = _load_upstream_image_transforms(ckpt_dir)
    bin_dir = out_dir / "pix_bins"
    bin_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        # (name, w, h, size, transform, resampler, seed)
        ("keep_area_448_sq_down", 640, 640, 448, "keep_ratio", "area", 1),
        ("keep_area_448_land_down", 1280, 720, 448, "keep_ratio", "area", 2),
        ("keep_area_448_port_down", 720, 1280, 448, "keep_ratio", "area", 3),
        ("keep_area_672_extreme", 900, 200, 672, "keep_ratio", "area", 4),
        ("keep_area_224_down", 512, 384, 224, "keep_ratio", "area", 5),
        ("keep_area_336_up", 180, 120, 336, "keep_ratio", "area", 6),
        ("keep_area_448_up_sq", 160, 160, 448, "keep_ratio", "area", 7),
        ("keep_area_1036_land", 1600, 900, 1036, "keep_ratio", "area", 8),
        ("squash_area_224_down", 400, 300, 224, "squash", "area", 9),
        ("squash_area_448_up", 200, 250, 448, "squash", "area", 10),
        ("crop_area_224_land", 640, 400, 224, "center_crop", "area", 11),
        ("crop_area_336_port", 300, 520, 336, "center_crop", "area", 12),
        ("keep_bicubic_448_land_down", 1280, 720, 448, "keep_ratio", "bicubic", 13),
        ("keep_bicubic_448_port_down", 720, 1280, 448, "keep_ratio", "bicubic", 14),
        ("keep_bicubic_672_extreme", 900, 200, 672, "keep_ratio", "bicubic", 15),
        ("keep_bicubic_336_up", 180, 120, 336, "keep_ratio", "bicubic", 16),
        ("keep_bicubic_1036_land", 1600, 900, 1036, "keep_ratio", "bicubic", 17),
        ("squash_bicubic_224_down", 400, 300, 224, "squash", "bicubic", 18),
        ("squash_bicubic_448_up", 200, 250, 448, "squash", "bicubic", 19),
        ("crop_bicubic_224_land", 640, 400, 224, "center_crop", "bicubic", 20),
        ("crop_bicubic_336_port", 300, 520, 336, "center_crop", "bicubic", 21),
        ("exact_noop_448", 448, 448, 448, "keep_ratio", "area", 22),
    ]

    rows = []
    for name, w, h, size, transform, resampler, seed in specs:
        rgb = _make_rich_image(w, h, seed)
        pil_img = Image.fromarray(rgb, mode="RGB")
        tf = it.build_transform(
            transform, size=size, use_cv2_resize=(resampler == "area")
        )
        expected = tf(pil_img).contiguous().numpy().astype(np.float32)  # (3, H, W)
        rgb_rel = f"pix_bins/{name}.rgb"
        exp_rel = f"pix_bins/{name}.f32"
        (out_dir / rgb_rel).write_bytes(rgb.tobytes())
        (out_dir / exp_rel).write_bytes(expected.tobytes())
        rows.append(
            {
                "name": name,
                "width": w,
                "height": h,
                "size": size,
                "transform": transform,
                "resampler": resampler,
                "rgbFile": rgb_rel,
                "expectedFile": exp_rel,
                "expectedH": int(expected.shape[1]),
                "expectedW": int(expected.shape[2]),
            }
        )

    out_path = out_dir / "pix_cases.json"
    out_path.write_text(json.dumps(rows, indent=2))
    print(f"Wrote {len(rows)} pixel preprocessing cases to {out_path}")
    return out_path


def generate_reference_vectors(ckpt_dir: Path, out_dir: Path) -> Path:
    it = _load_upstream_image_transforms(ckpt_dir)
    tok = AutoTokenizer.from_pretrained(str(ckpt_dir))
    model = AutoModel.from_pretrained(
        str(ckpt_dir), trust_remote_code=True, dtype=torch.float32
    ).eval()

    bin_dir = out_dir / "ref_bins"
    bin_dir.mkdir(parents=True, exist_ok=True)

    text_prompts = [
        ("short_en", "A sleek red sports car parked on a mountain pass at sunrise."),
        ("single_word", "espresso"),
        ("empty", ""),
        ("cjk_ja", "京都の古い寺院と紅葉の風景、静かな朝の光。"),
        ("cjk_zh", "夕阳下的海滩上，一只金毛寻回犬正在追逐海浪。"),
        ("emoji_mix", "🚀 Rocket launch over Florida coastline at night ✨"),
        (
            "code",
            "async func embed(text: String) async throws -> [Float] { l2Normalize(raw) }",
        ),
        (
            "long_256",
            " ".join(
                f"segment_{i} describing architectural photography of glass bridges in fog"
                for i in range(30)
            ),
        ),
        (
            "long_1024",
            " ".join(
                f"item_{i} multimodal contrastive retrieval evaluation passage with concrete visual concepts"
                for i in range(95)
            ),
        ),
        (
            "special_tok",
            "[INST] Find photos of snowy alpine peaks under clear blue skies. [/INST]",
        ),
        ("arabic", "غروب الشمس فوق الصحراء الذهبية مع جمال في الأفق."),
        ("hindi", "सूर्योदय के समय हिमालय की बर्फीली चोटियाँ सुनहरी चमक रही हैं।"),
    ]

    text_rows = []
    with torch.no_grad():
        for name, text in text_prompts:
            ids = tok.encode(text, add_special_tokens=True)
            ids_t = torch.tensor([ids], dtype=torch.long)
            vec = model.get_text_features(ids_t)[0].float().numpy()
            text_rows.append(
                {"name": name, "text": text, "expected": [float(x) for x in vec]}
            )

    image_specs = [
        ("img_224_sq_area", 320, 320, 224, "keep_ratio", "area", 101),
        ("img_336_sq_area", 500, 500, 336, "keep_ratio", "area", 102),
        ("img_448_sq_area", 640, 640, 448, "keep_ratio", "area", 103),
        ("img_448_land_area", 1280, 720, 448, "keep_ratio", "area", 104),
        ("img_448_port_area", 720, 1280, 448, "keep_ratio", "area", 105),
        ("img_672_wide_area", 900, 200, 672, "keep_ratio", "area", 106),
        ("img_448_land_bicubic", 1024, 600, 448, "keep_ratio", "bicubic", 107),
        ("img_336_crop_area", 600, 400, 336, "center_crop", "area", 108),
        ("img_224_squash_bicubic", 400, 260, 224, "squash", "bicubic", 109),
        ("img_672_sq_area", 800, 800, 672, "keep_ratio", "area", 110),
    ]

    image_rows = []
    with torch.no_grad():
        for name, w, h, size, transform, resampler, seed in image_specs:
            rgb = _make_rich_image(w, h, seed)
            tf = it.build_transform(
                transform, size=size, use_cv2_resize=(resampler == "area")
            )
            px = tf(Image.fromarray(rgb, mode="RGB")).unsqueeze(0)
            vec = model.get_image_features(px)[0].float().numpy()
            rgb_rel = f"ref_bins/{name}.rgb"
            (out_dir / rgb_rel).write_bytes(rgb.tobytes())
            image_rows.append(
                {
                    "name": name,
                    "width": w,
                    "height": h,
                    "size": size,
                    "transform": transform,
                    "resampler": resampler,
                    "rgbFile": rgb_rel,
                    "expected": [float(x) for x in vec],
                }
            )

    # Multi-frame video oracle cases (temporal motion: moving bright objects across frames!)
    video_specs = [
        ("vid_4f_224_sq", 4, 280, 280, 224, "keep_ratio", "area", 201),
        ("vid_8f_224_land", 8, 360, 200, 224, "keep_ratio", "area", 202),
        ("vid_16f_224_land", 16, 480, 270, 224, "keep_ratio", "area", 203),
        ("vid_8f_336_sq", 8, 400, 400, 336, "keep_ratio", "bicubic", 204),
    ]

    video_rows = []
    with torch.no_grad():
        for name, nf, w, h, size, transform, resampler, seed in video_specs:
            tf = it.build_transform(
                transform, size=size, use_cv2_resize=(resampler == "area")
            )
            raw_frames = []
            tensors = []
            for f_idx in range(nf):
                frame = _make_rich_image(w, h, seed + f_idx * 17)
                # Inject coherent horizontal motion bar so temporal encoder carries real motion signal
                x0 = int((f_idx / max(nf - 1, 1)) * (w - 40))
                frame[h // 3 : h // 3 + 30, x0 : x0 + 36, :] = [245, 220, 40]
                raw_frames.append(frame)
                tensors.append(tf(Image.fromarray(frame, mode="RGB")))
            vid_t = torch.stack(tensors, dim=0).unsqueeze(0)  # (1, T, 3, H', W')
            vec = model.get_video_features(vid_t)[0].float().numpy()
            rel = f"ref_bins/{name}.rgb"
            (out_dir / rel).write_bytes(b"".join(f.tobytes() for f in raw_frames))
            video_rows.append(
                {
                    "name": name,
                    "numFrames": nf,
                    "width": w,
                    "height": h,
                    "size": size,
                    "transform": transform,
                    "resampler": resampler,
                    "framesRGBFile": rel,
                    "expected": [float(x) for x in vec],
                }
            )

    out_path = out_dir / "ref_cases.json"
    out_path.write_text(
        json.dumps({"texts": text_rows, "images": image_rows, "videos": video_rows})
    )
    print(
        f"Wrote fp32 oracle ref_cases ({len(text_rows)} texts, {len(image_rows)} images, {len(video_rows)} videos) to {out_path}"
    )
    return out_path


def generate_all(out_dir: Path | None = None) -> None:
    ckpt_dir = find_checkpoint_dir()
    target = out_dir or FIXTURES_DIR
    target.mkdir(parents=True, exist_ok=True)
    generate_tokenizer_fixture(ckpt_dir, target)
    generate_pixel_fixture(ckpt_dir, target)
    generate_reference_vectors(ckpt_dir, target)


if __name__ == "__main__":
    generate_all()
