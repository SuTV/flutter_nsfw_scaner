#!/usr/bin/env python3
"""Convert HuggingFace / timm NSFW classifiers to TFLite (.tflite.zip) for Android.

Run inside `.venv-tflite`:
    .venv-tflite/bin/python tools/convert_tflite.py --mobile-sota --auto-download
    .venv-tflite/bin/python tools/convert_tflite.py --model marqo --auto-download
    .venv-tflite/bin/python tools/convert_tflite.py --all

Supported classifier targets:
  - marqo     -> MarqoNSFW.tflite.zip     (Marqo/nsfw-image-detection-384, 2-class [safe, nudity], ~5.6 MB INT8)
  - viddexa   -> ViddexaNSFW.tflite.zip   (viddexa/nsfw-detection-2-mini, 4-class [safe, suggestive, nudity, explicitNudity], ~16.4 MB INT8)
  - adamcodd  -> AdamCoddNSFW.tflite.zip  (legacy)
  - falconsai -> FalconsaiNSFW.tflite.zip (legacy)

Per-channel `(x - mean) / std` normalization and softmax + canonical class projection
are baked directly into the exported TFLite graph so Android `TFLiteEngine.kt`
passes `[0, 1]` float RGB pixels and reads `[0, 1]` canonical probabilities directly!
"""

from __future__ import annotations

import argparse
import os
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import torch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = REPO_ROOT / "models_cache"
OUTPUT_DIR = CACHE_DIR / "converted"


@dataclass(frozen=True)
class ModelSpec:
    key: str
    hf_id: str
    local_dir: str
    output_name: str
    default_input_size: int
    loader: str = "transformers"  # "transformers" | "timm"

    @property
    def src_path(self) -> Path:
        return CACHE_DIR / self.local_dir


MODELS: dict[str, ModelSpec] = {
    "marqo": ModelSpec(
        key="marqo",
        hf_id="Marqo/nsfw-image-detection-384",
        local_dir="Marqo_nsfw-image-detection-384",
        output_name="MarqoNSFW",
        default_input_size=384,
        loader="timm",
    ),
    "viddexa": ModelSpec(
        key="viddexa",
        hf_id="viddexa/nsfw-detection-2-mini",
        local_dir="viddexa_nsfw-detection-2-mini",
        output_name="ViddexaNSFW",
        default_input_size=380,
        loader="transformers",
    ),
    "adamcodd": ModelSpec(
        key="adamcodd",
        hf_id="AdamCodd/vit-base-nsfw-detector",
        local_dir="AdamCodd_vit-base-nsfw-detector",
        output_name="AdamCoddNSFW",
        default_input_size=384,
        loader="transformers",
    ),
    "falconsai": ModelSpec(
        key="falconsai",
        hf_id="Falconsai/nsfw_image_detection",
        local_dir="Falconsai_nsfw_image_detection",
        output_name="FalconsaiNSFW",
        default_input_size=224,
        loader="transformers",
    ),
}

MOBILE_SOTA_KEYS = ("marqo", "viddexa")


def _canonical_bucket(raw_label: str) -> str:
    norm = raw_label.strip().lower().replace("-", "_").replace(" ", "_")
    if norm in ("safe", "sfw", "normal", "neutral", "drawing", "drawings", "non_nsfw"):
        return "safe"
    if norm in ("suggestive", "sexy", "revealing", "questionable"):
        return "suggestive"
    if norm in ("nudity", "nude", "nsfw"):
        return "nudity"
    if norm in ("explicit", "explicit_nudity", "explicite", "porn", "pornographic", "hentai"):
        return "explicitNudity"
    if "hentai" in norm or "porn" in norm or norm.startswith("explicit"):
        return "explicitNudity"
    if norm.startswith(("nsfw", "nude", "adult")):
        return "nudity"
    if norm.startswith(("sex", "suggest", "reveal")):
        return "suggestive"
    raise ValueError(f"Unmapped raw label: {raw_label!r}")


def _build_wrapped_tflite_module(
    spec: ModelSpec,
    *,
    auto_download: bool,
) -> Tuple[torch.nn.Module, int]:
    if spec.loader == "timm":
        import timm

        if not auto_download and not (spec.src_path.exists() and any(spec.src_path.iterdir())):
            raise SystemExit(f"Run with --auto-download to pull timm checkpoint {spec.hf_id}")
        model = timm.create_model(f"hf-hub:{spec.hf_id}", pretrained=True).eval()
        data_cfg = timm.data.resolve_model_data_config(model)
        in_shape = data_cfg.get("input_size", (3, spec.default_input_size, spec.default_input_size))
        size = int(in_shape[-1])
        mean = tuple(float(x) for x in data_cfg.get("mean", (0.5, 0.5, 0.5)))
        std = tuple(float(x) for x in data_cfg.get("std", (0.5, 0.5, 0.5)))
        raw_labels = list(model.pretrained_cfg.get("label_names") or ("NSFW", "SFW"))
        buckets = [_canonical_bucket(lbl) for lbl in raw_labels]
        safe_indices = [i for i, b in enumerate(buckets) if b == "safe"] or [1]
        nsfw_indices = [i for i, b in enumerate(buckets) if b != "safe"] or [0]
        print(f"[{spec.output_name}] timm labels={raw_labels} -> [safe={safe_indices}, nudity={nsfw_indices}], size={size}")

        class WrappedTimmTFLite(torch.nn.Module):
            def __init__(
                self,
                m: torch.nn.Module,
                m_rgb: Tuple[float, float, float],
                s_rgb: Tuple[float, float, float],
                s_idx: Sequence[int],
                n_idx: Sequence[int],
            ) -> None:
                super().__init__()
                self.m = m
                self.register_buffer("mean", torch.tensor(m_rgb, dtype=torch.float32).view(1, 3, 1, 1))
                self.register_buffer("std", torch.tensor(s_rgb, dtype=torch.float32).view(1, 3, 1, 1))
                self.s_idx = list(s_idx)
                self.n_idx = list(n_idx)

            def forward(self, x_0_1: torch.Tensor) -> torch.Tensor:
                x = (x_0_1 - self.mean) / self.std
                probs = torch.softmax(self.m(x), dim=-1)
                p_safe = sum(probs[:, i] for i in self.s_idx)
                p_nsfw = sum(probs[:, i] for i in self.n_idx)
                return torch.stack([p_safe, p_nsfw], dim=-1)

        return WrappedTimmTFLite(model, mean, std, safe_indices, nsfw_indices).eval(), size

    from transformers import AutoImageProcessor, AutoModelForImageClassification

    src = spec.src_path
    if not (src.exists() and any(src.iterdir())):
        if not auto_download:
            raise SystemExit(
                f"Source not found: {src}\n"
                f"Run with --auto-download or execute: hf download {spec.hf_id} --local-dir {src}"
            )
        from huggingface_hub import snapshot_download

        src.mkdir(parents=True, exist_ok=True)
        snapshot_download(repo_id=spec.hf_id, local_dir=str(src))

    print(f"[{spec.output_name}] Loading PyTorch model from {src}", flush=True)
    proc = AutoImageProcessor.from_pretrained(src)
    model = AutoModelForImageClassification.from_pretrained(src).eval()

    # HuggingFace EfficientNetModel implements global pooling as
    # `nn.AvgPool2d(config.hidden_dim, ceil_mode=True)` (kernel=1792 on 12x12).
    # Exporting that directly to TFLite/LiteRT materialises a padded
    # [1, 1792, 1792, 1792] float32 tensor (~23 GB RAM -> instant OOM on Android!).
    # Adaptive{Avg,Max}Pool2d(1) lowers cleanly to a tiny MEAN op over [1, 12, 12, 1792].
    backbone = getattr(model, "efficientnet", None)
    pooler = getattr(backbone, "pooler", None)
    if isinstance(pooler, torch.nn.AvgPool2d) and getattr(pooler, "ceil_mode", False):
        backbone.pooler = torch.nn.AdaptiveAvgPool2d(1)
    elif isinstance(pooler, torch.nn.MaxPool2d) and getattr(pooler, "ceil_mode", False):
        backbone.pooler = torch.nn.AdaptiveMaxPool2d(1)

    mean = tuple(float(x) for x in getattr(proc, "image_mean", [0.5, 0.5, 0.5]))
    std = tuple(float(x) for x in getattr(proc, "image_std", [0.5, 0.5, 0.5]))
    # EfficientNetImageProcessor divides by image_std a second time when
    # include_top=True (e.g. viddexa/nsfw-detection-2-mini stores sqrt(ImageNet std)).
    if getattr(proc, "include_top", False) and getattr(proc, "do_normalize", True):
        std = tuple(s * s for s in std)
    proc_size = getattr(proc, "size", None) or {}
    if isinstance(proc_size, dict):
        size = int(proc_size.get("height") or proc_size.get("shortest_edge") or spec.default_input_size)
    elif isinstance(proc_size, int):
        size = int(proc_size)
    else:
        size = spec.default_input_size

    id2label = getattr(model.config, "id2label", None) or {0: "safe", 1: "nudity"}
    raw_labels = [str(id2label[k]) for k in sorted(id2label.keys(), key=int)]
    buckets = [_canonical_bucket(lbl) for lbl in raw_labels]
    print(f"[{spec.output_name}] HF labels={raw_labels} -> buckets={buckets}, size={size}, mean={mean}, std={std}", flush=True)

    if len(raw_labels) == 2 and set(buckets) <= {"safe", "nudity"}:
        safe_idx = buckets.index("safe") if "safe" in buckets else 0
        nsfw_idx = 1 - safe_idx

        class WrappedHf2TFLite(torch.nn.Module):
            def __init__(
                self,
                m: torch.nn.Module,
                m_rgb: Tuple[float, float, float],
                s_rgb: Tuple[float, float, float],
                s_i: int,
                n_i: int,
            ) -> None:
                super().__init__()
                self.m = m
                self.register_buffer("mean", torch.tensor(m_rgb, dtype=torch.float32).view(1, 3, 1, 1))
                self.register_buffer("std", torch.tensor(s_rgb, dtype=torch.float32).view(1, 3, 1, 1))
                self.s_i = s_i
                self.n_i = n_i

            def forward(self, x_0_1: torch.Tensor) -> torch.Tensor:
                x = (x_0_1 - self.mean) / self.std
                probs = torch.softmax(self.m(pixel_values=x).logits, dim=-1)
                return torch.stack([probs[:, self.s_i], probs[:, self.n_i]], dim=-1)

        return WrappedHf2TFLite(model, mean, std, safe_idx, nsfw_idx).eval(), size

    canonical4 = ["safe", "suggestive", "nudity", "explicitNudity"]
    idx_map = {cat: [i for i, b in enumerate(buckets) if b == cat] for cat in canonical4}

    class WrappedHf4TFLite(torch.nn.Module):
        def __init__(
            self,
            m: torch.nn.Module,
            m_rgb: Tuple[float, float, float],
            s_rgb: Tuple[float, float, float],
            mapping: dict[str, list[int]],
        ) -> None:
            super().__init__()
            self.m = m
            self.register_buffer("mean", torch.tensor(m_rgb, dtype=torch.float32).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor(s_rgb, dtype=torch.float32).view(1, 3, 1, 1))
            self.safe_i = mapping["safe"]
            self.sugg_i = mapping["suggestive"]
            self.nude_i = mapping["nudity"]
            self.expl_i = mapping["explicitNudity"]

        def forward(self, x_0_1: torch.Tensor) -> torch.Tensor:
            x = (x_0_1 - self.mean) / self.std
            probs = torch.softmax(self.m(pixel_values=x).logits, dim=-1)
            zeros = probs[:, 0] * 0.0
            p_safe = sum((probs[:, i] for i in self.safe_i), zeros)
            p_sugg = sum((probs[:, i] for i in self.sugg_i), zeros)
            p_nude = sum((probs[:, i] for i in self.nude_i), zeros)
            p_expl = sum((probs[:, i] for i in self.expl_i), zeros)
            return torch.stack([p_safe, p_sugg, p_nude, p_expl], dim=-1)

    return WrappedHf4TFLite(model, mean, std, idx_map).eval(), size


def convert_one(spec: ModelSpec, *, auto_download: bool) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tflite_path = OUTPUT_DIR / f"{spec.output_name}.tflite"

    wrapped, size = _build_wrapped_tflite_module(spec, auto_download=auto_download)
    example = torch.zeros(1, 3, size, size, dtype=torch.float32)

    print(f"[{spec.output_name}] Converting PyTorch -> TFLite (FP32, {size}x{size})", flush=True)
    try:
        import litert_torch as _ledge  # type: ignore[import-not-found]
    except ImportError:
        import ai_edge_torch as _ledge  # type: ignore[import-not-found]
    edge_model = _ledge.convert(wrapped, (example,))
    edge_model.export(str(tflite_path))
    fp32_mb = tflite_path.stat().st_size / 1_000_000
    print(f"[{spec.output_name}]   FP32 size: {fp32_mb:.1f} MB", flush=True)

    print(f"[{spec.output_name}] Quantising -> INT8 weight-only", flush=True)
    from ai_edge_quantizer import Quantizer, recipe

    q = Quantizer(float_model=str(tflite_path))
    q.load_quantization_recipe(recipe.weight_only_wi8_afp32())
    q_result = q.quantize()
    int8_path = OUTPUT_DIR / f"{spec.output_name}.int8.tflite"
    q_result.export_model(str(int8_path), overwrite=True)
    os.replace(int8_path, tflite_path)
    int8_mb = tflite_path.stat().st_size / 1_000_000
    print(f"[{spec.output_name}]   INT8 size: {int8_mb:.1f} MB ({int8_mb/fp32_mb:.1%})", flush=True)

    zip_path = OUTPUT_DIR / f"{spec.output_name}.tflite.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(tflite_path, tflite_path.name)
    zip_mb = zip_path.stat().st_size / 1_000_000
    print(f"[{spec.output_name}] OK {zip_path.name} ({zip_mb:.1f} MB)", flush=True)
    return zip_path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--model", choices=list(MODELS.keys()), help="Convert one classifier")
    p.add_argument(
        "--mobile-sota",
        action="store_true",
        help="Convert the ultra-compact mobile classifier pair (marqo + viddexa)",
    )
    p.add_argument("--all", action="store_true", help="Convert all known classifiers")
    p.add_argument("--auto-download", action="store_true", help="Download missing HF checkpoints automatically")
    args = p.parse_args(argv)

    if args.all:
        selected = list(MODELS.values())
    elif args.mobile_sota:
        selected = [MODELS[k] for k in MOBILE_SOTA_KEYS]
    elif args.model:
        selected = [MODELS[args.model]]
    else:
        p.error("Specify --model <name>, --mobile-sota, or --all")

    for spec in selected:
        convert_one(spec, auto_download=args.auto_download)

    print(f"\nTFLite artefacts written to: {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
