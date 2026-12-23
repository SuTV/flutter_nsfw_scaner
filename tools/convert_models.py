#!/usr/bin/env python3
"""Convert HuggingFace / timm NSFW classifiers to CoreML (.mlmodelc.zip) for iOS.

Supported classifier targets:
  - marqo     -> MarqoNSFW.mlmodelc.zip     (Marqo/nsfw-image-detection-384, ViT-Tiny 384, ~10.4 MB FP16)
  - viddexa   -> ViddexaNSFW.mlmodelc.zip   (viddexa/nsfw-detection-2-mini, 5-class -> 4 canonical, ~32.5 MB FP16)
  - adamcodd  -> AdamCoddNSFW.mlmodelc.zip  (AdamCodd/vit-base-nsfw-detector, legacy)
  - falconsai -> FalconsaiNSFW.mlmodelc.zip (Falconsai/nsfw_image_detection, legacy)

Key design guarantees:
  1. Per-model RGB `mean` and `std` are read dynamically from the checkpoint's
     own `AutoImageProcessor` / `timm.data.resolve_model_data_config` and baked
     into CoreML `ImageType(scale, bias)` so Swift `CoreMLEngine` passes raw
     `0..255` RGB `CVPixelBuffer`s with zero model-specific pixel math.
  2. Outputs are projected to canonical probability/logit order:
     - 2-class models (`marqo`, `adamcodd`, `falconsai`) ALWAYS emit `["safe", "nudity"]`
       (automatically flipping Marqo's raw `[NSFW, SFW]` to `["safe", "nudity"]`!).
     - Multi-class models (`viddexa` 5-class `safe/drawing/sexy/porn/hentai`) emit
       canonical 4-class probabilities `["safe", "suggestive", "nudity", "explicitNudity"]`
       so both Vision (`VNClassificationObservation`) and direct batch (`MLMultiArray`)
       produce identical normalized `[0, 1]` probabilities!

Usage:
    .venv/bin/python tools/convert_models.py --mobile-sota --auto-download
    .venv/bin/python tools/convert_models.py --model marqo --auto-download
    .venv/bin/python tools/convert_models.py --all
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence, Tuple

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


def _ensure_hf_snapshot(spec: ModelSpec, *, auto_download: bool) -> Path:
    if spec.src_path.exists() and any(spec.src_path.iterdir()):
        return spec.src_path
    if not auto_download:
        raise SystemExit(
            f"Source not found: {spec.src_path}\n"
            f"Run with --auto-download or execute:\n"
            f"  hf download {spec.hf_id} --local-dir {spec.src_path}"
        )
    from huggingface_hub import snapshot_download

    spec.src_path.mkdir(parents=True, exist_ok=True)
    print(f"[{spec.output_name}] Downloading {spec.hf_id} -> {spec.src_path}...")
    snapshot_download(repo_id=spec.hf_id, local_dir=str(spec.src_path))
    return spec.src_path


def _load_wrapped_classifier(
    spec: ModelSpec,
    *,
    auto_download: bool,
) -> Tuple["object", list[str], int, Tuple[float, float, float], Tuple[float, float, float]]:
    import torch

    if spec.loader == "timm":
        import timm

        if not auto_download and not (spec.src_path.exists() and any(spec.src_path.iterdir())):
            raise SystemExit(
                f"Run with --auto-download to pull timm checkpoint {spec.hf_id}"
            )
        # timm resolves hf-hub checkpoints via HuggingFace Hub cache.
        model = timm.create_model(f"hf-hub:{spec.hf_id}", pretrained=True).eval()

        data_cfg = timm.data.resolve_model_data_config(model)
        in_shape = data_cfg.get("input_size", (3, spec.default_input_size, spec.default_input_size))
        size = int(in_shape[-1])
        mean = tuple(float(x) for x in data_cfg.get("mean", (0.5, 0.5, 0.5)))
        std = tuple(float(x) for x in data_cfg.get("std", (0.5, 0.5, 0.5)))
        raw_labels = list(model.pretrained_cfg.get("label_names") or ("NSFW", "SFW"))
        buckets = [_canonical_bucket(lbl) for lbl in raw_labels]
        print(f"[{spec.output_name}] timm labels={raw_labels} -> buckets={buckets}, size={size}, mean={mean}, std={std}")

        safe_indices = [i for i, b in enumerate(buckets) if b == "safe"] or [1]
        nsfw_indices = [i for i, b in enumerate(buckets) if b != "safe"] or [0]

        class WrappedTimm2Class(torch.nn.Module):
            def __init__(self, m: torch.nn.Module, s_idx: Sequence[int], n_idx: Sequence[int]) -> None:
                super().__init__()
                self.m = m
                self.s_idx = list(s_idx)
                self.n_idx = list(n_idx)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                probs = torch.softmax(self.m(x), dim=-1)
                p_safe = sum(probs[:, i] for i in self.s_idx)
                p_nsfw = sum(probs[:, i] for i in self.n_idx)
                return torch.stack([p_safe, p_nsfw], dim=-1)

        return WrappedTimm2Class(model, safe_indices, nsfw_indices).eval(), ["safe", "nudity"], size, mean, std  # type: ignore[return-value]

    # Transformers AutoModelForImageClassification
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    src = _ensure_hf_snapshot(spec, auto_download=auto_download)
    print(f"[{spec.output_name}] Loading transformers model from {src}")
    proc = AutoImageProcessor.from_pretrained(src)
    model = AutoModelForImageClassification.from_pretrained(src).eval()

    # HuggingFace EfficientNetModel implements global pooling as
    # `nn.AvgPool2d(config.hidden_dim, ceil_mode=True)` (e.g. kernel=1792 on 12x12).
    # PyTorch clamps the denominator to the valid 12x12 region, whereas CoreML MIL
    # pads out to 1792x1792 and divides by 1792^2, squashing all pooled features to ~0.
    # Adaptive{Avg,Max}Pool2d(1) is mathematically identical in PyTorch and exports cleanly.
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
    print(f"[{spec.output_name}] HF labels={raw_labels} -> buckets={buckets}, size={size}, mean={mean}, std={std}")

    if len(raw_labels) == 2 and set(buckets) <= {"safe", "nudity"}:
        safe_idx = buckets.index("safe") if "safe" in buckets else 0
        nsfw_idx = 1 - safe_idx

        class WrappedHf2Class(torch.nn.Module):
            def __init__(self, m: torch.nn.Module, s_i: int, n_i: int) -> None:
                super().__init__()
                self.m = m
                self.s_i = s_i
                self.n_i = n_i

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                probs = torch.softmax(self.m(pixel_values=x).logits, dim=-1)
                return torch.stack([probs[:, self.s_i], probs[:, self.n_i]], dim=-1)

        return WrappedHf2Class(model, safe_idx, nsfw_idx).eval(), ["safe", "nudity"], size, mean, std  # type: ignore[return-value]

    canonical4 = ["safe", "suggestive", "nudity", "explicitNudity"]
    idx_map = {cat: [i for i, b in enumerate(buckets) if b == cat] for cat in canonical4}

    class WrappedHf4Class(torch.nn.Module):
        def __init__(self, m: torch.nn.Module, mapping: dict[str, list[int]]) -> None:
            super().__init__()
            self.m = m
            self.safe_i = mapping["safe"]
            self.sugg_i = mapping["suggestive"]
            self.nude_i = mapping["nudity"]
            self.expl_i = mapping["explicitNudity"]

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            probs = torch.softmax(self.m(pixel_values=x).logits, dim=-1)
            zeros = probs[:, 0] * 0.0
            p_safe = sum((probs[:, i] for i in self.safe_i), zeros)
            p_sugg = sum((probs[:, i] for i in self.sugg_i), zeros)
            p_nude = sum((probs[:, i] for i in self.nude_i), zeros)
            p_expl = sum((probs[:, i] for i in self.expl_i), zeros)
            return torch.stack([p_safe, p_sugg, p_nude, p_expl], dim=-1)

    return WrappedHf4Class(model, idx_map).eval(), canonical4, size, mean, std  # type: ignore[return-value]


def convert_to_coreml(spec: ModelSpec, *, auto_download: bool) -> Path:
    import coremltools as ct
    import torch

    wrapped, class_labels, size, mean, std = _load_wrapped_classifier(spec, auto_download=auto_download)

    # CoreML ImageType applies: channel_out = raw_pixel_0_255 * scale + bias[c]
    # Note CoreML uses a single scalar `scale`, so when per-channel std differs slightly
    # (e.g. ImageNet std=[0.229, 0.224, 0.225]), we bake exact per-channel `(x/255 - mean)/std`
    # inside a thin TorchScript input normalizer and set CoreML ImageType `scale=1/255, bias=[0,0,0]`!
    class ExactNormalizedCoreMLModule(torch.nn.Module):
        def __init__(
            self,
            inner: torch.nn.Module,
            m_rgb: Tuple[float, float, float],
            s_rgb: Tuple[float, float, float],
        ) -> None:
            super().__init__()
            self.inner = inner
            self.register_buffer("mean", torch.tensor(m_rgb, dtype=torch.float32).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor(s_rgb, dtype=torch.float32).view(1, 3, 1, 1))

        def forward(self, x_0_1: torch.Tensor) -> torch.Tensor:
            return self.inner((x_0_1 - self.mean) / self.std)

    print(f"[{spec.output_name}] Tracing PyTorch graph ({size}x{size})...")
    norm_wrapped = ExactNormalizedCoreMLModule(wrapped, mean, std).eval()
    trace_fn = getattr(torch.jit, "trace", None) or torch.jit._trace.trace
    norm_traced = trace_fn(norm_wrapped, torch.rand(1, 3, size, size), strict=False)

    print(f"[{spec.output_name}] Converting -> CoreML (FP16, ImageType, labels={class_labels})")
    mlmodel = ct.convert(
        norm_traced,
        inputs=[
            ct.ImageType(
                name="image",
                shape=(1, 3, size, size),
                scale=1.0 / 255.0,
                bias=[0.0, 0.0, 0.0],
                color_layout=ct.colorlayout.RGB,
            )
        ],
        classifier_config=ct.ClassifierConfig(class_labels=class_labels),
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.iOS16,
        convert_to="mlprogram",
    )

    mlmodel.author = f"nsfw_detect — converted from {spec.hf_id}"
    mlmodel.short_description = f"NSFW classifier ({spec.hf_id}, {size}x{size}) — labels: {class_labels}"
    mlmodel.version = "2.0"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    mlpackage = OUTPUT_DIR / f"{spec.output_name}.mlpackage"
    if mlpackage.exists():
        shutil.rmtree(mlpackage)
    mlmodel.save(str(mlpackage))
    print(f"[{spec.output_name}] Wrote {mlpackage}")
    return mlpackage


def compile_and_zip_coreml(mlpackage: Path) -> Path:
    out_dir = mlpackage.parent
    print(f"[{mlpackage.name}] Compiling -> .mlmodelc via xcrun coremlc")
    proc = subprocess.run(
        ["xcrun", "coremlc", "compile", str(mlpackage), str(out_dir)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise SystemExit(f"coremlc failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")

    mlmodelc = out_dir / f"{mlpackage.stem}.mlmodelc"
    if not mlmodelc.exists():
        raise SystemExit(f"Expected {mlmodelc} after compile — got nothing")

    zip_path = out_dir / f"{mlpackage.stem}.mlmodelc.zip"
    if zip_path.exists():
        zip_path.unlink()
    print(f"[{mlpackage.name}] Zipping -> {zip_path.name}")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for item in sorted(mlmodelc.rglob("*")):
            zf.write(item, item.relative_to(out_dir))

    size_mb = zip_path.stat().st_size / 1_000_000
    print(f"[{mlpackage.name}] OK {zip_path.name} ({size_mb:.1f} MB)")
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
        mlpackage = convert_to_coreml(spec, auto_download=args.auto_download)
        compile_and_zip_coreml(mlpackage)

    print(f"\nCoreML artefacts are in: {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
