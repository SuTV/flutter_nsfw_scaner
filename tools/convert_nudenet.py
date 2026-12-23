#!/usr/bin/env python3
"""Convert YOLO NSFW object detectors (NudeNet 320n/640m & EraX YOLO11n) -> CoreML + TFLite.

Supported detector targets:
  - nudenet_320n  -> NudeNet320n.{mlmodelc,tflite}.zip       (YOLOv8n, 320x320, ~5.6 MB CoreML / ~2.6 MB LiteRT)
  - erax_yolo11n  -> EraXYolo11n.{mlmodelc,tflite}.zip       (YOLO11n, 640x640, ~4.8 MB CoreML / ~2.3 MB LiteRT)
  - nudenet_640m  -> NudeNetDetector.{mlmodelc,tflite}.zip   (YOLOv8m, 640x640, ~46 MB FP16, legacy)

CoreML export enables built-in NMS (`nms=True`) so iOS Vision wraps predictions
directly into `VNRecognizedObjectObservation`.
TFLite export emits raw `[1, 4+C, A]` FP16 tensors decoded by `TFLiteDetectorEngine.kt`
using `descriptor.metadata["classLabels"]`.

Usage:
    .venv/bin/python tools/convert_nudenet.py --mobile-sota --auto-download
    .venv/bin/python tools/convert_nudenet.py --model erax_yolo11n --auto-download
    .venv/bin/python tools/convert_nudenet.py --all
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = REPO_ROOT / "models_cache"
OUTPUT_DIR = CACHE_DIR / "converted"


@dataclass(frozen=True)
class DetectorSpec:
    key: str
    output_name: str
    input_size: int
    local_rel_path: str
    expected_labels: Tuple[str, ...]
    hf_repo_id: Optional[str] = None
    hf_filename: Optional[str] = None
    gh_repo: Optional[str] = None
    gh_release_tag: Optional[str] = None
    gh_pattern: Optional[str] = None

    @property
    def source_pt(self) -> Path:
        return CACHE_DIR / self.local_rel_path


NUDENET_EXPECTED_LABELS: Tuple[str, ...] = (
    "FEMALE_GENITALIA_COVERED",
    "FACE_FEMALE",
    "BUTTOCKS_EXPOSED",
    "FEMALE_BREAST_EXPOSED",
    "FEMALE_GENITALIA_EXPOSED",
    "MALE_BREAST_EXPOSED",
    "ANUS_EXPOSED",
    "FEET_EXPOSED",
    "BELLY_COVERED",
    "FEET_COVERED",
    "ARMPITS_COVERED",
    "ARMPITS_EXPOSED",
    "FACE_MALE",
    "BELLY_EXPOSED",
    "MALE_GENITALIA_EXPOSED",
    "ANUS_COVERED",
    "FEMALE_BREAST_COVERED",
    "BUTTOCKS_COVERED",
)

ERAX_EXPECTED_LABELS: Tuple[str, ...] = (
    "ANUS",
    "MAKE_LOVE",
    "NIPPLE",
    "PENIS",
    "VAGINA",
)


DETECTORS: dict[str, DetectorSpec] = {
    "nudenet_320n": DetectorSpec(
        key="nudenet_320n",
        output_name="NudeNet320n",
        input_size=320,
        local_rel_path="NudeNet/320n.pt",
        expected_labels=NUDENET_EXPECTED_LABELS,
        gh_repo="notAI-tech/NudeNet",
        gh_release_tag="v3.4-weights",
        gh_pattern="320n.pt",
    ),
    "erax_yolo11n": DetectorSpec(
        key="erax_yolo11n",
        output_name="EraXYolo11n",
        input_size=640,
        local_rel_path="EraX/erax-anti-nsfw-yolo11n-v1.1.pt",
        expected_labels=ERAX_EXPECTED_LABELS,
        hf_repo_id="erax-ai/EraX-Anti-NSFW-V1.1",
        hf_filename="erax-anti-nsfw-yolo11n-v1.1.pt",
    ),
    "nudenet_640m": DetectorSpec(
        key="nudenet_640m",
        output_name="NudeNetDetector",
        input_size=640,
        local_rel_path="NudeNet/640m.pt",
        expected_labels=NUDENET_EXPECTED_LABELS,
        gh_repo="notAI-tech/NudeNet",
        gh_release_tag="v3.4-weights",
        gh_pattern="640m.pt",
    ),
}

MOBILE_SOTA_KEYS = ("nudenet_320n", "erax_yolo11n")


def _ensure_source(spec: DetectorSpec, *, auto_download: bool) -> Path:
    pt_path = spec.source_pt
    if pt_path.exists():
        return pt_path

    if not auto_download:
        hint = (
            f"hf download {spec.hf_repo_id} {spec.hf_filename} --local-dir {pt_path.parent}"
            if spec.hf_repo_id
            else f"gh release download {spec.gh_release_tag} -R {spec.gh_repo} -p '{spec.gh_pattern}' -D {pt_path.parent}"
        )
        raise SystemExit(f"Source not found: {pt_path}\nRun with --auto-download or execute:\n  {hint}")

    pt_path.parent.mkdir(parents=True, exist_ok=True)
    if spec.hf_repo_id and spec.hf_filename:
        from huggingface_hub import hf_hub_download

        print(f"[{spec.output_name}] Downloading {spec.hf_repo_id}/{spec.hf_filename}...")
        downloaded = Path(
            hf_hub_download(
                repo_id=spec.hf_repo_id,
                filename=spec.hf_filename,
                local_dir=str(pt_path.parent),
            )
        )
        if downloaded.resolve() != pt_path.resolve():
            shutil.copy2(downloaded, pt_path)
    elif spec.gh_repo and spec.gh_release_tag and spec.gh_pattern:
        if shutil.which("gh"):
            print(f"[{spec.output_name}] Downloading {spec.gh_repo}@{spec.gh_release_tag}:{spec.gh_pattern} via gh...")
            subprocess.run(
                [
                    "gh",
                    "release",
                    "download",
                    spec.gh_release_tag,
                    "-R",
                    spec.gh_repo,
                    "-p",
                    spec.gh_pattern,
                    "-D",
                    str(pt_path.parent),
                    "--clobber",
                ],
                check=True,
            )
        else:
            api_url = f"https://api.github.com/repos/{spec.gh_repo}/releases/tags/{spec.gh_release_tag}"
            print(f"[{spec.output_name}] Querying {api_url} for {spec.gh_pattern} ...")
            meta_req = urllib.request.Request(
                api_url,
                headers={
                    "Accept": "application/vnd.github+json",
                    "User-Agent": "nsfw_detect-converter/1.0",
                },
            )
            with urllib.request.urlopen(meta_req) as resp:
                release = json.load(resp)
            asset = next(
                (a for a in release.get("assets", []) if a.get("name") == spec.gh_pattern),
                None,
            )
            if not asset or not asset.get("url"):
                raise SystemExit(
                    f"Asset {spec.gh_pattern!r} not found in {spec.gh_repo}@{spec.gh_release_tag}"
                )
            asset_url = asset["url"]
            print(f"[{spec.output_name}] Downloading {asset_url} ({asset.get('size', '?')} bytes) ...")
            tmp_path = pt_path.with_suffix(pt_path.suffix + ".part")
            dl_req = urllib.request.Request(
                asset_url,
                headers={
                    "Accept": "application/octet-stream",
                    "User-Agent": "nsfw_detect-converter/1.0",
                },
            )
            with urllib.request.urlopen(dl_req) as resp, open(tmp_path, "wb") as dst:
                shutil.copyfileobj(resp, dst)
            tmp_path.replace(pt_path)

    if not pt_path.exists():
        raise SystemExit(f"Failed to acquire detector checkpoint: {pt_path}")
    return pt_path


def _verify_yolo_labels(spec: DetectorSpec, yolo: object) -> None:
    names = getattr(yolo, "names", None) or {}
    if isinstance(names, dict):
        actual = tuple(str(names[k]).strip().upper() for k in sorted(names.keys(), key=int))
    elif isinstance(names, (list, tuple)):
        actual = tuple(str(v).strip().upper() for v in names)
    else:
        actual = ()
    print(f"[{spec.output_name}] Classes ({len(actual)}): {names}")
    if actual != spec.expected_labels:
        raise SystemExit(
            f"[{spec.output_name}] Label table mismatch!\n"
            f"  Expected: {spec.expected_labels}\n"
            f"  Actual:   {actual}\n"
            "Update TFLiteDetectorEngine label table before exporting."
        )


def convert_to_coreml(spec: DetectorSpec, source_pt: Path) -> Path:
    from ultralytics import YOLO

    print(f"[{spec.output_name}] Loading {source_pt}")
    yolo = YOLO(str(source_pt))
    _verify_yolo_labels(spec, yolo)

    print(f"[{spec.output_name}] Exporting -> CoreML (NMS=on, FP16, imgsz={spec.input_size})")
    out_path = yolo.export(format="coreml", nms=True, imgsz=spec.input_size, half=True)
    mlpackage = Path(out_path)
    if not mlpackage.exists():
        raise SystemExit(f"ultralytics returned {mlpackage} but file is missing")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[{spec.output_name}] Compiling -> .mlmodelc via xcrun coremlc")
    proc = subprocess.run(
        ["xcrun", "coremlc", "compile", str(mlpackage), str(OUTPUT_DIR)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise SystemExit(f"coremlc failed:\n{proc.stderr}")

    src_mlmodelc = OUTPUT_DIR / f"{mlpackage.stem}.mlmodelc"
    dst_mlmodelc = OUTPUT_DIR / f"{spec.output_name}.mlmodelc"
    if src_mlmodelc.resolve() != dst_mlmodelc.resolve():
        if dst_mlmodelc.exists():
            shutil.rmtree(dst_mlmodelc)
        shutil.move(str(src_mlmodelc), str(dst_mlmodelc))

    zip_path = OUTPUT_DIR / f"{spec.output_name}.mlmodelc.zip"
    if zip_path.exists():
        zip_path.unlink()
    print(f"[{spec.output_name}] Zipping -> {zip_path.name}")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for item in sorted(dst_mlmodelc.rglob("*")):
            zf.write(item, item.relative_to(OUTPUT_DIR))

    size_mb = zip_path.stat().st_size / 1_000_000
    print(f"[{spec.output_name}] OK {zip_path.name} ({size_mb:.1f} MB)")
    return zip_path


def convert_to_tflite(spec: DetectorSpec, source_pt: Path) -> Path:
    from ultralytics import YOLO

    yolo = YOLO(str(source_pt))
    _verify_yolo_labels(spec, yolo)
    print(f"[{spec.output_name}] Exporting -> TFLite/LiteRT (imgsz={spec.input_size}, no NMS)")
    try:
        # Ultralytics >= 8.4.83 replaced format="tflite" (FP16) with format="litert"
        # supporting weight-only/dynamic INT8 ("w8a32") without needing TensorFlow/onnx2tf.
        out_path = yolo.export(format="litert", imgsz=spec.input_size, quantize="w8a32")
    except (AssertionError, ValueError, TypeError):
        out_path = yolo.export(format="tflite", imgsz=spec.input_size, half=True)
    src_tflite = Path(out_path)
    if not src_tflite.exists():
        raise SystemExit(f"ultralytics returned {src_tflite} but file is missing")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dst_tflite = OUTPUT_DIR / f"{spec.output_name}.tflite"
    shutil.copy2(src_tflite, dst_tflite)

    zip_path = OUTPUT_DIR / f"{spec.output_name}.tflite.zip"
    if zip_path.exists():
        zip_path.unlink()
    print(f"[{spec.output_name}] Zipping -> {zip_path.name}")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(dst_tflite, dst_tflite.name)
    size_mb = zip_path.stat().st_size / 1_000_000
    print(f"[{spec.output_name}] OK {zip_path.name} ({size_mb:.1f} MB)")
    return zip_path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--model", choices=list(DETECTORS.keys()), help="Convert one detector")
    p.add_argument(
        "--mobile-sota",
        action="store_true",
        help="Convert the ultra-compact mobile detector pair (nudenet_320n + erax_yolo11n)",
    )
    p.add_argument("--all", action="store_true", help="Convert all known detectors")
    p.add_argument("--auto-download", action="store_true", help="Download missing .pt weights automatically")
    fmt = p.add_mutually_exclusive_group()
    fmt.add_argument("--coreml-only", action="store_true", help="Only iOS CoreML output")
    fmt.add_argument("--tflite-only", action="store_true", help="Only Android TFLite output")
    args = p.parse_args(argv)

    if args.all:
        selected = list(DETECTORS.values())
    elif args.mobile_sota:
        selected = [DETECTORS[k] for k in MOBILE_SOTA_KEYS]
    elif args.model:
        selected = [DETECTORS[args.model]]
    else:
        # Default to the mobile SOTA detector pair when invoked with no flags.
        selected = [DETECTORS[k] for k in MOBILE_SOTA_KEYS]

    for spec in selected:
        src_pt = _ensure_source(spec, auto_download=args.auto_download)
        if not args.tflite_only:
            if sys.platform != "darwin":
                print(
                    "WARN: CoreML compile (xcrun coremlc) is macOS-only; skip with --tflite-only on non-Mac.",
                    file=sys.stderr,
                )
            convert_to_coreml(spec, src_pt)
        if not args.coreml_only:
            convert_to_tflite(spec, src_pt)

    print(f"\nDetector artefacts written to: {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
