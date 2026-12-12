"""Modal cloud GPU workers for see-through-modal.

Security & billing architecture:
- ZERO public HTTP/ASGI endpoints are exposed on Modal.
- All functions are private Modal RPC methods callable ONLY via the owner's
  authenticated Modal session (`modal setup` -> `~/.modal.toml`).
- All GPU workers use `min_containers=0` and `scaledown_window=15` so idle cost is $0.
- HuggingFace & ESRGAN weights are persisted in the `see-through-cache` Modal Volume
  so weights download only once and load quickly on subsequent runs.
"""

from __future__ import annotations

import io
import json
import os
import re
import subprocess
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import modal

APP_NAME = "see-through-modal"
CACHE_VOLUME_NAME = "see-through-cache"
CACHE_MOUNT = "/cache"
WORK_DIR = "/root/see-through"
ESRGAN_URL = (
    "https://github.com/xinntao/Real-ESRGAN/releases/download/"
    "v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth"
)
APP_VERSION = "0.2.1"

app = modal.App(APP_NAME)
cache_vol = modal.Volume.from_name(CACHE_VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(
        "git",
        "libgl1",
        "libglib2.0-0",
        "libsm6",
        "libxrender1",
        "libxext6",
        "build-essential",
    )
    .pip_install(
        "torch==2.8.0",
        "torchvision==0.23.0",
        "torchaudio==2.8.0",
        extra_index_url="https://download.pytorch.org/whl/cu128",
    )
    .pip_install(
        "numpy==2.2.6",
        "opencv-python-headless==4.13.0.92",
        "pillow==12.1.1",
        "pillow-jxl-plugin==1.3.7",
        "matplotlib==3.9.4",
        "pandas==2.3.3",
        "scikit-learn==1.7.2",
        "scipy==1.15.3",
        "scikit-image==0.25.2",
        "einops==0.8.2",
        "transformers==5.0.0",
        "diffusers==0.37.0",
        "huggingface-hub==1.7.2",
        "tokenizers==0.22.2",
        "accelerate==1.13.0",
        "safetensors==0.7.0",
        "simple-parsing==0.1.8",
        "kornia==0.8.2",
        "omegaconf==2.3.0",
        "pycocotools==2.0.11",
        "grad-cam==1.5.5",
        "natsort==8.4.0",
        "py7zr==1.1.0",
        "termcolor==3.3.0",
        "colorama==0.4.6",
        "pyyaml==6.0.3",
        "click==8.3.1",
        "psd-tools[composite]==1.14.2",
        "tqdm==4.67.3",
        "lpips==0.1.4",
        "spandrel==0.4.1",
    )
    .pip_install(
        "timm @ git+https://github.com/huggingface/pytorch-image-models@6e3fdda39508db30766f9d9e6ec32380ebee8b8c",
        "convnext_perceptual_loss @ git+https://github.com/sypsyp97/convnext_perceptual_loss.git@967cd172dfcc6407f6b8e5ea489cfd2f4fba51ba",
    )
    .run_commands(
        f"git clone --depth 1 https://github.com/shitagaki-lab/see-through {WORK_DIR}",
        f"cd {WORK_DIR} && pip install --no-deps -e ./common",
        f"ln -sf {WORK_DIR}/common/assets {WORK_DIR}/assets",
    )
    .env(
        {
            "HF_HOME": f"{CACHE_MOUNT}/huggingface",
            "HUGGINGFACE_HUB_CACHE": f"{CACHE_MOUNT}/huggingface/hub",
            "TORCH_HOME": f"{CACHE_MOUNT}/torch",
        }
    )
)


def _sanitize_stem(filename: str) -> str:
    stem = Path(filename).stem
    safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", stem).strip("._-")
    return safe or "character"


def _sanitize_layer_name(name: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", name.strip()).strip("._-")
    return safe or "layer"


def _bleed_rgb_into_transparent(rgba):
    """Fill transparent pixels with nearest opaque edge RGB to prevent dark ESRGAN halos."""
    import cv2
    import numpy as np

    alpha = rgba[..., 3]
    rgb = rgba[..., :3].copy()
    if (alpha > 15).all() or not (alpha > 15).any():
        return rgb
    invalid = (alpha <= 15).astype(np.uint8)
    _, labels = cv2.distanceTransformWithLabels(
        invalid, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
    )
    ys, xs = np.where(invalid == 0)
    nearest_idx = labels - 1
    out = np.empty_like(rgb)
    out[..., 0] = rgb[ys[nearest_idx], xs[nearest_idx], 0]
    out[..., 1] = rgb[ys[nearest_idx], xs[nearest_idx], 1]
    out[..., 2] = rgb[ys[nearest_idx], xs[nearest_idx], 2]
    return out


def _upscale_layers_cuda(
    layer_paths: list[Path], out_dir: Path, *, factor: int = 2
) -> None:
    """Alpha-safe RealESRGAN_x4plus_anime_6B upscale on CUDA (2x supersampled or 4x native)."""
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from spandrel import ModelLoader

    if factor not in (2, 4):
        raise ValueError(f"Unsupported upscale factor: {factor}")

    esrgan_dir = Path(CACHE_MOUNT) / "esrgan"
    esrgan_dir.mkdir(parents=True, exist_ok=True)
    weights_path = esrgan_dir / "RealESRGAN_x4plus_anime_6B.pth"
    if not weights_path.exists():
        urllib.request.urlretrieve(ESRGAN_URL, weights_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ModelLoader().load_from_file(weights_path).model.to(device).eval()

    out_dir.mkdir(parents=True, exist_ok=True)
    tile = 512
    pad = 32
    scale = 4

    def run_tiled(rgb: np.ndarray) -> np.ndarray:
        h, w, _ = rgb.shape
        out4 = np.zeros((h * scale, w * scale, 3), dtype=np.float32)
        with torch.inference_mode():
            for y in range(0, h, tile):
                for x in range(0, w, tile):
                    y1, y2 = y, min(y + tile, h)
                    x1, x2 = x, min(x + tile, w)
                    py1, py2 = max(0, y1 - pad), min(h, y2 + pad)
                    px1, px2 = max(0, x1 - pad), min(w, x2 + pad)
                    patch = rgb[py1:py2, px1:px2].astype(np.float32) / 255.0
                    t = torch.from_numpy(patch).permute(2, 0, 1).unsqueeze(0).to(device)
                    pred = model(t).squeeze(0).clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()
                    oy1 = (y1 - py1) * scale
                    oy2 = oy1 + (y2 - y1) * scale
                    ox1 = (x1 - px1) * scale
                    ox2 = ox1 + (x2 - x1) * scale
                    out4[y1 * scale : y2 * scale, x1 * scale : x2 * scale] = pred[
                        oy1:oy2, ox1:ox2
                    ]
        out4_u8 = np.clip(out4 * 255.0 + 0.5, 0, 255).astype(np.uint8)
        if factor == 4:
            return out4_u8
        return np.asarray(
            Image.fromarray(out4_u8).resize((w * 2, h * 2), Image.Resampling.LANCZOS)
        )

    for lp in layer_paths:
        arr = np.asarray(Image.open(lp).convert("RGBA"))
        h, w = arr.shape[:2]
        ys, xs = np.where(arr[..., 3] > 2)
        out = np.zeros((h * factor, w * factor, 4), dtype=np.uint8)
        if len(ys) > 0:
            roi_pad = 24
            y1, y2 = max(0, int(ys.min()) - roi_pad), min(h, int(ys.max()) + 1 + roi_pad)
            x1, x2 = max(0, int(xs.min()) - roi_pad), min(w, int(xs.max()) + 1 + roi_pad)
            roi = arr[y1:y2, x1:x2]
            rgb_up = run_tiled(_bleed_rgb_into_transparent(roi))
            a_up = np.clip(
                cv2.resize(
                    roi[..., 3],
                    ((x2 - x1) * factor, (y2 - y1) * factor),
                    interpolation=cv2.INTER_CUBIC,
                ),
                0,
                255,
            ).astype(np.uint8)
            out[y1 * factor : y2 * factor, x1 * factor : x2 * factor, :3] = rgb_up
            out[y1 * factor : y2 * factor, x1 * factor : x2 * factor, 3] = a_up
        Image.fromarray(out).save(out_dir / lp.name)


def _run_seethrough_decompose(
    *,
    img_bytes: bytes,
    filename: str,
    resolution: int,
    resolution_depth: int,
    inference_steps: int,
    tblr_split: bool,
    upscale_mode: str,
    include_depth_psd: bool,
    gpu_label: str,
) -> dict[str, Any]:
    import numpy as np
    from PIL import Image
    from psd_tools import PSDImage

    t0 = time.time()
    cache_vol.reload()

    ext = Path(filename).suffix.lower()
    if ext not in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
        ext = ".png"
    stem = _sanitize_stem(filename)

    with tempfile.TemporaryDirectory(prefix="seethrough_") as tmp:
        tmp_path = Path(tmp)
        input_path = tmp_path / f"{stem}{ext}"
        output_dir = tmp_path / "output"
        output_dir.mkdir(parents=True, exist_ok=True)
        input_path.write_bytes(img_bytes)

        cmd = [
            "python",
            "inference/scripts/inference_psd.py",
            "--srcp",
            str(input_path),
            "--save_dir",
            str(output_dir),
            "--resolution",
            str(resolution),
            "--resolution_depth",
            str(resolution_depth),
            "--inference_steps",
            str(inference_steps),
            "--save_to_psd",
            "--disable_progressbar",
        ]
        if tblr_split:
            cmd.append("--tblr_split")

        proc = subprocess.run(
            cmd,
            check=False,
            cwd=WORK_DIR,
            capture_output=True,
            text=True,
            env={**os.environ},
        )
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "")[-2000:]
            raise RuntimeError(f"See-through inference failed (exit {proc.returncode}):\n{tail}")

        psd_candidates = [
            p for p in sorted(output_dir.glob("*.psd")) if not p.name.endswith("_depth.psd")
        ]
        if not psd_candidates:
            raise RuntimeError("See-through completed but no .psd file was produced.")
        main_psd_path = psd_candidates[0]

        # Extract ordered full-canvas transparent PNG layers from the PSD
        psd = PSDImage.open(main_psd_path)
        canvas_w, canvas_h = psd.width, psd.height
        layers_dir = output_dir / "layers_png"
        layers_dir.mkdir(exist_ok=True)

        layer_manifest: list[dict[str, Any]] = []
        exported_pngs: list[Path] = []
        for idx, layer in enumerate(psd):
            full = np.zeros((canvas_h, canvas_w, 4), dtype=np.uint8)
            comp = layer.composite()
            lx1, ly1, lx2, ly2 = layer.bbox
            if comp is not None and lx2 > lx1 and ly2 > ly1:
                arr = np.asarray(comp.convert("RGBA"), dtype=np.uint8)
                full[ly1:ly2, lx1:lx2] = arr
            safe_nm = _sanitize_layer_name(layer.name)
            png_name = f"{idx:02d}_{safe_nm}.png"
            png_path = layers_dir / png_name
            Image.fromarray(full).save(png_path)
            exported_pngs.append(png_path)
            layer_manifest.append(
                {
                    "index": idx,
                    "name": layer.name,
                    "filename": png_name,
                    "bbox": [int(lx1), int(ly1), int(lx2), int(ly2)],
                }
            )

        if upscale_mode == "2x" and exported_pngs:
            _upscale_layers_cuda(exported_pngs, output_dir / "layers_png_2k", factor=2)
        elif upscale_mode == "4x" and exported_pngs:
            _upscale_layers_cuda(exported_pngs, output_dir / "layers_png_4k", factor=4)

        if not include_depth_psd:
            for dp in output_dir.glob("*_depth.psd"):
                dp.unlink(missing_ok=True)

        manifest = {
            "version": APP_VERSION,
            "stem": stem,
            "gpu": gpu_label,
            "resolution": resolution,
            "resolution_depth": resolution_depth,
            "inference_steps": inference_steps,
            "tblr_split": tblr_split,
            "upscale_mode": upscale_mode,
            "upscale_2k": upscale_mode == "2x",
            "canvas_width": int(canvas_w),
            "canvas_height": int(canvas_h),
            "psd_filename": main_psd_path.name,
            "layer_count": len(layer_manifest),
            "layers": layer_manifest,
        }
        (output_dir / "layers_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        # Persist any newly downloaded HuggingFace / ESRGAN weights to Modal Volume
        cache_vol.commit()

        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            for p in sorted(output_dir.rglob("*")):
                if p.is_file():
                    tar.add(p, arcname=str(p.relative_to(output_dir)))

        elapsed = round(time.time() - t0, 2)
        return {
            "archive": buf.getvalue(),
            "layer_count": len(layer_manifest),
            "width": int(canvas_w),
            "height": int(canvas_h),
            "elapsed_sec": elapsed,
            "gpu": gpu_label,
            "upscale_mode": upscale_mode,
            "upscaled_2k": upscale_mode == "2x",
            "version": APP_VERSION,
        }


class _BaseWorker:
    gpu_label: str = "L40S"

    @modal.method()
    def ping(self) -> dict[str, Any]:
        return {"status": "ok", "gpu": self.gpu_label, "version": APP_VERSION}

    @modal.method()
    def decompose(
        self,
        img_bytes: bytes,
        filename: str = "character.png",
        resolution: int = 1280,
        resolution_depth: int = 768,
        inference_steps: int = 30,
        tblr_split: bool = True,
        upscale_2k: bool = False,
        include_depth_psd: bool = True,
        upscale_mode: str | None = None,
    ) -> dict[str, Any]:
        resolved_upscale = upscale_mode if upscale_mode is not None else ("2x" if upscale_2k else "none")
        return _run_seethrough_decompose(
            img_bytes=img_bytes,
            filename=filename,
            resolution=resolution,
            resolution_depth=resolution_depth,
            inference_steps=inference_steps,
            tblr_split=tblr_split,
            upscale_mode=resolved_upscale,
            include_depth_psd=include_depth_psd,
            gpu_label=self.gpu_label,
        )


@app.cls(
    image=image,
    gpu="L40S",
    cpu=4,
    memory=32768,
    timeout=1800,
    min_containers=0,
    scaledown_window=15,
    volumes={CACHE_MOUNT: cache_vol},
)
class SeeThroughWorker_L40S(_BaseWorker):
    gpu_label = "L40S"


@app.cls(
    image=image,
    gpu="A100",
    cpu=4,
    memory=49152,
    timeout=1800,
    min_containers=0,
    scaledown_window=15,
    volumes={CACHE_MOUNT: cache_vol},
)
class SeeThroughWorker_A100(_BaseWorker):
    gpu_label = "A100"


@app.cls(
    image=image,
    gpu="A10G",
    cpu=4,
    memory=32768,
    timeout=1800,
    min_containers=0,
    scaledown_window=15,
    volumes={CACHE_MOUNT: cache_vol},
)
class SeeThroughWorker_A10G(_BaseWorker):
    gpu_label = "A10G"


@app.function(
    image=image,
    gpu="L40S",
    cpu=4,
    memory=32768,
    timeout=1800,
    volumes={CACHE_MOUNT: cache_vol},
)
def warmup_models(include_upscaler: bool = True) -> dict[str, Any]:
    """Pre-download See-through & optional ESRGAN weights into the persistent Modal Volume."""
    from PIL import Image

    t0 = time.time()
    cache_vol.reload()

    # Run a tiny fast pass on a dummy image so See-through populates all HF checkpoints automatically
    with tempfile.TemporaryDirectory(prefix="warmup_") as tmp:
        dummy = Path(tmp) / "warmup.png"
        Image.new("RGB", (512, 512), (250, 250, 250)).save(dummy)
        out_dir = Path(tmp) / "out"
        out_dir.mkdir()
        subprocess.run(
            [
                "python",
                "inference/scripts/inference_psd.py",
                "--srcp",
                str(dummy),
                "--save_dir",
                str(out_dir),
                "--resolution",
                "512",
                "--resolution_depth",
                "384",
                "--inference_steps",
                "1",
                "--disable_progressbar",
            ],
            cwd=WORK_DIR,
            check=True,
            capture_output=True,
            text=True,
            env={**os.environ},
        )

    if include_upscaler:
        esrgan_dir = Path(CACHE_MOUNT) / "esrgan"
        esrgan_dir.mkdir(parents=True, exist_ok=True)
        weights_path = esrgan_dir / "RealESRGAN_x4plus_anime_6B.pth"
        if not weights_path.exists():
            urllib.request.urlretrieve(ESRGAN_URL, weights_path)

    cache_vol.commit()
    return {"status": "warmed", "elapsed_sec": round(time.time() - t0, 2)}
