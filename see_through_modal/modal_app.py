"""Modal cloud GPU workers for see-through-modal.

Security, billing & cold-start architecture:
- ZERO public HTTP/ASGI endpoints are exposed on Modal.
- All functions are private Modal RPC methods callable ONLY via the owner's
  authenticated Modal session (`modal setup` / `modal token new` -> `~/.modal.toml`).
- All GPU workers use `min_containers=0` and `scaledown_window=15` so idle cost is $0.
- L40S & A100 workers use Modal GPU Memory Snapshots (`enable_memory_snapshot=True`,
  `experimental_options={"enable_gpu_snapshot": True}`) with `@modal.enter(snap=True)`
  to keep LayerDiff3D, Marigold, and RealESRGAN preloaded in CUDA VRAM across cold starts!
- HuggingFace & ESRGAN weights are persisted in the `see-through-cache` Modal Volume
  with `hf-transfer` enabled for fast initial downloads.
"""

from __future__ import annotations

import gc
import io
import json
import os
import re
import sys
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
REPO_LAYERDIFF = "layerdifforg/seethroughv0.0.2_layerdiff3d"
REPO_DEPTH = "24yearsold/seethroughv0.0.1_marigold"
ESRGAN_URL = (
    "https://github.com/xinntao/Real-ESRGAN/releases/download/"
    "v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth"
)
APP_VERSION = "0.3.2"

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
        "hf-transfer==0.1.9",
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
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "TORCH_HOME": f"{CACHE_MOUNT}/torch",
            "OPENBLAS_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
            "OMP_NUM_THREADS": "4",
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


def _ensure_seethrough_env() -> None:
    """Ensure See-through working directory and common package path are active."""
    common_dir = f"{WORK_DIR}/common"
    if common_dir not in sys.path:
        sys.path.insert(0, common_dir)
    if os.getcwd() != WORK_DIR and Path(WORK_DIR).exists():
        os.chdir(WORK_DIR)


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


def _load_esrgan_model():
    """Load RealESRGAN_x4plus_anime_6B onto CUDA in FP16 for fast Tensor Core upscaling."""
    import torch
    from spandrel import ModelLoader

    esrgan_dir = Path(CACHE_MOUNT) / "esrgan"
    esrgan_dir.mkdir(parents=True, exist_ok=True)
    weights_path = esrgan_dir / "RealESRGAN_x4plus_anime_6B.pth"
    downloaded = False
    if not weights_path.exists() or weights_path.stat().st_size < 1_000_000:
        tmp_path = weights_path.with_suffix(".pth.tmp")
        urllib.request.urlretrieve(ESRGAN_URL, tmp_path)
        if tmp_path.stat().st_size < 1_000_000:
            tmp_path.unlink(missing_ok=True)
            raise RuntimeError("Downloaded RealESRGAN weights appear incomplete or corrupted.")
        tmp_path.replace(weights_path)
        downloaded = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ModelLoader().load_from_file(weights_path).model.to(device).eval()
    if device.type == "cuda":
        model = model.half()
    return model, device, downloaded


def _preload_seethrough_pipelines(*, group_offload: bool = False) -> tuple[Any, Any, bool]:
    """Load LayerDiff3D, Marigold, and RealESRGAN directly into CUDA VRAM for snapshotting."""
    import torch

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    _ensure_seethrough_env()
    from modules.layerdiffuse.diffusers_kdiffusion_sdxl import KDiffusionStableDiffusionXLPipeline
    from modules.layerdiffuse.layerdiff3d import UNetFrameConditionModel
    from modules.layerdiffuse.vae import TransparentVAE
    from modules.marigold import MarigoldDepthPipeline
    from utils import inference_utils

    # Track whether cache volume existed/was populated before loading
    hub_dir = Path(CACHE_MOUNT) / "huggingface" / "hub"
    had_layerdiff = (hub_dir / f"models--{REPO_LAYERDIFF.replace('/', '--')}").exists()
    had_depth = (hub_dir / f"models--{REPO_DEPTH.replace('/', '--')}").exists()

    if inference_utils.layerdiff_pipeline is None:
        trans_vae = TransparentVAE.from_pretrained(REPO_LAYERDIFF, subfolder="trans_vae")
        unet = UNetFrameConditionModel.from_pretrained(REPO_LAYERDIFF, subfolder="unet")
        pipe = KDiffusionStableDiffusionXLPipeline.from_pretrained(
            REPO_LAYERDIFF,
            trans_vae=trans_vae,
            unet=unet,
            scheduler=None,
        )
        pipe.vae.to(dtype=torch.bfloat16, device="cuda")
        pipe.trans_vae.to(dtype=torch.bfloat16, device="cuda")
        pipe.unet.to(dtype=torch.bfloat16, device="cuda")
        pipe.text_encoder.to(dtype=torch.bfloat16, device="cuda")
        pipe.text_encoder_2.to(dtype=torch.bfloat16, device="cuda")
        if group_offload:
            pipe.enable_group_offload("cuda", num_blocks_per_group=1)
        pipe.cache_tag_embeds()
        inference_utils.layerdiff_pipeline = pipe

    if inference_utils.marigold_pipeline is None:
        depth_unet = UNetFrameConditionModel.from_pretrained(REPO_DEPTH, subfolder="unet")
        marigold = MarigoldDepthPipeline.from_pretrained(REPO_DEPTH, unet=depth_unet)
        marigold.to(device="cuda", dtype=torch.bfloat16)
        if group_offload:
            marigold.enable_group_offload("cuda", num_blocks_per_group=1)
        inference_utils.marigold_pipeline = marigold

    esrgan_model, esrgan_device, downloaded_esrgan = _load_esrgan_model()
    torch.cuda.synchronize()
    needs_commit = (not had_layerdiff) or (not had_depth) or downloaded_esrgan
    return esrgan_model, esrgan_device, needs_commit


def _upscale_layers_cuda(
    layer_paths: list[Path],
    out_dir: Path,
    *,
    factor: int = 2,
    model: Any = None,
    device: Any = None,
) -> bool:
    """Alpha-safe RealESRGAN_x4plus_anime_6B upscale on CUDA (2x supersampled or 4x native).

    Returns True if ESRGAN weights were freshly downloaded and should be committed to cache_vol.
    """
    import cv2
    import numpy as np
    import torch
    from PIL import Image

    if factor not in (2, 4):
        raise ValueError(f"Unsupported upscale factor: {factor}")

    downloaded = False
    if model is None or device is None:
        model, device, downloaded = _load_esrgan_model()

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
                    if device.type == "cuda":
                        t = t.half()
                    pred = (
                        model(t).float().squeeze(0).clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()
                    )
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

    return downloaded


def _build_upscaled_psd(
    layer_records: list[dict[str, Any]],
    upscaled_dir: Path,
    canvas_size: tuple[int, int],
    out_psd_path: Path,
) -> Path:
    """Assemble tightly-cropped upscaled RGBA layers into a multi-layer PSD file."""
    import numpy as np
    from PIL import Image
    from psd_tools import PSDImage
    from psd_tools.api.layers import PixelLayer

    out_w, out_h = canvas_size
    out_psd = PSDImage.new("RGBA", (out_w, out_h))

    for rec in layer_records:
        png_path = upscaled_dir / rec["filename"]
        if not png_path.exists():
            continue
        im = Image.open(png_path).convert("RGBA")
        arr = np.asarray(im, dtype=np.uint8)
        ys, xs = np.where(arr[..., 3] > 0)
        if len(ys) > 0:
            y1, y2 = int(ys.min()), int(ys.max()) + 1
            x1, x2 = int(xs.min()), int(xs.max()) + 1
            crop = im.crop((x1, y1, x2, y2))
        else:
            x1, y1 = 0, 0
            crop = Image.new("RGBA", (1, 1), (0, 0, 0, 0))

        new_layer = PixelLayer.frompil(crop, out_psd, name=rec["name"], top=y1, left=x1)
        # PixelLayer.frompil attaches a redundant user layer mask on top of the RGBA alpha channel,
        # which squares semi-transparent alpha when composited; remove it to keep exact alpha.
        if new_layer.has_mask():
            new_layer.remove_mask()
        if rec.get("opacity") is not None:
            new_layer.opacity = int(rec["opacity"])
        if rec.get("blend_mode") is not None:
            new_layer.blend_mode = rec["blend_mode"]
        if rec.get("visible") is not None:
            new_layer.visible = bool(rec["visible"])

    out_psd.save(out_psd_path)
    return out_psd_path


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
    group_offload: bool = False,
    esrgan_model: Any = None,
    esrgan_device: Any = None,
    seed: int = 42,
) -> dict[str, Any]:
    import numpy as np
    import torch
    from PIL import Image
    from psd_tools import PSDImage

    t0 = time.time()
    _ensure_seethrough_env()
    from utils import inference_utils
    from utils.inference_utils import apply_layerdiff, apply_marigold, further_extr
    from utils.torch_utils import seed_everything

    # Lazy fallback if pipelines were not preloaded via @modal.enter
    if inference_utils.layerdiff_pipeline is None or inference_utils.marigold_pipeline is None:
        cache_vol.reload()
        loaded_esrgan, loaded_dev, needs_commit = _preload_seethrough_pipelines(
            group_offload=group_offload
        )
        if esrgan_model is None:
            esrgan_model, esrgan_device = loaded_esrgan, loaded_dev
        if needs_commit:
            cache_vol.commit()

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

        seed_everything(seed)
        t_ld = time.time()
        with torch.inference_mode():
            apply_layerdiff(
                str(input_path),
                REPO_LAYERDIFF,
                save_dir=str(output_dir),
                seed=seed,
                resolution=resolution,
                disable_progressbar=True,
                num_inference_steps=inference_steps,
                group_offload=group_offload,
            )
            t_mg = time.time()
            apply_marigold(
                str(input_path),
                REPO_DEPTH,
                save_dir=str(output_dir),
                seed=seed,
                disable_progressbar=True,
                resolution=resolution_depth,
                num_inference_steps=-1,
                group_offload=group_offload,
            )

        t_ext = time.time()
        saved_dir = output_dir / stem
        further_extr(
            str(saved_dir),
            rotate=False,
            save_to_psd=True,
            tblr_split=tblr_split,
        )
        t_up = time.time()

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
        layer_psd_records: list[dict[str, Any]] = []
        exported_pngs: list[Path] = []
        for idx, layer in enumerate(psd):
            full = np.zeros((canvas_h, canvas_w, 4), dtype=np.uint8)
            # Prefer topil() so psd-tools does not double-apply the redundant user layer mask
            comp = layer.topil() if hasattr(layer, "topil") else None
            if comp is None:
                comp = layer.composite()
            lx1, ly1, lx2, ly2 = layer.bbox
            if comp is not None and lx2 > lx1 and ly2 > ly1:
                arr = np.asarray(comp.convert("RGBA"), dtype=np.uint8)
                cx1, cy1 = max(0, lx1), max(0, ly1)
                cx2, cy2 = min(canvas_w, lx2), min(canvas_h, ly2)
                if cx2 > cx1 and cy2 > cy1:
                    full[cy1:cy2, cx1:cx2] = arr[
                        cy1 - ly1 : cy2 - ly1, cx1 - lx1 : cx2 - lx1
                    ]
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
            layer_psd_records.append(
                {
                    "name": layer.name,
                    "filename": png_name,
                    "opacity": layer.opacity,
                    "blend_mode": layer.blend_mode,
                    "visible": layer.visible,
                }
            )

        upscale_factor = 1
        psd_2k_name: str | None = None
        psd_4k_name: str | None = None
        if upscale_mode in ("2x", "4x") and exported_pngs:
            # Release fragmented diffusion VRAM before running RealESRGAN upscaling
            gc.collect()
            torch.cuda.empty_cache()

            upscale_factor = 2 if upscale_mode == "2x" else 4
            tag = "2k" if upscale_factor == 2 else "4k"
            up_layers_dir = output_dir / f"layers_png_{tag}"
            downloaded_esrgan = _upscale_layers_cuda(
                exported_pngs,
                up_layers_dir,
                factor=upscale_factor,
                model=esrgan_model,
                device=esrgan_device,
            )
            if downloaded_esrgan:
                cache_vol.commit()

            up_psd_path = output_dir / f"{main_psd_path.stem}_{tag}.psd"
            _build_upscaled_psd(
                layer_psd_records,
                up_layers_dir,
                (int(canvas_w * upscale_factor), int(canvas_h * upscale_factor)),
                up_psd_path,
            )
            if upscale_factor == 2:
                psd_2k_name = up_psd_path.name
            else:
                psd_4k_name = up_psd_path.name

        if not include_depth_psd:
            for dp in output_dir.glob("*_depth.psd"):
                dp.unlink(missing_ok=True)

        out_w = int(canvas_w * upscale_factor)
        out_h = int(canvas_h * upscale_factor)
        manifest = {
            "version": APP_VERSION,
            "stem": stem,
            "gpu": gpu_label,
            "resolution": resolution,
            "resolution_depth": resolution_depth,
            "inference_steps": inference_steps,
            "tblr_split": tblr_split,
            "upscale_mode": upscale_mode,
            "upscale_factor": upscale_factor,
            "upscale_2k": upscale_mode == "2x",
            "canvas_width": int(canvas_w),
            "canvas_height": int(canvas_h),
            "output_width": out_w,
            "output_height": out_h,
            "psd_filename": main_psd_path.name,
            "psd_2k_filename": psd_2k_name,
            "psd_4k_filename": psd_4k_name,
            "layer_count": len(layer_manifest),
            "layers": layer_manifest,
        }
        (output_dir / "layers_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            for p in sorted(output_dir.rglob("*")):
                if p.is_file():
                    if saved_dir in p.parents:
                        continue
                    tar.add(p, arcname=str(p.relative_to(output_dir)))

        gc.collect()
        torch.cuda.empty_cache()

        t_done = time.time()
        elapsed = round(t_done - t0, 2)
        timings = {
            "layerdiff_sec": round(t_mg - t_ld, 2),
            "marigold_sec": round(t_ext - t_mg, 2),
            "extract_sec": round(t_up - t_ext, 2),
            "export_and_upscale_sec": round(t_done - t_up, 2),
        }
        return {
            "archive": buf.getvalue(),
            "layer_count": len(layer_manifest),
            "width": int(canvas_w),
            "height": int(canvas_h),
            "output_width": out_w,
            "output_height": out_h,
            "upscale_factor": upscale_factor,
            "elapsed_sec": elapsed,
            "timings": timings,
            "gpu": gpu_label,
            "upscale_mode": upscale_mode,
            "upscaled_2k": upscale_mode == "2x",
            "psd_2k_filename": psd_2k_name,
            "psd_4k_filename": psd_4k_name,
            "version": APP_VERSION,
        }


class _SnapshotGpuWorker:
    """Base worker that preloads all pipelines into CUDA VRAM during @modal.enter(snap=True)."""

    gpu_label: str = "L40S"
    group_offload: bool = False
    _esrgan_model: Any = None
    _esrgan_device: Any = None

    @modal.enter(snap=True)
    def load_into_vram(self) -> None:
        t0 = time.time()
        cache_vol.reload()
        model, device, needs_commit = _preload_seethrough_pipelines(
            group_offload=self.group_offload
        )
        self._esrgan_model = model
        self._esrgan_device = device
        if needs_commit:
            cache_vol.commit()
        print(
            f"[{self.gpu_label}] Preloaded LayerDiff3D + Marigold + RealESRGAN into VRAM "
            f"for GPU snapshot in {time.time() - t0:.2f}s"
        )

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
        resolved_upscale = (
            upscale_mode if upscale_mode is not None else ("2x" if upscale_2k else "none")
        )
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
            group_offload=self.group_offload,
            esrgan_model=self._esrgan_model,
            esrgan_device=self._esrgan_device,
        )


@app.cls(
    image=image,
    gpu="L40S",
    cpu=4,
    memory=32768,
    timeout=1800,
    min_containers=0,
    scaledown_window=15,
    enable_memory_snapshot=True,
    experimental_options={"enable_gpu_snapshot": True},
    volumes={CACHE_MOUNT: cache_vol},
)
class SeeThroughWorker_L40S(_SnapshotGpuWorker):
    gpu_label = "L40S"
    group_offload = False


@app.cls(
    image=image,
    gpu="A100-80GB",
    cpu=4,
    memory=49152,
    timeout=1800,
    min_containers=0,
    scaledown_window=15,
    enable_memory_snapshot=True,
    experimental_options={"enable_gpu_snapshot": True},
    volumes={CACHE_MOUNT: cache_vol},
)
class SeeThroughWorker_A100(_SnapshotGpuWorker):
    gpu_label = "A100-80GB"
    group_offload = False


@app.cls(
    image=image,
    gpu="A10G",
    cpu=4,
    memory=32768,
    timeout=1800,
    min_containers=0,
    scaledown_window=15,
    enable_memory_snapshot=True,
    volumes={CACHE_MOUNT: cache_vol},
)
class SeeThroughWorker_A10G:
    gpu_label = "A10G"
    _esrgan_model: Any = None
    _esrgan_device: Any = None

    @modal.enter(snap=True)
    def warmup_imports(self) -> None:
        # CPU memory snapshot captures heavy Python/PyTorch/Diffusers imports cleanly
        _ensure_seethrough_env()
        import cv2  # noqa: F401
        import diffusers  # noqa: F401
        import torch  # noqa: F401
        import transformers  # noqa: F401

    @modal.enter(snap=False)
    def load_gpu_models(self) -> None:
        cache_vol.reload()
        model, device, needs_commit = _preload_seethrough_pipelines(group_offload=True)
        self._esrgan_model = model
        self._esrgan_device = device
        if needs_commit:
            cache_vol.commit()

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
        resolved_upscale = (
            upscale_mode if upscale_mode is not None else ("2x" if upscale_2k else "none")
        )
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
            group_offload=True,
            esrgan_model=self._esrgan_model,
            esrgan_device=self._esrgan_device,
        )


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
    t0 = time.time()
    cache_vol.reload()
    _preload_seethrough_pipelines(group_offload=False)
    if include_upscaler:
        _load_esrgan_model()
    cache_vol.commit()
    return {"status": "warmed", "elapsed_sec": round(time.time() - t0, 2)}
