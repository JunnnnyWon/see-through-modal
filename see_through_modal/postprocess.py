"""Local post-processing helpers: safe archive extraction, layer grid, and PNG ZIP export."""

from __future__ import annotations

import io
import json
import math
import shutil
import tarfile
import zipfile
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw


def clean_run_output_dir(dest_dir: Path) -> None:
    """Remove stale generated artifacts from a previous run in dest_dir.

    Raises PermissionError on Windows if a previous output file is locked (e.g. open in Photoshop).
    """
    if not dest_dir.exists():
        return
    for sub in ("layers_png", "layers_png_2k", "layers_png_4k"):
        sub_path = dest_dir / sub
        if sub_path.exists():
            shutil.rmtree(sub_path)
    for pattern in ("*.psd", "layers_png*.zip", "layers_grid.png", "layers_manifest.json"):
        for f in dest_dir.glob(pattern):
            if f.is_file():
                f.unlink()


def extract_archive_safely(archive_bytes: bytes, dest_dir: Path) -> list[Path]:
    """Extract a .tar.gz archive into dest_dir while rejecting path traversal entries."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest_dir.resolve()
    extracted: list[Path] = []

    with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:gz") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            rel = Path(member.name)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"Unsafe archive member path: {member.name}")
            target = (dest_dir / rel).resolve()
            if dest_resolved not in target.parents and target != dest_resolved:
                raise ValueError(f"Archive entry escapes destination: {member.name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            src = tar.extractfile(member)
            if src is None:
                continue
            target.write_bytes(src.read())
            extracted.append(target)

    return extracted


def _make_checkerboard(width: int, height: int, tile: int = 12) -> Image.Image:
    bg = Image.new("RGB", (width, height), (236, 236, 240))
    draw = ImageDraw.Draw(bg)
    c_alt = (218, 218, 224)
    for y in range(0, height, tile):
        for x in range(0, width, tile):
            if ((x // tile) + (y // tile)) % 2 == 1:
                draw.rectangle([x, y, x + tile - 1, y + tile - 1], fill=c_alt)
    return bg


def build_layer_grid(
    layers_dir: Path,
    manifest: dict[str, Any],
    out_path: Path,
    *,
    cell_w: int = 240,
    cell_h: int = 280,
    cols: int = 4,
) -> Path | None:
    """Create a clean checkerboard overview sheet of all separated layers."""
    layers = manifest.get("layers", [])
    if not layers or not layers_dir.exists():
        return None

    label_h = 28
    pad = 12
    cols = max(1, min(cols, len(layers)))
    rows = math.ceil(len(layers) / cols)

    sheet_w = pad + cols * (cell_w + pad)
    sheet_h = pad + rows * (cell_h + label_h + pad)
    sheet = Image.new("RGB", (sheet_w, sheet_h), (247, 247, 249))
    draw = ImageDraw.Draw(sheet)
    checker = _make_checkerboard(cell_w, cell_h)

    for idx, entry in enumerate(layers):
        png_path = layers_dir / entry["filename"]
        if not png_path.exists():
            continue
        r, c = divmod(idx, cols)
        x0 = pad + c * (cell_w + pad)
        y0 = pad + r * (cell_h + label_h + pad)

        tile_img = checker.copy()
        layer_im = Image.open(png_path).convert("RGBA")
        # Fit layer cleanly inside cell preserving aspect ratio
        scale = min(cell_w / max(1, layer_im.width), cell_h / max(1, layer_im.height))
        nw = max(1, round(layer_im.width * scale))
        nh = max(1, round(layer_im.height * scale))
        resized = layer_im.resize((nw, nh), Image.Resampling.LANCZOS)
        ox = (cell_w - nw) // 2
        oy = (cell_h - nh) // 2
        tile_img.paste(resized, (ox, oy), resized)

        sheet.paste(tile_img, (x0, y0))
        draw.rectangle([x0, y0, x0 + cell_w - 1, y0 + cell_h - 1], outline=(210, 212, 218), width=1)
        draw.rectangle(
            [x0, y0 + cell_h, x0 + cell_w - 1, y0 + cell_h + label_h - 1],
            fill=(255, 255, 255),
            outline=(210, 212, 218),
            width=1,
        )
        title = f"{entry['index']:02d}  {entry['name']}"
        draw.text((x0 + 8, y0 + cell_h + 7), title[:28], fill=(38, 41, 48))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return out_path


def build_layers_zip(layers_dir: Path, zip_path: Path) -> Path | None:
    """Package all PNG layers inside layers_dir into a flat ZIP archive."""
    if not layers_dir.exists():
        return None
    pngs = sorted(layers_dir.glob("*.png"))
    if not pngs:
        return None
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in pngs:
            zf.write(p, arcname=p.name)
    return zip_path


def finalize_local_output(dest_dir: Path) -> dict[str, Any]:
    """Build convenience artifacts (layers_grid.png, PNG ZIPs) and return summary metadata."""
    manifest_path = dest_dir / "layers_manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    layers_dir = dest_dir / "layers_png"
    layers_2k_dir = dest_dir / "layers_png_2k"
    layers_4k_dir = dest_dir / "layers_png_4k"

    grid_path = build_layer_grid(layers_dir, manifest, dest_dir / "layers_grid.png")
    zip_path = build_layers_zip(layers_dir, dest_dir / "layers_png.zip")
    zip_2k_path = (
        build_layers_zip(layers_2k_dir, dest_dir / "layers_png_2k.zip")
        if layers_2k_dir.exists()
        else None
    )
    zip_4k_path = (
        build_layers_zip(layers_4k_dir, dest_dir / "layers_png_4k.zip")
        if layers_4k_dir.exists()
        else None
    )

    psd_name = manifest.get("psd_filename")
    psd_path = (dest_dir / psd_name) if psd_name and (dest_dir / psd_name).exists() else None
    if psd_path is None:
        psds = [
            p
            for p in sorted(dest_dir.glob("*.psd"))
            if not p.name.endswith(("_depth.psd", "_2k.psd", "_4k.psd"))
        ]
        psd_path = psds[0] if psds else None

    psd_2k_name = manifest.get("psd_2k_filename")
    psd_2k_path = (
        (dest_dir / psd_2k_name) if psd_2k_name and (dest_dir / psd_2k_name).exists() else None
    )
    if psd_2k_path is None:
        psds_2k = sorted(dest_dir.glob("*_2k.psd"))
        psd_2k_path = psds_2k[0] if psds_2k else None

    psd_4k_name = manifest.get("psd_4k_filename")
    psd_4k_path = (
        (dest_dir / psd_4k_name) if psd_4k_name and (dest_dir / psd_4k_name).exists() else None
    )
    if psd_4k_path is None:
        psds_4k = sorted(dest_dir.glob("*_4k.psd"))
        psd_4k_path = psds_4k[0] if psds_4k else None

    upscale_mode = manifest.get("upscale_mode")
    if upscale_mode == "4x" and psd_4k_path:
        primary_psd_path = psd_4k_path
    elif upscale_mode == "2x" and psd_2k_path:
        primary_psd_path = psd_2k_path
    else:
        primary_psd_path = psd_4k_path or psd_2k_path or psd_path

    depth_psds = sorted(dest_dir.glob("*_depth.psd"))
    depth_psd_path = depth_psds[0] if depth_psds else None

    return {
        "output_dir": str(dest_dir),
        "psd_path": str(psd_path) if psd_path else None,
        "psd_2k_path": str(psd_2k_path) if psd_2k_path else None,
        "psd_4k_path": str(psd_4k_path) if psd_4k_path else None,
        "primary_psd_path": str(primary_psd_path) if primary_psd_path else None,
        "depth_psd_path": str(depth_psd_path) if depth_psd_path else None,
        "grid_path": str(grid_path) if grid_path else None,
        "zip_path": str(zip_path) if zip_path else None,
        "zip_2k_path": str(zip_2k_path) if zip_2k_path else None,
        "zip_4k_path": str(zip_4k_path) if zip_4k_path else None,
        "layers_dir": str(layers_dir) if layers_dir.exists() else None,
        "layers_2k_dir": str(layers_2k_dir) if layers_2k_dir.exists() else None,
        "layers_4k_dir": str(layers_4k_dir) if layers_4k_dir.exists() else None,
        "manifest": manifest,
    }
