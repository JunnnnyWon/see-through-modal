"""Tests for safe archive extraction, layer inspection grid, and PNG ZIP generation."""

from __future__ import annotations

import io
import json
import tarfile
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from see_through_modal.postprocess import (
    build_layer_grid,
    build_layers_zip,
    extract_archive_safely,
    finalize_local_output,
)


def _make_sample_archive(include_2k: bool = False) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        # Fake PSD bytes
        psd_bytes = b"8BPS_FAKE_PSD"
        info = tarfile.TarInfo(name="hero.psd")
        info.size = len(psd_bytes)
        tar.addfile(info, io.BytesIO(psd_bytes))

        # Two RGBA layers
        manifest_layers = []
        for idx, (nm, color) in enumerate(
            [("back hair", (240, 180, 90, 255)), ("face", (255, 224, 210, 255))]
        ):
            im = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
            im.paste(color, (12, 12, 52, 52))
            img_buf = io.BytesIO()
            im.save(img_buf, format="PNG")
            raw = img_buf.getvalue()
            fname = f"{idx:02d}_{nm.replace(' ', '_')}.png"
            ti = tarfile.TarInfo(name=f"layers_png/{fname}")
            ti.size = len(raw)
            tar.addfile(ti, io.BytesIO(raw))
            if include_2k:
                ti2 = tarfile.TarInfo(name=f"layers_png_2k/{fname}")
                ti2.size = len(raw)
                tar.addfile(ti2, io.BytesIO(raw))
            manifest_layers.append(
                {"index": idx, "name": nm, "filename": fname, "bbox": [12, 12, 52, 52]}
            )

        manifest = {
            "psd_filename": "hero.psd",
            "canvas_width": 64,
            "canvas_height": 64,
            "layer_count": 2,
            "layers": manifest_layers,
        }
        m_bytes = json.dumps(manifest).encode("utf-8")
        mi = tarfile.TarInfo(name="layers_manifest.json")
        mi.size = len(m_bytes)
        tar.addfile(mi, io.BytesIO(m_bytes))

    return buf.getvalue()


def test_extract_archive_rejects_path_traversal(tmp_path: Path) -> None:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        data = b"evil"
        ti = tarfile.TarInfo(name="../escape.txt")
        ti.size = len(data)
        tar.addfile(ti, io.BytesIO(data))

    with pytest.raises(ValueError, match="Unsafe archive member"):
        extract_archive_safely(buf.getvalue(), tmp_path / "out")


def test_finalize_local_output_builds_grid_and_zips(tmp_path: Path) -> None:
    dest = tmp_path / "hero"
    extract_archive_safely(_make_sample_archive(include_2k=True), dest)
    summary = finalize_local_output(dest)

    assert Path(summary["psd_path"]).name == "hero.psd"
    assert Path(summary["grid_path"]).exists()
    assert Path(summary["zip_path"]).exists()
    assert Path(summary["zip_2k_path"]).exists()

    with zipfile.ZipFile(summary["zip_path"]) as zf:
        assert sorted(zf.namelist()) == ["00_back_hair.png", "01_face.png"]


def test_build_helpers_return_none_on_empty(tmp_path: Path) -> None:
    assert build_layer_grid(tmp_path / "missing", {}, tmp_path / "grid.png") is None
    assert build_layers_zip(tmp_path / "missing", tmp_path / "out.zip") is None
