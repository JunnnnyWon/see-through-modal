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
    clean_run_output_dir,
    extract_archive_safely,
    finalize_local_output,
)


def _make_sample_archive(include_2k: bool = False, include_4k: bool = False) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        # Fake PSD bytes
        psd_bytes = b"8BPS_FAKE_PSD"
        info = tarfile.TarInfo(name="hero.psd")
        info.size = len(psd_bytes)
        tar.addfile(info, io.BytesIO(psd_bytes))

        if include_2k:
            psd2k = b"8BPS_FAKE_2K_PSD"
            ti_psd2k = tarfile.TarInfo(name="hero_2k.psd")
            ti_psd2k.size = len(psd2k)
            tar.addfile(ti_psd2k, io.BytesIO(psd2k))
        if include_4k:
            psd4k = b"8BPS_FAKE_4K_PSD"
            ti_psd4k = tarfile.TarInfo(name="hero_4k.psd")
            ti_psd4k.size = len(psd4k)
            tar.addfile(ti_psd4k, io.BytesIO(psd4k))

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
            if include_4k:
                ti4 = tarfile.TarInfo(name=f"layers_png_4k/{fname}")
                ti4.size = len(raw)
                tar.addfile(ti4, io.BytesIO(raw))
            manifest_layers.append(
                {"index": idx, "name": nm, "filename": fname, "bbox": [12, 12, 52, 52]}
            )

        upscale_mode = "4x" if include_4k else ("2x" if include_2k else "none")
        factor = 4 if include_4k else (2 if include_2k else 1)
        manifest = {
            "psd_filename": "hero.psd",
            "psd_2k_filename": "hero_2k.psd" if include_2k else None,
            "psd_4k_filename": "hero_4k.psd" if include_4k else None,
            "upscale_mode": upscale_mode,
            "upscale_factor": factor,
            "canvas_width": 64,
            "canvas_height": 64,
            "output_width": 64 * factor,
            "output_height": 64 * factor,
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
    assert Path(summary["psd_2k_path"]).name == "hero_2k.psd"
    assert Path(summary["primary_psd_path"]).name == "hero_2k.psd"
    assert summary["psd_4k_path"] is None
    assert Path(summary["grid_path"]).exists()
    assert Path(summary["zip_path"]).exists()
    assert Path(summary["zip_2k_path"]).exists()

    with zipfile.ZipFile(summary["zip_path"]) as zf:
        assert sorted(zf.namelist()) == ["00_back_hair.png", "01_face.png"]


def test_clean_run_output_dir_clears_stale_upscale_artifacts(tmp_path: Path) -> None:
    dest = tmp_path / "hero"
    extract_archive_safely(_make_sample_archive(include_2k=True), dest)
    first = finalize_local_output(dest)
    assert first["psd_2k_path"] is not None
    assert first["zip_2k_path"] is not None

    # Re-run without upscale into same directory: stale 2k artifacts must disappear
    clean_run_output_dir(dest)
    extract_archive_safely(_make_sample_archive(include_2k=False), dest)
    second = finalize_local_output(dest)
    assert Path(second["psd_path"]).name == "hero.psd"
    assert Path(second["primary_psd_path"]).name == "hero.psd"
    assert second["psd_2k_path"] is None
    assert second["zip_2k_path"] is None


def test_build_helpers_return_none_on_empty(tmp_path: Path) -> None:
    assert build_layer_grid(tmp_path / "missing", {}, tmp_path / "grid.png") is None
    assert build_layers_zip(tmp_path / "missing", tmp_path / "out.zip") is None
