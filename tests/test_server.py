"""Tests for the private localhost FastAPI Web UI server."""

from __future__ import annotations

import time
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from see_through_modal.postprocess import extract_archive_safely, finalize_local_output
from see_through_modal.server import create_app
from tests.test_postprocess import _make_sample_archive


def test_index_and_status_endpoints(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-test")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "as-secret")

    client = TestClient(create_app(default_output_dir=tmp_path))

    r_html = client.get("/")
    assert r_html.status_code == 200
    assert "See-through Modal" in r_html.text

    r_status = client.get("/api/status")
    assert r_status.status_code == 200
    body = r_status.json()
    assert body["auth"]["authenticated"] is True
    assert len(body["presets"]) == 3
    assert len(body["gpus"]) == 3
    assert [u["key"] for u in body["upscale_modes"]] == ["none", "2x", "4x"]
    assert len(body["step_guides"]) == 4
    assert body["limits"]["max_resolution"] == 1536


def test_decompose_rejects_resolution_over_max(tmp_path: Path) -> None:
    client = TestClient(create_app(default_output_dir=tmp_path))
    r = client.post(
        "/api/decompose",
        files={"file": ("char.png", b"\x89PNG\r\n\x1a\n", "image/png")},
        data={"resolution": "2048", "inference_steps": "30"},
    )
    assert r.status_code == 400
    assert "1536" in r.json()["detail"]


def test_logout_endpoint_clears_auth(tmp_path: Path, monkeypatch) -> None:
    cfg = tmp_path / ".modal.toml"
    cfg.write_text(
        '[myws]\ntoken_id = "ak-x"\ntoken_secret = "as-x"\nactive = true\n',
        encoding="utf-8",
    )
    vf = tmp_path / "deployed_version"
    vf.write_text("0.2.0", encoding="utf-8")
    monkeypatch.delenv("MODAL_TOKEN_ID", raising=False)
    monkeypatch.delenv("MODAL_TOKEN_SECRET", raising=False)
    monkeypatch.setenv("MODAL_CONFIG_PATH", str(cfg))
    monkeypatch.setattr("see_through_modal.client._deployed_version_file", lambda: vf)

    client = TestClient(create_app(default_output_dir=tmp_path))
    assert client.get("/api/status").json()["auth"]["authenticated"] is True

    r_out = client.post("/api/logout")
    assert r_out.status_code == 200
    assert r_out.json()["logged_out"] is True
    assert client.get("/api/status").json()["auth"]["authenticated"] is False



def test_decompose_upload_rejects_bad_extension(tmp_path: Path) -> None:
    client = TestClient(create_app(default_output_dir=tmp_path))
    r = client.post(
        "/api/decompose",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert r.status_code == 400


def test_decompose_job_lifecycle_and_downloads(tmp_path: Path) -> None:
    def _fake_run_decompose(*, img_bytes, filename, output_dir, options, auto_deploy, progress_cb):
        if progress_cb:
            progress_cb("running", "Working...")
        dest = output_dir / "hero"
        extract_archive_safely(_make_sample_archive(include_2k=True), dest)
        (dest / "original_input.png").write_bytes(img_bytes)
        summary = finalize_local_output(dest)
        summary.update(
            {
                "elapsed_sec": 3.2,
                "gpu": "L40S",
                "layer_count": 2,
                "width": 64,
                "height": 64,
                "upscaled_2k": True,
                "original_path": str(dest / "original_input.png"),
            }
        )
        return summary

    with patch("see_through_modal.server.run_decompose", side_effect=_fake_run_decompose):
        client = TestClient(create_app(default_output_dir=tmp_path))
        r = client.post(
            "/api/decompose",
            files={"file": ("hero.png", b"\x89PNG\r\n\x1a\n", "image/png")},
            data={
                "preset": "standard",
                "gpu": "l40s",
                "resolution": "1280",
                "inference_steps": "40",
                "upscale_mode": "2x",
            },
        )
        assert r.status_code == 200
        job_id = r.json()["job_id"]

        # Poll briefly until background thread completes
        job = {}
        for _ in range(30):
            job = client.get(f"/api/jobs/{job_id}").json()
            if job["status"] in ("done", "error"):
                break
            time.sleep(0.05)

        assert job["status"] == "done"
        assert job["result"]["layer_count"] == 2

        # Layer preview & download endpoints work cleanly
        assert client.get(f"/api/jobs/{job_id}/layer/00_back_hair.png").status_code == 200
        assert client.get(f"/api/jobs/{job_id}/download/psd").status_code == 200
        assert client.get(f"/api/jobs/{job_id}/download/psd_2k").status_code == 200
        assert client.get(f"/api/jobs/{job_id}/download/primary_psd").status_code == 200
        assert client.get(f"/api/jobs/{job_id}/download/zip").status_code == 200
        assert client.get(f"/api/jobs/{job_id}/download/zip_2k").status_code == 200
        assert client.get(f"/api/jobs/{job_id}/download/grid").status_code == 200
        # Path traversal rejected
        assert client.get(f"/api/jobs/{job_id}/layer/..%2Fhero.psd").status_code in (400, 404)
