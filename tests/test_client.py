"""Tests for Modal OAuth detection, auto-deploy state, and RPC client."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from see_through_modal import __version__
from see_through_modal.client import (
    ModalAuthError,
    get_modal_auth_status,
    is_deploy_needed,
    run_decompose,
)
from tests.test_postprocess import _make_sample_archive


def test_auth_status_from_modal_toml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MODAL_TOKEN_ID", raising=False)
    monkeypatch.delenv("MODAL_TOKEN_SECRET", raising=False)
    cfg = tmp_path / ".modal.toml"
    cfg.write_text(
        '[my-workspace]\ntoken_id = "ak-test"\ntoken_secret = "as-secret"\nactive = true\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("MODAL_CONFIG_PATH", str(cfg))

    status = get_modal_auth_status()
    assert status == {"authenticated": True, "profile": "my-workspace", "source": "config"}


def test_auth_status_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MODAL_TOKEN_ID", raising=False)
    monkeypatch.delenv("MODAL_TOKEN_SECRET", raising=False)
    monkeypatch.setenv("MODAL_CONFIG_PATH", str(tmp_path / "nonexistent.toml"))

    status = get_modal_auth_status()
    assert status["authenticated"] is False


def test_run_decompose_requires_auth(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MODAL_TOKEN_ID", raising=False)
    monkeypatch.delenv("MODAL_TOKEN_SECRET", raising=False)
    monkeypatch.setenv("MODAL_CONFIG_PATH", str(tmp_path / "missing.toml"))

    with pytest.raises(ModalAuthError):
        run_decompose(img_bytes=b"fake", filename="a.png", output_dir=tmp_path)


def test_run_decompose_mocks_modal_rpc_and_saves_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-test")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "as-secret")

    fake_res = {
        "archive": _make_sample_archive(include_2k=False),
        "layer_count": 2,
        "width": 64,
        "height": 64,
        "elapsed_sec": 12.3,
        "gpu": "L40S",
        "upscaled_2k": False,
        "version": __version__,
    }

    with (
        patch("see_through_modal.client.ensure_deployed", return_value=False) as mock_dep,
        patch("see_through_modal.client._invoke_worker_decompose", return_value=fake_res),
    ):
        stages: list[str] = []
        summary = run_decompose(
            img_bytes=b"\x89PNG\r\n\x1a\n",
            filename="cute cat.png",
            output_dir=tmp_path,
            progress_cb=lambda s, _m: stages.append(s),
        )

    mock_dep.assert_called_once()
    assert "running" in stages and "saving" in stages
    assert summary["layer_count"] == 2
    assert Path(summary["psd_path"]).exists()
    assert Path(summary["zip_path"]).exists()
    assert Path(summary["original_path"]).exists()


def test_is_deploy_needed_reads_state_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state_file = tmp_path / "deployed_version"
    monkeypatch.setattr("see_through_modal.client._deployed_version_file", lambda: state_file)
    assert is_deploy_needed() is True
    state_file.write_text(__version__, encoding="utf-8")
    assert is_deploy_needed() is False


def test_run_decompose_retries_once_on_not_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-test")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "as-secret")

    class NotFoundError(Exception):
        pass

    fake_res = {
        "archive": _make_sample_archive(),
        "layer_count": 2,
        "width": 64,
        "height": 64,
        "elapsed_sec": 5.0,
        "gpu": "L40S",
        "upscaled_2k": False,
    }
    invoker = MagicMock(side_effect=[NotFoundError("App not found"), fake_res])

    with (
        patch("see_through_modal.client.ensure_deployed", return_value=False),
        patch("see_through_modal.client.deploy_modal_app") as mock_redeploy,
        patch("see_through_modal.client._invoke_worker_decompose", invoker),
    ):
        summary = run_decompose(img_bytes=b"png", filename="test.png", output_dir=tmp_path)

    mock_redeploy.assert_called_once()
    assert invoker.call_count == 2
    assert summary["layer_count"] == 2


def test_windows_launcher_and_utf8_env() -> None:
    from see_through_modal.client import _utf8_env

    env = _utf8_env()
    assert env["PYTHONUTF8"] == "1"
    assert env["PYTHONIOENCODING"] == "utf-8"

    bat = Path(__file__).resolve().parent.parent / "run_windows.bat"
    assert bat.exists()
    content = bat.read_text(encoding="utf-8")
    assert "PYTHONUTF8=1" in content
    assert "get_modal_auth_status" in content
    assert "-m modal token new" in content
    assert "-m see_through_modal" in content

    mac_cmd = Path(__file__).resolve().parent.parent / "run_mac.command"
    assert mac_cmd.exists()
    mac_content = mac_cmd.read_text(encoding="utf-8")
    assert "get_modal_auth_status" in mac_content
    assert "-m modal token new" in mac_content
    assert "-m see_through_modal" in mac_content


def test_post_startup_login_reloads_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression test: OAuth login written after import modal must not fail with Token missing."""
    from see_through_modal.client import _get_live_modal_client

    monkeypatch.delenv("MODAL_TOKEN_ID", raising=False)
    monkeypatch.delenv("MODAL_TOKEN_SECRET", raising=False)
    cfg = tmp_path / ".modal.toml"
    monkeypatch.setenv("MODAL_CONFIG_PATH", str(cfg))

    # Initially unauthenticated (like fresh Web UI launch before OAuth login)
    with pytest.raises(ModalAuthError):
        _get_live_modal_client()

    # Now simulate `modal token new` writing ~/.modal.toml while server is still running
    cfg.write_text(
        '[new-user]\ntoken_id = "ak-fresh"\ntoken_secret = "as-fresh"\nactive = true\n',
        encoding="utf-8",
    )

    fake_client = MagicMock()
    with (
        patch("see_through_modal.client.modal.config.config.override_locally") as mock_override,
        patch(
            "see_through_modal.client.modal.Client.from_credentials",
            return_value=fake_client,
        ) as mock_from_creds,
    ):
        client = _get_live_modal_client()

    assert client is fake_client
    mock_from_creds.assert_called_once_with("ak-fresh", "as-fresh")
    mock_override.assert_any_call("token_id", "ak-fresh")
    mock_override.assert_any_call("token_secret", "as-fresh")


def test_logout_modal_clears_config_and_deployed_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from see_through_modal.client import logout_modal

    cfg = tmp_path / ".modal.toml"
    cfg.write_text(
        '[ws]\ntoken_id = "ak-1"\ntoken_secret = "as-1"\nactive = true\n',
        encoding="utf-8",
    )
    vf = tmp_path / "deployed_version"
    vf.write_text(__version__, encoding="utf-8")

    monkeypatch.setenv("MODAL_CONFIG_PATH", str(cfg))
    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-env")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "as-env")
    monkeypatch.setattr("see_through_modal.client._deployed_version_file", lambda: vf)

    res = logout_modal()
    assert res["logged_out"] is True
    assert res["removed_config"] is True
    assert res["auth"]["authenticated"] is False
    assert not cfg.exists()
    assert not vf.exists()


def test_prepare_target_dir_falls_back_on_windows_file_lock(tmp_path: Path) -> None:
    from see_through_modal.client import _prepare_target_dir

    locked = tmp_path / "hero"
    locked.mkdir()
    with patch(
        "see_through_modal.client.clean_run_output_dir",
        side_effect=PermissionError("locked by Photoshop"),
    ):
        chosen = _prepare_target_dir(tmp_path, "hero.png")

    assert chosen == tmp_path / "hero_2"


def test_run_decompose_redeploys_on_outdated_worker_signature(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-test")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "as-secret")

    fake_res = {
        "archive": _make_sample_archive(include_2k=True),
        "layer_count": 2,
        "width": 64,
        "height": 64,
        "output_width": 128,
        "output_height": 128,
        "upscale_factor": 2,
        "upscale_mode": "2x",
        "upscaled_2k": True,
        "elapsed_sec": 6.5,
        "gpu": "L40S",
    }
    invoker = MagicMock(
        side_effect=[
            TypeError("decompose() got an unexpected keyword argument 'upscale_mode'"),
            fake_res,
        ]
    )

    with (
        patch("see_through_modal.client.ensure_deployed", return_value=False),
        patch("see_through_modal.client.deploy_modal_app") as mock_redeploy,
        patch("see_through_modal.client._invoke_worker_decompose", invoker),
    ):
        summary = run_decompose(img_bytes=b"png", filename="hero.png", output_dir=tmp_path)

    mock_redeploy.assert_called_once()
    assert invoker.call_count == 2
    assert summary["output_width"] == 128
    assert summary["output_height"] == 128
    assert Path(summary["psd_2k_path"]).name == "hero_2k.psd"
    assert Path(summary["primary_psd_path"]).name == "hero_2k.psd"




