"""Tests for GitHub auto-updater (git clone, ZIP install, CLI, server endpoints, launchers)."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from see_through_modal.cli import main as cli_main
from see_through_modal.server import create_app
from see_through_modal.updater import (
    ENV_LAUNCHER_ACTIVE,
    ENV_NO_UPDATE,
    _safe_extract_zip,
    _sync_tree_from_zip,
    check_for_updates,
    is_newer_version,
    parse_version,
    perform_update,
)


def _make_github_zip(files: dict[str, str], top_dir: str = "see-through-modal-main") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel, content in files.items():
            zf.writestr(f"{top_dir}/{rel}", content.encode("utf-8"))
    return buf.getvalue()


def test_version_parsing_and_comparison() -> None:
    assert parse_version("0.3.2") == (0, 3, 2)
    assert is_newer_version("0.3.2", "0.3.1") is True
    assert is_newer_version("0.10.0", "0.9.9") is True
    assert is_newer_version("0.3.2", "0.3.2") is False
    assert is_newer_version("0.3.1", "0.3.2") is False


def test_check_for_updates_handles_offline_gracefully() -> None:
    with patch("see_through_modal.updater.fetch_remote_version", side_effect=OSError("offline")):
        info = check_for_updates()
    assert info["ok"] is False
    assert info["update_available"] is False
    assert "offline" in info["error"]


def test_check_for_updates_detects_newer_version() -> None:
    with patch("see_through_modal.updater.fetch_remote_version", return_value="9.9.9"):
        info = check_for_updates()
    assert info["ok"] is True
    assert info["latest_version"] == "9.9.9"
    assert info["update_available"] is True


def test_safe_extract_zip_rejects_traversal(tmp_path: Path) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("../evil.txt", b"boom")
    with pytest.raises(ValueError, match="Unsafe ZIP"):
        _safe_extract_zip(buf.getvalue(), tmp_path / "extract")


def test_sync_tree_from_zip_preserves_user_data_and_stages_windows_bat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dst = tmp_path / "app"
    (dst / "see_through_modal").mkdir(parents=True)
    (dst / "see_through_modal" / "__init__.py").write_text('__version__ = "0.3.1"\n', encoding="utf-8")
    (dst / "see_through_modal" / "old_deleted.py").write_text("# obsolete\n", encoding="utf-8")
    (dst / "pyproject.toml").write_text('[project]\nversion = "0.3.1"\n', encoding="utf-8")
    (dst / "run_windows.bat").write_text("@echo off\necho old\n", encoding="utf-8")
    (dst / ".venv" / "Scripts").mkdir(parents=True)
    (dst / ".venv" / "Scripts" / "python.exe").write_bytes(b"fake-python")
    (dst / "output" / "my_char").mkdir(parents=True)
    (dst / "output" / "my_char" / "result.psd").write_bytes(b"my-psd")

    src = tmp_path / "src"
    (src / "see_through_modal").mkdir(parents=True)
    (src / "see_through_modal" / "__init__.py").write_text('__version__ = "0.3.2"\n', encoding="utf-8")
    (src / "see_through_modal" / "new_mod.py").write_text("x = 1\n", encoding="utf-8")
    (src / "pyproject.toml").write_text('[project]\nversion = "0.3.2"\n', encoding="utf-8")
    (src / "run_windows.bat").write_text("@echo off\necho new\n", encoding="utf-8")

    monkeypatch.setattr("see_through_modal.updater.os.name", "nt")
    staged = _sync_tree_from_zip(src, dst, launcher_active=True)

    assert staged is True
    assert '0.3.2' in (dst / "see_through_modal" / "__init__.py").read_text(encoding="utf-8")
    assert (dst / "see_through_modal" / "new_mod.py").is_file()
    assert not (dst / "see_through_modal" / "old_deleted.py").exists()
    # Running run_windows.bat was NOT overwritten in place; staged as .new instead
    assert "old" in (dst / "run_windows.bat").read_text(encoding="utf-8")
    assert "new" in (dst / "run_windows.bat.new").read_text(encoding="utf-8")
    # Protected user folders untouched
    assert (dst / ".venv" / "Scripts" / "python.exe").read_bytes() == b"fake-python"
    assert (dst / "output" / "my_char" / "result.psd").read_bytes() == b"my-psd"


def test_perform_update_zip_skips_pip_when_deps_unchanged(tmp_path: Path) -> None:
    root = tmp_path / "zip_install"
    (root / "see_through_modal").mkdir(parents=True)
    (root / "see_through_modal" / "__init__.py").write_text('__version__ = "0.3.1"\n', encoding="utf-8")
    (root / "pyproject.toml").write_text(
        '[project]\nversion = "0.3.1"\ndependencies = ["modal>=1.0.0"]\n',
        encoding="utf-8",
    )

    archive_bytes = _make_github_zip(
        {
            "see_through_modal/__init__.py": '__version__ = "0.3.2"\n',
            "pyproject.toml": '[project]\nversion = "0.3.2"\ndependencies = ["modal>=1.0.0"]\n',
        }
    )

    fake_resp = MagicMock()
    fake_resp.__enter__.return_value.read.return_value = archive_bytes

    with (
        patch("see_through_modal.updater.get_project_root", return_value=root),
        patch("see_through_modal.updater.fetch_remote_version", return_value="0.3.2"),
        patch("see_through_modal.updater.urllib.request.urlopen", return_value=fake_resp),
        patch("see_through_modal.updater._reinstall_editable_deps") as mock_pip,
    ):
        res = perform_update()

    assert res["ok"] is True
    assert res["updated"] is True
    assert res["old_version"] == "0.3.1"
    assert res["new_version"] == "0.3.2"
    assert res["deps_reinstalled"] is False
    mock_pip.assert_not_called()


def test_perform_update_git_skips_dirty_repo(tmp_path: Path) -> None:
    root = tmp_path / "git_install"
    (root / ".git").mkdir(parents=True)
    (root / "see_through_modal").mkdir(parents=True)
    (root / "see_through_modal" / "__init__.py").write_text('__version__ = "0.3.1"\n', encoding="utf-8")
    (root / "pyproject.toml").write_text('[project]\nversion = "0.3.1"\n', encoding="utf-8")

    dirty_proc = MagicMock(returncode=0, stdout=" M see_through_modal/cli.py\n", stderr="")
    with (
        patch("see_through_modal.updater.get_project_root", return_value=root),
        patch("see_through_modal.updater.fetch_remote_version", return_value="0.3.2"),
        patch("see_through_modal.updater._run_git", return_value=dirty_proc),
    ):
        res = perform_update()

    assert res["updated"] is False
    assert res["status"] == "dirty_repo"


def test_server_update_endpoints_and_restart_callback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ENV_LAUNCHER_ACTIVE, "1")
    restarted = MagicMock()
    app = create_app(default_output_dir=tmp_path, on_restart_request=restarted)
    client = TestClient(app)

    fake_check = {
        "ok": True,
        "current_version": "0.3.1",
        "latest_version": "0.3.2",
        "update_available": True,
        "install_mode": "zip",
        "can_auto_update": True,
        "repo_url": "https://github.com/JunnnnyWon/see-through-modal",
        "error": None,
    }
    fake_apply = {
        "ok": True,
        "updated": True,
        "status": "updated",
        "old_version": "0.3.1",
        "new_version": "0.3.2",
        "message": "v0.3.1 → v0.3.2 업데이트 완료!",
    }
    with (
        patch("see_through_modal.server.check_for_updates", return_value=fake_check),
        patch("see_through_modal.server.perform_update", return_value=fake_apply),
        patch("see_through_modal.server.threading.Timer") as mock_timer,
    ):
        r_chk = client.get("/api/update/check")
        assert r_chk.status_code == 200
        assert r_chk.json()["update_available"] is True
        assert r_chk.json()["can_auto_restart"] is True

        r_app = client.post("/api/update/apply")
        assert r_app.status_code == 200
        body = r_app.json()
        assert body["updated"] is True
        assert body["restarting"] is True
        mock_timer.assert_called_once()


def test_cli_update_quiet_respects_disable_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV_NO_UPDATE, "1")
    with patch("see_through_modal.cli.perform_update") as mock_upd:
        code = cli_main(["update", "--quiet"])
    assert code == 0
    mock_upd.assert_not_called()


def test_launchers_include_auto_update_and_restart_loop() -> None:
    root = Path(__file__).resolve().parent.parent
    bat = (root / "run_windows.bat").read_text(encoding="utf-8")
    assert "SEE_THROUGH_LAUNCHER_ACTIVE=1" in bat
    assert "-m see_through_modal update --quiet" in bat
    assert "run_windows.bat.new" in bat
    assert '"75"' in bat

    mac = (root / "run_mac.command").read_text(encoding="utf-8")
    assert "SEE_THROUGH_LAUNCHER_ACTIVE=1" in mac
    assert "-m see_through_modal update --quiet" in mac
    assert "-eq 75" in mac
