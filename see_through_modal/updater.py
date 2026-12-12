"""Self-updater supporting both git clones and GitHub ZIP downloads (Windows/macOS)."""

from __future__ import annotations

import io
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

try:
    import tomllib
except ImportError:  # pragma: no cover - Python 3.10 fallback
    import tomli as tomllib  # type: ignore[no-redef]

from see_through_modal import __version__

GITHUB_REPO = "JunnnnyWon/see-through-modal"
GITHUB_BRANCH = "main"
RAW_INIT_URL = (
    f"https://raw.githubusercontent.com/{GITHUB_REPO}/{GITHUB_BRANCH}/see_through_modal/__init__.py"
)
ARCHIVE_ZIP_URL = f"https://github.com/{GITHUB_REPO}/archive/refs/heads/{GITHUB_BRANCH}.zip"

# Exit code used to ask run_windows.bat / run_mac.command to restart the local Web UI cleanly
RESTART_EXIT_CODE = 75
ENV_NO_UPDATE = "SEE_THROUGH_MODAL_NO_UPDATE"
ENV_LAUNCHER_ACTIVE = "SEE_THROUGH_LAUNCHER_ACTIVE"
ENV_NO_AUTO_BROWSER = "SEE_THROUGH_NO_AUTO_BROWSER"

# Top-level entries that must NEVER be touched or removed during ZIP updates
PROTECTED_TOP_LEVEL = {
    ".venv",
    "output",
    ".git",
    ".env",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    "run_windows.bat.new",
}

_VERSION_RE = re.compile(r"""__version__\s*=\s*["']([^"']+)["']""")


def parse_version(version_str: str) -> tuple[int, ...]:
    """Parse a semantic version string like '0.3.2' into a comparable integer tuple."""
    nums = [int(part) for part in re.findall(r"\d+", version_str)]
    return tuple(nums) if nums else (0,)


def is_newer_version(remote: str, local: str) -> bool:
    """Return True if remote version is strictly newer than local version."""
    r = parse_version(remote)
    l_ver = parse_version(local)
    max_len = max(len(r), len(l_ver))
    r_pad = r + (0,) * (max_len - len(r))
    l_pad = l_ver + (0,) * (max_len - len(l_ver))
    return r_pad > l_pad


def get_project_root() -> Path | None:
    """Locate editable/source checkout root; returns None if installed in site-packages."""
    root = Path(__file__).resolve().parent.parent
    if (root / "pyproject.toml").is_file() and (root / "see_through_modal" / "__init__.py").is_file():
        return root
    return None


def get_install_mode(root: Path | None = None) -> str:
    """Detect how see-through-modal was installed: 'git', 'zip', or 'package'."""
    proj = root if root is not None else get_project_root()
    if proj is None:
        return "package"
    if (proj / ".git").exists():
        return "git"
    return "zip"


def _extract_version_from_source(text: str) -> str | None:
    m = _VERSION_RE.search(text)
    return m.group(1).strip() if m else None


def _read_local_source_version(root: Path) -> str:
    init_file = root / "see_through_modal" / "__init__.py"
    if init_file.is_file():
        parsed = _extract_version_from_source(init_file.read_text(encoding="utf-8"))
        if parsed:
            return parsed
    return __version__


def _read_pyproject_dependencies(root: Path) -> list[str]:
    pp = root / "pyproject.toml"
    if not pp.is_file():
        return []
    try:
        data = tomllib.loads(pp.read_text(encoding="utf-8"))
        deps = data.get("project", {}).get("dependencies", [])
        return [str(d) for d in deps] if isinstance(deps, list) else []
    except (OSError, ValueError):
        return []


def fetch_remote_version(timeout: float = 4.0) -> str:
    """Fetch the latest __version__ from GitHub main branch (no GitHub API rate limits)."""
    req = urllib.request.Request(
        RAW_INIT_URL,
        headers={
            "User-Agent": f"see-through-modal/{__version__}",
            "Cache-Control": "no-cache",
            "Pragma": "no-cache",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8", errors="replace")
    ver = _extract_version_from_source(body)
    if not ver:
        raise ValueError("Could not parse __version__ from remote repository.")
    return ver


def check_for_updates(timeout: float = 4.0) -> dict[str, Any]:
    """Check whether a newer version is available on GitHub without raising on network errors."""
    root = get_project_root()
    mode = get_install_mode(root)
    local_ver = _read_local_source_version(root) if root else __version__
    base: dict[str, Any] = {
        "ok": False,
        "current_version": local_ver,
        "latest_version": None,
        "update_available": False,
        "install_mode": mode,
        "can_auto_update": mode in ("git", "zip"),
        "repo_url": f"https://github.com/{GITHUB_REPO}",
        "error": None,
    }
    try:
        latest = fetch_remote_version(timeout=timeout)
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        base["error"] = str(exc)
        return base

    base["ok"] = True
    base["latest_version"] = latest
    base["update_available"] = is_newer_version(latest, local_ver)
    return base


def _run_git(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )


def _update_via_git(root: Path) -> dict[str, Any]:
    try:
        status = _run_git(["status", "--porcelain"], root)
    except FileNotFoundError:
        return {
            "ok": False,
            "updated": False,
            "status": "git_missing",
            "message": "git 명령어를 찾을 수 없어 자동 업데이트할 수 없습니다.",
        }
    if status.returncode != 0:
        return {
            "ok": False,
            "updated": False,
            "status": "git_error",
            "message": (status.stderr or status.stdout or "git status failed").strip(),
        }
    if status.stdout.strip():
        return {
            "ok": False,
            "updated": False,
            "status": "dirty_repo",
            "message": "로컬에 커밋되지 않은 변경 사항이 있어 자동 업데이트를 건너뛰었습니다.",
        }

    pull = _run_git(["pull", "--ff-only", "origin", GITHUB_BRANCH], root)
    if pull.returncode != 0:
        detail = (pull.stderr or pull.stdout or "git pull failed").strip()
        return {
            "ok": False,
            "updated": False,
            "status": "git_pull_failed",
            "message": f"git pull 실패: {detail}",
        }
    return {
        "ok": True,
        "updated": True,
        "status": "updated",
        "launcher_staged": False,
        "message": "git pull 완료",
    }


def _safe_extract_zip(zip_bytes: bytes, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest_dir.resolve()
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            rel = Path(info.filename)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"Unsafe ZIP archive member: {info.filename}")
            target = (dest_dir / rel).resolve()
            if dest_resolved not in target.parents and target != dest_resolved:
                raise ValueError(f"ZIP member escapes destination: {info.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(zf.read(info))

    subdirs = [p for p in dest_dir.iterdir() if p.is_dir()]
    if len(subdirs) != 1:
        raise RuntimeError("Unexpected GitHub ZIP structure.")
    return subdirs[0]


def _sync_tree_from_zip(src_root: Path, dst_root: Path, *, launcher_active: bool) -> bool:
    """Copy updated project files from extracted GitHub ZIP while preserving user data.

    Returns True if run_windows.bat was staged as run_windows.bat.new for safe launcher reload.
    """
    if not (src_root / "see_through_modal" / "__init__.py").is_file():
        raise RuntimeError("Downloaded archive is missing see_through_modal package.")
    if not (src_root / "pyproject.toml").is_file():
        raise RuntimeError("Downloaded archive is missing pyproject.toml.")

    launcher_staged = False
    src_pkg_files: set[Path] = set()

    for src_path in sorted(src_root.rglob("*")):
        if not src_path.is_file():
            continue
        rel = src_path.relative_to(src_root)
        if not rel.parts or rel.parts[0] in PROTECTED_TOP_LEVEL:
            continue
        if rel.parts[0] == "see_through_modal":
            src_pkg_files.add(rel)

        new_bytes = src_path.read_bytes()
        dst_path = dst_root / rel

        # Skip identical files (avoids touching running scripts like run_windows.bat unnecessarily)
        if dst_path.is_file():
            try:
                if dst_path.read_bytes() == new_bytes:
                    continue
            except OSError:
                pass

        # On Windows, never overwrite run_windows.bat mid-execution; stage as .new for atomic swap
        if rel.as_posix() == "run_windows.bat" and launcher_active and os.name == "nt":
            staged = dst_root / "run_windows.bat.new"
            staged.write_bytes(new_bytes)
            launcher_staged = True
            continue

        dst_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_dst = dst_path.with_name(dst_path.name + ".upd.tmp")
        tmp_dst.write_bytes(new_bytes)
        tmp_dst.replace(dst_path)

        if rel.as_posix() == "run_mac.command" and os.name != "nt":
            mode = dst_path.stat().st_mode
            dst_path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    # Remove files deleted upstream inside see_through_modal/ only (never touch user folders)
    dst_pkg_dir = dst_root / "see_through_modal"
    if dst_pkg_dir.is_dir():
        for existing in list(dst_pkg_dir.rglob("*")):
            if not existing.is_file():
                continue
            if "__pycache__" in existing.parts or existing.suffix == ".pyc":
                continue
            rel = existing.relative_to(dst_root)
            if rel not in src_pkg_files:
                existing.unlink(missing_ok=True)

    return launcher_staged


def _update_via_zip(root: Path, *, launcher_active: bool) -> dict[str, Any]:
    req = urllib.request.Request(
        ARCHIVE_ZIP_URL,
        headers={
            "User-Agent": f"see-through-modal/{__version__}",
            "Cache-Control": "no-cache",
        },
    )
    with urllib.request.urlopen(req, timeout=30.0) as resp:
        zip_bytes = resp.read()

    with tempfile.TemporaryDirectory(prefix="seethrough_upd_") as tmp:
        src_root = _safe_extract_zip(zip_bytes, Path(tmp))
        launcher_staged = _sync_tree_from_zip(
            src_root, root, launcher_active=launcher_active
        )

    return {
        "ok": True,
        "updated": True,
        "status": "updated",
        "launcher_staged": launcher_staged,
        "message": "최신 버전 파일 동기화 완료",
    }


def _reinstall_editable_deps(root: Path) -> None:
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-e", str(root)],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()[-1000:]
        raise RuntimeError(f"의존성 재설치 실패 (exit {proc.returncode}): {detail}")


def perform_update(
    *,
    force: bool = False,
    reinstall_deps: bool = True,
    timeout: float = 4.0,
) -> dict[str, Any]:
    """Check and apply update from GitHub main branch (supports git clone & ZIP installs)."""
    root = get_project_root()
    mode = get_install_mode(root)
    old_ver = _read_local_source_version(root) if root else __version__

    if root is None:
        return {
            "ok": False,
            "updated": False,
            "status": "unsupported_install",
            "old_version": old_ver,
            "new_version": old_ver,
            "install_mode": mode,
            "launcher_staged": False,
            "deps_reinstalled": False,
            "message": "패키지 설치 환경에서는 `pip install -U` 또는 최신 레포지토리를 다시 받아 업데이트하세요.",
        }

    check = check_for_updates(timeout=timeout)
    if not check["ok"]:
        return {
            "ok": False,
            "updated": False,
            "status": "check_failed",
            "old_version": old_ver,
            "new_version": old_ver,
            "install_mode": mode,
            "launcher_staged": False,
            "deps_reinstalled": False,
            "message": f"업데이트 확인 실패 (오프라인 또는 네트워크 오류): {check['error']}",
        }

    if not force and not check["update_available"]:
        return {
            "ok": True,
            "updated": False,
            "status": "up_to_date",
            "old_version": old_ver,
            "new_version": old_ver,
            "latest_version": check["latest_version"],
            "install_mode": mode,
            "launcher_staged": False,
            "deps_reinstalled": False,
            "message": f"이미 최신 버전입니다 (v{old_ver}).",
        }

    old_deps = _read_pyproject_dependencies(root)
    launcher_active = os.environ.get(ENV_LAUNCHER_ACTIVE) == "1"

    try:
        if mode == "git":
            res = _update_via_git(root)
        else:
            res = _update_via_zip(root, launcher_active=launcher_active)
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "updated": False,
            "status": "update_failed",
            "old_version": old_ver,
            "new_version": old_ver,
            "install_mode": mode,
            "launcher_staged": False,
            "deps_reinstalled": False,
            "message": f"업데이트 적용 중 오류: {exc}",
        }

    if not res.get("updated"):
        return {
            **res,
            "old_version": old_ver,
            "new_version": old_ver,
            "install_mode": mode,
            "launcher_staged": False,
            "deps_reinstalled": False,
        }

    new_ver = _read_local_source_version(root)
    new_deps = _read_pyproject_dependencies(root)
    deps_reinstalled = False
    if reinstall_deps and new_deps != old_deps:
        try:
            _reinstall_editable_deps(root)
            deps_reinstalled = True
        except Exception as exc:  # noqa: BLE001
            return {
                "ok": False,
                "updated": True,
                "status": "deps_failed",
                "old_version": old_ver,
                "new_version": new_ver,
                "install_mode": mode,
                "launcher_staged": bool(res.get("launcher_staged")),
                "deps_reinstalled": False,
                "message": f"코드는 v{new_ver}로 업데이트되었으나 의존성 설치에 실패했습니다: {exc}",
            }

    return {
        "ok": True,
        "updated": True,
        "status": "updated",
        "old_version": old_ver,
        "new_version": new_ver,
        "latest_version": check["latest_version"],
        "install_mode": mode,
        "launcher_staged": bool(res.get("launcher_staged")),
        "deps_reinstalled": deps_reinstalled,
        "message": f"v{old_ver} → v{new_ver} 업데이트 완료!",
    }


def is_auto_update_disabled() -> bool:
    val = os.environ.get(ENV_NO_UPDATE, "").strip().lower()
    return val in ("1", "true", "yes", "on")


def clear_pycache(root: Path) -> None:
    """Remove stale .pyc caches under see_through_modal after updating source files."""
    pkg = root / "see_through_modal"
    if not pkg.is_dir():
        return
    for pc in pkg.rglob("__pycache__"):
        if pc.is_dir():
            shutil.rmtree(pc, ignore_errors=True)
