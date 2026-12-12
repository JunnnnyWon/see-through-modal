"""Local Modal OAuth auth check, auto-deploy manager, and private RPC client."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any

import modal

try:
    import tomllib
except ImportError:  # pragma: no cover - Python 3.10 fallback
    import tomli as tomllib  # type: ignore[no-redef]

from see_through_modal import APP_NAME, __version__
from see_through_modal.config import GPU_PROFILES, DecomposeOptions
from see_through_modal.postprocess import (
    clean_run_output_dir,
    extract_archive_safely,
    finalize_local_output,
)

ProgressCallback = Callable[[str, str], None]


class ModalAuthError(RuntimeError):
    """Raised when the user has not completed Modal OAuth login yet."""


def _state_dir() -> Path:
    d = Path.home() / ".config" / "see-through-modal"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _deployed_version_file() -> Path:
    return _state_dir() / "deployed_version"


def _load_live_modal_credentials() -> tuple[str, str, str] | None:
    """Read fresh Modal credentials from env or ~/.modal.toml at call time.

    Returns (token_id, token_secret, profile_name) or None if not logged in.
    Avoids Modal SDK's import-time config cache when users sign in via OAuth
    after the local Web UI server has already started.
    """
    env_id = os.environ.get("MODAL_TOKEN_ID")
    env_secret = os.environ.get("MODAL_TOKEN_SECRET")
    if env_id and env_secret:
        return (env_id, env_secret, os.environ.get("MODAL_PROFILE") or "env")

    cfg_path = Path(os.environ.get("MODAL_CONFIG_PATH") or (Path.home() / ".modal.toml"))
    if not cfg_path.exists():
        return None

    try:
        data = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None

    requested_profile = os.environ.get("MODAL_PROFILE")
    if requested_profile:
        sec = data.get(requested_profile)
        if isinstance(sec, dict) and sec.get("token_id") and sec.get("token_secret"):
            return (str(sec["token_id"]), str(sec["token_secret"]), requested_profile)

    fallback: tuple[str, str, str] | None = None
    for name, section in data.items():
        if not isinstance(section, dict):
            continue
        tid, tsec = section.get("token_id"), section.get("token_secret")
        if tid and tsec:
            if section.get("active"):
                return (str(tid), str(tsec), name)
            if fallback is None:
                fallback = (str(tid), str(tsec), name)
    return fallback


def _get_live_modal_client() -> modal.Client:
    """Build an authenticated Modal Client using fresh credentials from disk/env."""
    creds = _load_live_modal_credentials()
    if creds is None:
        raise ModalAuthError(
            "Modal account not connected. Run `see-through-modal login` (or `modal setup`) first."
        )
    token_id, token_secret, _profile = creds
    # Sync in-memory Modal config so post-startup OAuth logins work without restarting the server
    modal.config.config.override_locally("token_id", token_id)
    modal.config.config.override_locally("token_secret", token_secret)
    return modal.Client.from_credentials(token_id, token_secret)


def get_modal_auth_status() -> dict[str, Any]:
    """Inspect local Modal OAuth credentials without ever reading/exposing secrets."""
    if os.environ.get("MODAL_TOKEN_ID") and os.environ.get("MODAL_TOKEN_SECRET"):
        return {
            "authenticated": True,
            "profile": os.environ.get("MODAL_PROFILE") or "env",
            "source": "env",
        }

    creds = _load_live_modal_credentials()
    if creds is None:
        return {"authenticated": False, "profile": None, "source": None}
    return {
        "authenticated": True,
        "profile": creds[2],
        "source": "config",
    }


def get_deployed_version() -> str | None:
    vf = _deployed_version_file()
    if not vf.exists():
        return None
    val = vf.read_text(encoding="utf-8").strip()
    return val or None


def is_deploy_needed() -> bool:
    return get_deployed_version() != __version__


def _modal_app_file() -> Path:
    return Path(__file__).resolve().parent / "modal_app.py"


def _utf8_env() -> dict[str, str]:
    """Force UTF-8 stdio so Modal CLI Unicode output never fails on Windows cp949."""
    return {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}


def deploy_modal_app(progress_cb: ProgressCallback | None = None) -> str:
    """Deploy the private Modal GPU app into the user's own Modal workspace."""
    auth = get_modal_auth_status()
    if not auth["authenticated"]:
        raise ModalAuthError(
            "Modal account not connected. Run `see-through-modal login` (or `modal setup`) first."
        )

    if progress_cb:
        progress_cb("deploying", "Deploying private See-through GPU worker to your Modal workspace...")

    deploy_env = _utf8_env()
    creds = _load_live_modal_credentials()
    if creds is not None:
        deploy_env.setdefault("MODAL_TOKEN_ID", creds[0])
        deploy_env.setdefault("MODAL_TOKEN_SECRET", creds[1])

    cmd = [sys.executable, "-m", "modal", "deploy", str(_modal_app_file())]
    proc = subprocess.run(
        cmd,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=deploy_env,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()[-1500:]
        raise RuntimeError(f"Modal deploy failed (exit {proc.returncode}):\n{detail}")

    _deployed_version_file().write_text(__version__, encoding="utf-8")
    return (proc.stdout or "").strip()


def ensure_deployed(
    *, force: bool = False, progress_cb: ProgressCallback | None = None
) -> bool:
    """Deploy automatically if never deployed or package version changed."""
    if not force and not is_deploy_needed():
        return False
    deploy_modal_app(progress_cb=progress_cb)
    return True


def launch_modal_oauth_login() -> subprocess.Popen[str]:
    """Launch Modal's official browser OAuth login (`modal token new`) in background."""
    return subprocess.Popen(
        [sys.executable, "-m", "modal", "token", "new"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=_utf8_env(),
    )


def logout_modal() -> dict[str, Any]:
    """Disconnect local Modal credentials and reset deploy state for account switching."""
    removed_config = False
    cfg_path = Path(os.environ.get("MODAL_CONFIG_PATH") or (Path.home() / ".modal.toml"))
    if cfg_path.exists():
        cfg_path.unlink()
        removed_config = True

    os.environ.pop("MODAL_TOKEN_ID", None)
    os.environ.pop("MODAL_TOKEN_SECRET", None)

    with suppress(RuntimeError, KeyError, AttributeError):
        modal.config.config.override_locally("token_id", "")
        modal.config.config.override_locally("token_secret", "")

    # Clear cached deployed version so a newly signed-in workspace auto-deploys cleanly
    vf = _deployed_version_file()
    if vf.exists():
        vf.unlink()

    return {
        "logged_out": True,
        "removed_config": removed_config,
        "auth": get_modal_auth_status(),
    }


def _safe_folder_stem(filename: str) -> str:
    stem = Path(filename).stem
    safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", stem).strip("._-")
    return safe or "character"


def _prepare_target_dir(output_dir: Path, filename: str) -> Path:
    """Return a clean output folder, falling back to a numbered suffix if locked on Windows."""
    base_stem = _safe_folder_stem(filename)
    candidate = output_dir / base_stem
    try:
        clean_run_output_dir(candidate)
        return candidate
    except PermissionError:
        for n in range(2, 100):
            alt = output_dir / f"{base_stem}_{n}"
            if not alt.exists():
                return alt
        raise


def _invoke_worker_decompose(
    *,
    img_bytes: bytes,
    filename: str,
    options: DecomposeOptions,
) -> dict[str, Any]:
    profile = GPU_PROFILES[options.gpu]
    client = _get_live_modal_client()
    worker_cls = modal.Cls.from_name(APP_NAME, profile.cls_name, client=client)
    worker = worker_cls()
    return worker.decompose.remote(
        img_bytes=img_bytes,
        filename=filename,
        resolution=options.resolution,
        resolution_depth=options.resolution_depth,
        inference_steps=options.inference_steps,
        tblr_split=options.tblr_split,
        upscale_2k=options.upscale_2k,
        include_depth_psd=options.include_depth_psd,
        upscale_mode=options.upscale_mode,
    )


def run_decompose(
    *,
    img_bytes: bytes,
    filename: str,
    output_dir: Path,
    options: DecomposeOptions | None = None,
    auto_deploy: bool = True,
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Run See-through on the user's private Modal GPU worker and save outputs locally."""
    opts = (options or DecomposeOptions()).validate()
    auth = get_modal_auth_status()
    if not auth["authenticated"]:
        raise ModalAuthError(
            "Modal account not connected. Run `see-through-modal login` (or `modal setup`) first."
        )

    if auto_deploy:
        ensure_deployed(progress_cb=progress_cb)

    if progress_cb:
        up_tag = f", +{opts.upscale_mode} upscale" if opts.upscale_mode != "none" else ""
        progress_cb(
            "running",
            f"Running See-through on Modal {GPU_PROFILES[opts.gpu].modal_spec} "
            f"({opts.resolution}px, {opts.inference_steps} steps{up_tag})...",
        )

    try:
        res = _invoke_worker_decompose(img_bytes=img_bytes, filename=filename, options=opts)
    except Exception as exc:
        # Auto-redeploy once if the app was deleted on Modal or has an outdated worker signature
        exc_name = type(exc).__name__
        exc_msg = str(exc).lower()
        needs_redeploy = (
            "NotFoundError" in exc_name
            or "not found" in exc_msg
            or (isinstance(exc, TypeError) and "unexpected keyword" in exc_msg)
        )
        if auto_deploy and needs_redeploy:
            deploy_modal_app(progress_cb=progress_cb)
            if progress_cb:
                progress_cb("running", "Retrying See-through inference after redeploy...")
            res = _invoke_worker_decompose(img_bytes=img_bytes, filename=filename, options=opts)
        else:
            raise

    if progress_cb:
        progress_cb("saving", "Extracting PSD, transparent PNG layers, and preview grid...")

    target_dir = _prepare_target_dir(output_dir, filename)
    extract_archive_safely(res["archive"], target_dir)
    # Also save original input image alongside outputs for side-by-side comparison in Web UI
    ext = Path(filename).suffix.lower() or ".png"
    (target_dir / f"original_input{ext}").write_bytes(img_bytes)

    summary = finalize_local_output(target_dir)
    summary["elapsed_sec"] = res.get("elapsed_sec")
    summary["gpu"] = res.get("gpu", GPU_PROFILES[opts.gpu].modal_spec)
    summary["layer_count"] = res.get("layer_count", len(summary["manifest"].get("layers", [])))
    summary["width"] = res.get("width", summary["manifest"].get("canvas_width"))
    summary["height"] = res.get("height", summary["manifest"].get("canvas_height"))
    resolved_mode = res.get("upscale_mode", opts.upscale_mode)
    default_factor = 4 if resolved_mode == "4x" else (2 if resolved_mode == "2x" else 1)
    factor = int(res.get("upscale_factor", summary["manifest"].get("upscale_factor", default_factor)))
    summary["upscale_mode"] = resolved_mode
    summary["upscale_factor"] = factor
    summary["upscaled_2k"] = bool(res.get("upscaled_2k", resolved_mode == "2x"))
    summary["output_width"] = res.get(
        "output_width",
        summary["manifest"].get("output_width")
        or (int(summary["width"]) * factor if summary["width"] else None),
    )
    summary["output_height"] = res.get(
        "output_height",
        summary["manifest"].get("output_height")
        or (int(summary["height"]) * factor if summary["height"] else None),
    )
    if "timings" in res:
        summary["timings"] = res["timings"]
    summary["original_path"] = str(target_dir / f"original_input{ext}")
    return summary


def run_warmup(
    *, include_upscaler: bool = True, progress_cb: ProgressCallback | None = None
) -> dict[str, Any]:
    """Pre-download model checkpoints into the user's `see-through-cache` Modal Volume."""
    auth = get_modal_auth_status()
    if not auth["authenticated"]:
        raise ModalAuthError(
            "Modal account not connected. Run `see-through-modal login` (or `modal setup`) first."
        )
    ensure_deployed(progress_cb=progress_cb)
    if progress_cb:
        progress_cb("warming", "Downloading See-through weights into Modal Volume cache...")
    client = _get_live_modal_client()
    fn = modal.Function.from_name(APP_NAME, "warmup_models", client=client)
    return fn.remote(include_upscaler=include_upscaler)
