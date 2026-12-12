"""Command-line interface for see-through-modal."""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
import webbrowser
from pathlib import Path

from see_through_modal import APP_NAME, __version__
from see_through_modal.client import (
    ModalAuthError,
    deploy_modal_app,
    get_deployed_version,
    get_modal_auth_status,
    launch_modal_oauth_login,
    logout_modal,
    run_decompose,
    run_warmup,
)
from see_through_modal.config import (
    GPU_PROFILES,
    PRESETS,
    SUPPORTED_EXTENSIONS,
    UPSCALE_PROFILES,
    DecomposeOptions,
)
from see_through_modal.updater import (
    ENV_NO_AUTO_BROWSER,
    RESTART_EXIT_CODE,
    check_for_updates,
    is_auto_update_disabled,
    perform_update,
)


def _collect_inputs(path: Path) -> list[Path]:
    if path.is_file():
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type '{path.suffix}'. "
                f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            )
        return [path]
    if path.is_dir():
        files = sorted(
            p for p in path.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if not files:
            raise ValueError(f"No supported images found in directory: {path}")
        return files
    raise FileNotFoundError(f"Input path does not exist: {path}")


def _cmd_web(args: argparse.Namespace) -> int:
    import uvicorn

    from see_through_modal.server import create_app

    output_dir = Path(args.out).resolve()
    restart_state = {"requested": False}
    server_holder: dict[str, uvicorn.Server | None] = {"server": None}

    def _request_restart() -> None:
        restart_state["requested"] = True
        srv = server_holder["server"]
        if srv is not None:
            srv.should_exit = True

    app = create_app(default_output_dir=output_dir, on_restart_request=_request_restart)
    url = f"http://127.0.0.1:{args.port}"

    print(f"see-through-modal v{__version__}")
    print(f"  Local Web UI : {url}  (localhost-only — zero public cloud URL)")
    print(f"  Output folder: {output_dir}")
    print("  Press Ctrl+C to stop.\n")

    auto_open = (not args.no_browser) and (os.environ.get(ENV_NO_AUTO_BROWSER) != "1")
    if auto_open:
        def _open() -> None:
            time.sleep(0.8)
            webbrowser.open(url)

        threading.Thread(target=_open, daemon=True).start()

    config = uvicorn.Config(app, host="127.0.0.1", port=args.port, log_level="warning")
    server = uvicorn.Server(config)
    server_holder["server"] = server
    server.run()
    return RESTART_EXIT_CODE if restart_state["requested"] else 0


def _cmd_run(args: argparse.Namespace) -> int:
    try:
        inputs = _collect_inputs(Path(args.input))
        options = DecomposeOptions.from_preset(
            args.preset,
            gpu=args.gpu,
            resolution=args.resolution,
            resolution_depth=args.resolution_depth,
            inference_steps=args.steps,
            tblr_split=not args.no_tblr_split,
            upscale_mode=args.upscale,
            upscale_2k=args.upscale_2k,
            include_depth_psd=not args.no_depth,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    output_dir = Path(args.out).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    def _progress(stage: str, msg: str) -> None:
        print(f"  [{stage}] {msg}")

    for idx, img_path in enumerate(inputs, start=1):
        print(f"\n({idx}/{len(inputs)}) Processing {img_path.name}...")
        try:
            summary = run_decompose(
                img_bytes=img_path.read_bytes(),
                filename=img_path.name,
                output_dir=output_dir,
                options=options,
                auto_deploy=not args.no_auto_deploy,
                progress_cb=_progress,
            )
        except ModalAuthError as exc:
            print(f"\nAuthentication required: {exc}", file=sys.stderr)
            return 1
        except Exception as exc:  # noqa: BLE001
            print(f"\nFailed on {img_path.name}: {exc}", file=sys.stderr)
            return 1

        out_w = summary.get("output_width") or summary["width"]
        out_h = summary.get("output_height") or summary["height"]
        print(
            f"  Done in {summary['elapsed_sec']}s on {summary['gpu']} "
            f"({summary['layer_count']} layers, {out_w}x{out_h})"
        )
        print(f"  Output folder: {summary['output_dir']}")
        if summary.get("psd_4k_path"):
            print(f"  4K PSD       : {summary['psd_4k_path']}")
        if summary.get("psd_2k_path"):
            print(f"  2K PSD       : {summary['psd_2k_path']}")
        if summary["psd_path"]:
            print(f"  PSD          : {summary['psd_path']}")
        if summary["zip_path"]:
            print(f"  PNG ZIP      : {summary['zip_path']}")
        if summary["zip_2k_path"]:
            print(f"  2K PNG ZIP   : {summary['zip_2k_path']}")
        if summary.get("zip_4k_path"):
            print(f"  4K PNG ZIP   : {summary['zip_4k_path']}")
        if summary["grid_path"]:
            print(f"  Layer Grid   : {summary['grid_path']}")

    return 0


def _cmd_deploy(_args: argparse.Namespace) -> int:
    try:
        out = deploy_modal_app(progress_cb=lambda s, m: print(f"[{s}] {m}"))
    except (ModalAuthError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if out:
        print(out)
    print(f"Successfully deployed {APP_NAME} v{__version__}.")
    return 0


def _cmd_warmup(args: argparse.Namespace) -> int:
    try:
        res = run_warmup(
            include_upscaler=not args.no_upscaler,
            progress_cb=lambda s, m: print(f"[{s}] {m}"),
        )
    except (ModalAuthError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Warmup complete in {res.get('elapsed_sec')}s. Weights cached in Modal Volume.")
    return 0


def _cmd_login(_args: argparse.Namespace) -> int:
    print("Opening Modal official browser OAuth login...")
    proc = launch_modal_oauth_login()
    out, err = proc.communicate()
    if out:
        print(out.strip())
    if proc.returncode != 0:
        if err:
            print(err.strip(), file=sys.stderr)
        return proc.returncode
    auth = get_modal_auth_status()
    print(f"Modal connected (profile: {auth['profile']}).")
    return 0


def _cmd_logout(_args: argparse.Namespace) -> int:
    logout_modal()
    print("Logged out of Modal (removed local credentials).")
    return 0


def _cmd_status(_args: argparse.Namespace) -> int:
    auth = get_modal_auth_status()
    deployed = get_deployed_version()
    print(f"see-through-modal v{__version__}")
    print(f"  Modal OAuth : {'Connected (' + str(auth['profile']) + ')' if auth['authenticated'] else 'Not logged in — run `see-through-modal login`'}")
    print(f"  App deployed: {deployed or 'Not yet (will auto-deploy on first run)'}")
    return 0


def _cmd_update(args: argparse.Namespace) -> int:
    if args.quiet and is_auto_update_disabled():
        return 0

    if args.check:
        info = check_for_updates()
        if not info["ok"]:
            if not args.quiet:
                print(f"Update check failed: {info['error']}", file=sys.stderr)
            return 0 if args.quiet else 1
        if info["update_available"]:
            print(
                f"Update available: v{info['current_version']} -> v{info['latest_version']} "
                f"(install mode: {info['install_mode']})"
            )
        elif not args.quiet:
            print(f"Already up to date (v{info['current_version']}).")
        return 0

    res = perform_update(force=args.force)
    if res["updated"]:
        print(f"[Update] {res['message']}")
        if res.get("deps_reinstalled"):
            print("[Update] Updated Python dependencies in .venv.")
        return 0

    if args.quiet:
        # Never block launcher startup on network failures or dirty dev repos
        if res.get("status") == "dirty_repo":
            print("[Update] Skipped auto-update (uncommitted local git changes detected).")
        return 0

    if res["ok"]:
        print(res["message"])
        return 0
    print(f"Update error: {res['message']}", file=sys.stderr)
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="see-through-modal",
        description="Run See-through anime character layer decomposition on Modal GPU cloud.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command")

    # Default: web UI
    p_web = sub.add_parser("web", help="Start private local Web UI (default when no subcommand)")
    p_web.add_argument("--port", type=int, default=8765, help="Localhost port (default: 8765)")
    p_web.add_argument("--out", default="./output", help="Output folder (default: ./output)")
    p_web.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    p_web.set_defaults(func=_cmd_web)

    # One-line CLI run
    p_run = sub.add_parser("run", help="Decompose an image or folder of images via CLI")
    p_run.add_argument("input", help="Path to an image file or directory of images")
    p_run.add_argument("--out", default="./output", help="Output directory (default: ./output)")
    p_run.add_argument(
        "--preset",
        choices=list(PRESETS.keys()),
        default="standard",
        help="Quality preset (default: standard)",
    )
    p_run.add_argument(
        "--gpu",
        choices=list(GPU_PROFILES.keys()),
        default="l40s",
        help="Modal GPU type (default: l40s)",
    )
    p_run.add_argument("--resolution", type=int, default=None, help="Override inference resolution")
    p_run.add_argument(
        "--resolution-depth", type=int, default=None, help="Override depth resolution"
    )
    p_run.add_argument("--steps", type=int, default=None, help="Override inference steps")
    p_run.add_argument(
        "--upscale",
        choices=list(UPSCALE_PROFILES.keys()),
        default=None,
        help="Optional post-process anime upscale on GPU: none, 2x (2K), or 4x (4K)",
    )
    p_run.add_argument(
        "--upscale-2k",
        action="store_true",
        help="Shorthand for --upscale 2x (2K RealESRGAN Anime)",
    )
    p_run.add_argument("--no-depth", action="store_true", help="Skip saving _depth.psd")
    p_run.add_argument("--no-tblr-split", action="store_true", help="Disable L/R part splitting")
    p_run.add_argument(
        "--no-auto-deploy",
        action="store_true",
        help="Skip automatic Modal app deploy check",
    )
    p_run.set_defaults(func=_cmd_run)

    # Deploy
    p_dep = sub.add_parser("deploy", help="Deploy or update the private Modal GPU app")
    p_dep.set_defaults(func=_cmd_deploy)

    # Warmup
    p_warm = sub.add_parser("warmup", help="Pre-download model weights into Modal Volume cache")
    p_warm.add_argument("--no-upscaler", action="store_true", help="Skip downloading 2K upscaler")
    p_warm.set_defaults(func=_cmd_warmup)

    # Login
    p_login = sub.add_parser("login", help="Authenticate with Modal official browser OAuth")
    p_login.set_defaults(func=_cmd_login)

    # Logout
    p_logout = sub.add_parser("logout", help="Remove local Modal credentials and sign out")
    p_logout.set_defaults(func=_cmd_logout)

    # Status
    p_status = sub.add_parser("status", help="Show Modal authentication and deploy status")
    p_status.set_defaults(func=_cmd_status)

    # Update
    p_update = sub.add_parser("update", help="Check and apply updates from GitHub")
    p_update.add_argument("--check", action="store_true", help="Only check for updates")
    p_update.add_argument(
        "--force", action="store_true", help="Force re-sync latest main even if version matches"
    )
    p_update.add_argument(
        "--quiet",
        action="store_true",
        help="Quiet startup mode (never fails on offline/dirty repo)",
    )
    p_update.set_defaults(func=_cmd_update)

    return parser


def _configure_utf8_console() -> None:
    """Prevent UnicodeEncodeError on legacy Windows cp949 terminals."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except OSError:
                pass


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_console()
    parser = build_parser()
    args_list = list(sys.argv[1:] if argv is None else argv)
    # Default to launching the private local Web UI when invoked with no subcommand
    if not args_list or (args_list[0].startswith("-") and args_list[0] not in ("-h", "--help", "--version")):
        args_list = ["web", *args_list]
    args = parser.parse_args(args_list)
    if not hasattr(args, "func"):
        parser.print_help()
        return 0
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
