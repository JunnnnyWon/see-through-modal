"""Private localhost-only FastAPI server powering the see-through-modal Web UI."""

from __future__ import annotations

import os
import platform
import subprocess
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

from see_through_modal import __version__
from see_through_modal.client import (
    get_deployed_version,
    get_modal_auth_status,
    is_deploy_needed,
    launch_modal_oauth_login,
    logout_modal,
    run_decompose,
)
from see_through_modal.config import (
    GPU_PROFILES,
    MAX_DEPTH_RESOLUTION,
    MAX_RESOLUTION,
    MAX_STEPS,
    MIN_DEPTH_RESOLUTION,
    MIN_RESOLUTION,
    MIN_STEPS,
    PRESETS,
    RECOMMENDED_MAX_RESOLUTION,
    STEP_GUIDES,
    SUPPORTED_EXTENSIONS,
    UPSCALE_PROFILES,
    DecomposeOptions,
)
from see_through_modal.updater import (
    ENV_LAUNCHER_ACTIVE,
    check_for_updates,
    perform_update,
)


def _open_path_in_os(path: Path) -> bool:
    sys_name = platform.system()
    try:
        if sys_name == "Darwin":
            subprocess.Popen(["open", str(path)])
        elif sys_name == "Windows":
            os.startfile(str(path))  # type: ignore[attr-defined]
        else:
            subprocess.Popen(["xdg-open", str(path)])
        return True
    except OSError:
        return False


def create_app(
    default_output_dir: Path | None = None,
    *,
    on_restart_request: Callable[[], None] | None = None,
) -> FastAPI:
    app = FastAPI(title="see-through-modal", version=__version__)
    out_root = (default_output_dir or Path("./output")).resolve()
    web_html_path = Path(__file__).resolve().parent / "web" / "index.html"

    jobs: dict[str, dict[str, Any]] = {}
    jobs_lock = threading.Lock()
    update_lock = threading.Lock()
    login_proc_holder: dict[str, subprocess.Popen[str] | None] = {"proc": None}

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(web_html_path.read_text(encoding="utf-8"))

    @app.get("/api/status")
    def api_status() -> dict[str, Any]:
        proc = login_proc_holder["proc"]
        login_running = proc is not None and proc.poll() is None
        if proc is not None and not login_running:
            login_proc_holder["proc"] = None
        return {
            "version": __version__,
            "auth": get_modal_auth_status(),
            "deployed_version": get_deployed_version(),
            "needs_deploy": is_deploy_needed(),
            "default_output_dir": str(out_root),
            "login_in_progress": login_running,
            "presets": [asdict(p) for p in PRESETS.values()],
            "gpus": [asdict(g) for g in GPU_PROFILES.values()],
            "upscale_modes": [asdict(u) for u in UPSCALE_PROFILES.values()],
            "step_guides": [asdict(s) for s in STEP_GUIDES],
            "limits": {
                "min_resolution": MIN_RESOLUTION,
                "max_resolution": MAX_RESOLUTION,
                "recommended_max_resolution": RECOMMENDED_MAX_RESOLUTION,
                "min_depth_resolution": MIN_DEPTH_RESOLUTION,
                "max_depth_resolution": MAX_DEPTH_RESOLUTION,
                "min_steps": MIN_STEPS,
                "max_steps": MAX_STEPS,
            },
        }

    @app.post("/api/login")
    def api_login() -> dict[str, Any]:
        proc = login_proc_holder["proc"]
        if proc is not None and proc.poll() is None:
            return {"status": "already_running"}
        login_proc_holder["proc"] = launch_modal_oauth_login()
        return {"status": "started"}

    @app.post("/api/logout")
    def api_logout() -> dict[str, Any]:
        proc = login_proc_holder["proc"]
        if proc is not None and proc.poll() is None:
            proc.terminate()
        login_proc_holder["proc"] = None
        return logout_modal()

    @app.get("/api/update/check")
    def api_update_check() -> dict[str, Any]:
        info = check_for_updates()
        info["can_auto_restart"] = bool(
            on_restart_request is not None and os.environ.get(ENV_LAUNCHER_ACTIVE) == "1"
        )
        return info

    @app.post("/api/update/apply")
    def api_update_apply() -> dict[str, Any]:
        with jobs_lock:
            busy = any(j.get("status") in ("queued", "running") for j in jobs.values())
        if busy:
            raise HTTPException(
                status_code=409,
                detail="파츠 분리 작업이 진행 중입니다. 완료 후 업데이트해 주세요.",
            )
        if not update_lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="이미 업데이트가 진행 중입니다.")
        try:
            res = perform_update()
            can_restart = bool(
                on_restart_request is not None and os.environ.get(ENV_LAUNCHER_ACTIVE) == "1"
            )
            res["restarting"] = bool(res.get("updated") and can_restart)
            if res["restarting"] and on_restart_request is not None:
                timer = threading.Timer(0.6, on_restart_request)
                timer.daemon = True
                timer.start()
            return res
        finally:
            update_lock.release()

    @app.post("/api/decompose")
    async def api_decompose(
        file: Annotated[UploadFile, File(...)],
        preset: Annotated[str, Form()] = "standard",
        gpu: Annotated[str, Form()] = "l40s",
        resolution: Annotated[int | None, Form()] = None,
        resolution_depth: Annotated[int | None, Form()] = None,
        inference_steps: Annotated[int | None, Form()] = None,
        upscale_mode: Annotated[str | None, Form()] = None,
        upscale_2k: Annotated[bool, Form()] = False,
        include_depth_psd: Annotated[bool, Form()] = True,
        tblr_split: Annotated[bool, Form()] = True,
        output_dir: Annotated[str, Form()] = "",
    ) -> dict[str, Any]:
        filename = file.filename or "character.png"
        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '{ext}'. Use PNG, JPG, WebP, or BMP.",
            )

        try:
            options = DecomposeOptions.from_preset(
                preset,  # type: ignore[arg-type]
                gpu=gpu,  # type: ignore[arg-type]
                resolution=resolution,
                resolution_depth=resolution_depth,
                inference_steps=inference_steps,
                tblr_split=tblr_split,
                upscale_mode=upscale_mode,
                upscale_2k=upscale_2k,
                include_depth_psd=include_depth_psd,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        img_bytes = await file.read()
        if not img_bytes:
            raise HTTPException(status_code=400, detail="Uploaded image is empty.")

        dest_root = Path(output_dir).expanduser().resolve() if output_dir.strip() else out_root
        job_id = uuid.uuid4().hex[:12]
        now = time.time()

        with jobs_lock:
            jobs[job_id] = {
                "job_id": job_id,
                "filename": filename,
                "status": "queued",
                "stage": "queued",
                "message": "Starting decomposition job...",
                "created_at": now,
                "finished_at": None,
                "error": None,
                "result": None,
            }

        def _worker() -> None:
            def _progress(stage: str, msg: str) -> None:
                with jobs_lock:
                    jobs[job_id]["status"] = "running"
                    jobs[job_id]["stage"] = stage
                    jobs[job_id]["message"] = msg

            try:
                summary = run_decompose(
                    img_bytes=img_bytes,
                    filename=filename,
                    output_dir=dest_root,
                    options=options,
                    auto_deploy=True,
                    progress_cb=_progress,
                )
                with jobs_lock:
                    jobs[job_id]["status"] = "done"
                    jobs[job_id]["stage"] = "done"
                    jobs[job_id]["message"] = "Completed!"
                    jobs[job_id]["finished_at"] = time.time()
                    jobs[job_id]["result"] = summary
            except Exception as exc:  # noqa: BLE001
                with jobs_lock:
                    jobs[job_id]["status"] = "error"
                    jobs[job_id]["stage"] = "error"
                    jobs[job_id]["message"] = str(exc)
                    jobs[job_id]["error"] = str(exc)
                    jobs[job_id]["finished_at"] = time.time()

        threading.Thread(target=_worker, daemon=True).start()
        return {"job_id": job_id}

    @app.get("/api/jobs/{job_id}")
    def api_job_status(job_id: str) -> dict[str, Any]:
        with jobs_lock:
            job = jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="Job not found")
            snapshot = dict(job)
        snapshot["elapsed_local_sec"] = round(
            (snapshot["finished_at"] or time.time()) - snapshot["created_at"], 1
        )
        return snapshot

    def _get_done_result(job_id: str) -> dict[str, Any]:
        with jobs_lock:
            job = jobs.get(job_id)
        if job is None or job.get("status") != "done" or not job.get("result"):
            raise HTTPException(status_code=404, detail="Completed job not found")
        return job["result"]

    @app.get("/api/jobs/{job_id}/original")
    def api_job_original(job_id: str) -> FileResponse:
        res = _get_done_result(job_id)
        orig = res.get("original_path")
        if not orig or not Path(orig).exists():
            raise HTTPException(status_code=404, detail="Original image not found")
        return FileResponse(orig)

    @app.get("/api/jobs/{job_id}/layer/{filename}")
    def api_job_layer(job_id: str, filename: str) -> FileResponse:
        if "/" in filename or "\\" in filename or ".." in filename:
            raise HTTPException(status_code=400, detail="Invalid layer filename")
        res = _get_done_result(job_id)
        layers_dir = res.get("layers_dir")
        if not layers_dir:
            raise HTTPException(status_code=404, detail="Layers directory not found")
        target = (Path(layers_dir) / filename).resolve()
        if target.parent != Path(layers_dir).resolve() or not target.exists():
            raise HTTPException(status_code=404, detail="Layer image not found")
        return FileResponse(target, media_type="image/png")

    @app.get("/api/jobs/{job_id}/download/{kind}")
    def api_job_download(job_id: str, kind: str) -> FileResponse:
        res = _get_done_result(job_id)
        key_map = {
            "psd": "psd_path",
            "psd_2k": "psd_2k_path",
            "psd_4k": "psd_4k_path",
            "primary_psd": "primary_psd_path",
            "depth_psd": "depth_psd_path",
            "zip": "zip_path",
            "zip_2k": "zip_2k_path",
            "zip_4k": "zip_4k_path",
            "grid": "grid_path",
        }
        if kind not in key_map:
            raise HTTPException(status_code=400, detail=f"Unknown download kind: {kind}")
        file_path = res.get(key_map[kind])
        if not file_path or not Path(file_path).exists():
            raise HTTPException(status_code=404, detail=f"Artifact '{kind}' not available")
        p = Path(file_path)
        return FileResponse(p, filename=p.name)

    @app.post("/api/jobs/{job_id}/open-folder")
    def api_open_folder(job_id: str) -> dict[str, Any]:
        res = _get_done_result(job_id)
        out_dir = Path(res["output_dir"])
        if not out_dir.exists():
            raise HTTPException(status_code=404, detail="Output folder not found")
        opened = _open_path_in_os(out_dir)
        return {"opened": opened, "path": str(out_dir)}

    return app
