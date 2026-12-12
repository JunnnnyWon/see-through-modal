@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion
cd /d "%~dp0"

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "SEE_THROUGH_LAUNCHER_ACTIVE=1"

echo ==================================================
echo   See-through Modal - Private Local Web UI
echo ==================================================
echo.

:: Detect Python 3.10+ via py launcher first, then PATH python
set "PY_CMD="
where py >nul 2>&1
if %errorlevel%==0 (
    py -3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
    if !errorlevel!==0 set "PY_CMD=py -3"
)

if "%PY_CMD%"=="" (
    where python >nul 2>&1
    if !errorlevel!==0 (
        python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
        if !errorlevel!==0 set "PY_CMD=python"
    )
)

if "%PY_CMD%"=="" (
    echo [ERROR] Python 3.10 or newer was not found on this PC.
    echo.
    echo Please install Python 3.10+ from:
    echo   https://www.python.org/downloads/
    echo ^(Check "Add python.exe to PATH" during installation.^)
    echo.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/2] Creating local virtual environment ^(.venv^)...
    %PY_CMD% -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create .venv.
        pause
        exit /b 1
    )
    echo [2/2] Installing see-through-modal dependencies ^(first time only^)...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip >nul
    ".venv\Scripts\python.exe" -m pip install -e .
    if errorlevel 1 (
        echo [ERROR] Failed to install dependencies.
        pause
        exit /b 1
    )
    echo.
    echo Setup complete!
    echo.
)

:: Auto-update from GitHub (skips quietly if offline or SEE_THROUGH_MODAL_NO_UPDATE=1)
".venv\Scripts\python.exe" -m see_through_modal update --quiet
if exist "run_windows.bat.new" (
    echo [Update] Launcher updated. Reloading run_windows.bat...
    move /y "run_windows.bat.new" "run_windows.bat" >nul
    call "run_windows.bat"
    exit /b !errorlevel!
)

:: Check if already logged into Modal; if not, automatically launch official Modal OAuth in browser first
".venv\Scripts\python.exe" -c "from see_through_modal.client import get_modal_auth_status; raise SystemExit(0 if get_modal_auth_status()['authenticated'] else 1)" >nul 2>&1
if errorlevel 1 (
    echo [Modal OAuth] First-time Modal sign-in detected.
    echo Opening Modal official login page in your browser...
    echo Please approve access in the browser; Web UI will open automatically right after.
    echo.
    ".venv\Scripts\python.exe" -m modal token new
    if errorlevel 1 (
        echo.
        echo [WARN] Modal login was cancelled or did not finish.
        echo You can still sign in using the "Modal OAuth Login" button inside the Web UI.
        echo.
    ) else (
        echo.
        echo Modal OAuth sign-in complete! Opening Web UI...
        echo.
    )
)

:run_ui
echo Starting private local Web UI at http://127.0.0.1:8765 ...
echo ^(Close this window or press Ctrl+C to stop.^)
echo.
".venv\Scripts\python.exe" -m see_through_modal
set "EXIT_CODE=!errorlevel!"
if "!EXIT_CODE!"=="75" (
    echo.
    echo [Update] Restarting Web UI with the latest version...
    echo.
    set "SEE_THROUGH_NO_AUTO_BROWSER=1"
    if exist "run_windows.bat.new" (
        move /y "run_windows.bat.new" "run_windows.bat" >nul
        call "run_windows.bat"
        exit /b !errorlevel!
    )
    goto run_ui
)
if not "!EXIT_CODE!"=="0" (
    echo.
    echo [ERROR] see-through-modal exited unexpectedly ^(code !EXIT_CODE!^).
    pause
    exit /b !EXIT_CODE!
)
