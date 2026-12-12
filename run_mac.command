#!/usr/bin/env bash
set -u

cd "$(dirname "$0")" || exit 1

export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8
export SEE_THROUGH_LAUNCHER_ACTIVE=1
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"

echo "=================================================="
echo "  See-through Modal - Private Local Web UI (macOS)"
echo "=================================================="
echo

# Detect Python 3.10+ (checking Homebrew & standard paths)
PY_BIN=""
for candidate in python3.13 python3.12 python3.11 python3.10 python3; do
    if command -v "$candidate" >/dev/null 2>&1; then
        if "$candidate" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >/dev/null 2>&1; then
            PY_BIN="$(command -v "$candidate")"
            break
        fi
    fi
done

if [ -z "$PY_BIN" ]; then
    echo "[ERROR] Python 3.10 or newer was not found on this Mac."
    echo
    echo "Please install Python 3.10+ from:"
    echo "  https://www.python.org/downloads/macos/"
    echo "  (or with Homebrew: brew install python@3.12)"
    echo
    read -r -p "Press Enter to close..."
    exit 1
fi

if [ ! -x ".venv/bin/python" ]; then
    echo "[1/2] Creating local virtual environment (.venv) with $PY_BIN..."
    if ! "$PY_BIN" -m venv .venv; then
        echo "[ERROR] Failed to create .venv."
        read -r -p "Press Enter to close..."
        exit 1
    fi
    echo "[2/2] Installing see-through-modal dependencies (first time only)..."
    ".venv/bin/python" -m pip install --upgrade pip >/dev/null
    if ! ".venv/bin/python" -m pip install -e .; then
        echo "[ERROR] Failed to install dependencies."
        read -r -p "Press Enter to close..."
        exit 1
    fi
    echo
    echo "Setup complete!"
    echo
fi

# Auto-update from GitHub (skips quietly if offline or SEE_THROUGH_MODAL_NO_UPDATE=1)
".venv/bin/python" -m see_through_modal update --quiet

# Check if already logged into Modal; if not, automatically launch official Modal OAuth in browser first
if ! ".venv/bin/python" -c "from see_through_modal.client import get_modal_auth_status; raise SystemExit(0 if get_modal_auth_status()['authenticated'] else 1)" >/dev/null 2>&1; then
    echo "[Modal OAuth] First-time Modal sign-in detected."
    echo "Opening Modal official login page in your browser..."
    echo "Please approve access in the browser; Web UI will open automatically right after."
    echo
    if ! ".venv/bin/python" -m modal token new; then
        echo
        echo "[WARN] Modal login was cancelled or did not finish."
        echo "You can still sign in using the \"Modal OAuth Login\" button inside the Web UI."
        echo
    else
        echo
        echo "Modal OAuth sign-in complete! Opening Web UI..."
        echo
    fi
fi

while true; do
    echo "Starting private local Web UI at http://127.0.0.1:8765 ..."
    echo "(Close this window or press Ctrl+C to stop.)"
    echo
    ".venv/bin/python" -m see_through_modal
    STATUS=$?
    if [ "$STATUS" -eq 75 ]; then
        echo
        echo "[Update] Restarting Web UI with the latest version..."
        echo
        export SEE_THROUGH_NO_AUTO_BROWSER=1
        continue
    fi
    if [ "$STATUS" -ne 0 ]; then
        echo
        echo "[ERROR] see-through-modal exited unexpectedly (code $STATUS)."
        read -r -p "Press Enter to close..."
        exit "$STATUS"
    fi
    break
done
