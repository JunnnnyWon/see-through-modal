"""Allow running `python -m see_through_modal` directly (used by run_windows.bat)."""

from see_through_modal.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
