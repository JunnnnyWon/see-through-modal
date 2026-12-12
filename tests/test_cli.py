"""Tests for CLI argument parsing and subcommand dispatch."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from see_through_modal.cli import _collect_inputs, build_parser, main


def test_collect_inputs_single_and_dir(tmp_path: Path) -> None:
    p1 = tmp_path / "a.png"
    p2 = tmp_path / "b.jpg"
    p3 = tmp_path / "readme.txt"
    for p in (p1, p2, p3):
        p.write_bytes(b"data")

    assert _collect_inputs(p1) == [p1]
    assert _collect_inputs(tmp_path) == [p1, p2]


def test_parser_run_options() -> None:
    parser = build_parser()
    args = parser.parse_args(
        ["run", "char.png", "--preset", "high", "--gpu", "a100", "--upscale-2k", "--no-depth"]
    )
    assert args.command == "run"
    assert args.preset == "high"
    assert args.gpu == "a100"
    assert args.upscale_2k is True
    assert args.no_depth is True


def test_cli_status_returns_zero(capsys) -> None:
    code = main(["status"])
    assert code == 0
    out = capsys.readouterr().out
    assert "see-through-modal" in out


def test_cli_defaults_to_web_subcommand() -> None:
    with patch("see_through_modal.cli._cmd_web", return_value=0) as mock_web:
        code = main(["--port", "9000", "--no-browser"])
    assert code == 0
    mock_web.assert_called_once()
    ns = mock_web.call_args.args[0]
    assert ns.port == 9000
    assert ns.no_browser is True
