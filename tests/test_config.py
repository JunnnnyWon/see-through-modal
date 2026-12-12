"""Tests for configuration presets and parameter validation."""

import pytest

from see_through_modal.config import GPU_PROFILES, PRESETS, DecomposeOptions


def test_presets_all_validate() -> None:
    for name in PRESETS:
        opts = DecomposeOptions.from_preset(name)
        assert opts.resolution >= 512
        assert opts.inference_steps >= 5
        assert opts.gpu in GPU_PROFILES


def test_preset_overrides() -> None:
    opts = DecomposeOptions.from_preset(
        "fast", gpu="a100", resolution=1280, inference_steps=40, upscale_2k=True
    )
    assert opts.gpu == "a100"
    assert opts.resolution == 1280
    assert opts.inference_steps == 40
    assert opts.upscale_2k is True


@pytest.mark.parametrize(
    "kwargs",
    [
        {"resolution": 256},
        {"resolution": 4096},
        {"resolution_depth": 128},
        {"inference_steps": 1},
        {"inference_steps": 500},
        {"gpu": "rtx4090"},
    ],
)
def test_invalid_options_raise(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        DecomposeOptions(**kwargs).validate()


def test_unknown_preset_raises() -> None:
    with pytest.raises(ValueError):
        DecomposeOptions.from_preset("ultra")  # type: ignore[arg-type]
