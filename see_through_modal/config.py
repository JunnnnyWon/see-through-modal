"""Configuration presets, GPU profiles, and parameter validation for see-through-modal."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

GpuName = Literal["l40s", "a100", "a10g"]
PresetName = Literal["standard", "fast", "high"]

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


@dataclass(frozen=True)
class Preset:
    name: PresetName
    label: str
    description: str
    resolution: int
    resolution_depth: int
    inference_steps: int


@dataclass(frozen=True)
class GpuProfile:
    key: GpuName
    modal_spec: str
    cls_name: str
    vram_gb: int
    label: str
    note: str


PRESETS: dict[PresetName, Preset] = {
    "standard": Preset(
        name="standard",
        label="Standard (1280px, 30 steps)",
        description="Recommended quality/speed balance (~35-50s on warm L40S).",
        resolution=1280,
        resolution_depth=768,
        inference_steps=30,
    ),
    "fast": Preset(
        name="fast",
        label="Fast Preview (1024px, 20 steps)",
        description="Quicker preview for checking layer separation (~20-30s).",
        resolution=1024,
        resolution_depth=512,
        inference_steps=20,
    ),
    "high": Preset(
        name="high",
        label="High Detail (1280px, 50 steps)",
        description="Finer hair/outfit edges for complex character sheets (~60-80s).",
        resolution=1280,
        resolution_depth=768,
        inference_steps=50,
    ),
}

GPU_PROFILES: dict[GpuName, GpuProfile] = {
    "l40s": GpuProfile(
        key="l40s",
        modal_spec="L40S",
        cls_name="SeeThroughWorker_L40S",
        vram_gb=48,
        label="L40S (48GB) — Recommended",
        note="Best balance of speed, VRAM headroom for 1280px, and price.",
    ),
    "a100": GpuProfile(
        key="a100",
        modal_spec="A100",
        cls_name="SeeThroughWorker_A100",
        vram_gb=80,
        label="A100 (80GB) — Maximum VRAM",
        note="Fastest heavy runs with maximum VRAM headroom.",
    ),
    "a10g": GpuProfile(
        key="a10g",
        modal_spec="A10G",
        cls_name="SeeThroughWorker_A10G",
        vram_gb=24,
        label="A10G (24GB) — Budget (best at 1024px)",
        note="Lowest cost; recommended with Fast preset (1024px) to avoid OOM.",
    ),
}


@dataclass(frozen=True)
class DecomposeOptions:
    resolution: int = 1280
    resolution_depth: int = 768
    inference_steps: int = 30
    gpu: GpuName = "l40s"
    tblr_split: bool = True
    upscale_2k: bool = False
    include_depth_psd: bool = True

    def validate(self) -> DecomposeOptions:
        if not (512 <= self.resolution <= 1536):
            raise ValueError(f"resolution must be between 512 and 1536, got {self.resolution}")
        if not (256 <= self.resolution_depth <= 1024):
            raise ValueError(
                f"resolution_depth must be between 256 and 1024, got {self.resolution_depth}"
            )
        if not (5 <= self.inference_steps <= 100):
            raise ValueError(
                f"inference_steps must be between 5 and 100, got {self.inference_steps}"
            )
        if self.gpu not in GPU_PROFILES:
            raise ValueError(
                f"Unsupported GPU '{self.gpu}'. Choose from: {', '.join(GPU_PROFILES)}"
            )
        return self

    @classmethod
    def from_preset(
        cls,
        preset: PresetName = "standard",
        *,
        gpu: GpuName = "l40s",
        resolution: int | None = None,
        resolution_depth: int | None = None,
        inference_steps: int | None = None,
        tblr_split: bool = True,
        upscale_2k: bool = False,
        include_depth_psd: bool = True,
    ) -> DecomposeOptions:
        if preset not in PRESETS:
            raise ValueError(f"Unknown preset '{preset}'. Choose from: {', '.join(PRESETS)}")
        p = PRESETS[preset]
        return cls(
            resolution=resolution if resolution is not None else p.resolution,
            resolution_depth=resolution_depth
            if resolution_depth is not None
            else p.resolution_depth,
            inference_steps=inference_steps if inference_steps is not None else p.inference_steps,
            gpu=gpu,
            tblr_split=tblr_split,
            upscale_2k=upscale_2k,
            include_depth_psd=include_depth_psd,
        ).validate()
