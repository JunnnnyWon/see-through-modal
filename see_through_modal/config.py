"""Configuration presets, GPU profiles, upscale modes, and parameter validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

GpuName = Literal["l40s", "a100", "a10g"]
PresetName = Literal["standard", "fast", "high"]
UpscaleMode = Literal["none", "2x", "4x"]

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

MIN_RESOLUTION = 512
MAX_RESOLUTION = 1536
RECOMMENDED_MAX_RESOLUTION = 1280
MIN_DEPTH_RESOLUTION = 256
MAX_DEPTH_RESOLUTION = 1024
MIN_STEPS = 10
MAX_STEPS = 60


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


@dataclass(frozen=True)
class UpscaleProfile:
    key: UpscaleMode
    label: str
    description: str


@dataclass(frozen=True)
class StepGuide:
    min_steps: int
    max_steps: int
    badge: str
    title: str
    description: str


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
        description="Finer hair/outfit edges and occluded-region inpainting (~60-80s).",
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
        label="L40S (48GB) — 권장",
        note="1280px 파츠 분리와 업스케일에 가장 균형 잡힌 속도와 비용.",
    ),
    "a100": GpuProfile(
        key="a100",
        modal_spec="A100",
        cls_name="SeeThroughWorker_A100",
        vram_gb=80,
        label="A100 (80GB) — 최대 VRAM",
        note="1280~1536px 고해상도 및 4x 업스케일 시 가장 넉넉한 VRAM.",
    ),
    "a10g": GpuProfile(
        key="a10g",
        modal_spec="A10G",
        cls_name="SeeThroughWorker_A10G",
        vram_gb=24,
        label="A10G (24GB) — 절약형 (1024px 권장)",
        note="가장 저렴하지만 VRAM 24GB 제한으로 1024px 이하 실행 권장.",
    ),
}

UPSCALE_PROFILES: dict[UpscaleMode, UpscaleProfile] = {
    "none": UpscaleProfile(
        key="none",
        label="사용 안 함 (원본 분리 해상도)",
        description="See-through 기본 분리 해상도 그대로 출력합니다. 가장 빠릅니다.",
    ),
    "2x": UpscaleProfile(
        key="2x",
        label="2x 애니메 업스케일 (2K PSD + PNG, 권장)",
        description="RealESRGAN_x4plus_anime_6B 4x 추론 후 Lanczos 2x 슈퍼샘플링으로 2K 멀티레이어 PSD와 투명 PNG를 함께 생성합니다.",
    ),
    "4x": UpscaleProfile(
        key="4x",
        label="4x 초고해상도 업스케일 (4K PSD + PNG)",
        description="RealESRGAN_x4plus_anime_6B 4배 원본 그대로 4K 멀티레이어 PSD와 투명 PNG를 생성합니다 (예: 1280→5120px, 용량이 큽니다).",
    ),
}

STEP_GUIDES: tuple[StepGuide, ...] = (
    StepGuide(
        min_steps=10,
        max_steps=20,
        badge="빠름 · 프리뷰",
        title="구도 및 분리 여부 빠른 확인 (약 20~30초)",
        description="속도가 가장 빠르지만 앞머리 뒤 피부 복원이나 머리카락 끝 경계가 다소 흐릴 수 있습니다.",
    ),
    StepGuide(
        min_steps=21,
        max_steps=35,
        badge="표준 · 권장",
        title="업스트림 기본 균형 구간 (30 steps 권장, 약 35~50초)",
        description="대부분의 서브컬쳐 일러스트에서 경계 선명도와 가려진 영역 복원 품질이 가장 안정적입니다.",
    ),
    StepGuide(
        min_steps=36,
        max_steps=50,
        badge="고디테일",
        title="복잡한 머리·레이스·장신구 정밀 분리 (50 steps, 약 60~80초)",
        description="파츠 개수가 늘어나는 것은 아니며, 복잡한 경계면의 색 번짐을 줄이고 가려진 부위를 더 정교하게 복원합니다.",
    ),
    StepGuide(
        min_steps=51,
        max_steps=60,
        badge="최대 · 수익 체감",
        title="미세 보정 구간 (50 steps 초과 시 체감 차이 미미)",
        description="50스텝 이후부터는 품질 개선 폭이 매우 작고 GPU 소요 시간과 비용만 증가합니다.",
    ),
)


def normalize_upscale_mode(
    upscale_mode: str | None = None, *, upscale_2k: bool = False
) -> UpscaleMode:
    if upscale_mode is not None:
        key = upscale_mode.strip().lower()
        if key not in UPSCALE_PROFILES:
            raise ValueError(
                f"Unsupported upscale_mode '{upscale_mode}'. "
                f"Choose from: {', '.join(UPSCALE_PROFILES)}"
            )
        return key  # type: ignore[return-value]
    return "2x" if upscale_2k else "none"


@dataclass(frozen=True)
class DecomposeOptions:
    resolution: int = 1280
    resolution_depth: int = 768
    inference_steps: int = 30
    gpu: GpuName = "l40s"
    tblr_split: bool = True
    upscale_mode: UpscaleMode = "none"
    include_depth_psd: bool = True

    @property
    def upscale_2k(self) -> bool:
        return self.upscale_mode == "2x"

    def validate(self) -> DecomposeOptions:
        if not (MIN_RESOLUTION <= self.resolution <= MAX_RESOLUTION):
            raise ValueError(
                f"resolution must be between {MIN_RESOLUTION} and {MAX_RESOLUTION}, "
                f"got {self.resolution}"
            )
        if not (MIN_DEPTH_RESOLUTION <= self.resolution_depth <= MAX_DEPTH_RESOLUTION):
            raise ValueError(
                f"resolution_depth must be between {MIN_DEPTH_RESOLUTION} and "
                f"{MAX_DEPTH_RESOLUTION}, got {self.resolution_depth}"
            )
        if not (MIN_STEPS <= self.inference_steps <= MAX_STEPS):
            raise ValueError(
                f"inference_steps must be between {MIN_STEPS} and {MAX_STEPS}, "
                f"got {self.inference_steps}"
            )
        if self.gpu not in GPU_PROFILES:
            raise ValueError(
                f"Unsupported GPU '{self.gpu}'. Choose from: {', '.join(GPU_PROFILES)}"
            )
        if self.upscale_mode not in UPSCALE_PROFILES:
            raise ValueError(
                f"Unsupported upscale_mode '{self.upscale_mode}'. "
                f"Choose from: {', '.join(UPSCALE_PROFILES)}"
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
        upscale_mode: str | None = None,
        upscale_2k: bool = False,
        include_depth_psd: bool = True,
    ) -> DecomposeOptions:
        if preset not in PRESETS:
            raise ValueError(f"Unknown preset '{preset}'. Choose from: {', '.join(PRESETS)}")
        p = PRESETS[preset]
        resolved_upscale = normalize_upscale_mode(upscale_mode, upscale_2k=upscale_2k)
        return cls(
            resolution=resolution if resolution is not None else p.resolution,
            resolution_depth=resolution_depth
            if resolution_depth is not None
            else p.resolution_depth,
            inference_steps=inference_steps if inference_steps is not None else p.inference_steps,
            gpu=gpu,
            tblr_split=tblr_split,
            upscale_mode=resolved_upscale,
            include_depth_psd=include_depth_psd,
        ).validate()
