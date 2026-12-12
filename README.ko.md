# see-through-modal

**[See-through](https://github.com/shitagaki-lab/see-through) (SIGGRAPH 2026) 애니메 캐릭터 자동 파츠 분리를 [Modal](https://modal.com) GPU 클라우드에서 가장 쉽게 실행할 수 있는 비공개 로컬 Web UI & 1줄 CLI 도구입니다.**

24GB+ 로컬 GPU, 복잡한 CUDA/PyTorch 설치, 공개 URL 무단 과금 걱정 없이 **유휴 비용 `$0`**으로 PSD와 투명 PNG 파츠를 뽑을 수 있습니다.

[English README](./README.md)

---

## 주요 특징

- **Modal 공식 OAuth 1회 로그인 (100% 본인 전용)** — `see-through-modal login`으로 Modal 공식 브라우저 로그인을 한 번만 하면 끝납니다. **클라우드에 공개 HTTP URL이 아예 생기지 않으며**, 로컬 Web UI(`http://127.0.0.1:8765`)가 본인 Modal OAuth 세션의 암호화 RPC로만 GPU 워커를 호출합니다.
- **완벽한 `$0` 유휴 비용 (Scale-to-Zero)** — 클라우드에 웹 서버(CPU 컨테이너)조차 띄우지 않습니다. "파츠 분리 시작"을 누른 30~60초 동안만 L40S GPU가 켜지고, 작업이 끝나면 자동 종료됩니다.
- **HuggingFace 가중치 영구 캐싱** — 최초 1회만 `see-through-cache` Modal Volume에 가중치(~10GB, 무료 티어 1 TiB/월 이내)를 받아두고, 두 번째 실행부터는 빠르게 추론합니다.
- **브라우저 인터랙티브 레이어 뷰어** — 포토샵이나 Live2D Cubism을 열기 전에, 브라우저 체커보드 위에서 분리된 16~23개 파츠를 개별 켜기/끄기 및 **단독(Solo)** 보기로 즉시 검수할 수 있습니다.
- **선택형 2K 애니메 업스케일** — 토글 하나만 켜면 Modal GPU에서 `RealESRGAN_x4plus_anime_6B`(검은 테두리 할로 방지 적용)로 모든 투명 PNG를 2K로 함께 업스케일합니다.

---

## 실제 과금 및 Scale-to-Zero 동작 방식

| 상태 | 클라우드 CPU 컨테이너 | 클라우드 GPU 컨테이너 | 비용 |
|---|---|---|---|
| **평상시 (미사용)** | **0개** (웹 UI는 내 PC 로컬 실행) | **0개** (자동 종료) | **`$0`** |
| **웹 UI 열기 / 레이어 미리보기** | **0개** | **0개** | **`$0`** |
| **일러스트 1장 분리 (캐시 완료 후)** | **0개** | L40S 1개 × 약 35~60초 | **장당 약 $0.02 ~ $0.05** |

> Modal 무료 Starter 플랜은 **매달 $30 무료 크레딧**을 제공하므로, 일반적인 개인 작업량이라면 사실상 무료로 수백 장을 분리할 수 있습니다.

---

## 3분 빠른 시작

### 사전 준비
- Python 3.10 이상
- 무료 [Modal 계정](https://modal.com)

### 1. 설치

```bash
git clone https://github.com/JunnnnyWon/see-through-modal
cd see-through-modal
pip install -e .
```

### 2. Modal 공식 OAuth 로그인 (최초 1회)

```bash
see-through-modal login
```

브라우저에 Modal 공식 로그인 창이 열리며, 승인 클릭만으로 `~/.modal.toml`이 자동 설정됩니다. (Web UI 상단의 **Modal OAuth 로그인** 버튼으로도 동일하게 로그인할 수 있습니다.)

### 3. 비공개 로컬 Web UI 실행

```bash
see-through-modal
```

자동으로 브라우저에 `http://127.0.0.1:8765`가 열립니다:
1. 캐릭터 일러스트(PNG / JPG / WebP)를 드래그 앤 드롭합니다.
2. 프리셋(`Standard 1280px`, `Fast 1024px`, `High Detail`)과 필요 시 **2K 업스케일**을 선택합니다.
3. **파츠 분리 시작**을 누르면 최초 실행 시 본인 Modal 워크스페이스에 비공개 GPU 워커가 자동 배포되고, 완료 즉시 로컬 `./output/<파일명>/` 폴더에 `.psd`와 투명 PNG가 저장됩니다.

---

## CLI 사용법 (단일 파일 & 폴더 일괄 배치)

```bash
# 1) 일러스트 1장 파츠 분리 -> ./output/character/ 폴더에 PSD, 투명 PNG, ZIP, 검수 그리드 저장
see-through-modal run ./character.png

# 2) 폴더 안의 모든 일러스트 일괄 처리
see-through-modal run ./characters_folder/ --out ./results

# 3) 빠른 프리뷰 (저가형 A10G GPU)
see-through-modal run ./character.png --preset fast --gpu a10g

# 4) 고품질 + GPU 2K 애니메 업스케일 동시 실행
see-through-modal run ./character.png --preset high --upscale-2k

# 5) (선택) 모델 가중치만 미리 Modal Volume에 캐싱해두기
see-through-modal warmup

# 6) Modal 로그인 및 배포 상태 확인
see-through-modal status
```

---

## 출력 파일 구성

`character.png` 실행 시 `./output/character/` 폴더에 다음 파일들이 생성됩니다:

```text
output/character/
├── character.psd           # 레이어 분리 PSD (Photoshop / 클립스튜디오 / Live2D Cubism 바로 불러오기)
├── character_depth.psd     # 깊이 맵 PSD (--no-depth로 생략 가능)
├── layers_png/             # 순서 번호가 붙은 전체 캔버스 투명 PNG (00_legwear.png, 01_...)
├── layers_png.zip          # 전체 투명 PNG 일괄 ZIP
├── layers_png_2k/          # (--upscale-2k 사용 시) 알파-세이프 2K 업스케일 PNG
├── layers_png_2k.zip       # (--upscale-2k 사용 시) 2K PNG 일괄 ZIP
├── layers_grid.png         # 전체 파츠를 한눈에 확인하는 체커보드 검수 시트
└── layers_manifest.json    # 레이어 순서, BBox, 실행 옵션 메타데이터
```

---

## 개발 및 테스트

```bash
pip install -e ".[dev]"
pytest
```

---

## 라이선스 및 출처

- 본 레포지토리의 래퍼 코드는 **MIT License** ([LICENSE](./LICENSE))를 따릅니다.
- 핵심 파츠 분리 모델: **[shitagaki-lab/see-through](https://github.com/shitagaki-lab/see-through)** (*Single-image Layer Decomposition for Anime Characters*, SIGGRAPH 2026) — **Apache License 2.0**.
- 실행 시 다운로드되는 개별 AI 모델 가중치는 각 업스트림(HuggingFace / Real-ESRGAN)의 라이선스 정책을 따릅니다.
