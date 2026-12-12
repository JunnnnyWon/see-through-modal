# see-through-modal

**[See-through](https://github.com/shitagaki-lab/see-through) (SIGGRAPH 2026) 애니메 캐릭터 자동 파츠 분리를 [Modal](https://modal.com) GPU 클라우드에서 누구나 3분 만에 실행할 수 있는 비공개 로컬 Web UI & 1줄 CLI 도구입니다.**

24GB+ 로컬 GPU, 복잡한 CUDA/PyTorch 설치, 공개 URL 무단 과금 걱정 없이 **유휴 비용 `$0`**으로 PSD와 투명 PNG 파츠를 추출할 수 있습니다.

[English README](./README.md)

---

## 주요 특징

- **윈도우 원클릭 실행 (`run_windows.bat`) & 자동 업데이트** — `git`이나 터미널 명령어를 몰라도 GitHub ZIP을 풀고 **`run_windows.bat` 더블클릭 한 번**으로 자동 설치·최신 버전 자동 업데이트·브라우저 Web UI 실행이 끝납니다. (Web UI 상단 원클릭 업데이트 버튼 및 `see-through-modal update` CLI도 지원)
- **Modal 공식 OAuth 1회 로그인 (100% 본인 전용)** — 별도 토큰 복사 없이 Modal 공식 브라우저 로그인 한 번으로 연결됩니다. **클라우드에 공개 HTTP URL이 아예 생기지 않으며**, 로컬 Web UI(`http://127.0.0.1:8765`)가 본인 Modal 세션의 암호화 RPC로만 GPU 워커를 호출합니다.
- **완벽한 `$0` 유휴 비용 (Scale-to-Zero)** — 클라우드에 CPU 웹 서버조차 띄우지 않습니다. "파츠 분리 시작"을 누른 30~60초 동안만 L40S GPU가 켜지고, 작업이 끝나면 15초 뒤 자동 종료됩니다.
- **GPU 메모리 스냅샷 + 고속 가중치 캐싱** — 최초 1회만 `hf-transfer`로 `see-through-cache` 볼륨(월 1 TiB 무료)에 가중치를 캐싱하고, L40S/A100 워커는 LayerDiff3D·Marigold·RealESRGAN을 CUDA VRAM에 상주시킨 채 Modal GPU Memory Snapshot으로 복원해 콜드스타트를 단축합니다.
- **브라우저 인터랙티브 레이어 뷰어 & 실시간 파라미터 가이드** — 웹 UI에서 추론 해상도(`512`~`1536px` 최대치 자동 보호), 스텝 수(`10`~`60` 구간별 실시간 품질 설명 카드), 후처리 업스케일링(`사용 안 함` / `2x (2K)` / `4x (4K)`)을 자유롭게 선택하고, 분리된 16~23개 파츠를 체커보드 위에서 켜고 끄거나 **단독(Solo)** 보기로 즉시 검수할 수 있습니다.

---

## 실제 과금 및 Scale-to-Zero 동작 방식

| 상태 | 클라우드 CPU 컨테이너 | 클라우드 GPU 컨테이너 | 비용 |
|---|---|---|---|
| **평상시 (미사용)** | **0개** (웹 UI는 내 PC 로컬 실행) | **0개** (자동 종료) | **`$0`** |
| **웹 UI 열기 / 레이어 미리보기** | **0개** | **0개** | **`$0`** |
| **일러스트 1장 분리 (캐시 완료 후)** | **0개** | L40S 1개 × 약 35~60초 | **장당 약 $0.02 ~ $0.05** |

> Modal 무료 Starter 플랜은 **매달 $30 무료 크레딧**을 제공하므로, 일반적인 개인 작업량이라면 사실상 무료로 수백 장을 분리할 수 있습니다.

---

## 빠른 시작 가이드

### 사전 준비
- **Python 3.10 이상** — [Python 공식 다운로드](https://www.python.org/downloads/) *(윈도우 설치 화면 맨 아래 **"Add python.exe to PATH"** 체크 권장)*
- 무료 **[Modal 계정](https://modal.com)**

---

### 방법 A — Windows 원클릭 실행 (윈도우 사용자 추천, 터미널 불필요)

`git`이나 PowerShell 명령어를 입력할 필요가 없습니다:

1. **레포지토리 다운로드**
   - GitHub 상단의 **Code → Download ZIP**을 눌러 다운로드한 뒤 원하는 폴더(예: `C:\see-through-modal`)에 압축을 풉니다.
2. **`run_windows.bat` 더블클릭**
   - 최초 실행 시 Python 3.10+ 자동 감지 → `.venv` 설치 → **Modal 공식 브라우저 OAuth 로그인 창이 자동으로 열립니다.**
   - 브라우저에서 승인만 누르면 `%USERPROFILE%\.modal.toml`이 자동 저장되고, **곧바로 로컬 Web UI(`http://127.0.0.1:8765`)가 자동으로 열립니다.**
   - 이미 로그인해 둔 상태라면 다음 실행부터는 로그인 과정 없이 **바로 Web UI가 열립니다.**
3. **일러스트 드래그 & 드롭 → 파츠 분리 시작**
   - 최초 1회 실행 시 본인 Modal 워크스페이스에 비공개 GPU 워커가 자동 배포되고 모델 가중치가 캐싱됩니다.
   - 완료 즉시 `output\<파일명>\` 폴더에 `.psd`, 투명 PNG ZIP, 검수 그리드가 저장되며, 웹 화면의 **출력 폴더 열기** 버튼으로 탐색기를 바로 열 수 있습니다.

---

### 방법 B — macOS 원클릭 실행 (`run_mac.command`)

1. 레포지토리를 클론하거나 ZIP 압축을 풉니다.
2. Finder에서 **`run_mac.command`**를 더블클릭합니다.
   - *(ZIP으로 받아 실행 권한이 없다면 터미널에서 `chmod +x run_mac.command`를 1회 실행하고, macOS 보안 경고가 뜨면 우클릭 → 열기를 선택하세요.)*
   - 최초 실행 시 Python 3.10+ 자동 감지 → `.venv` 설치 → **Modal 공식 브라우저 OAuth 로그인** → 완료 즉시 로컬 Web UI(`http://127.0.0.1:8765`)가 열리며, 다음 실행부터는 바로 Web UI가 열립니다.

---

### 방법 C — macOS / Linux / 개발자 CLI 설치

```bash
# 1. 클론 및 설치
git clone https://github.com/JunnnnyWon/see-through-modal
cd see-through-modal
python3 -m venv .venv
source .venv/bin/activate
pip install -e .

# 2. Modal 공식 브라우저 OAuth 로그인 (최초 1회)
see-through-modal login

# 3. 비공개 로컬 Web UI 실행 (http://127.0.0.1:8765)
see-through-modal
```

*([`uv`](https://docs.astral.sh/uv/) 사용 시: `uv run see-through-modal`)*

---

## CLI 사용법 (단일 이미지 & 폴더 일괄 배치)

```bash
# 1) 일러스트 1장 파츠 분리 -> ./output/character/ 폴더에 PSD, 투명 PNG, ZIP, 검수 그리드 저장
see-through-modal run ./character.png

# 2) 폴더 안의 모든 일러스트 일괄 처리
see-through-modal run ./characters_folder/ --out ./results

# 3) 빠른 프리뷰 (저가형 A10G GPU)
see-through-modal run ./character.png --preset fast --gpu a10g

# 4) 고품질 + 후처리 2x (2K) 또는 4x (4K) 애니메 업스케일 선택
see-through-modal run ./character.png --preset high --upscale 2x
see-through-modal run ./character.png --preset high --upscale 4x --gpu a100

# 5) (선택) 모델 가중치만 미리 Modal Volume에 캐싱해두기
see-through-modal warmup

# 6) Modal 로그인 및 배포 상태 확인
see-through-modal status

# 7) GitHub 최신 버전 확인 및 자동 업데이트 (ZIP/git clone 모두 지원)
see-through-modal update
see-through-modal update --check
```

---

## 출력 파일 구성

`character.png` 실행 시 `output/character/` 폴더에 다음 파일들이 자동 저장됩니다:

```text
output/character/
├── character.psd           # 원본 해상도 레이어 분리 PSD (Photoshop / 클립스튜디오 / Live2D Cubism)
├── character_2k.psd        # (2x 업스케일 시) 알파-세이프 2K 업스케일 멀티레이어 PSD
├── character_4k.psd        # (4x 업스케일 시) 알파-세이프 4K 업스케일 멀티레이어 PSD
├── character_depth.psd     # 깊이 맵 PSD (--no-depth로 생략 가능)
├── layers_png/             # 순서 번호가 붙은 전체 캔버스 투명 PNG (00_legwear.png, 01_...)
├── layers_png.zip          # 전체 투명 PNG 일괄 ZIP
├── layers_png_2k/          # (2x 업스케일 시) 알파-세이프 2K 업스케일 PNG
├── layers_png_2k.zip       # (2x 업스케일 시) 2K PNG 일괄 ZIP
├── layers_png_4k/          # (4x 업스케일 시) 알파-세이프 4K 업스케일 PNG
├── layers_png_4k.zip       # (4x 업스케일 시) 4K PNG 일괄 ZIP
├── layers_grid.png         # 전체 파츠를 한눈에 확인하는 체커보드 검수 시트
└── layers_manifest.json    # 레이어 순서, BBox, 실행 옵션 메타데이터
```

---

## GPU & 프리셋 안내

| 프리셋 | 해상도 | Depth 해상도 | 스텝 | 예상 소요 시간 (캐시 후 L40S) |
|---|---|---|---|---|
| `standard` *(기본값)* | 1280 | 768 | 30 | 약 35~50초 |
| `fast` | 1024 | 512 | 20 | 약 20~30초 |
| `high` | 1280 | 768 | 50 | 약 60~80초 |

| GPU | VRAM | 권장 용도 |
|---|---|---|
| `l40s` *(기본값)* | 48 GB | 1280px 안정성·속도·비용 밸런스 최적 |
| `a100` | 80 GB | 최대 VRAM 여유 |
| `a10g` | 24 GB | 절약 모드 (`--preset fast`, 1024px 권장) |

---

## 자주 묻는 질문 / 문제 해결

- **윈도우에서 "Python 3.10 or newer was not found" 오류:** [python.org](https://www.python.org/downloads/)에서 Python 3.10 이상을 설치(설치 시 **"Add python.exe to PATH"** 체크)한 뒤 `run_windows.bat`을 다시 더블클릭하세요.
- **첫 번째 실행이 3~4분 걸려요:** 정상입니다! 최초 1회 실행 시 Modal 컨테이너 이미지 빌드와 See-through 모델 가중치(~10GB)를 `see-through-cache` 볼륨에 저장하기 때문입니다. 두 번째 실행부터는 약 35~60초 내에 끝납니다.
- **GPU가 계속 켜져 있는지 확인하고 싶어요:** 터미널에서 `modal container list`를 입력하거나 [Modal 대시보드](https://modal.com/apps)에서 확인할 수 있습니다. 모든 GPU 워커는 15초 무응답 시 자동으로 완전 종료됩니다.

---

## 개발 및 테스트

```bash
pip install -e ".[dev]"
pytest
ruff check see_through_modal tests
```

---

## 라이선스 및 출처

- 본 레포지토리의 래퍼 코드는 **MIT License** ([LICENSE](./LICENSE))를 따릅니다.
- 핵심 파츠 분리 모델: **[shitagaki-lab/see-through](https://github.com/shitagaki-lab/see-through)** (*Single-image Layer Decomposition for Anime Characters*, SIGGRAPH 2026) — **Apache License 2.0**.
- 실행 시 다운로드되는 개별 AI 모델 가중치는 각 업스트림(HuggingFace / Real-ESRGAN)의 라이선스 정책을 따릅니다.
