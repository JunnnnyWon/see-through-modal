# see-through-modal

**Run [See-through](https://github.com/shitagaki-lab/see-through) (SIGGRAPH 2026) anime character layer decomposition on [Modal](https://modal.com) GPU cloud — via a private local Web UI or 1-line CLI.**

No local 24GB+ GPU, no CUDA/PyTorch dependency hell, no public URLs, and **`$0` idle cost**.

[한국어 README](./README.ko.md)

---

## Why `see-through-modal`?

- **1-Click Windows Launch (`run_windows.bat`) & Auto-Update** — Download the ZIP, double-click `run_windows.bat`, and start separating character layers in your browser. Launchers automatically check & apply GitHub updates (for both ZIP downloads and `git clone`, preserving `.venv/` and `output/`), and the Web UI also shows a 1-click update button.
- **Modal Official OAuth Login (100% Private)** — Sign in once with Modal's official browser OAuth flow. **Zero public cloud URLs** are ever created — your local Web UI (`http://127.0.0.1:8765`) talks directly to your own Modal workspace over encrypted RPC.
- **`$0` Idle Cost (True Scale-to-Zero)** — No cloud CPU web server is deployed. The L40S GPU spins up **only** during the 30–60 seconds of layer decomposition and shuts down automatically after 15 seconds idle.
- **GPU Memory Snapshots + Persistent Cache** — Model weights (~10 GB) download once via `hf-transfer` into your `see-through-cache` Modal Volume (free within Modal's 1 TiB/month volume tier), and L40S/A100 workers preload LayerDiff3D + Marigold + RealESRGAN into CUDA VRAM with Modal GPU Memory Snapshots for fast cold starts.
- **Interactive Layer Inspector & Live Parameter Guides** — Adjust inference resolution (`512`–`1536px` clamped), sampling steps (`10`–`60` with live step-by-step quality explanations), and optional post-process upscaling (`None` / `2x (2K)` / `4x (4K)`), then inspect every separated part on a checkerboard canvas with visibility toggles & Solo mode.

---

## How Billing & Scale-to-Zero Work

| State | Cloud CPU Containers | Cloud GPU Containers | Cost |
|---|---|---|---|
| **Idle (not running)** | **0** (Web UI runs locally on your PC) | **0** (auto-stopped) | **`$0`** |
| **Browsing Web UI / inspecting layers** | **0** | **0** | **`$0`** |
| **Decomposing 1 illustration (cached)** | **0** | 1 × L40S for ~35–60s | **~$0.02 – $0.05 / image** |

> Modal's free Starter plan includes **$30/month in free compute credits** — enough for hundreds of character decompositions per month at no out-of-pocket cost.

---

## Quickstart

### Requirements
- **Python 3.10+** — [Download Python](https://www.python.org/downloads/) *(on Windows, check **"Add python.exe to PATH"** during setup)*
- A free **[Modal account](https://modal.com)**

---

### Option A — Windows 1-Click (Recommended for Windows Users)

No `git` or command-line knowledge needed:

1. **Download this repository**
   - Click **Code → Download ZIP** on GitHub and extract it anywhere (e.g., `C:\see-through-modal`).
2. **Double-click `run_windows.bat`**
   - On the first run, it automatically detects Python 3.10+, creates `.venv`, installs dependencies, and **automatically opens Modal's official browser OAuth login**.
   - As soon as you approve login in the browser, **`http://127.0.0.1:8765`** opens automatically — already connected!
   - On all future runs, it skips login and opens the Web UI directly.
3. **Drag & drop your illustration → click Run**
   - The first run auto-deploys your private GPU worker and caches weights in Modal.
   - Outputs (`.psd`, transparent PNG ZIP, checkerboard grid) are saved straight to `output\<filename>\` and can be opened with one click.

---

### Option B — macOS 1-Click (`run_mac.command`)

1. Clone this repository (or download & extract the ZIP).
2. Double-click **`run_mac.command`** in Finder.
   - *(If downloaded as a ZIP without execute bits, run `chmod +x run_mac.command` once in Terminal, or Right-click → Open if macOS Gatekeeper prompts.)*
   - First run automatically detects Python 3.10+, installs `.venv`, opens **Modal official browser OAuth**, and launches `http://127.0.0.1:8765` right after. Future runs open the Web UI immediately.

---

### Option C — macOS / Linux / Developer CLI

```bash
# 1. Clone & install
git clone https://github.com/JunnnnyWon/see-through-modal
cd see-through-modal
python3 -m venv .venv
source .venv/bin/activate
pip install -e .

# 2. Authenticate once with Modal official browser OAuth
see-through-modal login

# 3. Launch the private local Web UI (http://127.0.0.1:8765)
see-through-modal
```

*(With [`uv`](https://docs.astral.sh/uv/): `uv run see-through-modal`)*

---

## CLI Usage (Single Image & Batch Folders)

On Windows PowerShell / CMD (inside `.venv`), or macOS / Linux:

```bash
# Single illustration -> saves PSD, transparent PNGs, ZIP, and preview grid to ./output/character/
see-through-modal run ./character.png

# Batch process an entire folder of illustrations
see-through-modal run ./my_characters/ --out ./results

# Fast preview on budget A10G GPU
see-through-modal run ./character.png --preset fast --gpu a10g

# High detail + GPU 2x (2K) or 4x (4K) post-process anime upscale
see-through-modal run ./character.png --preset high --upscale 2x
see-through-modal run ./character.png --preset high --upscale 4x --gpu a100

# Optional: pre-download model weights into Modal Volume ahead of time
see-through-modal warmup

# Check Modal OAuth & deploy status
see-through-modal status

# Check for and apply latest GitHub updates (supports both ZIP & git clone)
see-through-modal update
see-through-modal update --check
```

---

## Output Files

For an input `character.png`, outputs are saved to `output/character/`:

```text
output/character/
├── character.psd           # Base-resolution multi-layered PSD (Photoshop / Clip Studio / Live2D Cubism)
├── character_2k.psd        # (With --upscale 2x) Alpha-safe 2K upscaled multi-layered PSD
├── character_4k.psd        # (With --upscale 4x) Alpha-safe 4K upscaled multi-layered PSD
├── character_depth.psd     # Pseudo-depth layered PSD (omit with --no-depth)
├── layers_png/             # Ordered full-canvas transparent PNGs (00_legwear.png, 01_...)
├── layers_png.zip          # Ready-to-share ZIP of all transparent PNG layers
├── layers_png_2k/          # (With --upscale 2x) Alpha-safe 2K RealESRGAN Anime PNGs
├── layers_png_2k.zip       # (With --upscale 2x) ZIP of 2K transparent PNGs
├── layers_png_4k/          # (With --upscale 4x) Alpha-safe 4K RealESRGAN Anime PNGs
├── layers_png_4k.zip       # (With --upscale 4x) ZIP of 4K transparent PNGs
├── layers_grid.png         # Checkerboard contact sheet of all separated parts
└── layers_manifest.json    # Layer order, bounding boxes, and run metadata
```

---

## GPU & Preset Reference

| Preset | Resolution | Depth Res | Steps | Typical Warm Time (L40S) |
|---|---|---|---|---|
| `standard` *(default)* | 1280 | 768 | 30 | ~35–50s |
| `fast` | 1024 | 512 | 20 | ~20–30s |
| `high` | 1280 | 768 | 50 | ~60–80s |

| GPU | VRAM | Recommendation |
|---|---|---|
| `l40s` *(default)* | 48 GB | Best balance of speed, 1280px stability, and cost |
| `a100` | 80 GB | Maximum VRAM headroom |
| `a10g` | 24 GB | Budget option — recommended with `--preset fast` (1024px) |

---

## Troubleshooting

- **"Python 3.10 or newer was not found" on Windows:** Install Python 3.10+ from [python.org](https://www.python.org/downloads/) and make sure **"Add python.exe to PATH"** is checked, then double-click `run_windows.bat` again.
- **First run takes ~3–4 minutes:** Completely normal! The first run builds your private Modal image and downloads See-through weights (~10 GB) into your `see-through-cache` Modal Volume. Every run after that loads from cache in ~35–60s.
- **Check if any GPU is still running:** Run `modal container list` (or check your [Modal dashboard](https://modal.com/apps)). All GPU workers automatically stop after 15s of inactivity.

---

## Development & Tests

```bash
pip install -e ".[dev]"
pytest
ruff check see_through_modal tests
```

---

## License & Credits

- Wrapper code in this repository is licensed under the **MIT License** ([LICENSE](./LICENSE)).
- Core layer decomposition model: **[shitagaki-lab/see-through](https://github.com/shitagaki-lab/see-through)** (*Single-image Layer Decomposition for Anime Characters*, SIGGRAPH 2026), licensed under the **Apache License 2.0**.
- Model checkpoints downloaded at runtime are governed by their respective upstream HuggingFace / Real-ESRGAN licenses.
