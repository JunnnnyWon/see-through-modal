# see-through-modal

**Run [See-through](https://github.com/shitagaki-lab/see-through) (SIGGRAPH 2026) anime character layer decomposition on [Modal](https://modal.com) GPU cloud — via a private local Web UI or 1-line CLI.**

No local 24GB+ GPU, no CUDA/PyTorch dependency hell, no public URLs, and **`$0` idle cost**.

[한국어 README](./README.ko.md)

---

## Why `see-through-modal`?

- **1-click Modal OAuth login (Private by default)** — Authenticate once with Modal's official browser OAuth (`see-through-modal login` / `modal setup`). **Zero public cloud URLs** are ever created — your local Web UI (`http://127.0.0.1:8765`) talks directly to your private Modal workspace over encrypted Modal RPC.
- **`$0` idle cost (True Scale-to-Zero)** — No cloud CPU web server is deployed at all. The L40S GPU container spins up **only** when you click Run, processes your illustration in ~30–60s, and shuts down automatically after 60s idle.
- **Persistent HuggingFace cache** — Model weights (~10 GB) download once into your `see-through-cache` Modal Volume (free within Modal's 1 TiB/mo volume tier) and load in seconds on every run after.
- **Interactive Layer Inspector** — Preview every separated part (`hair`, `face`, `irides-l/r`, `eyelash-l/r`, `topwear`, `bottomwear`, etc.) on a checkerboard canvas with visibility toggles & Solo mode before opening Photoshop / Clip Studio Paint / Live2D Cubism.
- **Optional 2K Anime Upscale** — Toggle `RealESRGAN_x4plus_anime_6B` (alpha-safe color bleeding, zero black halos) right on the Modal GPU in ~3 seconds.

---

## How Billing & Scale-to-Zero Work

| State | Cloud CPU Containers | Cloud GPU Containers | Cost |
|---|---|---|---|
| **Idle (not running)** | **0** (Web UI runs locally on your PC) | **0** (auto-stopped) | **`$0`** |
| **Browsing Web UI / inspecting layers** | **0** | **0** | **`$0`** |
| **Decomposing 1 illustration (warm cache)** | **0** | 1 × L40S for ~35–60s | **~$0.02 – $0.05 / image** |

> Modal provides **$30/month in free compute credits** on the Starter plan — enough for hundreds of character decompositions per month at no out-of-pocket cost.

---

## 3-Minute Quickstart

### Requirements
- Python 3.10+
- A free [Modal account](https://modal.com)

### 1. Install

```bash
git clone https://github.com/JunnnnyWon/see-through-modal
cd see-through-modal
pip install -e .
```

*(Or with [`uv`](https://docs.astral.sh/uv/): `uv tool install .`)*

### 2. Sign in with Modal Official OAuth (once)

```bash
see-through-modal login
```

This opens Modal's official browser OAuth login page and saves your credentials to `~/.modal.toml` automatically. You can also click **Modal OAuth Login** directly inside the Web UI.

### 3. Launch the Private Local Web UI

```bash
see-through-modal
```

Your browser opens `http://127.0.0.1:8765`:
1. Drag & drop an anime character illustration (PNG / JPG / WebP).
2. Choose a preset (`Standard 1280px`, `Fast 1024px`, or `High Detail`) and optional **2K Anime Upscale**.
3. Click **Run on Modal GPU** — the first run auto-deploys your private GPU worker and caches weights into `see-through-cache`.
4. Inspect individual layers right in the browser, then open your local `./output/<name>/` folder for the `.psd` and transparent PNG layers!

---

## CLI Usage (Single Image & Batch Folders)

```bash
# Single illustration -> saves PSD, transparent PNGs, ZIP, and preview grid to ./output/character/
see-through-modal run ./character.png

# Batch process an entire folder of illustrations
see-through-modal run ./my_characters/ --out ./results

# Fast preview on budget A10G GPU
see-through-modal run ./character.png --preset fast --gpu a10g

# High detail + GPU 2K anime upscale on L40S
see-through-modal run ./character.png --preset high --upscale-2k

# Optional: pre-download model weights into Modal Volume ahead of time
see-through-modal warmup

# Check Modal auth & deploy status
see-through-modal status
```

---

## Output Files

For an input `character.png`, outputs are saved to `./output/character/`:

```text
output/character/
├── character.psd           # Multi-layered PSD (Photoshop / Clip Studio / Live2D Cubism ready)
├── character_depth.psd     # Pseudo-depth layered PSD (omit with --no-depth)
├── layers_png/             # Ordered full-canvas transparent PNGs (00_legwear.png, 01_...)
├── layers_png.zip          # Ready-to-share ZIP of all transparent PNG layers
├── layers_png_2k/          # (Optional, --upscale-2k) Alpha-safe 2K RealESRGAN Anime PNGs
├── layers_png_2k.zip       # (Optional, --upscale-2k) ZIP of 2K transparent PNGs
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

## Development & Tests

```bash
pip install -e ".[dev]"
pytest
```

---

## License & Credits

- Wrapper code in this repository is licensed under the **MIT License** ([LICENSE](./LICENSE)).
- Core layer decomposition model: **[shitagaki-lab/see-through](https://github.com/shitagaki-lab/see-through)** (*Single-image Layer Decomposition for Anime Characters*, SIGGRAPH 2026), licensed under the **Apache License 2.0**.
- Model checkpoints downloaded at runtime are subject to their respective upstream HuggingFace / Real-ESRGAN licenses.
