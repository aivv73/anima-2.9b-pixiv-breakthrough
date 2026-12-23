---
license: other
license_name: circlestone-labs-non-commercial-license
license_link: LICENSE.md
language:
  - en
base_model:
  - silvermoong/SilvermoonMix-Anima-Evolved
  - Gazingstars123/Anima-2.9B
  - circlestone-labs/Anima
library_name: diffusion-single-file
pipeline_tag: text-to-image
tags:
  - anime
  - pixiv
  - 2d
  - anima
  - anima-gem
  - comfyui
  - forge-neo
  - reforge
  - diffusers
  - flow-matching
  - diffusion-nft
  - riemannion
  - lora
---

# Anima-Gem-2.9B (`v3`, `v2` & `v1.1`)

[![Civitai](https://img.shields.io/badge/Civitai-Anima--Gem--2.9B-1971c2?style=flat-square)](https://civitai.com/models/3086582) [![Discord](https://img.shields.io/badge/Discord-RU%20Community-5865F2?style=flat-square&logo=discord&logoColor=white)](https://discord.gg/cHmzfB8mkN) [![Boosty](https://img.shields.io/badge/Support%20GPU%20Training-Boosty-f15f2c?style=flat-square)](https://boosty.to/aivv73)

> **NEW — Looking for the 52-layer `Qwen3.5-4B` flagship?** Check out **[`aivv73/Anima-Gem-3.8B`](https://huggingface.co/aivv73/Anima-Gem-3.8B)** — our new all-in-one single-file (`8.81 GB`) `Anima-3.8B` release with `Qwen3.5-4B` + embedded Semantic Connector v2, winning **`15W / 6T / 3L (+0.242)`** vs. `DeltaMix V6_clean` and **`7W / 3T / 2L (+0.195)`** vs. `Anima-Gem-2.9B v3`!

**Pure 2D Japanese Pixiv anime** post-training family on the 40-layer **Anima-2.9B** architecture (`CosmosTransformer3DModel` + `Qwen3-0.6B` + `AnimaLLMAdapter` + Wan VAE).

### Which version should I pick?
- **`Anima-Gem-2.9B-v3.safetensors` *(recommended for generation)*:** Builds on `v2` with a surgical, orthogonal **`+0.25 × ΔG1`** upgrade to the 12 inserted 2.9B G1 layers (from **[_Luner_](https://civitai.com/user/_Luner_)**'s clean 2.9B G1 bake, 0% touch to the 28 base layers or `llm_adapter`), followed by fresh on-policy **C2F-DiffusionNFT** post-training using the **[Riemannion](https://arxiv.org/abs/2507.12142)** fixed-rank manifold optimizer (`99.2%` effective rank utilization, `0` NaNs across 120,000 layer steps). Delivers our strongest canonical character recognition (`+0.117` mid-tier characters, `+0.052` top characters), multi-character / action framing (`+0.050`), natural-language compliance (`+0.062`), and cleaner anatomy/artifacts while preserving `v2`'s crisp 2D Pixiv style and LoRA compatibility.
- **`Anima-Gem-2.9B-v2.safetensors` *(previous stable release)*:** Pure-LoRA `DiffusionNFT` **50/50 weight-space soup** on **[silvermoong/SilvermoonMix-Anima-Evolved](https://huggingface.co/silvermoong/SilvermoonMix-Anima-Evolved) (`V2.3`)** + frozen `0.75 / 0.25` blended `llm_adapter`. Kept live for reproducibility and users who prefer `v2`'s exact seed behavior.
- **`Anima-Gem-2.9B-v1.1.safetensors` *(recommended as a clean base for fine-tuning)*:** **100% first-party** (zero third-party merges) — trained directly on `Gazingstars123/Anima-2.9B` with the exact official frozen `anima-base-v1.0` `llm_adapter`.

![Base Anima-2.9B vs Anima-Gem-2.9B v3](assets/v3_baseline_vs_v3_lumine.jpg)

*(Identical prompt & seed (`kc06`, Lumine / Genshin Impact), `1152×896`, `Euler`, `30 steps`, `CFG 4.5`.)*

---

## What's New in `v3`

- **Surgical G1-Layer Upgrade (`+0.25 × ΔG1`) + Fresh On-Policy Riemannion RL:**
  - The 12 depth-expansion layers inserted when scaling Anima `2B → 2.9B` (`blocks [2, 5, 8, 11, 14, 17, 21, 24, 27, 30, 33, 36]`) received a clean, strictly orthogonal (`cos ≈ 0.0001`) `+0.25 × ΔG1` delta from **[_Luner_](https://civitai.com/user/_Luner_)**'s clean 2.9B G1 bake — leaving all 28 original base layers and the frozen `0.75 / 0.25` `llm_adapter` completely untouched.
  - On top of that anchor (`base_g1_0.25`), we generated **1,357 fresh on-policy C2F-DiffusionNFT rollouts** across 334 zero-overlap prompts (`356` gated Coarse-to-Fine prompt transfers, `mean_25d = 0.0749`) and trained with **`Riemannion`** (`arXiv:2507.12142v2`, FP32 master factors, `MLP r=32 / Attn r=16`, `0` NaNs), selecting **`step 100`** (`rel_l2 = 0.000844`, `erank_mlp = 31.75/32 [99.2%]`, `erank_attn = 15.86/16 [99.1%]`).
- **Measured Gains vs. Its Exact Pre-RL Base (`base_g1_0.25`, same-run Blackwell `Euler / 30 steps / CFG 4.5`):**
  - **Combined 48-Prompt Suite (`Civ24 + Kn24`):** `0.4433 →` **`0.4743 (+0.0310)`** · blind H2H **`27/48 (+0.0677)`** (`14W / 27T / 7L`).
  - **Held-Out Knowledge-24 (`12 @artist + 12 characters`):** `0.4620 →` **`0.5119 (+0.0499)`** · mid-tier characters **`0.437 → 0.554 (+0.117)`** · top characters **`0.464 → 0.516 (+0.052)`** · `@artist` **`0.474 → 0.489`** · anatomy defect **`0.280 → 0.212 (-0.067)`** · artifacts **`0.306 → 0.246 (-0.061)`**.
  - **Real Civitai-24 Prompts:** `0.4246 →` **`0.4366 (+0.0120)`** · blind H2H **`15/24 (+0.0644)`** · `multi_or_action` **`0.354 → 0.404 (+0.050)`** · `natural_language` **`0.354 → 0.416 (+0.062)`** · `scene_atmosphere` **`0.475 → 0.495`**.
  - **Unseen Hard Stress-32 (zero-overlap stress test):** artifact rate drops **`0.392 → 0.369 (-0.023)`**, blind H2H **`16/32 (8W/18T/6L, +0.0004)`**, gains in `hard_poses_camera (+0.020)`, `lighting_no_artist (+0.034)`, and `multi_character (+0.023)`. Combined **80-prompt total**: `0.4379 →` **`0.4555 (+0.0176)`**, blind H2H **`43/80 (22W/45T/13L, +0.0408)`**.
- **Validated Against `v2` on 16 Real Civitai Community Prompts:**
  - Tested on 16 SFW prompts and exact seeds taken from Civitai model `#3086582` posts (`v2` vs. `v3` vs. `v3_la1.00`).
  - `v3` (keeping the `0.75/0.25` `llm_adapter`) beat a `1.00` 2B-adapter swap decisively (**`5W / 10T / 1L, +0.1011`** — preventing multi-subject/anatomy collapses on complex scenes) and went **`3W / 11T / 2L`** against `v2` even on `v2`'s own cherry-picked seeds (fixing cropped poses, crystal wings, lighting depth, and background clarity).
- **Strong 2B-Level Niche `@artist` Preservation + Tiny Weight Drift (`rel_l2 = 0.000844`):**
  - Preserves distinctive Pixiv artists (`@g_yuusuke`, `@huke`, `@redjuice`, `@take`, `@mika pikazo`, `@ask`) at **`0.5121`** vs. `Anima 2B Base` **`0.4449`** (`+0.0672`), and stays close to base geometry for clean LoRA stacking.
- **True Drop-In 928-Key Single File (`5.84 GB`, BF16)** — exact `net.*` layout of `Anima-2.9B-preview-v1.safetensors` with the frozen `0.75 / 0.25` `llm_adapter` bundled inside.

![Anima-Gem-2.9B v2 vs v3 Real Civitai Highlights](assets/v3_v2_vs_v3_highlights.jpg)

<details>
<summary><strong>Click to view Niche @artist Style Fidelity comparison (Anima 2B Base vs v2 vs v3)</strong></summary>

![Niche Artists Comparison: Anima 2B Base vs v2 vs v3](assets/v3_niche_artists_compare.jpg)

</details>

---

## Files in This Repository

| Path | Size | Format / Notes |
|---|---:|---|
| **`Anima-Gem-2.9B-v3.safetensors`** | `5,843,204,206` bytes (`5.84 GB`) | **Recommended (`v3`, BF16)** — verified 928 keys (`v2` + `0.25×ΔG1` from `_Luner_` + fresh on-policy C2F-DiffusionNFT trained with `Riemannion` step 100). Drop-in for ComfyUI & Forge Neo.<br>SHA256: `0bae4ce9a7373d419e4cf76b8e5362fb3431004eca6c3abfc7f3aed6cb36aa0a` · AutoV2: `0BAE4CE9A7` |
| **`Anima-Gem-2.9B-v3-int8.safetensors`** | `3,330,998,110` bytes (`3.33 GB`) | **Fast / Low-VRAM (`v3`, native ComfyUI `INT8-ConvRot`)** — official `comfy-kitchen` QuaRot Hadamard (`g=256`) mixed-precision INT8 on the 400 transformer Attention/MLP layers (`llm_adapter`, AdaLN, norms & embedders kept in pure `BF16`). **4.56 GB peak VRAM**, **1.13× faster than BF16** on A100, virtually identical to BF16 (`PSNR 18.36 dB`, `cos 0.955`). Requires ComfyUI with `comfy-kitchen` on NVIDIA `SM >= 7.5` (GTX 16xx / RTX 20xx–50xx).<br>SHA256: `88bf8144d8a3c137c66073e7d0c5603b4dc173064cd0a1382bb05baee685b961` · AutoV2: `88BF8144D8` |
| **`Anima-Gem-2.9B-Turbo-LoRA.safetensors`** | `262,292,832` bytes (`262.3 MB`) | **⚡ NEW — Native 40-Layer 4–8 Step Turbo LoRA (`CFG 1.0`)** — 2-stage on-policy **Reflow + Data-Free DMD2** (`rank=64`, `1,200` ComfyUI tensors, patches all `400/400` transformer weights cleanly via stock `Load LoRA (Model Only)`). Verified up to **`15.0×` faster on BF16** and **`16.4×` faster on INT8** (`106.6s → 6.48s` at `4.57 GB` VRAM on Tesla T4) with zero custom nodes and pure-2D fidelity preserved.<br>SHA256: `da3383bb5be1260c1574546d5c90b0db36846549e057cc1da304d76be019a450` · AutoV2: `DA3383BB5B` |
| `Anima-Gem-2.9B-v2.safetensors` | `5,843,204,206` bytes (`5.84 GB`) | **Previous stable (`v2`)** — BF16, 928 keys (`SilvermoonMix V2.3` + `0.75/0.25` `llm_adapter` + 50/50 pure-LoRA `DiffusionNFT` soup).<br>SHA256: `14f39e64462df4535e92e09708935e1cc72b0d45e5faba8ef38f0eb75ce64ef6` · AutoV2: `14F39E6446` |
| `Anima-Gem-2.9B-v1.1.safetensors` | `5,843,204,206` bytes (`5.84 GB`) | **100% first-party base (`v1.1`)** — BF16, 928 keys (`v1` transformer + official `anima-base-v1.0` `llm_adapter`, zero third-party merges).<br>SHA256: `7034cf9de189d63effa426ac329f1d6f25791fea9869db2d4ec2eb73535ff5d1` · AutoV2: `7034CF9DE1` |
| `Anima-Gem-2.9B-v1.safetensors` | `~5.84 GB` | Original `v1` release (retained for backward compatibility / reproducibility). |
| `diffusers_merged/` | `~7.4 GB` | Full Diffusers pipeline (**currently at `v1.1`** — for `v3` or `v2`, use the single-file `.safetensors`). |
| `assets/` | `~8.1 MB` | Showcase grids and benchmark comparison sheets. |
| `examples/` | `~4.5 MB` | 4 lossless full-resolution `v1` PNG outputs. |
| `LICENSE.md` | `18 KB` | CircleStone Labs Non-Commercial License v1.2. |

Required shared components for ComfyUI / Forge Neo (from **[circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima)**):
- **Text Encoder:** [`qwen_3_06b_base.safetensors`](https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/text_encoders/qwen_3_06b_base.safetensors) → `ComfyUI/models/text_encoders/`
- **VAE:** [`qwen_image_vae.safetensors`](https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/vae/qwen_image_vae.safetensors) → `ComfyUI/models/vae/`

---

## Quick Start

### ComfyUI, SD WebUI reForge & Forge Neo
1. **ComfyUI:** Update to `>= 0.33.1` (native `Anima-2.9B` support) — or install [ComfyUI-Anima-2.9B](https://github.com/gazingstars123/ComfyUI-Anima-2.9B) on older versions.
2. **SD WebUI reForge / Forge Neo:** Both natively support `Anima-Gem-2.9B` out of the box — and **[reForge](https://github.com/Panchovix/stable-diffusion-webui-reForge)** includes built-in native `2B → 2.9B` LoRA block remapping!
3. Put `Anima-Gem-2.9B-v3.safetensors` into `models/diffusion_models/` (ComfyUI) or `models/Stable-diffusion/` (reForge / Forge Neo).
4. Load `qwen_3_06b_base.safetensors` as Text Encoder (`anima`) and `qwen_image_vae.safetensors` as VAE.
5. No separate `llm_adapter` file is required — it is bundled directly inside the `.safetensors` file.

### Recommended Settings
- **Steps:** `28–50` (`v3` benchmarks run at `30`)
- **CFG:** `3.5–5.0` (benchmarks run at `4.5`)
- **Sampler / Scheduler:** `euler` + `sgm_uniform` (or `er_sde` + `simple` around CFG `4.0` for crisp flat 2D lines; `res_multistep` + `linear_quadratic` for stronger high-noise composition)
- **Resolutions:** `896×1152`, `1024×1024`, `1152×896`, `832×1216`, `1216×832`, `1280×704`, `1280×768`
- **Default Negative Prompt:**
  ```text
  worst quality, low quality, blurry, jpeg artifacts, watermark, signature, text, 3d, cgi, 2.5d, semi-realistic, photorealistic, plastic skin, bad anatomy, bad hands, extra fingers, fused fingers, missing fingers, mutated hands, deformed eyes
  ```

### Prompting Tips
- Works best with **hybrid prompts**: lowercase Danbooru-style tags (spaces instead of underscores) + concise natural-language scene/lighting description.
- Pair character tags with their **series tag** (e.g., `flandre scarlet, touhou`, `lumine, genshin impact`, `kitagawa marin, sono bisque doll wa koi wo suru`). Avoid conflicting hair/outfit tags.
- Supports `@artist` tags indexed on [anima.mooshieblob.com](https://anima.mooshieblob.com/) or [animadex.net](https://animadex.net/), and handles **no-`@artist` prompts** cleanly in `v3`.
- Plays nicely with 2.9B LoRAs — and with **standard 2B Anima LoRAs via a block remapper** (see the guide below!).

---

## ⚡ Native 4–8 Step Turbo LoRA (`CFG 1.0`, up to `16.4×` Faster!)

Need rapid iteration or fast generation on consumer GPUs? Drop **`Anima-Gem-2.9B-Turbo-LoRA.safetensors`** (`262 MB`) into `ComfyUI/models/loras/` and attach it with stock **`Load LoRA (Model Only)`** — **no custom nodes or block remapper required** (native 40-layer LoRA, patches all `400/400` transformer Attention & MLP layers on both `BF16` and `INT8`, and also works on other standard 40-layer `Anima-2.9B` checkpoints).

![ComfyUI BF16 vs INT8 Turbo LoRA on Tesla T4](assets/v3_turbo_comfy_bf16_vs_int8.jpg)

### Recommended Turbo Settings (Stock ComfyUI / Forge Neo)
- **LoRA Strength:** `1.0` (`Load LoRA (Model Only)`)
- **Steps:** **`6`** *(recommended sweet spot)* · **`4`** *(maximum speed)* · **`8`** *(maximum fine detail)*
- **CFG:** **`1.0`** *(important — CFG guidance is already distilled into the LoRA)*
- **Sampler / Scheduler:** **`euler` + `simple`** (native `shift = 3.0`)
- **Quantization:** Works seamlessly on **`Anima-Gem-2.9B-v3-int8.safetensors`** with virtually identical pixels to BF16!

### Verified Stock ComfyUI Speedup (NVIDIA Tesla T4 · `SM 7.5` · `1 MP` · `euler + simple`)

| Configuration | Steps / CFG | Avg Time / Image | Speedup | Peak VRAM |
|---|---:|---:|---:|---:|
| `BF16` *(standard baseline)* | `30 / 4.5` | `106.60 s` | `1.0×` | `6.94 GB` |
| `BF16 + Turbo LoRA` | `8 / 1.0` | `15.15 s` | **`7.0×`** | `6.94 GB` |
| `BF16 + Turbo LoRA` | `6 / 1.0` | `10.77 s` | **`9.9×`** | `6.94 GB` |
| `BF16 + Turbo LoRA` | `4 / 1.0` | `7.11 s` | **`15.0×`** | `6.94 GB` |
| `INT8 + Turbo LoRA` | `6 / 1.0` | `9.72 s` | **`11.0×`** | **`4.57 GB`** |
| **`INT8 + Turbo LoRA`** | **`4 / 1.0`** | **`6.48 s`** | **`16.4×`** | **`4.57 GB`** |

*(Also verified locally on a **6 GB GTX 1660 (`SM 7.5`)** with desktop apps open: `INT8 + Turbo LoRA` renders `896×1152` in **`33.3 s` (4 steps, `3.67 GB` peak VRAM)** and **`42.9 s` (6 steps, `3.72 GB` peak VRAM)**!)*

*Trained via 2-stage on-policy **Reflow Warmup (500 steps) → Data-Free DMD2 (300 steps, EMA + `0.15` Reflow anchor)** directly on `Anima-Gem-2.9B v3` (`rank=64`, all 40 blocks) so crisp 2D lineart, multi-character layout, and `@artist` styles transfer cleanly without CFG burn.*

---

## Using 2B LoRAs on Anima-Gem-2.9B (Important!)

**Why standard `Load LoRA` breaks 2B character/style LoRAs on 2.9B:**
`Anima 2B` has **28 transformer blocks (`0..27`)**, whereas `Anima-2.9B` has **40 blocks (`0..39`)** created by interleaving 12 new `G1` blocks at indices `[2, 5, 8, 11, 14, 17, 21, 24, 27, 30, 33, 36]`. If you plug a 28-block 2B LoRA into a stock ComfyUI `Load LoRA` node on a 40-block checkpoint, block indices `>= 2` get shifted onto the wrong physical layers — making character LoRAs look broken or weak.

**How to use existing 2B LoRAs cleanly on `Anima-Gem-2.9B` (on-the-fly, no retraining needed):**
- **SD WebUI reForge *(built-in!)*:** **[reForge](https://github.com/Panchovix/stable-diffusion-webui-reForge)** natively remaps 2B Anima LoRAs onto `2.9B` (40L) and `3.8B` (52L) out of the box — no extra extension needed!
- **ComfyUI Option 1 — [`ComfyUI-Anima-Remap`](https://github.com/shin131002/ComfyUI-Anima-Remap) *(recommended)*:** Dedicated bidirectional `28 ↔ 40 ↔ 52` LoRA & ControlNet remapper nodes for ComfyUI.
- **ComfyUI Option 2 — [`ComfyUI-Lora-Manager`](https://github.com/willmiao/ComfyUI-Lora-Manager):** Built-in `anima_legacy_remap` option right inside its standard `Lora Loader` / `Lora Text Loader` nodes.
- **ComfyUI Option 3 — [`ComfyUI-Anima-LoRA-ControlNet-Patch`](https://github.com/INuBq8/ComfyUI-Anima-LoRA-ControlNet-Patch):** Automatic transparent patch for 28 / 40 / 52 block architectures with your existing workflow nodes.
- **Tips:**
  - Start at **`0.8–1.0`** LoRA strength (remapped 2B LoRAs apply cleanly to the 28 inherited stem blocks while leaving the 12 `G1` blocks untouched).
  - For **native 2.9B LoRAs** (40 blocks), load them directly with ComfyUI's standard `Load LoRA` node — no remapper needed.

---

## Zero-Shot Character, Pose & Style Reference (No Character LoRA Needed)

Both **`Anima-Gem-2.9B-v3.safetensors` (BF16)** and **`Anima-Gem-2.9B-v3-int8.safetensors` (INT8)** are verified end-to-end with zero-shot KV reference adapters in ComfyUI:

- **[`AnticPan/Anima-Role-Ref-KV`](https://huggingface.co/AnticPan/Anima-Role-Ref-KV) (`v3.1` & `v2.0`):** Single-image **character + pose reference** without training a character LoRA (works out-of-the-box on both BF16 and INT8 with automatic `28 → 40` block routing).
- **[`ArcAnima/SnapRef`](https://github.com/ArcAnima/SnapRef) (`v3`):** Single-image **character (`char`)**, **character + style (`cs`)**, **style transfer (`style`)**, and mask-free **two-character (`duo`)** reference — works out-of-the-box on both BF16 and INT8 (`char` mode cleanly strips non-2D reference styles while keeping `Anima-Gem`'s pure-2D cel shading).

---

## `v3` Benchmarks

All `v3` Stage 3b evaluations use position-debiased blind pairwise judging and continuous expected-value scoring via **`gemini-decision-2`** (`Euler`, `steps=30`, `CFG=4.5`, identical seeds on RTX PRO 6000 Blackwell, `0` API-blocked outputs).

> **Note on cross-hardware scale:** Stage 3b ran on RTX PRO 6000 Blackwell at `30 steps`, whereas earlier `v2` benchmarks ran on A100 at `28 steps`. Because CUDA RNG trajectories differ across GPU architectures, raw absolute scores shift by `~ -0.03` on the exact same `base_g1_0.25` checkpoint (`0.4762` on A100/28 vs. `0.4433` on Blackwell/30). Every table below reports **strictly same-run, identical-seed** comparisons.

### 1. Stage 3b Riemannion Progression (`Civ24 + Kn24`, 48 prompts)

| Checkpoint | `rel_l2` | Mean-48 | Civitai-24 | Knowledge-24 | Kn `@Artist` | Kn Mid-Char | Kn Top-Char | Civ Multi | Civ NL | Anat ↓ (Kn) | Artf ↓ (Kn) | 2.5D ↓ (Civ) | Blind H2H vs. Base |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_g1_0.25` *(v2 + 0.25×ΔG1)* | `0.00000` | `0.4433` | `0.4246` | `0.4620` | `0.474` | `0.437` | `0.464` | `0.354` | `0.354` | `0.280` | `0.306` | `0.057` | ref |
| **`v3` (`riem_100`, shipped)** | `0.00084` | **`0.4743`** | **`0.4366`** | **`0.5119`** | **`0.489`** | **`0.554`** | **`0.516`** | **`0.404`** | **`0.416`** | **`0.212`** | **`0.246`** | **`0.052`** | **`27/48 (+0.0677)`** |
| `riem_200` | `0.00106` | `0.4612` | `0.4239` | `0.4985` | `0.476` | `0.531` | `0.511` | `0.349` | `0.309` | `0.218` | `0.254` | `0.053` | `31/48 (+0.0545)` |
| `riem_300` | `0.00108` | `0.4613` | `0.4342` | `0.4883` | `0.474` | `0.506` | `0.500` | `0.371` | `0.351` | `0.228` | `0.264` | `0.056` | `29/48 (+0.0359)` |
| `riem_soup50(200,300)` | `0.00104` | `0.4589` | `0.4258` | `0.4920` | `0.477` | `0.517` | `0.496` | `0.355` | `0.335` | `0.224` | `0.258` | `0.054` | `26/48 (+0.0328)` |

*(Every Riemannion arm outperformed `base_g1_0.25`; **`riem_100`** peaked cleanly across both Civitai-24 and Knowledge-24 with the highest pairwise margin `+0.0677` and cleanest `Lizardon-4` visual inspection.)*

### 2. Unseen Hard `Stress-32` & Combined 80-Prompt Generalization

| Suite | `base_g1_0.25` | **`Anima-Gem-2.9B v3`** | Δ Composite | Artf ↓ | Blind H2H (`W/T/L`, Margin) |
|---|---:|---:|---:|---:|---:|
| `Civitai-24` (real SFW) | `0.4246` | **`0.4366`** | `+0.0120` | `0.291 → 0.281` | `15/24` (`7W/13T/4L`, `+0.0644`) |
| `Knowledge-24` (held-out) | `0.4620` | **`0.5119`** | **`+0.0499`** | `0.306 → 0.246` | `12/24` (`7W/14T/3L`, `+0.0710`) |
| `Stress-32` (unseen hard) | `0.4297` | `0.4274` | `-0.0023` | **`0.392 → 0.369`** | `16/32` (`8W/18T/6L`, `+0.0004`) |
| **Combined 80-Prompt Total** | `0.4379` | **`0.4555`** | **`+0.0176`** | **`0.336 → 0.306`** | **`43/80` (`22W/45T/13L`, `+0.0408`)** |

*(On unseen `Stress-32`, `v3` gained in `lighting_no_artist` `0.446 → 0.480`, `multi_character` `0.359 → 0.382`, and `hard_poses_camera` `0.541 → 0.561`, while cutting artifacts by `-0.023`.)*

### 3. Niche `@artist` Style Fidelity (`NicheArtists-6`) & `llm_adapter` Ablation

Tested across 6 distinctive Pixiv artists (`@g_yuusuke`, `@huke`, `@redjuice`, `@take`, `@mika pikazo`, `@ask (askzy)`):

| Checkpoint | `NicheArtists-6` | 2D Aesthetic | Face/Eyes | Anat ↓ | 2.5D ↓ | Notes |
|---|---:|---:|---:|---:|---:|---|
| `Anima 2B Base` | `0.4449` | `0.682` | `0.667` | `0.303` | `0.057` | Official 2B reference |
| `v3` (`la0.00`, pure 2.9B adapter) | `0.5007` | `0.673` | `0.752` | `0.201` | `0.116` | Highest 2.5D drift |
| **`Anima-Gem-2.9B v3` (`la0.75`, shipped)** | **`0.5121`** | **`0.702`** | `0.739` | `0.219` | **`0.069`** | **Best real-world stability & 2D craft** |
| `v3` (`la1.00`, pure 2B adapter) | `0.5233` | `0.700` | `0.719` | `0.181` | `0.070` | Lost **`1W/10T/5L (-0.1011)`** vs. `la0.75` on 16 real Civitai prompts |
| `Anima-Gem-2.9B v2` | `0.5285` | `0.694` | `0.741` | `0.195` | `0.078` | Previous release |

On the 16-prompt Civitai `#3086582` real-world showcase (`v2` vs. `v3_la0.75` vs. `v3_la1.00`, A100, exact community prompts & seeds):
- **`v3 (la0.75)` vs. `v3 (la1.00)`:** **`5W / 10T / 1L` (`+0.1011`)** overall, `+0.1111` anatomy — pure `la1.00` occasionally fused multi-subject scenes or shrank figures, whereas `0.75/0.25` kept every composition locked.
- **`v3 (la0.75)` vs. `v2` (on `v2`'s own curated seeds):** **`3W / 11T / 2L`** (`+0.0431` anatomy, `+0.0234` 2D aesthetic), with standout visual wins on `c05` Flandre (`+0.809`), `c04` Kitsune (`+0.267`), and `c08` Mahiro cafe (`+0.183`).

---

## `v3` Training Recipe

1. **Orthogonal G1-Block Upgrade (`+0.25 × ΔG1`):** Starting from `Anima-Gem-2.9B v2`, we extracted only the delta on the 12 inserted 2.9B depth-expansion blocks (`blocks [2, 5, 8, 11, 14, 17, 21, 24, 27, 30, 33, 36]`) from **[_Luner_](https://civitai.com/user/_Luner_)**'s clean 2.9B G1 bake (confirmed free of non-derivative checkpoints) and added `0.25 × ΔG1` linearly (`cos ≈ 0.0001` vs. `v2`'s delta; 0% modification to the 28 base layers or the frozen `0.75 / 0.25` `llm_adapter`).
2. **Fresh On-Policy C2F-DiffusionNFT Rollouts:** Generated fresh on-policy trajectories directly from `base_g1_0.25` on a 400-prompt zero-overlap pool (`334` prompts kept, `1,357` rollouts, `356` gated Coarse-to-Fine prompt transfers, continuous multi-axis scoring via `gemini-decision-2`, `mean_25d = 0.0749`).
3. **Riemannion Fixed-Rank Manifold RL (`arXiv:2507.12142v2`):** Trained low-rank FP32 master adapters (`MLP r=32`, `Attention r=16`) directly on the fixed-rank manifold using `Riemannion` (`lr=2.0e-4`, `attn_lr_mult=0.50`, `early_lr_mult=1.20`, `beta=0.90`, `wd=0.003`, `kl_weight=0.06`, `beta_nft=1.0`, tangent-norm RL gate, all norms/conditioning/adapter frozen). Full-rank utilization stayed at **`99.2%`** (`erank_mlp = 31.75/32`, `top1_mlp = 4.11%`) with **`0` NaNs** across 120,000 layer steps.
4. **Selection & Export:** Evaluated steps `100 / 200 / 300` and a `200+300` weight-space soup across 80+10 prompts; **`step 100`** (`rel_l2 = 0.000844`) won cleanly and was merged in FP32 and exported to a verified 928-key BF16 single file.

---

## Known Limitations
- **Derivative lineage in `v3` & `v2`:** Both `v3` and `v2` build on community checkpoints (`silvermoong/SilvermoonMix-Anima-Evolved V2.3`, and in `v3` a `+0.25×ΔG1` contribution on the 12 G1 layers from `_Luner_`). If you need a **100% first-party** base for fine-tuning or merging, use **`Anima-Gem-2.9B-v1.1.safetensors`**.
- **Exact text / numbers on signs:** Like other 2.9B Anima checkpoints, tiny handwritten numerals or text inside signs (e.g., `"2.9B"`) can occasionally drift by a character (`"3.9B"`).
- **Dark/dim scenes & stark borders:** Under explicit `dark, dim lighting` cues with dark outfits, adding `soft rim light` or `warm ambient light` lifts midtones nicely; on stark 2-tone poster prompts, adding `border, letterbox` to the negative prompt avoids framing bars.
- **Diffusers folder:** `diffusers_merged/` remains at **`v1.1`** for now; use `Anima-Gem-2.9B-v3.safetensors` in ComfyUI / Forge Neo (or via `load_comfyui_into_anima_pipeline`).

---

<details>
<summary><strong>Historical v2, v1.1 & v1 Benchmarks, Galleries & Diffusers Snippet</strong></summary>

### `v2` Benchmark: Real Civitai Anima Prompts (24 SFW prompts, A100 / `Euler` / `28 steps` / `CFG 4.5`)

| Checkpoint | Composite | Excl. NL (20) | Nat. Lang (4) | Char | Portrait | Artist | Scene | Multi | 2D | Artf ↓ | Anat ↓ | 2.5D ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Nova Orange AM v7` | `0.4527` | `0.4501` | `0.465` | `0.466` | `0.486` | `0.476` | `0.481` | `0.341` | `0.648` | `0.252` | `0.235` | `0.074` |
| **`Anima-Gem-2.9B v2`** | **`0.4443`** | **`0.4545`** | `0.393` | `0.473` | `0.484` | `0.465` | **`0.500`** | **`0.351`** | `0.618` | `0.266` | **`0.213`** | `0.061` |
| `SilvermoonMix V2.3 + la2b` *(v2 base)* | `0.4430` | `0.4390` | `0.463` | `0.451` | `0.467` | `0.435` | `0.497` | `0.345` | `0.619` | `0.265` | `0.226` | `0.059` |
| `Anima Delta Mix v8` | `0.4399` | `0.4588` | `0.345` | `0.529` | `0.548` | `0.469` | `0.481` | `0.267` | `0.646` | `0.283` | `0.222` | `0.074` |
| `Nova Anime AL v8` | `0.4154` | `0.4235` | `0.375` | `0.465` | `0.463` | `0.484` | `0.499` | `0.206` | `0.611` | `0.259` | `0.267` | `0.056` |
| `SilvermoonMix V2.3` *(orig)* | `0.4017` | `0.4214` | `0.303` | `0.471` | `0.392` | `0.471` | `0.500` | `0.272` | `0.594` | `0.325` | `0.254` | `0.060` |
| **`Anima-Gem-2.9B v1.1`** *(1st-party)* | `0.3639` | `0.4105` | `0.131` | `0.351` | `0.502` | `0.485` | `0.387` | `0.328` | `0.552` | **`0.249`** | `0.238` | `0.068` |
| `Anima-Gem-2.9B v1` | `0.3116` | `0.3717` | `0.011` | `0.433` | `0.426` | `0.433` | `0.370` | `0.196` | `0.516` | `0.339` | `0.250` | `0.081` |
| Base `Anima-2.9B` | `0.3005` | `0.3494` | `0.056` | `0.475` | `0.321` | `0.285` | `0.373` | `0.293` | `0.473` | `0.305` | `0.278` | `0.061` |

*(On A100/28, `v2` reached `0.4886` on Knowledge-24 and `0.4665` across 48 prompts; `v2 + 0.25×ΔG1` (`base_g1_0.25`) reached `0.4762` on A100/28 before Stage 3b's `+0.0310` Riemannion RL gain.)*

![Anima-Gem-2.9B v1.1 vs v2 Comparison](assets/v2_vs_v1_1_lizardon.jpg)

![Anima-Gem-2.9B v2 2x2 Showcase](assets/v2_lizardon_2x2.jpg)

### Pixiv 2D Benchmark (`v1`, 36 prompts, 35 paired vs. Base)

| Stage | Composite | Pairwise vs. Base | 2D Aesthetic | Face/Eyes | Hands/Anat | Comp/Light | Prompt Adh | Artifacts ↓ | 2.5D/Plastic ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base `Anima-2.9B` | `0.429` | — | `0.591` | `0.688` | `0.535` | `0.482` | `0.817` | `0.328` | `0.058` |
| Stage 1 · Step 200 (SPARE) | `0.444` | `85.7%` (`+0.207`) | `0.610` | `0.710` | `0.549` | `0.510` | `0.822` | `0.368` | `0.050` |
| Stage 1 · Final (SFT) | `0.462` | `85.7%` (`+0.223`) | `0.617` | `0.717` | `0.559` | `0.474` | `0.831` | `0.360` | `0.044` |
| **Anima-Gem-2.9B v1 (RL)** | **`0.478`** | **`91.4%` (`+0.306`)** | **`0.624`** | `0.711` | **`0.565`** | **`0.483`** | **`0.837`** | **`0.300`** | `0.047` |

*(In `v1.1`, swapping `llm_adapter` to official `anima-base-v1.0` lifted Civitai-24 from `0.3116 → 0.3639`, winning `18/24` (`+0.093`) vs. `v1` with zero transformer weight changes.)*

![Anima-Gem-2.9B v1.1 Hotfix Comparison](assets/v1_1_la2b_compare.jpg)

![Anima-Gem-2.9B v1 12-Image Gallery](assets/gallery_12.jpg)

### Diffusers (Python — loads `v1.1` from `diffusers_merged/`)
```python
import importlib.util
from pathlib import Path
import torch
from diffusers import AutoencoderKLWan, CosmosTransformer3DModel, FlowMatchEulerDiscreteScheduler
from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoTokenizer, T5TokenizerFast

repo_dir = Path(snapshot_download("aivv73/Anima-Gem-2.9B", allow_patterns=["diffusers_merged/*"]))
d = repo_dir / "diffusers_merged"

def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

llm_mod = load_mod("modeling_llm_adapter", d / "llm_adapter" / "modeling_llm_adapter.py")
pipe_mod = load_mod("anima_pipeline_custom", d / "pipeline.py")

pipe = pipe_mod.AnimaTextToImagePipeline(
    text_encoder=AutoModel.from_pretrained(d / "text_encoder", torch_dtype=torch.bfloat16),
    tokenizer=AutoTokenizer.from_pretrained(d / "tokenizer"),
    t5_tokenizer=T5TokenizerFast.from_pretrained(d / "t5_tokenizer"),
    llm_adapter=llm_mod.AnimaLLMAdapter.from_pretrained(d / "llm_adapter", torch_dtype=torch.bfloat16),
    transformer=CosmosTransformer3DModel.from_pretrained(d / "transformer", torch_dtype=torch.bfloat16),
    vae=AutoencoderKLWan.from_pretrained(d / "vae", torch_dtype=torch.bfloat16),
    scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(d / "scheduler"),
).to("cuda")
```

</details>

---

## Community & Support / コミュニティ・開発支援

- **Discord (RU / EN Anima Community):** **[Russian Underground Waifu Enjoyers](https://discord.gg/cHmzfB8mkN)** — early test builds, ComfyUI/reForge help, LoRA/INT8 tips & showcases.
- **Support GPU Training:** All **Anima-Gem** checkpoints, INT8 quants, and LoRAs stay **100% free & open-weights** on Hugging Face and Civitai. If these models help your art or projects, you can help fund A100 / H100 GPU hours for upcoming releases (**Anima-Gem-3.8B Turbo LoRA**, **Anima-Gem-3.8B v2**, and improved quantization) on **[Boosty](https://boosty.to/aivv73)** *(select **USD `$`** at checkout for international Visa / Mastercard)*.

> **日本語:** Anima-Gemシリーズのモデル・INT8版・Turbo LoRAはすべて無料公開を続けます。次期モデル学習用のGPUレンタル費用へのご支援は **[Boosty (`boosty.to/aivv73`)](https://boosty.to/aivv73)** よりお願いいたします（※海外カード決済時は通貨を **USD** に設定してください）。

---

## License & Acknowledgements

- Released under the **[CircleStone Labs Non-Commercial License v1.2](LICENSE.md)** as a derivative model. The non-commercial restriction applies to model weights (and certain hosted services); generated images may be used commercially under its terms.
  > The CircleStone Model is licensed by CircleStone Labs LLC under the CircleStone Non-Commercial License. Copyright CircleStone Labs LLC.
- This is an independent community release and is **not** an official CircleStone Labs product, nor endorsed or verified by CircleStone Labs.
- Built on NVIDIA Cosmos (`nvidia/Cosmos-Predict2-2B-Text2Image`); the [NVIDIA Open Model License Agreement](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) also applies to derivative models.
- **Credits:**
  - **`_Luner_`** — **[_Luner_ on Civitai](https://civitai.com/user/_Luner_)** (clean 2.9B G1-block bake used for the orthogonal `+0.25 × ΔG1` upgrade in `v3`)
  - **`silvermoong`** — **[SilvermoonMix-Anima-Evolved](https://huggingface.co/silvermoong/SilvermoonMix-Anima-Evolved)** (`V2.3`, base transformer for `v2` → `v3`)
  - **`CircleStone Labs LLC`** — **[circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima)** (`anima-base-v1.0` `llm_adapter`, original Anima model)
  - **`Gazingstars123`** — **[Anima-2.9B](https://huggingface.co/Gazingstars123/Anima-2.9B)** (40-layer architecture & `v1`/`v1.1` base)
  - **`CalamitousFelicitousness`** — **[Anima-2.9B-Preview-v1-Diffusers](https://huggingface.co/CalamitousFelicitousness/Anima-2.9B-Preview-v1-Diffusers)**
  - Optimization method: **[Riemannion](https://arxiv.org/abs/2507.12142)** (fixed-rank manifold optimization) & **DiffusionNFT** (ICLR 2026 Oral)
  - Artist/character indexes: [anima.mooshieblob.com](https://anima.mooshieblob.com/) & [animadex.net](https://animadex.net/)
