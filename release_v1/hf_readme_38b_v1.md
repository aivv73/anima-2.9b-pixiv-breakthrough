---
license: other
license_name: circlestone-labs-non-commercial-license
license_link: LICENSE.md
language:
  - en
base_model:
  - lylogummy/Anima-3.8B-v1.1
  - aivv73/Anima-Gem-2.9B
  - circlestone-labs/Anima
library_name: diffusion-single-file
pipeline_tag: text-to-image
tags:
  - anime
  - pixiv
  - 2d
  - anima
  - anima-3.8b
  - anima-gem
  - qwen3.5
  - comfyui
  - forge-neo
  - reforge
  - flow-matching
  - task-arithmetic
---

# Anima-Gem-3.8B (`v1`)

[![Live Demo](https://img.shields.io/badge/🤗%20Live%20Demo-ZeroGPU%20Space-ffd21e?style=flat-square)](https://huggingface.co/spaces/hugging-apps/anima-gem-3-8b) [![Civitai](https://img.shields.io/badge/Civitai-Anima--Gem--3.8B-1971c2?style=flat-square)](https://civitai.com/models/3090449) [![Discord](https://img.shields.io/badge/Discord-RU%20Community-5865F2?style=flat-square&logo=discord&logoColor=white)](https://discord.gg/cHmzfB8mkN) [![Boosty](https://img.shields.io/badge/Support%20GPU%20Training-Boosty-f15f2c?style=flat-square)](https://boosty.to/aivv73)

**Pure 2D Japanese Pixiv anime** checkpoint on the 52-layer **Anima-3.8B** architecture (`CosmosTransformer3DModel 52L` + **`Qwen3.5-4B`** + **Semantic Connector v2** + `AnimaLLMAdapter` + Wan 2.1 VAE).

> **All-in-one `anima.3-8B-v2` single-file bundle (`8.81 GB`, `1,358` BF16 keys):** includes the 52-layer transformer, the native `Anima-3.8B-v1.1` `llm_adapter`, and the **190-tensor Semantic Connector v2** inside one `.safetensors` file — **no separate connector file or attach node required** in `comfyui-anima-3-8B` or Forge Neo.

![Anima-Gem-3.8B v1 Showcase](assets/v1_showcase_3x3.jpg)

---

## Highlights

- **Shelf-Aware Task-Arithmetic Merge (`ta_gem65_v645`):**
  - Combines the pure-2D Pixiv craft, crisp cel-shading, and zero-plastic discipline of **[`Anima-Gem-2.9B v3`](https://huggingface.co/aivv73/Anima-Gem-2.9B)** with the 52-layer structural backbone, multi-character reasoning, and typography of **[_Luner_ (Ajax)](https://civitai.com/user/_Luner_)**'s **`DeltaMix 3.8 1.1 V6_clean`** over the native **[`lylogummy/Anima-3.8B-v1.1`](https://huggingface.co/lylogummy/Anima-3.8B-v1.1)** anchor:
    - **40 shared blocks (`stem_52` 28L + `G1_52` 12L):** `0.65 · Anima-Gem-2.9B-v3 + 0.45 · DeltaMix-V6_clean − 0.10 · Anima-3.8B-v1.1` (`v1.1 + 0.65·ΔGem + 0.45·ΔV6`)
    - **12 upper 3.8B blocks (`G2_52`):** `100%` `DeltaMix-V6_clean` (untouched — preserves full 52-layer composition & text fidelity)
    - **`llm_adapter` & `Semantic Connector v2` (`190` tensors):** `100%` untouched native `lylogummy/Anima-3.8B-v1.1`
- **Dominates across all 3 held-out benchmark suites (24 prompts, `res_multistep + beta`, `30 steps`, `CFG 5.0`, identical seeds, blind order-debiased `gemini-decision-2`):**
  - **vs. `DeltaMix 3.8 1.1 V6_clean`:** **`15W / 6T / 3L` (`+0.2418` H2H margin)** — wins every single group (`lylogummy` README prompts **`+0.279`**, `lilting.ch` camera/composition **`+0.160`**, daily 2D/typography/bare-neg **`+0.287`**), lifting composite **`0.3825 → 0.4362`** and slashing 2.5D/plastic drift **`0.133 → 0.090`**.
  - **vs. `Anima-Gem-2.9B v3` (12-prompt 3.8B suite):** **`7W / 3T / 2L` (`+0.1948` H2H margin)** — keeps pure 2D anime aesthetics while unlocking `Qwen3.5-4B` multi-character & typography fidelity.
  - **vs. Raw `Anima-3.8B-v1.1` (12-prompt 3.8B suite):** composite jumps nearly **2× (`0.2297 → 0.4177`)**, `2D: 0.441 → 0.592`, `Face: 0.541 → 0.676`, `Adherence: 0.697 → 0.816`.
- **Crisp typography, multi-character scenes & bare-negative 2D:** Nails multi-line signs (`"I'M NOT AN ADDICT." / "NITRO-FUEL" / "SAYS LOCAL ADDICT."`, `"OPEN"`, `"HOT COFFEE"`, `"ANIMA 3.8B"` + `"QWEN 4B"`), 3–4 character scenes (including 4-girl rock band with drummer), distinctive `@artist` tags (`@mika pikazo`, `@ask`, `@chen bin`), and stays pure 2D even with an empty/minimal negative prompt.
- **Why no RL on top of `v1`?** We also trained and evaluated surgical bare-negative `Riemannion` RL candidates (`rl_soup_half`, `rl_soup_40_80`) on the exact same 24-prompt held-out showdown. Pure `ta_gem65_v645` beat both in blind H2H (`+0.0286` vs. `rl_soup_half`, `+0.0049` vs. `rl_soup_40_80`) and kept typo-free signage (`"HOT COFFEE"` vs. RL's `"HOT COFFE"`), so we ship the cleanest, strongest verified checkpoint.

![DeltaMix V6_clean vs Anima-Gem-3.8B v1 Comparison](assets/v1_compare_vs_v6clean.jpg)

---

## Files in This Repository

| Path | Size | Format / Notes |
|---|---:|---|
| **`Anima-Gem-3.8B-v1.safetensors`** | `8,809,227,678` bytes (`8.81 GB`) | **Recommended (`v1`)** — BF16, verified **1,358 keys** (`anima.3-8B-v2` single-file bundle: 52L transformer + native `llm_adapter` + 190-tensor Semantic Connector v2).<br>SHA256: `edb227fa8283d4f6fc597070207f12420043fd62be246dd06436f4ec2a4ff8c2` · AutoV2: `EDB227FA82` |
| `assets/` | `~4 MB` | Showcase collage, side-by-side benchmark comparison, and Steppe 2.0 4MP crop sheet. |
| `LICENSE.md` | `18 KB` | CircleStone Labs Non-Commercial License v1.2. |

Required shared components (download once):
- **Native Text Encoder (`Qwen3-0.6B`):** [`qwen_3_06b_base.safetensors`](https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/text_encoders/qwen_3_06b_base.safetensors) → `ComfyUI/models/text_encoders/`
- **Semantic Text Encoder (`Qwen3.5-4B`):** [`qwen35_4b.safetensors`](https://huggingface.co/lylogummy/Anima-3.8B/resolve/main/text_encoders/qwen35_4b.safetensors) → `ComfyUI/models/text_encoders/`
- **VAE:** [`qwen_image_vae.safetensors`](https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/vae/qwen_image_vae.safetensors) → `ComfyUI/models/vae/`

---

## Quick Start

### ComfyUI (Recommended)
1. Install **[`GumGum10/comfyui-anima-3-8B`](https://github.com/GumGum10/comfyui-anima-3-8B)** into `ComfyUI/custom_nodes/` and install its requirements (`pip install -r requirements.txt`).
2. Put `Anima-Gem-3.8B-v1.safetensors` into `ComfyUI/models/diffusion_models/`.
3. Put **both** `qwen_3_06b_base.safetensors` and `qwen35_4b.safetensors` into `ComfyUI/models/text_encoders/`, and `qwen_image_vae.safetensors` into `ComfyUI/models/vae/`.
4. Use the **`Anima 3.8B`** loader & unified prompt nodes from `comfyui-anima-3-8B` (connecting both `qwen_3_06b_base` and `qwen35_4b`). **No separate connector file or attach node is needed** — the 190-tensor Semantic Connector v2 is already embedded inside `Anima-Gem-3.8B-v1.safetensors`.
5. **Precision tip — use `bf16` (NOT `fp16`)!** All native weights and norms are `bfloat16`. Running in `bf16` is **~8–10% faster** on Ampere/Ada/Blackwell GPUs than `fp16` and avoids half-precision overflow in the 52-layer attention/norm stack.

### SD WebUI reForge & Forge Neo
- **[SD WebUI reForge](https://github.com/Panchovix/stable-diffusion-webui-reForge):** Supports **`Anima-Gem-3.8B` out of the box** — including **built-in native `2B → 3.8B` LoRA block remapping** (no extra plugins needed)!
- **Forge Neo:** Place `Anima-Gem-3.8B-v1.safetensors` in `models/Stable-diffusion/`, select `qwen35_4b.safetensors` as Text Encoder and `qwen_image_vae.safetensors` as VAE, and run with `bf16`.

### Recommended Generation Settings
- **Sampler / Scheduler:** `res_multistep` + `beta` *(also works nicely with `euler` + `sgm_uniform` or `er_sde` + `simple`)*
- **Steps:** `24–35` (`30` default for all benchmarks; looks great even at `24` steps!)
- **CFG:** `4.5–5.5` (`5.0` default)
- **Resolutions:** `896×1152`, `1024×1024`, `1152×896`, `832×1216`, `1216×832`, `1280×768`, `1280×704`
- **Negative Prompt:**
  - **Minimal (works out of the box!):** `worst quality, low quality`
  - **Standard (cleanest hands & artifacts):**
    ```text
    worst quality, low quality, blurry, jpeg artifacts, watermark, signature, bad anatomy, bad hands, extra fingers, deformed eyes
    ```
  - *(Note: intentionally omit `text` from your negative prompt when generating signs, logos, or speech bubbles!)*

### Prompting Tips
- `Qwen3.5-4B` excels at **structured natural-language descriptions combined with Danbooru/character/`@artist` tags**.
- Putting a short `Description:` block after quality / `@artist` tags works very well for complex spatial layouts, multi-character interactions, and exact quoted text (e.g., `a sign reading "HOT COFFEE"`).
- Supports `@artist` tags indexed on [anima.mooshieblob.com](https://anima.mooshieblob.com/) and [animadex.net](https://animadex.net/).

---

## Using 2B & 2.9B LoRAs on Anima-Gem-3.8B

**Why standard `Load LoRA` breaks 2B / 2.9B LoRAs on 3.8B:**
`Anima-3.8B` has **52 transformer blocks (`0..51`)** built by two interleaved depth expansions (`28 → 40 → 52`):
- **28 inherited 2B blocks (`stem_52`):** `[0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 26, 29, 30, 33, 34, 37, 38, 41, 42, 45, 46, 49, 50, 51]`
- **12 inherited 2.9B blocks (`G1_52`):** `[2, 6, 10, 14, 18, 22, 28, 32, 36, 40, 44, 48]`
- **12 new 3.8B blocks (`G2_52`):** `[3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47]`

If you apply a 28-block (2B) or 40-block (2.9B) LoRA with a plain `Load LoRA` node, its block indices land on the wrong physical layers.

**How to run existing 2B & 2.9B LoRAs on `Anima-Gem-3.8B` right now (on-the-fly, no retraining):**
- **SD WebUI reForge *(built-in!)*:** **[reForge](https://github.com/Panchovix/stable-diffusion-webui-reForge)** supports `Anima-Gem-3.8B` and native `2B → 3.8B` LoRA remapping right out of the box!
- **[`ComfyUI-Anima-Remap`](https://github.com/shin131002/ComfyUI-Anima-Remap) *(ComfyUI, recommended)*:** Bidirectional `28 ↔ 40 ↔ 52` LoRA & ControlNet block-index remapping for ComfyUI.
- **[`ComfyUI-Anima-3.8B-LoRA-Bridge`](https://github.com/Lakeside529/ComfyUI-Anima-3.8B-LoRA-Bridge):** Purpose-built bridge routing 2B (28L) and 2.9B (40L) LoRAs directly onto their matching blocks in 52-layer `Anima-3.8B`.
- **[`ComfyUI-Lora-Manager`](https://github.com/willmiao/ComfyUI-Lora-Manager):** Built-in `anima_legacy_remap` inside its `Lora Loader` / `Lora Text Loader` nodes.
- **[`ComfyUI-Anima-LoRA-ControlNet-Patch`](https://github.com/INuBq8/ComfyUI-Anima-LoRA-ControlNet-Patch):** Automatic dynamic patch across 28 / 40 / 52 block architectures.
- **Tips:**
  - Remapped 2B/2.9B character, style, and utility LoRAs (including 2K/slider LoRAs) transfer surprisingly well on `Anima-Gem-3.8B v1` at **`0.8–1.0`** strength!
  - Native 52-layer 3.8B LoRAs work directly with standard `Load LoRA` (no remapper needed).

---

## Zero-Shot Character & Pose Reference (`Anima-Role-Ref-KV`)

**`Anima-Gem-3.8B v1`** is **natively supported** by **[`AnticPan/Anima-Role-Ref-KV`](https://huggingface.co/AnticPan/Anima-Role-Ref-KV)** (`v3.1` & `v2.0` — upstream 52-block `28 → 52` routing merged and verified on `Anima-Gem-3.8B v1`!):
- Plug in **1 character reference image** (and optionally a **pose reference image**) to keep consistent OC / character identity across scenes — **no character LoRA training required**.
- Works seamlessly with the bundled `Semantic Connector v2` in ComfyUI (`comfyui-anima-3-8B`).

---

## Bonus: Native 1-Pass 4MP Generation & ~0.4s Upscaling

Two verified ways to get razor-sharp **~4MP (`2K`)** outputs from `Anima-Gem-3.8B v1`:

### Option A — Native 1-Pass 4MP LoRA (`Anima Native 2K` by `Mike_832`, No Hires Fix!)
- **[`Anima Native 2K — 1-Pass 4MP (Anima-Gem-3.8B v1.0)`](https://civitai.com/models/3087556?modelVersionId=3528954)** (`anima_native_2k_gem38b_v1.safetensors`, `70 MB`): a native **52-layer** DPO utility LoRA trained specifically on `Anima-Gem-3.8B v1`!
- Unlocks razor-sharp **1-pass native `2K–4.8MP`** generation (`2048×2048`, `1664×2496`, `2560×1408`, `2688×1152`) directly with stock `Load LoRA` (no remapper, no Hires Fix, no TiledDiffusion — pair with `VAEDecodeTiled` on lower-VRAM cards).

### Option B — Instant 4MP Upscaling in ~0.4s with Steppe 2.0

Because Anima-3.8B uses the **Wan 2.1 VAE** latent space (`qwen_image_vae`), you can drop **[ComfyUI-Steppe](https://github.com/TensorForger/ComfyUI-Steppe)** (`Steppe 2.0`) directly between `KSampler` and `VAEDecode` for a **1-step 2× latent upscale to ~4MP** with zero face drift and zero ESRGAN over-sharpening:

| Decode / Upscale Path (exact same `Anima-Gem-3.8B v1` latent) | Time (Blackwell) | Output | Notes |
|---|---:|---:|---|
| Native `qwen_image_vae` (`1×`) | `156 ms` | `~1 MP` | Crisp 2D baseline |
| **`Steppe-Wan2.1` (`200M`, 1-step `2×`) → `qwen_image_vae`** | **`416 ms`** | **`~4 MP`** | **Recommended 4MP path** — 1 extra node, 1 tiny 200M file, preserves pure 2D vibe & smooth vector-like lineart |
| `Wan2.1→AyVAE-2D` → `Steppe-AyVAE-2D` (`500M`, `2×`) → `AyVAE-2D` | `665 ms` | `~4 MP` | `+6.9%` sharper 4MP edges on thick cel-shaded lineart |

<details>
<summary><strong>Click to view 1:1 4MP pixel zoom crops (Lanczos 2× vs. AyVAE 1× vs. Steppe-Wan2.1 2× vs. Steppe-AyVAE-2D 2×)</strong></summary>

![Steppe 2.0 1:1 4MP Zoom Crops on Anima-Gem-3.8B v1](assets/v1_steppe2_4mp_crops.jpg)

</details>

---

## Benchmarks

All 3.8B evaluations run in a single ComfyUI session (`res_multistep` + `beta`, `steps=30`, `CFG=5.0`, `bf16`, identical seeds per prompt) and are scored by position-debiased blind pairwise judging + continuous expected-value scoring via **`gemini-decision-2`**.

### 1. Definitive 24-Prompt Held-Out Final Showdown
- **Group L (8 prompts):** All 8 official `lylogummy/Anima-3.8B` public README prompts (signs, mirror room, kanji calligraphy, 3-girl cafe, anime pairs, dynamic action).
- **Group C (8 prompts):** 8 `lilting.ch` camera/composition & 4-girl rock band adherence presets.
- **Group D (8 prompts):** 8 held-out pure-2D anime, multi-line typography (`"NITRO-FUEL"`, `"OPEN"`, `"HOT COFFEE"`), bare-negative portrait/dark, and held-out `@artist` (`@mika pikazo`, `@ask`) tests.

| Model | ALL (24) | Group L (8) | Group C (8) | Group D (8) | 2D Craft | Prompt Adh | Face/Eyes | Artf ↓ | 2.5D ↓ | Blind H2H vs. `V6_clean` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `DeltaMix 3.8 1.1 V6_clean` | `0.3825` | `0.3405` | `0.5097` | `0.2975` | `0.614` | `0.736` | `0.664` | `0.448` | `0.133` | ref |
| **`Anima-Gem-3.8B v1` (`ta_gem65_v645`, shipped)** | **`0.4362`** | **`0.3944`** | **`0.5289`** | **`0.3854`** | **`0.638`** | **`0.778`** | **`0.686`** | **`0.388`** | **`0.090`** | **`15W / 6T / 3L (+0.2418)`** |
| *Ablation: `v1 + 0.5× RL` (`rl_soup_half`)* | `0.4375` | `0.4051` | `0.5215` | `0.3860` | `0.637` | `0.778` | `0.681` | `0.379` | `0.095` | `13W / 8T / 3L (+0.2356)` *(lost to `v1` `-0.0286`)* |
| *Ablation: `v1 + 1.0× RL` (`rl_soup_40_80`)* | `0.4236` | `0.3621` | `0.5358` | `0.3728` | `0.628` | `0.782` | `0.680` | `0.405` | `0.101` | `12W / 10T / 2L (+0.2054)` *(lost to `v1` `-0.0049`)* |

Per-group blind H2H of **`Anima-Gem-3.8B v1`** vs. `DeltaMix V6_clean`:
- **Group L (`lylogummy`):** **`5W / 2T / 1L` (`+0.2788`)**
- **Group C (`lilting.ch`):** **`4W / 3T / 1L` (`+0.1598`)**
- **Group D (`daily 2D / text / bare-neg`):** **`6W / 1T / 1L` (`+0.2868`)**

### 2. Cross-Architecture Progression (12-Prompt 3.8B Core Suite)

| Checkpoint | Architecture | Composite (12) | 2D | Adh | Face | Anat ↓ | 2.5D ↓ | Blind H2H |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `Anima-3.8B-v1.1` *(raw base)* | 52L (`Qwen3.5-4B`) | `0.2297` | `0.441` | `0.697` | `0.541` | `0.272` | `0.198` | — |
| `DeltaMix 3.8 1.1 V6_clean` | 52L (`Qwen3.5-4B`) | `0.3633` | `0.576` | `0.802` | `0.647` | `0.224` | `0.200` | `v1` wins `4W/7T/1L (+0.0968)` |
| `Anima-Gem-2.9B v3` | 40L (`Qwen3-0.6B`) | — | — | — | — | — | — | `v1` wins **`7W/3T/2L (+0.1948)`** |
| **`Anima-Gem-3.8B v1` (`ta_gem65_v645`)** | **52L (`Qwen3.5-4B`)** | **`0.4177`** | **`0.592`** | **`0.816`** | **`0.676`** | **`0.202`** | **`0.144`** | **Beats every baseline** |

---

## Known Limitations

- **VRAM & speed:** At 52 layers + `Qwen3.5-4B`, `Anima-3.8B` is heavier than 2.9B (`8.81 GB` diffusion checkpoint + `Qwen3.5-4B` TE). Use `bf16` (or GGUF/FP8 quantization on 8–12 GB cards) and ComfyUI's built-in smart offloading.
- **Derivative lineage:** `Anima-Gem-3.8B v1` is a shelf-aware task-arithmetic merge combining `Anima-Gem-2.9B v3`, `_Luner_`'s `DeltaMix 3.8 1.1 V6_clean`, and `lylogummy/Anima-3.8B-v1.1`.
- **2B / 2.9B LoRA compatibility:** Because `Anima-3.8B` has 52 interleaved blocks, standard 28-block (2B) or 40-block (2.9B) LoRAs must be loaded through a block remapper (see **Using 2B & 2.9B LoRAs on Anima-Gem-3.8B** above).
- **Dense text & small background hands:** Major signage (`"OPEN"`, `"HOT COFFEE"`, `"NITRO-FUEL"`, `"ANIMA 3.8B"`) is dramatically stronger than 2.9B, though tiny secondary labels in crowded scenes can still occasionally misspell a letter.

---

## Community & Support / コミュニティ・開発支援

- **Discord (RU / EN Anima Community):** **[Russian Underground Waifu Enjoyers](https://discord.gg/cHmzfB8mkN)** — early test builds, ComfyUI/reForge help, LoRA/INT8 tips & showcases.
- **Support GPU Training:** All **Anima-Gem** checkpoints, INT8 quants, and LoRAs stay **100% free & open-weights** on Hugging Face and Civitai. If these models help your art or projects, you can help fund A100 / H100 GPU hours for upcoming releases (**Anima-Gem-3.8B Turbo LoRA**, **Anima-Gem-3.8B v2**, and ecosystem patches) on **[Boosty](https://boosty.to/aivv73)** *(select **USD `$`** at checkout for international Visa / Mastercard)*.

> **日本語:** Anima-Gemシリーズのモデル・INT8版・Turbo LoRAはすべて無料公開を続けます。次期モデル学習用のGPUレンタル費用へのご支援は **[Boosty (`boosty.to/aivv73`)](https://boosty.to/aivv73)** よりお願いいたします（※海外カード決済時は通貨を **USD** に設定してください）。

---

## License & Acknowledgements

- Released under the **[CircleStone Labs Non-Commercial License v1.2](LICENSE.md)** as a derivative model. The non-commercial restriction applies to model weights (and certain hosted services); generated images may be used commercially under its terms.
  > The CircleStone Model is licensed by CircleStone Labs LLC under the CircleStone Non-Commercial License. Copyright CircleStone Labs LLC.
- This is an independent community release and is **not** an official CircleStone Labs product, nor endorsed or verified by CircleStone Labs.
- Built on NVIDIA Cosmos (`nvidia/Cosmos-Predict2-2B-Text2Image`); the [NVIDIA Open Model License Agreement](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) also applies to derivative models.
- **Huge thanks & credits:**
  - **`_Luner_` (Ajax)** — **[_Luner_ on Civitai](https://civitai.com/user/_Luner_)** for **`DeltaMix 3.8 1.1 V6_clean`** (52-layer structural backbone & `G2_52` blocks — huge thank you for permission and feedback!)
  - **`lylogummy`** — **[lylogummy/Anima-3.8B-v1.1](https://huggingface.co/lylogummy/Anima-3.8B-v1.1)** (52-layer `Anima-3.8B` architecture, `Qwen3.5-4B` integration, native `llm_adapter` & Semantic Connector v2)
  - **`GumGum10`** — **[GumGum10/comfyui-anima-3-8B](https://github.com/GumGum10/comfyui-anima-3-8B)** (ComfyUI `anima.3-8B-v2` single-file loader & Semantic Connector v2 support)
  - **`silvermoong`** — **[SilvermoonMix-Anima-Evolved](https://huggingface.co/silvermoong/SilvermoonMix-Anima-Evolved)** (upstream lineage via `Anima-Gem-2.9B v3`)
  - **`Gazingstars123`** — **[Anima-2.9B](https://huggingface.co/Gazingstars123/Anima-2.9B)** (40-layer intermediate expansion)
  - **`CircleStone Labs LLC`** — **[circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima)** (original Anima model & VAE)
  - **`TensorForger`** — **[ComfyUI-Steppe](https://github.com/TensorForger/ComfyUI-Steppe)** (`Steppe 2.0` 1-step 2× latent upscaler)
  - Artist/character indexes: [anima.mooshieblob.com](https://anima.mooshieblob.com/) & [animadex.net](https://animadex.net/)
