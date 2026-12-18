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
  - diffusers
  - flow-matching
  - diffusion-nft
  - model-soup
  - lora
---

# Anima-Gem-2.9B (`v2` & `v1.1`)

**Pure 2D Japanese Pixiv anime** post-training family on the 40-layer **Anima-2.9B** architecture (`CosmosTransformer3DModel` + `Qwen3-0.6B` + `AnimaLLMAdapter` + Wan VAE).

### Which version should I pick?
- **`Anima-Gem-2.9B-v2.safetensors` *(recommended for generation)*:** Pure-LoRA `DiffusionNFT` **50/50 weight-space soup** post-trained on **[silvermoong/SilvermoonMix-Anima-Evolved](https://huggingface.co/silvermoong/SilvermoonMix-Anima-Evolved) (`V2.3`)** with a frozen `0.75 / 0.25` blended `llm_adapter` (`circlestone-labs/Anima` `base-v1.0` + `Anima-2.9B`). Huge jump over `v1.1` on default scenes, lighting, natural language, and anatomy (`+0.0804` on Civitai-24, `#1` lowest anatomy defect `0.213` across all tested public 2.9B checkpoints, `0.4886` on Knowledge-24) while staying pure 2D Pixiv anime with strong `@artist` control.
- **`Anima-Gem-2.9B-v1.1.safetensors` *(recommended as a clean base for fine-tuning)*:** **100% first-party** (zero third-party merges) — trained directly on `Gazingstars123/Anima-2.9B` with the exact official frozen `anima-base-v1.0` `llm_adapter`. Kept available alongside `v2` for trainers and users who prefer a pure first-party lineage.

![Anima-Gem-2.9B v1.1 vs v2 Comparison](assets/v2_vs_v1_1_lizardon.jpg)

*(4-prompt `Lizardon1024` comparison suite, `Seed: 1`, `896×1152`, no `@artist` tags, minimal negative `worst quality, low quality, score_1`. `v2` rendered via Diffusers `Euler` / `28 steps` / `CFG 4.5`.)*

---

## What's New in `v2`

- **`+0.0804` composite gain over `v1.1` on Civitai-24 (`0.3639 → 0.4443`)** — and **`+0.0426` over original `SilvermoonMix V2.3` (`0.4017 → 0.4443`)** on 24 real high-reaction SFW Civitai Anima prompts (`Euler`, `28 steps`, `CFG 4.5`, identical seeds).
- **`0.4545` excluding long prose NL (20 prompts)** — beating `Nova Orange AM v7` (`0.4501`), `SilvermoonMix V2.3 + la2b` (`0.4390`), `SilvermoonMix V2.3` (`0.4214`), and `v1.1` (`0.4105`).
- **`#1` lowest `has_anatomy_or_hand_defect` (`0.213`)** and **`#1` highest `multi_or_action` (`0.351`)** across all 8 public Anima-2.9B checkpoints evaluated (including `Nova Orange AM v7` `0.235` / `0.341` and `Anima Delta Mix v8` `0.222` / `0.267`).
- **Cleaner than its exact training base (`SilvermoonMix V2.3 + la2b 0.75`):** wins **`14/24` (`58.3%`, `+0.050`)** blind pairwise on Civitai-24 across all three sub-axes (`anatomy 12/24 +0.048`, `2D aesthetic 14/24 +0.042`), and lifts Knowledge-24 from `0.4697 →` **`0.4886`** (`@artist` `0.460 →` **`0.473`**).
- **`19/24` (`79.2%`, `+0.225`) blind pairwise vs. `v1`** on held-out Knowledge-24 (`anatomy 19/24 +0.232`, `2D aesthetic 16/24 +0.105`).
- **Pure 2D without `@artist` tags:** fixes `v1.1`'s dark 2.5D drift on unstyled portraits and dramatically reduces blank/white-background defaults while keeping `is_25d_or_3d_plastic` at **`0.061`** (vs. `0.074` on `Nova Orange AM v7` and `Delta Mix v8`).
- **True drop-in 928-key single file (`5.84 GB`, BF16)** — exact `net.*` layout of `Anima-2.9B-preview-v1.safetensors` with the frozen blended `llm_adapter` bundled inside.

<details>
<summary><strong>Click to view full-resolution v2 2×2 showcase grid (1792×2304)</strong></summary>

![Anima-Gem-2.9B v2 2x2 Showcase](assets/v2_lizardon_2x2.jpg)

</details>

---

## Files in This Repository

| Path | Size | Format / Notes |
|---|---:|---|
| **`Anima-Gem-2.9B-v2.safetensors`** | `{{V2_SIZE_BYTES}}` bytes (`5.84 GB`) | **Recommended (`v2`)** — BF16, verified 928 keys (`SilvermoonMix V2.3` + `0.75/0.25` `llm_adapter` + 50/50 pure-LoRA `DiffusionNFT` soup). Drop-in for ComfyUI & Forge Neo.<br>SHA256: `{{V2_SHA256}}` · AutoV2: `{{V2_AUTOV2}}` |
| `Anima-Gem-2.9B-v1.1.safetensors` | `5,843,204,206` bytes (`5.84 GB`) | **100% first-party base (`v1.1`)** — BF16, 928 keys (`v1` transformer + official `anima-base-v1.0` `llm_adapter`, zero third-party merges).<br>SHA256: `7034cf9de189d63effa426ac329f1d6f25791fea9869db2d4ec2eb73535ff5d1` · AutoV2: `7034CF9DE1` |
| `Anima-Gem-2.9B-v1.safetensors` | `~5.84 GB` | Original `v1` release (retained for backward compatibility / reproducibility). |
| `diffusers_merged/` | `~7.4 GB` | Full Diffusers pipeline (**currently at `v1.1`** — for `v2`, use `Anima-Gem-2.9B-v2.safetensors`). |
| `assets/` | `~5.7 MB` | Showcase grids and benchmark comparison sheets. |
| `examples/` | `~4.5 MB` | 4 lossless full-resolution `v1` PNG outputs. |
| `LICENSE.md` | `18 KB` | CircleStone Labs Non-Commercial License v1.2. |

Required shared components for ComfyUI / Forge Neo (from **[circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima)**):
- **Text Encoder:** [`qwen_3_06b_base.safetensors`](https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/text_encoders/qwen_3_06b_base.safetensors) → `ComfyUI/models/text_encoders/`
- **VAE:** [`qwen_image_vae.safetensors`](https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/vae/qwen_image_vae.safetensors) → `ComfyUI/models/vae/`

---

## Quick Start

### ComfyUI & SD WebUI Forge Neo
1. Update **ComfyUI** to `>= 0.33.1` (native `Anima-2.9B` support) — or install [ComfyUI-Anima-2.9B](https://github.com/gazingstars123/ComfyUI-Anima-2.9B) on older versions. Forge Neo is natively supported.
2. Put `Anima-Gem-2.9B-v2.safetensors` into `models/diffusion_models/` (ComfyUI) or `models/Stable-diffusion/` (Forge Neo).
3. Load `qwen_3_06b_base.safetensors` as Text Encoder (`anima`) and `qwen_image_vae.safetensors` as VAE.
4. No separate `llm_adapter` file is required — it is bundled directly inside the `.safetensors` file.

### Recommended Settings
- **Steps:** `28–50` (benchmarks run at `28`)
- **CFG:** `3.5–5.0` (benchmarks run at `4.5`)
- **Sampler / Scheduler:** `euler` + `sgm_uniform` (or `er_sde` + `simple` around CFG `4.0` for crisp flat 2D lines; `res_multistep` + `linear_quadratic` for stronger high-noise composition)
- **Resolutions:** `896×1152`, `1024×1024`, `1152×896`, `832×1216`, `1216×832`, `1280×768`
- **Default Negative Prompt:**
  ```text
  worst quality, low quality, blurry, jpeg artifacts, watermark, signature, text, 3d, cgi, 2.5d, semi-realistic, photorealistic, plastic skin, bad anatomy, bad hands, extra fingers, fused fingers, missing fingers, mutated hands, deformed eyes
  ```

### Prompting Tips
- Works best with **hybrid prompts**: lowercase Danbooru-style tags (spaces instead of underscores) + concise natural-language scene/lighting description.
- Pair character tags with their **series tag** (e.g., `flandre scarlet, touhou`, `kitagawa marin, sono bisque doll wa koi wo suru`). Avoid conflicting hair tags.
- Supports `@artist` tags indexed on [anima.mooshieblob.com](https://anima.mooshieblob.com/) or [animadex.net](https://animadex.net/). Also handles **no-`@artist` prompts** cleanly in `v2`.

---

## Benchmarks

All evaluations use position-debiased blind pairwise judging and continuous expected-value scoring via **`gemini-decision-2`** (`Euler`, `steps=28`, `CFG=4.5`, identical seeds across models, `0` API-blocked outputs).

### 1. Real Civitai Anima Prompts (24 SFW prompts)

Evaluated across 6 categories (`character`, `portrait`, `artist_style`, `scene_atmosphere`, `multi_or_action`, `natural_language`):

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

*(Direct blind pairwise `v2` vs. `SilvermoonMix V2.3 + la2b`: **`14/24` (`58.3%`, `+0.050`)** overall, `12/24` (`+0.048`) anatomy, `14/24` (`+0.042`) 2D aesthetic. Vs. `Nova Orange AM v7`: `8/24` (`33.3%`, `-0.092`). Note on `Nat. Lang`: `civ23` (a 2-panel panda illustration) receives a pointwise `artf=0.60` penalty despite fixing the base model's book-fusion glitch; excluding that single outlier yields `0.4507` for `v2` vs. `0.4545` for `Nova Orange AM v7` and `0.4421` for `SilvermoonMix + la2b`.)*

### 2. Held-Out Knowledge Preservation (24 prompts)

12 held-out `@artist` tags (`anima.mooshieblob.com`) + 12 canonical characters (6 top + 6 mid, distinct series, `animadex.net`):

| Model | All 24 | `@Artist` (12) | Char Top (6) | Char Mid (6) | 2D | Face | Anat ↓ | 2.5D ↓ | vs. `v1` (pairwise) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Anima-Gem-2.9B v2`** | **`0.4886`** | **`0.473`** | `0.499` | `0.509` | **`0.651`** | **`0.720`** | `0.252` | **`0.059`** | **`19/24` (`79.2%`, `+0.225`)** |
| `SilvermoonMix V2.3 + la2b` | `0.4697` | `0.460` | `0.485` | `0.475` | `0.646` | `0.718` | `0.270` | `0.061` | `19/24` (`79.2%`, `+0.242`) |
| `Anima-Gem-2.9B v1` | `0.470` | `0.419` | `0.503` | `0.539` | — | — | — | — | ref |
| Base `Anima-2.9B` | `0.431` | `0.415` | `0.408` | `0.484` | — | — | — | — | — |

*(Across all 48 combined prompts, `v2` reaches **`0.4665`** mean composite — highest of all tested `v2` candidates, beating `SilvermoonMix + la2b` `0.4564`, `purelora150` `0.4524`, `purelora350` `0.4631`, and `dora34` `0.4632` — and wins `25/48` (`+0.023`) vs. `SilvermoonMix + la2b`.)*

### 3. `v2` Ablation — Why the 50/50 Soup Beats Both Parents

| Candidate | 48-img Mean | Civitai-24 | Excl. NL | Anat ↓ (civ) | Knowledge-24 | Knowledge Min | `@Artist` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `purelora150` (103 steps, `rel_l2=0.00089`) | `0.4524` | `0.4309` | `0.4314` | `0.231` | `0.4739` | `0.187` | `0.457` |
| `purelora350` (239 steps, `rel_l2=0.00123`) | `0.4631` | `0.4291` | `0.4342` | `0.226` | `0.4972` | `0.168` | `0.494` |
| **`v2` (`soup50`, `rel_l2=0.00079`)** | **`0.4665`** | **`0.4443`** | **`0.4545`** | **`0.213`** | `0.4886` | **`0.243`** | `0.473` |

In direct 48-image blind H2H, `purelora150` and `purelora350` tied `24/48` (`-0.011`) with exact mirror strengths (`purelora150` led Civitai-24 `15/24`, `purelora350` led Knowledge-24 `15/24` and `@artist 10/12`). Weight-space cosine similarity between their FP32 deltas is **`+0.089`** overall (`+0.091` MLP, `+0.086` attention, **`+0.218`** on `late_cv` blocks 30–39). Merging them linearly in weight space (`W_base + 0.5·Δ_150 + 0.5·Δ_350`) drops total `rel_l2` to `0.00079` (`0.64×` of `purelora350`), cancelling per-run RL noise while reinforcing the shared signal — raising both the average and the worst-case floor (`0.243` min on Knowledge-24).

---

## `v2` Training Recipe

1. **Base & Adapter Swap:** Started from **`SilvermoonMix-Anima29B-Evolved-V2.3`** and replaced its `llm_adapter` with a frozen `0.75 / 0.25` linear blend of official `circlestone-labs/Anima` (`anima-base-v1.0`) and `Anima-2.9B` Preview v1 (`lr=0`). Skipping Stage 1 SFT was deliberate: an ablation showed SFT on top of `SilvermoonMix + la2b` regressed Civitai-24 from `0.443 → 0.355`.
2. **Two Pure-LoRA `DiffusionNFT` Runs:** Online negative-aware Flow-Matching RL (**DiffusionNFT**, ICLR 2026 Oral) with Coarse-to-Fine prompt exploration, continuous multi-axis rewards from **`gemini-decision-2`**, and embedding diversity protection (`--no-dora`, split rank MLP `r=64` / attention `r=32`, `alpha=64`, `lr=1.5e-5`, `attn_lr_mult=0.50`, `late_cv_lr_mult=0.25` on blocks 30–39 `attn2.to_v`, `kl_weight=0.05`, `beta_nft=1.0`, `3` epochs, all conditioning/norm layers frozen):
   - **`purelora150`:** 150 prompts (`103` optimizer steps).
   - **`purelora350`:** 350 prompts (`1,286` unique rollouts, `239` optimizer steps).
3. **Exact Weight-Space Model Soup:** Merged the two FP32 `Linear` deltas (`0.5·Δ_150 + 0.5·Δ_350`) — avoiding `A`/`B` cross-term interference — and exported directly to a verified 928-key BF16 single file.

---

## Known Limitations
- **Third-party base in `v2`:** Unlike `v1.1` (100% first-party), `v2` builds on `silvermoong/SilvermoonMix-Anima-Evolved` (`V2.3`). If you want a clean first-party checkpoint for fine-tuning or merging, use **`Anima-Gem-2.9B-v1.1.safetensors`**.
- **Dark/dim lighting prompts:** Under explicit `dark, dim lighting` cues with dark outfits, `v2` can render slightly darker shadows than brighter community mixes (add `soft rim light`, `warm ambient light`, or `visible details in shadows` if you prefer higher midtone lift).
- **Minimalist high-contrast graphic prompts:** Occasional dark framing edges can still appear on stark 2-tone cel/poster prompts (`simple_background` / `borderless` or adding `border, letterbox` to the negative prompt removes them).
- **Diffusers folder:** `diffusers_merged/` remains at **`v1.1`** for now; use `Anima-Gem-2.9B-v2.safetensors` in ComfyUI / Forge Neo (or via `load_comfyui_into_anima_pipeline`).

---

<details>
<summary><strong>Historical v1 / v1.1 Benchmarks, Galleries & Diffusers Snippet</strong></summary>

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

repo_dir = Path(snapshot_download("zamay/Anima-Gem-2.9B", allow_patterns=["diffusers_merged/*"]))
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

## License & Acknowledgements

- Released under the **[CircleStone Labs Non-Commercial License v1.2](LICENSE.md)** as a derivative model. The non-commercial restriction applies to model weights (and certain hosted services); generated images may be used commercially under its terms.
  > The CircleStone Model is licensed by CircleStone Labs LLC under the CircleStone Non-Commercial License. Copyright CircleStone Labs LLC.
- This is an independent community release and is **not** an official CircleStone Labs product, nor endorsed or verified by CircleStone Labs.
- Built on NVIDIA Cosmos (`nvidia/Cosmos-Predict2-2B-Text2Image`); the [NVIDIA Open Model License Agreement](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) also applies to derivative models.
- **Credits:**
  - **`silvermoong`** — **[SilvermoonMix-Anima-Evolved](https://huggingface.co/silvermoong/SilvermoonMix-Anima-Evolved)** (`V2.3`, base transformer for `v2`)
  - **`CircleStone Labs LLC`** — **[circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima)** (`anima-base-v1.0` `llm_adapter`, original Anima model)
  - **`Gazingstars123`** — **[Anima-2.9B](https://huggingface.co/Gazingstars123/Anima-2.9B)** (40-layer architecture & `v1`/`v1.1` base)
  - **`CalamitousFelicitousness`** — **[Anima-2.9B-Preview-v1-Diffusers](https://huggingface.co/CalamitousFelicitousness/Anima-2.9B-Preview-v1-Diffusers)**
  - Artist/character indexes: [anima.mooshieblob.com](https://anima.mooshieblob.com/) & [animadex.net](https://animadex.net/)
