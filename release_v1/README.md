---
license: other
license_name: circlestone-labs-non-commercial-license
license_link: LICENSE.md
language:
  - en
base_model:
  - Gazingstars123/Anima-2.9B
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
  - spare
  - colors
---

# Anima-Gem-2.9B v1

**Pure 2D Japanese Pixiv anime** post-training release built on **[Gazingstars123/Anima-2.9B](https://huggingface.co/Gazingstars123/Anima-2.9B)** (Preview v1 — 40-layer `CosmosTransformer3DModel` + `Qwen3-0.6B` + `AnimaLLMAdapter` + Wan VAE).

Designed for crisp, authentic **2D cel & painterly anime illustration** with strong anti-2.5D/CGI bias while preserving Anima's `@artist` styles and canonical character knowledge.

![Anima-Gem-2.9B v1 Hero Showcase](assets/hero_banner.jpg)

## Highlights
- **91.4% blind pairwise win rate (`32/35`, margin `+0.306`)** vs. base `Anima-2.9B` across a 36-prompt Pixiv 2D benchmark — all 5 quality axes improve and all 4 defect axes drop.
- **87.5% blind pairwise win rate (`21/24`, margin `+0.286`)** on a held-out knowledge-preservation eval (**12/12** canonical characters won and retained/restored canon details; **12/12** `@artist` styles preserved, **9/12** pairwise wins).
- **Drop-in ComfyUI & SD WebUI Forge Neo single file (`Anima-Gem-2.9B-v1.safetensors`, 928 BF16 tensors, `5.84 GB`)** — converted to the exact `net.*` layout of `Anima-2.9B-preview-v1.safetensors` with the **harmonized `llm_adapter` bundled inside**.
- **Beats `Nova Orange AM` on pure 2D aesthetic (`19/36 = 52.8%`, `+0.028`)** in blind head-to-head comparison, while remaining a lighter, lineart-forward niche v1 (see [Known Limitations](#known-limitations-v1)).

---

## Files in This Repository

| Path | Size | Format / Notes |
|---|---:|---|
| `Anima-Gem-2.9B-v1.safetensors` | `~5.84 GB` | **Recommended single-file checkpoint** (BF16, 928 keys: 40-layer transformer + bundled harmonized `llm_adapter` + `pos_embedder` buffers). Exact drop-in replacement for `Anima-2.9B-preview-v1.safetensors` in ComfyUI & Forge Neo. |
| `diffusers_merged/` | `~7.4 GB` | Full Diffusers pipeline (`transformer`, harmonized `llm_adapter`, `text_encoder`, `vae`, `scheduler`, tokenizers, custom `pipeline.py`). |
| `assets/` | `~4.5 MB` | Showcase grids and benchmark comparison sheets. |
| `examples/` | `~4.5 MB` | 4 lossless full-resolution PNG outputs for 1:1 inspection. |
| `LICENSE.md` | `18 KB` | CircleStone Labs Non-Commercial License v1.2. |

Required shared components for ComfyUI / Forge Neo (from **[circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima)**):
- **Text Encoder:** [`qwen_3_06b_base.safetensors`](https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/text_encoders/qwen_3_06b_base.safetensors) → `ComfyUI/models/text_encoders/`
- **VAE:** [`qwen_image_vae.safetensors`](https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/vae/qwen_image_vae.safetensors) → `ComfyUI/models/vae/`

---

## Quick Start

### ComfyUI & SD WebUI Forge Neo
1. Update **ComfyUI** to `>= 0.33.1` (native `Anima-2.9B` support) — or install [ComfyUI-Anima-2.9B](https://github.com/gazingstars123/ComfyUI-Anima-2.9B) on older versions. Forge Neo is natively supported.
2. Put `Anima-Gem-2.9B-v1.safetensors` into `models/diffusion_models/` (ComfyUI) or `models/Stable-diffusion/` (Forge Neo).
3. Load `qwen_3_06b_base.safetensors` as Text Encoder (`anima`) and `qwen_image_vae.safetensors` as VAE.
4. No separate `llm_adapter` file is required — it is bundled directly inside `Anima-Gem-2.9B-v1.safetensors`.

### Recommended Settings
- **Steps:** `28–50` (benchmarks run at `28`)
- **CFG:** `3.5–5.0` (benchmarks run at `4.5`)
- **Sampler / Scheduler:** `euler` + `sgm_uniform` (or `er_sde` for crisper flat 2D lines; `res_multistep` + `linear_quadratic` for stronger high-noise composition)
- **Resolutions:** `896×1152`, `1024×1024`, `1152×896`, `832×1216`, `1216×832`
- **Default Negative Prompt:**
  ```text
  worst quality, low quality, blurry, jpeg artifacts, watermark, signature, text, 3d, cgi, 2.5d, semi-realistic, photorealistic, plastic skin, bad anatomy, bad hands, extra fingers, fused fingers, missing fingers, mutated hands, deformed eyes
  ```

### Diffusers (Python)
```python
import importlib.util, sys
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
    sys.modules[name] = mod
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

img = pipe(
    prompt="1girl, solo, @om nk2007, cycling, countryside road, bright blue sky, crisp summer clouds, pure 2D anime illustration",
    negative_prompt="worst quality, low quality, watermark, signature, text, 3d, 2.5d, plastic skin, bad anatomy, bad hands",
    width=1152,
    height=896,
    num_inference_steps=28,
    guidance_scale=4.5,
    generator=torch.Generator("cuda").manual_seed(42),
).images[0]
img.save("out.png")
```

### Prompting Tips
- Works best with **hybrid prompts**: Danbooru-style tags (lowercase, spaces instead of underscores) + concise natural-language scene/lighting description.
- Always pair character tags with their **series tag** (e.g., `megurine luka, vocaloid`, `zero two (darling in the franxx), darling in the franxx`). Avoid conflicting hair tags (e.g., adding `short hair` to `kasane teto (sv)` can override twin drills).
- Specify the **background, lighting, and palette explicitly** — short prompts with no background cues can default to light/white backgrounds or vignette frames in `v1`.
- Use `@artist` tags indexed on [anima.mooshieblob.com](https://anima.mooshieblob.com/) or [animadex.net](https://animadex.net/).

---

## Gallery

![Anima-Gem-2.9B v1 12-Image Gallery](assets/gallery_12.jpg)

---

## Benchmarks

All evaluations use position-debiased blind pairwise judging and continuous expected-value scoring via **`gemini-decision-2`** (`steps=28`, `CFG=4.5`, identical seeds across models).

### 1. Pixiv 2D Benchmark (36 prompts, 35 paired vs. Base)

| Stage | Composite | Pairwise vs. Base | 2D Aesthetic | Face/Eyes | Hands/Anat | Comp/Light | Prompt Adh | Artifacts ↓ | 2.5D/Plastic ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base `Anima-2.9B` | `0.429` | — | `0.591` | `0.688` | `0.535` | `0.482` | `0.817` | `0.328` | `0.058` |
| Stage 1 · Step 200 (SPARE) | `0.444` | `85.7%` (`+0.207`) | `0.610` | `0.710` | `0.549` | `0.510` | `0.822` | `0.368` | `0.050` |
| Stage 1 · Final (SFT) | `0.462` | `85.7%` (`+0.223`) | `0.617` | `0.717` | `0.559` | `0.474` | `0.831` | `0.360` | `0.044` |
| **Anima-Gem-2.9B v1 (RL)** | **`0.478`** | **`91.4%` (`+0.306`)** | **`0.624`** | `0.711` | **`0.565`** | **`0.483`** | **`0.837`** | **`0.300`** | `0.047` |

*(Stage 2 RL cut `has_artifacts_or_text` by `-0.060` and boosted `multi_character` from `0.351` → `0.467`. `has_anatomy_or_hand_defect` dropped `0.251 → 0.221`; `has_face_defect` dropped `0.067 → 0.054`.)*

![Training Progression: Base -> Step 200 -> Stage 1 -> Final v1](assets/progression_4way.jpg)

### 2. Held-Out Knowledge Preservation (24 prompts, 0 blocked)

Tested on 12 held-out `@artist` tags spanning 10 aesthetic facets + 2 curated artists ([anima.mooshieblob.com](https://anima.mooshieblob.com/)) and 12 characters (6 top + 6 mid, distinct series, [animadex.net](https://animadex.net/)):

| Split | Base | **v1** | Delta | Pairwise Wins |
|---|---:|---:|---:|---:|
| **All 24** | `0.431` | **`0.470`** | **`+0.039`** | **`21/24` (`87.5%`, `+0.286`)** |
| `@Artist` (12) | `0.415` | `0.419` | `+0.004` | `9/12` (`75.0%`; `12/12` styles preserved) |
| Characters · Top (6) | `0.408` | **`0.503`** | **`+0.094`** | **`6/6` (`100%`)** |
| Characters · Mid (6) | `0.484` | **`0.539`** | **`+0.055`** | **`6/6` (`100%`)** |

<details>
<summary><strong>Click to view all 12 Held-Out Characters (Base vs. v1)</strong></summary>

![Held-Out Characters: Base vs Anima-Gem-2.9B v1](assets/knowledge_chars.jpg)

</details>

<details>
<summary><strong>Click to view all 12 Held-Out @Artists (Base vs. v1)</strong></summary>

![Held-Out Artists: Base vs Anima-Gem-2.9B v1](assets/knowledge_artists.jpg)

</details>

### 3. Head-to-Head vs. `Nova Orange AM` (36 prompts)

| Sub-axis | `Anima-Gem-2.9B v1` Wins | Mean Margin |
|---|---:|---:|
| `aesthetic_2d_winner` | **`19/36` (`52.8%`)** | **`+0.028`** |
| `anatomy_winner` | `9/36` (`25.0%`) | `-0.213` |
| `overall_winner` | `7/36` (`19.4%`) | `-0.220` |

---

## Training Pipeline
1. **Golden 2025–2026 Pure-2D Pixiv Dataset (`6,682` images):**
   - `6,439` verified 2025–2026 pure-2D Pixiv artworks (`1,556` from 2026, `3,552` unique `@artist` tags) curated from `nyanko-devs/danbooru2026`, gated against 2.5D/CGI plastic with **`gemini-decision-2`**, deduplicated via **`gemini-embedding-2`**, and hybrid-captioned in native Anima syntax.
   - `243` hard-pose / complex-hands / 2-character pure-2D illustrations synthesized with **`gemini-nano-banana-3`** conditioned on real Pixiv references and gated by `gemini-decision-2`.
2. **Stage 1 — Joint 40-Layer Harmonization SFT + SPARE (HASTE Early-Stop):**
   - Rank-64 DoRA across all 40 `CosmosTransformer3DModel` blocks + low-LR `AnimaLLMAdapter` harmonization synchronizing Preview v1's 28 original blocks with its 12 inserted blocks, guided by **`SPARE`** affinity alignment on block 16/40 (steps 1–200) followed by pure Flow-Matching polish (`DetVal` `0.09887 → 0.09833`).
3. **Stage 2 — C2F-DiffusionNFT + COLORS Orthogonal RL:**
   - Online Flow-Matching RL (**DiffusionNFT**, ICLR 2026 Oral) with Coarse-to-Fine prompt exploration, **`gemini-decision-2`** multi-axis rewards, embedding diversity protection, and **`COLORS`** orthogonal QR subspace projection (`arXiv:2612.17876`, `kl_weight=0.05`, `beta_nft=1.0`) over 60% OC / 20% `@artist` / 10% character / 10% character+`@artist` rollouts.

---

## Known Limitations (`v1`)
- **Light/white background & occasional white-frame bias:** Auditing the `v1` dataset after training revealed that ~30% of samples carried `simple_background` / `white_background` / border tags. Without explicit scene/lighting cues, `v1` can default to lighter backgrounds, white vignette corners, or minimalist sketch-like finishes.
- **Occasional corner signatures or garbled text:** On rare prompts (and when invoking artists who sign heavily), small corner signatures or stall/neon gibberish can appear (`has_artifacts_or_text = 0.300` on `pixiv_v1`, `0.297` on `knowledge`).
- **Best niche vs. `v2` roadmap:** `v1` shines as a **pure-2D, clean-lineart, character- and `@artist`-faithful** model rather than a dense default-scene all-rounder. `v2` (planned) strips all empty/white-background, border, and signature-tagged images, adds watermark-masked loss, and raises `hands_anatomy` / `composition_lighting` / full-scene reward weights.

---

## License & Acknowledgements
- Released under the **[CircleStone Labs Non-Commercial License v1.2](LICENSE.md)** as a derivative model. As a derivative of `nvidia/Cosmos-Predict2-2B-Text2Image`, weights are also subject to the NVIDIA Open Model License. The non-commercial restriction applies to the model weights, not to generated images.
- Built on **[Gazingstars123/Anima-2.9B](https://huggingface.co/Gazingstars123/Anima-2.9B)**, **[CalamitousFelicitousness/Anima-2.9B-Preview-v1-Diffusers](https://huggingface.co/CalamitousFelicitousness/Anima-2.9B-Preview-v1-Diffusers)**, and **[circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima)**.
- Artist/character indexes: [anima.mooshieblob.com](https://anima.mooshieblob.com/) & [animadex.net](https://animadex.net/).
