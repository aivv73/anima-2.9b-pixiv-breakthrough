# Anima-2.9B Pixiv 2D Breakthrough (Track 2)

End-to-end post-training pipeline to push `Gazingstars123/Anima-2.9B` (40-layer CosmosTransformer3D + Qwen3-0.6B + AnimaLLMAdapter + Wan VAE) into an S-tier **pure 2D Pixiv anime** model (strictly anti-2.5D/CGI).

## Core Breakthrough Architecture
1. **Zero-Output-Token Multimodal Reward Engine (`reward/decision_reward.py`)**  
   Uses **`gemini-decision-2`** (`POST /v1beta/decisions`) to score every image in ~1s (`total_output_tokens = 0`) across 5 calibrated continuous rubrics (`pixiv_2d_aesthetic`, `face_eyes_craft`, `hands_anatomy`, `composition_lighting`, `prompt_adherence`) + 4 `noul` defect detectors with a **hard anti-2.5D penalty** (`is_25d_or_3d_plastic`). Also supports position-debiased blind pairwise judging (`compare_pair`).
2. **Multimodal Dedup & Anti-Mode-Collapse (`reward/embedding_diversity.py`)**  
   Uses **`gemini-embedding-2`** to eliminate near-duplicate compositions in the golden dataset and add group diversity bonuses during Flow-DPO rollout selection.
3. **Zero-Scraping Golden Pixiv 2D Dataset (`data/curate_danbooru.py` + `data/caption_hydrogen.py`)**  
   Filters `deepghs/danbooru2024-webp-4Mpixel/metadata.parquet` offline, downloads only selected IDs via `cheesechaser`, gates with `gemini-decision-2` + `gemini-embedding-2`, and generates Anima-native hybrid captions (no score tags!) via **`gemini-4-hydrogen`** (`thinking=LOW`).
4. **Stage 1: Joint 40-Layer Harmonization SFT (`train/train_sft_harmonize.py`)**  
   Trains high-rank DoRA/LoRA across all 40 transformer blocks + low-LR `AnimaLLMAdapter` to harmonize Preview v1's 28 frozen base layers with its 12 newly inserted layers.
5. **Stage 2: Margin-Weighted Iterative Flow-DPO (`train/generate_dpo_pairs.py` + `train/train_flow_dpo.py`)**  
   Uses exact CONST flow-matching DPO with zero extra VRAM for the frozen reference model (`transformer.disable_adapter()`), weighted by `gemini-decision-2` preference margin + SFT lineart anchor.

## Quickstart on Google Colab (A100 80GB / H100)
Open `notebooks/Anima_2_9B_Pixiv_Breakthrough.ipynb` in Colab (or via `colab-mcp`), store your `GEMINI_API_KEY` in Colab Secrets, and run Stages 0 → 1 → 2 → 3 with automatic Google Drive checkpointing.
