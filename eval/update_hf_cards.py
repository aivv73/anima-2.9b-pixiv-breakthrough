"""15-Second Free CPU Colab Script: Update BOTH Hugging Face Model Cards + New Killer 3x3 Showcase!

Updates:
  1. `zamay/Anima-Gem-3.8B`:
       - Rebuilds `assets/v1_showcase_3x3.jpg` using the top 9 Civitai/Playground bangers
         (Megumin on capybara "EXPLOSION!", 90s "NEO TOKYO 2099", Miku on giraffe,
          @mika pikazo 4MP leap, flooded railway 4MP, @ask library 4MP, rainy ramen,
          Burnice "NITRO-FUEL", Frieren+Miku+Fern "OPEN").
       - Uploads updated `README.md` (adds `qwen_3_06b_base.safetensors` + 2B/2.9B LoRA remapper guide).
  2. `zamay/Anima-Gem-2.9B`:
       - Uploads updated `README.md` (adds top link banner to `zamay/Anima-Gem-3.8B` +
         2B LoRA remapper guide + filled `v3` hashes).
"""

from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import HfApi
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
DRIVE = Path("/content/drive/MyDrive")
PLAY = DRIVE / "anima_gem_38b_playground"
SHOW = DRIVE / "anima_waifu_breakthrough" / "v38b_final_showdown_24" / "images" / "ta_gem65_v645"

TOP9_PATHS = [
    PLAY / "gem38b_20261221_220519_s862790811968599_896x1152.png",   # Megumin on capybara "EXPLOSION!"
    PLAY / "gem38b_20261221_221132_s588847287593033_896x1152.png",   # 90s "NEO TOKYO 2099"
    PLAY / "gem38b_20261221_214448_s413164542598590_896x1152.png",   # Hatsune Miku on giraffe
    PLAY / "gem38b_20261221_220808_s1073414180111227_1664x2432.png", # @mika pikazo 4MP skyscraper leap
    PLAY / "gem38b_20261221_220947_s745075032974670_2304x1792.png",  # Flooded railway reflection 4MP
    PLAY / "gem38b_20261221_221241_s927563606920490_2048x2048.png",  # @ask marble library 4MP
    PLAY / "gem38b_20261221_220250_s584345244954347_1152x896.png",   # Rainy Tokyo ramen stall
    SHOW / "D01_nitro_fuel.png",                                     # Burnice "NITRO-FUEL"
    SHOW / "D02_frieren_miku_fern.png",                              # Frieren + Miku + Fern "OPEN"
]


def build_showcase_3x3(paths: list[Path], out_path: Path, cell: int = 640) -> None:
    pad = 12
    canvas = Image.new("RGB", (pad + 3 * (cell + pad), pad + 3 * (cell + pad)), (14, 17, 23))
    for idx, p in enumerate(paths):
        assert p.exists(), f"Missing showcase image: {p}"
        im = ImageOps.fit(Image.open(p).convert("RGB"), (cell, cell), method=Image.Resampling.LANCZOS)
        r, c = divmod(idx, 3)
        canvas.paste(im, (pad + c * (cell + pad), pad + r * (cell + pad)))
    canvas.save(out_path, quality=94)
    print(f"Built {out_path} ({canvas.size[0]}x{canvas.size[1]}, {out_path.stat().st_size / 1e3:.0f} KB)", flush=True)


def main() -> None:
    token = os.environ.get("HF_TOKEN")
    assert token, "HF_TOKEN env var is required!"
    api = HfApi(token=token)

    out_grid = Path("/tmp/v1_showcase_3x3.jpg")
    build_showcase_3x3(TOP9_PATHS, out_grid)

    # 1) Update zamay/Anima-Gem-3.8B
    print("Uploading updated README.md + new v1_showcase_3x3.jpg -> zamay/Anima-Gem-3.8B...", flush=True)
    api.upload_file(
        path_or_fileobj=str(out_grid),
        path_in_repo="assets/v1_showcase_3x3.jpg",
        repo_id="zamay/Anima-Gem-3.8B",
        repo_type="model",
        commit_message="Update v1_showcase_3x3.jpg with best Civitai/4MP showcase generations",
    )
    api.upload_file(
        path_or_fileobj=str(ROOT / "release_v1" / "hf_readme_38b_v1.md"),
        path_in_repo="README.md",
        repo_id="zamay/Anima-Gem-3.8B",
        repo_type="model",
        commit_message="Add qwen_3_06b_base shared TE note and 2B/2.9B LoRA remapping guide",
    )

    # 2) Update zamay/Anima-Gem-2.9B
    print("Uploading updated README.md -> zamay/Anima-Gem-2.9B...", flush=True)
    api.upload_file(
        path_or_fileobj=str(ROOT / "release_v1" / "README.md"),
        path_in_repo="README.md",
        repo_id="zamay/Anima-Gem-2.9B",
        repo_type="model",
        commit_message="Link Anima-Gem-3.8B v1 and add 2B LoRA remapping guide",
    )

    print("\n✅ DONE! Both HF cards updated:", flush=True)
    print("  - https://huggingface.co/zamay/Anima-Gem-3.8B", flush=True)
    print("  - https://huggingface.co/zamay/Anima-Gem-2.9B", flush=True)


if __name__ == "__main__":
    main()
