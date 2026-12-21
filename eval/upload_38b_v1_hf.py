"""CPU-Only (~2 min) Hugging Face Release & Civitai Pack Builder for `Anima-Gem-3.8B v1`.

Runs on a FREE CPU Colab runtime (zero GPU required!):
  1. Verifies `Anima-Gem-3.8B-v1-ta_gem65_v645.safetensors` on Google Drive (1,358 keys, 52L,
     native `llm_adapter` + 190-tensor Semantic Connector v2) and computes exact SHA256 + AutoV2.
  2. Builds 3 clean public showcase grids from the verified `ta_gem65_v645` outputs:
       - `assets/v1_showcase_3x3.jpg`       (3x3 SFW showcase collage)
       - `assets/v1_compare_vs_v6clean.jpg` (2-column side-by-side: DeltaMix V6_clean vs Anima-Gem-3.8B v1)
       - `assets/v1_steppe2_4mp_crops.jpg`  (1:1 4MP Steppe 2.0 zoom crop comparison)
  3. Builds a ready-to-upload Civitai PNG pack on Google Drive (`release_38b_v1_civitai_pack/`)
     with A1111/Civitai-readable `parameters` PNGInfo embedded in every PNG (exact prompt,
     negative, seed, steps=30, CFG=5.0, res_multistep + Beta, model hash).
  4. Renders `release_v1/hf_readme_38b_v1.md` with exact SHA256 & AutoV2 and uploads the full
     release (`Anima-Gem-3.8B-v1.safetensors`, `README.md`, `LICENSE.md`, `assets/*`) to
     `https://huggingface.co/zamay/Anima-Gem-3.8B`.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

from huggingface_hub import HfApi
from PIL import Image, ImageDraw, ImageOps, PngImagePlugin
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]


def load_prompts_24() -> List[Dict[str, Any]]:
    """Extract PROMPTS_24 + STD_NEG/BARE_NEG purely via AST (zero heavy GPU imports on CPU Colab)."""
    src = (ROOT / "eval" / "ab_38b_final_showdown_24.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    ns: Dict[str, Any] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ("STD_NEG", "BARE_NEG"):
                ns[name] = ast.literal_eval(node.value)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "PROMPTS_24":
            # Evaluate list literal referencing STD_NEG / BARE_NEG only
            code = compile(ast.Expression(node.value), "<prompts_24>", "eval")
            return eval(code, {"__builtins__": {}}, ns)
    raise RuntimeError("Could not find PROMPTS_24 in eval/ab_38b_final_showdown_24.py")

REPO_ID = "zamay/Anima-Gem-3.8B"
HF_FILENAME = "Anima-Gem-3.8B-v1.safetensors"

DRIVE_ROOT = Path("/content/drive/MyDrive/anima_waifu_breakthrough")
MODEL_PATH = DRIVE_ROOT / "v38b_gem_x_deltamix_micro" / "export" / "Anima-Gem-3.8B-v1-ta_gem65_v645.safetensors"
SHOWDOWN_DIR = DRIVE_ROOT / "v38b_final_showdown_24" / "images"
STEPPE_CROPS = DRIVE_ROOT / "v38b_steppe2_test" / "grid_steppe2_crops.jpg"
CIVITAI_PACK_DIR = DRIVE_ROOT / "release_38b_v1_civitai_pack"

SHOWCASE_IDS = [
    "D01_nitro_fuel",
    "D02_frieren_miku_fern",
    "D04_konbini_coffee",
    "D05_bare_portrait",
    "D07_mikapikazo_skate",
    "D08_ask_conservatory",
    "L01_signs",
    "L04_3girls_cafe",
    "C08_4girl_band",
]

COMPARE_IDS = [
    ("D01_nitro_fuel", "Multi-Line Typography (Burnice NITRO-FUEL)"),
    ("D02_frieren_miku_fern", "3-Character + Neon Sign (Frieren / Miku / Fern)"),
    ("D04_konbini_coffee", "2-Character + Sign (HOT COFFEE)"),
    ("D05_bare_portrait", "Bare-Negative Portrait (Zero 2.5D Plastic)"),
]


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    total = path.stat().st_size
    done = 0
    t0 = time.time()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(16 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
            done += len(chunk)
    dt = time.time() - t0
    print(f"  SHA256 computed over {total / 1e9:.2f} GB in {dt:.1f}s", flush=True)
    return h.hexdigest()


def verify_bundle(path: Path) -> Dict[str, int]:
    assert path.exists(), f"Missing model file: {path}"
    with safe_open(str(path), framework="numpy") as f:
        keys = list(f.keys())
    n_total = len(keys)
    n_conn = sum(1 for k in keys if "anima_v2_connector" in k)
    n_la = sum(1 for k in keys if "llm_adapter" in k)
    n_blocks = len({k.split("blocks.")[1].split(".")[0] for k in keys if "blocks." in k})
    print(f"  Verified bundle: total={n_total} keys | blocks={n_blocks} | llm_adapter={n_la} | connector_v2={n_conn}", flush=True)
    assert n_total == 1358, f"Expected 1,358 keys, got {n_total}"
    assert n_blocks == 52, f"Expected 52 blocks, got {n_blocks}"
    assert n_conn == 190, f"Expected 190 connector tensors, got {n_conn}"
    return {"total_keys": n_total, "blocks": n_blocks, "llm_adapter": n_la, "connector_v2": n_conn}


def build_showcase_3x3(img_dir: Path, out_path: Path, cell: int = 576) -> None:
    pad = 12
    canvas = Image.new("RGB", (pad + 3 * (cell + pad), pad + 3 * (cell + pad)), (14, 17, 23))
    for idx, pid in enumerate(SHOWCASE_IDS):
        p = img_dir / f"{pid}.png"
        assert p.exists(), f"Missing showcase image: {p}"
        im = ImageOps.fit(Image.open(p).convert("RGB"), (cell, cell), method=Image.Resampling.LANCZOS)
        r, c = divmod(idx, 3)
        canvas.paste(im, (pad + c * (cell + pad), pad + r * (cell + pad)))
    canvas.save(out_path, quality=93)
    print(f"  Built {out_path.name} ({canvas.size[0]}x{canvas.size[1]}, {out_path.stat().st_size / 1e3:.0f} KB)", flush=True)


def build_compare_2col(base_dir: Path, v1_dir: Path, out_path: Path, target_w: int = 640) -> None:
    pad, hdr = 14, 34
    rows = []
    for pid, label in COMPARE_IDS:
        im_a = Image.open(base_dir / f"{pid}.png").convert("RGB")
        im_b = Image.open(v1_dir / f"{pid}.png").convert("RGB")
        h = int(round(im_a.height * (target_w / im_a.width)))
        im_a = im_a.resize((target_w, h), Image.Resampling.LANCZOS)
        im_b = im_b.resize((target_w, h), Image.Resampling.LANCZOS)
        rows.append((label, im_a, im_b, h))

    total_w = pad + 2 * (target_w + pad)
    total_h = pad + sum(hdr + h + pad for _, _, _, h in rows)
    canvas = Image.new("RGB", (total_w, total_h), (14, 17, 23))
    draw = ImageDraw.Draw(canvas)

    y = pad
    for label, im_a, im_b, h in rows:
        draw.text((pad + 4, y + 8), f"{label}  |  DeltaMix 3.8 1.1 V6_clean", fill=(195, 202, 215))
        draw.text((pad + target_w + pad + 4, y + 8), "Anima-Gem-3.8B v1 (ta_gem65_v645)", fill=(130, 235, 175))
        canvas.paste(im_a, (pad, y + hdr))
        canvas.paste(im_b, (pad + target_w + pad, y + hdr))
        y += hdr + h + pad

    canvas.save(out_path, quality=93)
    print(f"  Built {out_path.name} ({canvas.size[0]}x{canvas.size[1]}, {out_path.stat().st_size / 1e3:.0f} KB)", flush=True)


def build_civitai_png_pack(v1_dir: Path, pack_dir: Path, autov2: str, assets_dir: Path) -> None:
    pack_dir.mkdir(parents=True, exist_ok=True)
    by_id = {it["id"]: it for it in load_prompts_24()}
    for pid in SHOWCASE_IDS:
        it = by_id[pid]
        src = v1_dir / f"{pid}.png"
        im = Image.open(src).convert("RGB")
        w, h = im.size
        params = (
            f"{it['prompt']}\n"
            f"Negative prompt: {it['neg']}\n"
            f"Steps: 30, Sampler: res_multistep, Schedule type: Beta, CFG scale: 5.0, "
            f"Seed: {it['seed']}, Size: {w}x{h}, Model hash: {autov2.lower()}, Model: Anima-Gem-3.8B-v1"
        )
        pnginfo = PngImagePlugin.PngInfo()
        pnginfo.add_text("parameters", params)
        im.save(pack_dir / f"{pid}.png", pnginfo=pnginfo)
    for jpg in assets_dir.glob("*.jpg"):
        shutil.copy2(jpg, pack_dir / jpg.name)
    print(f"  Saved {len(SHOWCASE_IDS)} PNGInfo-tagged gallery PNGs + grids -> {pack_dir}", flush=True)


def main() -> None:
    token = os.environ.get("HF_TOKEN")
    assert token, "HF_TOKEN env var is required!"
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

    print("=== [1/4] Verifying 8.81 GB bundle & computing SHA256 / AutoV2 ===", flush=True)
    meta = verify_bundle(MODEL_PATH)
    size_bytes = MODEL_PATH.stat().st_size
    sha256 = compute_sha256(MODEL_PATH)
    autov2 = sha256[:10].upper()
    print(f"  SIZE   : {size_bytes:,} bytes ({size_bytes / 1e9:.2f} GB)", flush=True)
    print(f"  SHA256 : {sha256}", flush=True)
    print(f"  AutoV2 : {autov2}", flush=True)

    print("\n=== [2/4] Building public showcase grids & Civitai PNGInfo pack ===", flush=True)
    stage_dir = Path("/tmp/hf_stage_anima_gem_38b_v1")
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    assets_dir = stage_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    v1_img_dir = SHOWDOWN_DIR / "ta_gem65_v645"
    v6_img_dir = SHOWDOWN_DIR / "v6_clean_base"
    build_showcase_3x3(v1_img_dir, assets_dir / "v1_showcase_3x3.jpg")
    build_compare_2col(v6_img_dir, v1_img_dir, assets_dir / "v1_compare_vs_v6clean.jpg")
    if STEPPE_CROPS.exists():
        shutil.copy2(STEPPE_CROPS, assets_dir / "v1_steppe2_4mp_crops.jpg")
        print("  Copied v1_steppe2_4mp_crops.jpg", flush=True)

    build_civitai_png_pack(v1_img_dir, CIVITAI_PACK_DIR, autov2, assets_dir)
    (CIVITAI_PACK_DIR / "hashes.json").write_text(
        json.dumps(
            {
                "repo_id": REPO_ID,
                "filename": HF_FILENAME,
                "size_bytes": size_bytes,
                "sha256": sha256,
                "autov2": autov2,
                **meta,
                "direct_hf_url": f"https://huggingface.co/{REPO_ID}/resolve/main/{HF_FILENAME}",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n=== [3/4] Rendering README.md & staging LICENSE.md ===", flush=True)
    readme_tpl = (ROOT / "release_v1" / "hf_readme_38b_v1.md").read_text(encoding="utf-8")
    readme_out = readme_tpl.replace("{{V1_SHA256}}", sha256).replace("{{V1_AUTOV2}}", autov2)
    (stage_dir / "README.md").write_text(readme_out, encoding="utf-8")
    shutil.copy2(ROOT / "release_v1" / "LICENSE.md", stage_dir / "LICENSE.md")

    print(f"\n=== [4/4] Creating & uploading to https://huggingface.co/{REPO_ID} ===", flush=True)
    api = HfApi(token=token)
    api.create_repo(repo_id=REPO_ID, repo_type="model", exist_ok=True, private=False)

    t0 = time.time()
    api.upload_folder(
        repo_id=REPO_ID,
        repo_type="model",
        folder_path=str(stage_dir),
        commit_message="Add Anima-Gem-3.8B v1 README, LICENSE, and showcase assets",
    )
    print("  Uploaded README.md, LICENSE.md, and assets/", flush=True)

    api.upload_file(
        path_or_fileobj=str(MODEL_PATH),
        path_in_repo=HF_FILENAME,
        repo_id=REPO_ID,
        repo_type="model",
        commit_message="Upload Anima-Gem-3.8B-v1.safetensors (8.81 GB, 1,358 keys, all-in-one v2 bundle)",
    )
    dt = time.time() - t0
    print(f"\nDONE in {dt / 60:.2f}m!", flush=True)
    print(f"HF Repo    : https://huggingface.co/{REPO_ID}", flush=True)
    print(f"Direct URL : https://huggingface.co/{REPO_ID}/resolve/main/{HF_FILENAME}", flush=True)
    print(f"SHA256     : {sha256}", flush=True)
    print(f"AutoV2     : {autov2}", flush=True)
    print(f"Civitai PNGs with metadata: {CIVITAI_PACK_DIR}", flush=True)


if __name__ == "__main__":
    main()
