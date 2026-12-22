"""End-to-end test of `shitagaki-lab/see-through` (SIGGRAPH 2026) on an `Anima-Gem-3.8B v1`
pure-2D anime character illustration (or any custom `--image-path`).

Pipeline:
  1. If `--image-path` is not provided, generates a crisp full-body standing anime character
     on a pure white background with `Anima-Gem-3.8B-v1` (ComfyUI).
  2. If the input image has no transparency (`alpha.min() == 255`), removes the background
     cleanly to RGBA (`isnet-anime` via `rembg`, falling back to clean white-bg flood matting).
  3. Runs `shitagaki-lab/see-through/inference/scripts/inference_psd.py --save_to_psd --tblr_split`
     at 1280 resolution (bf16).
  4. Renders a visual contact sheet (`grid_seethrough_layers.jpg`) showing the original image,
     reconstructed PSD composite, and EVERY extracted & inpainted RGBA layer over a checkerboard,
     and copies both the `.psd` and the grid to `--out-dir`.
"""

from __future__ import annotations

import argparse
import gc
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_PROMPT = (
    "masterpiece, best quality, newest, year 2025, 1girl, solo, full body, standing, "
    "looking at viewer, cheerful gentle smile, long flowing silver hair with a navy ribbon, "
    "sapphire blue eyes, stylish fantasy academy uniform with white blouse, navy pleated skirt, "
    "cropped capelet, knee-high socks, brown loafers, arms slightly apart, symmetrical standing pose, "
    "pure solid white background, simple background, crisp 2d Japanese Pixiv anime character sheet"
)
DEFAULT_NEG = (
    "worst quality, low quality, blurry, jpeg artifacts, watermark, signature, "
    "bad anatomy, bad hands, extra fingers, deformed eyes, complex background, scenery, shadow on ground, text"
)


def sh(cmd: List[str], cwd: Path, env: dict | None = None) -> None:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    p = subprocess.Popen(cmd, cwd=str(cwd), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert p.stdout is not None
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed ({rc}): {' '.join(cmd)}")


def generate_character_38b(comfy_dir: Path, dst_png: Path, prompt: str, seed: int) -> Path:
    from huggingface_hub import hf_hub_download
    from train.connector_v2_bridge import load_anima38b_package

    if str(comfy_dir) not in sys.path:
        sys.path.insert(0, str(comfy_dir))
    old_cwd = os.getcwd()
    os.chdir(str(comfy_dir))
    try:
        import comfy.model_management as mm
        import nodes

        te_dir = comfy_dir / "models" / "text_encoders"
        vae_dir = comfy_dir / "models" / "vae"
        dm_dir = comfy_dir / "models" / "diffusion_models"
        for d in (te_dir, vae_dir, dm_dir):
            d.mkdir(parents=True, exist_ok=True)

        def _link(repo: str, filename: str, d: Path) -> Path:
            dst = d / Path(filename).name
            if dst.exists() and dst.stat().st_size > 1000:
                return dst
            src = Path(hf_hub_download(repo, filename))
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            dst.symlink_to(src)
            return dst

        _link("circlestone-labs/Anima", "split_files/text_encoders/qwen_3_06b_base.safetensors", te_dir)
        _link("lylogummy/Anima-3.8B", "text_encoders/qwen35_4b.safetensors", te_dir)
        _link("circlestone-labs/Anima", "split_files/vae/qwen_image_vae.safetensors", vae_dir)
        ckpt = _link("zamay/Anima-Gem-3.8B", "Anima-Gem-3.8B-v1.safetensors", dm_dir)

        pkg = load_anima38b_package(comfy_dir)
        v2_mod = sys.modules[f"{pkg.__name__}.v2"]
        prompt_mod = sys.modules[f"{pkg.__name__}.prompt"]
        runtime_mod = sys.modules[f"{pkg.__name__}.semantic_v2_runtime"]
        AnimaQwen35Loader = pkg.NODE_CLASS_MAPPINGS["AnimaQwen35Loader"]

        clip06 = nodes.CLIPLoader().load_clip("qwen_3_06b_base.safetensors", type="stable_diffusion")[0]
        clip4b = AnimaQwen35Loader().load_clip("qwen35_4b.safetensors")[0]
        vae = nodes.VAELoader().load_vae("qwen_image_vae.safetensors")[0]
        ks, vd, ce = nodes.KSampler(), nodes.VAEDecode(), nodes.CLIPTextEncode()

        with torch.inference_mode():
            UnifiedPrompt = prompt_mod.AnimaQwen35UnifiedPrompt
            native = UnifiedPrompt._encode_native(clip06, prompt)
            sem_states, sem_mask = UnifiedPrompt._encode_semantic_layers(clip4b, prompt)
            sem_states = [t.cpu() if torch.is_tensor(t) else t for t in sem_states] if isinstance(sem_states, list) else sem_states.cpu()
            sem_mask = sem_mask.cpu() if torch.is_tensor(sem_mask) else sem_mask
            neg = ce.encode(clip06, DEFAULT_NEG)[0]

        del clip06, clip4b
        mm.unload_all_models()
        mm.soft_empty_cache()

        model = v2_mod.load_bundled_v2_model(str(ckpt), disable_dynamic=True)
        dm = model.model.diffusion_model
        with torch.inference_mode():
            native_source, native_meta = native[0]
            pos, _ = runtime_mod.emit_conditioning(
                expanded_adapter=dm.anima_v2_connector,
                native_adapter=dm.llm_adapter,
                native=native,
                native_source=native_source,
                native_metadata=native_meta,
                semantic_states=sem_states,
                semantic_mask=sem_mask,
                adapter_strength=1.0,
                architecture=prompt_mod.V2_ARCHITECTURE,
                checkpoint_path=ckpt.name,
            )
            lat = {"samples": torch.zeros([1, 16, 1280 // 8, 832 // 8])}
            t0 = time.perf_counter()
            samp = ks.sample(model, seed, 30, 5.0, "res_multistep", "beta", pos, neg, lat, denoise=1.0)[0]
            img_t = vd.decode(vae, samp)[0]
            arr = (img_t[0].detach().clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
            im = Image.fromarray(arr[:, :, :3])
            dst_png.parent.mkdir(parents=True, exist_ok=True)
            im.save(dst_png)
            print(f"[Anima-Gem-3.8B] Generated character in {time.perf_counter() - t0:.2f}s -> {dst_png}", flush=True)

        del model, vae
        mm.unload_all_models()
        mm.soft_empty_cache()
        torch.cuda.empty_cache()
        gc.collect()
    finally:
        os.chdir(old_cwd)
    return dst_png


def ensure_transparent_rgba(src_png: Path, dst_rgba: Path) -> Path:
    im = Image.open(src_png).convert("RGBA")
    arr = np.asarray(im)
    if arr[..., 3].min() < 250:
        im.save(dst_rgba)
        print(f"[Matting] Input already has transparency -> {dst_rgba}", flush=True)
        return dst_rgba

    try:
        from rembg import new_session, remove
        print("[Matting] Running rembg (isnet-anime) for crisp RGBA cutout...", flush=True)
        sess = new_session("isnet-anime")
        cut = remove(im, session=sess)
        cut.save(dst_rgba)
        print(f"[Matting] Saved transparent RGBA -> {dst_rgba}", flush=True)
        return dst_rgba
    except Exception as exc:
        print(f"[Matting] rembg unavailable ({exc}); falling back to border white flood-fill...", flush=True)
        import cv2
        rgb = arr[..., :3]
        h, w = rgb.shape[:2]
        white_mask = ((rgb[..., 0] > 240) & (rgb[..., 1] > 240) & (rgb[..., 2] > 240)).astype(np.uint8)
        ff = white_mask.copy()
        flood_pad = np.zeros((h + 2, w + 2), dtype=np.uint8)
        for sx, sy in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
            if ff[sy, sx] == 1:
                cv2.floodFill(ff, flood_pad, (sx, sy), 2)
        bg = (ff == 2)
        alpha = np.where(bg, 0, 255).astype(np.uint8)
        out = np.dstack([rgb, alpha])
        Image.fromarray(out).save(dst_rgba)
        print(f"[Matting] Saved flood-fill RGBA -> {dst_rgba}", flush=True)
        return dst_rgba


def make_checkerboard(w: int, h: int, cell: int = 16) -> Image.Image:
    yy, xx = np.mgrid[0:h, 0:w]
    board = (((xx // cell) + (yy // cell)) % 2).astype(np.uint8)
    c0 = np.array([218, 222, 228], dtype=np.uint8)
    c1 = np.array([186, 192, 200], dtype=np.uint8)
    rgb = np.where(board[..., None] == 0, c0, c1)
    return Image.fromarray(rgb, mode="RGB")


def composite_on_checker(rgba: Image.Image, tile_w: int, tile_h: int) -> Image.Image:
    s = min(tile_w / rgba.width, tile_h / rgba.height)
    nw, nh = max(1, int(round(rgba.width * s))), max(1, int(round(rgba.height * s)))
    r = rgba.resize((nw, nh), Image.Resampling.LANCZOS)
    bg = make_checkerboard(tile_w, tile_h, cell=14).convert("RGBA")
    bg.alpha_composite(r, ((tile_w - nw) // 2, (tile_h - nh) // 2))
    return bg.convert("RGB")


def render_psd_grid(orig_rgba: Path, psd_path: Path, out_grid: Path, cols: int = 5, tile_w: int = 340) -> List[str]:
    from psd_tools import PSDImage

    psd = PSDImage.open(str(psd_path))
    pw, ph = psd.size
    tile_h = int(round(tile_w * (ph / pw)))

    tiles: List[Tuple[str, Image.Image]] = []
    orig_im = Image.open(orig_rgba).convert("RGBA")
    tiles.append(("0. Input RGBA", composite_on_checker(orig_im, tile_w, tile_h)))

    comp = psd.composite()
    if comp is not None:
        tiles.append(("1. PSD Composite", composite_on_checker(comp.convert("RGBA"), tile_w, tile_h)))

    layer_names: List[str] = []
    # Iterate top-to-bottom visually
    for idx, layer in enumerate(reversed(list(psd)), 1):
        full = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
        lim = layer.topil()
        if lim is not None:
            full.alpha_composite(lim.convert("RGBA"), (layer.left, layer.top))
        name = layer.name or f"layer_{idx}"
        layer_names.append(name)
        tiles.append((f"{idx}. {name}", composite_on_checker(full, tile_w, tile_h)))

    pad, hdr = 10, 28
    rows = math.ceil(len(tiles) / cols)
    total_w = pad + cols * (tile_w + pad)
    total_h = pad + rows * (hdr + tile_h + pad)
    canvas = Image.new("RGB", (total_w, total_h), (14, 17, 23))
    draw = ImageDraw.Draw(canvas)

    for i, (lbl, im) in enumerate(tiles):
        r, c = divmod(i, cols)
        x = pad + c * (tile_w + pad)
        y = pad + r * (hdr + tile_h + pad)
        draw.text((x + 6, y + 7), lbl[:34], fill=(235, 240, 248))
        canvas.paste(im, (x, y + hdr))

    out_grid.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_grid, quality=93)
    print(f"[Grid] Saved {len(layer_names)} layers -> {out_grid}", flush=True)
    return layer_names


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--see-through-dir", type=Path, default=Path("/content/see-through"))
    ap.add_argument("--comfy-dir", type=Path, default=Path("/content/ComfyUI"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/drive/MyDrive/anima_waifu_breakthrough/see_through_test"))
    ap.add_argument("--image-path", type=str, default="", help="Optional existing character PNG; if empty, generates one with Anima-Gem-3.8B-v1")
    ap.add_argument("--prompt", type=str, default=DEFAULT_PROMPT)
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--resolution", type=int, default=1280)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--tblr-split", action="store_true", default=True)
    args = ap.parse_args()

    st_dir = args.see_through_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path("/tmp/see_through_work")
    work_dir.mkdir(parents=True, exist_ok=True)

    # Ensure assets symlink in see-through root
    assets_link = st_dir / "assets"
    if not assets_link.exists():
        assets_link.symlink_to(st_dir / "common" / "assets")

    t0 = time.perf_counter()
    if args.image_path:
        raw_png = Path(args.image_path).resolve()
        assert raw_png.exists(), f"Image not found: {raw_png}"
    else:
        raw_png = out_dir / "anima_gem_38b_character_raw.png"
        generate_character_38b(args.comfy_dir.resolve(), raw_png, args.prompt, args.seed)

    rgba_png = out_dir / f"{raw_png.stem}_rgba.png"
    ensure_transparent_rgba(raw_png, rgba_png)

    # Run See-Through official inference_psd.py
    save_dir = work_dir / "layerdiff_output"
    if save_dir.exists():
        shutil.rmtree(save_dir)
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{st_dir / 'common'}:{env.get('PYTHONPATH', '')}".rstrip(":")

    cmd = [
        sys.executable,
        "inference/scripts/inference_psd.py",
        "--srcp", str(rgba_png),
        "--save_dir", str(save_dir),
        "--resolution", str(args.resolution),
        "--inference_steps", str(args.steps),
        "--seed", str(args.seed),
        "--save_to_psd",
    ]
    if args.tblr_split:
        cmd.append("--tblr_split")

    t_st = time.perf_counter()
    sh(cmd, cwd=st_dir, env=env)
    st_sec = round(time.perf_counter() - t_st, 1)

    # Locate generated PSD (excluding *_depth.psd) under work_dir (covers save_dir and its parent)
    psds = sorted(p for p in work_dir.rglob("*.psd") if not p.name.endswith("_depth.psd"))
    assert psds, f"No PSD produced under {work_dir}!"
    psd_src = psds[0]
    psd_dst = out_dir / f"{raw_png.stem}_seethrough.psd"
    shutil.copy2(psd_src, psd_dst)
    print(f"[See-Through] Finished in {st_sec}s -> {psd_dst} ({psd_dst.stat().st_size / 1e6:.1f} MB)", flush=True)

    # Render contact sheet of all RGBA layers
    grid_path = out_dir / "grid_seethrough_layers.jpg"
    layers = render_psd_grid(rgba_png, psd_dst, grid_path)
    print(f"[DONE] Total {time.perf_counter() - t0:.1f}s | {len(layers)} layers: {layers}", flush=True)


if __name__ == "__main__":
    main()
