"""Remake favorite Anima rollout images on Anima-Gem-2.9B v1 (or any future Anima checkpoint).

Supports two modes:
  - txt2img: generates fresh variations from the exact matched prompts (and optional best C2F prompt).
  - img2img: performs Flow-Matching SDEdit (partial noise injection at sigma_start = strength)
             starting from an existing image to preserve exact pose/composition while upgrading
             linework, lighting, hands, and polish with the new model!
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.run_eval import DEFAULT_NEGATIVE
from train.common_anima import encode_image_to_normalized_latent, get_wan_vae_stats, load_anima_pipeline


@torch.no_grad()
def anima_flow_img2img(
    pipe,
    init_image: Image.Image,
    prompt: str,
    negative_prompt: str,
    width: int,
    height: int,
    strength: float = 0.45,
    num_inference_steps: int = 32,
    guidance_scale: float = 4.5,
    seed: int = 42,
) -> Image.Image:
    """Exact CONST Flow-Matching SDEdit (img2img) for AnimaTextToImagePipeline."""
    device = pipe._execution_device
    dtype = pipe.transformer.dtype

    prompt_embeds, neg_embeds = pipe.encode_prompt(
        prompt=prompt,
        negative_prompt=negative_prompt,
        do_classifier_free_guidance=guidance_scale > 1.0,
        device=device,
        dtype=dtype,
    )

    x_0 = encode_image_to_normalized_latent(pipe.vae, init_image, width, height, device=device)  # float32 [1,16,1,H/8,W/8]
    pipe.scheduler.set_timesteps(num_inference_steps, device=device)
    timesteps = pipe.scheduler.timesteps
    sigmas = pipe.scheduler.sigmas

    # Start from the first scheduler step whose sigma <= strength (clamped to [0, len-2])
    start_idx = 0
    for i, s in enumerate(sigmas[:-1]):
        if float(s.item()) <= strength:
            start_idx = i
            break
    else:
        start_idx = max(0, len(timesteps) - 2)

    if hasattr(pipe.scheduler, "set_begin_index"):
        pipe.scheduler.set_begin_index(start_idx)

    sigma_start = float(sigmas[start_idx].item())
    gen = torch.Generator(device=device).manual_seed(seed)
    eps = torch.randn(x_0.shape, generator=gen, device=device, dtype=torch.float32)
    latents = (1.0 - sigma_start) * x_0 + sigma_start * eps

    padding_mask = latents.new_zeros(1, 1, height, width, dtype=dtype)
    for i in range(start_idx, len(timesteps)):
        t = timesteps[i]
        sigma = sigmas[i]
        timestep = sigma.expand(1).to(dtype)
        lat_in = latents.to(dtype)

        vel = pipe.transformer(
            hidden_states=lat_in,
            timestep=timestep,
            encoder_hidden_states=prompt_embeds,
            padding_mask=padding_mask,
            return_dict=False,
        )[0].float()
        if guidance_scale > 1.0:
            vel_u = pipe.transformer(
                hidden_states=lat_in,
                timestep=timestep,
                encoder_hidden_states=neg_embeds,
                padding_mask=padding_mask,
                return_dict=False,
            )[0].float()
            vel = vel_u + guidance_scale * (vel - vel_u)

        latents = pipe.scheduler.step(vel, t, latents, return_dict=False)[0]

    mean, std = get_wan_vae_stats(pipe.vae, device=device, dtype=latents.dtype)
    z = latents * std + mean
    video = pipe.vae.decode(z.to(pipe.vae.dtype), return_dict=False)[0]
    img = pipe.video_processor.postprocess_video(video, output_type="pil")[0][0]
    return img


def main() -> None:
    parser = argparse.ArgumentParser(description="Remake favorite rollout images on a new Anima checkpoint.")
    parser.add_argument("--manifest", default=str(ROOT / "eval" / "prompts_user_favorites_16.json"))
    parser.add_argument("--model-id", required=True, help="Path to diffusers_merged or HF model repo")
    parser.add_argument("--lora-path", default=None)
    parser.add_argument("--init-dir", default=None, help="Folder of source images named fav01.png / 46219.jpg for img2img")
    parser.add_argument("--rollouts-root", default=None, help="Path to nft_iter1/rollouts to auto-read exact lossless dpo_XXXXX/kY.png")
    parser.add_argument("--copy-src-to", default=None, help="Optional dir (e.g. fav_src) to copy the 16 exact lossless PNGs into")
    parser.add_argument("--strength", type=float, default=0.45, help="Denoise strength for img2img (0.35-0.55 preserves pose)")
    parser.add_argument("--use-c2f", action="store_true", help="Prefer best_c2f_prompt when available")
    parser.add_argument("--num-seeds", type=int, default=2, help="Number of seeds per prompt in txt2img mode")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--guidance-scale", type=float, default=4.5)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    items = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    init_dir = Path(args.init_dir) if args.init_dir else None
    rollouts_root = Path(args.rollouts_root) if args.rollouts_root else None
    copy_src_to = Path(args.copy_src_to) if args.copy_src_to else None
    if copy_src_to is not None:
        copy_src_to.mkdir(parents=True, exist_ok=True)

    pipe = load_anima_pipeline(
        model_id=args.model_id,
        lora_path=args.lora_path,
        merge_lora=bool(args.lora_path),
        dtype=torch.bfloat16,
    )

    for it in items:
        fid = it["id"]
        prompt = (
            it.get("exact_gen_prompt")
            or (it.get("best_c2f_prompt") if args.use_c2f else None)
            or it["prompt"]
        )
        w, h = int(it["width"]), int(it["height"])
        base_seed = int(it["seed"])

        src_img: Optional[Path] = None
        if init_dir is not None:
            for cand_name in (it.get("source_filename", ""), f"{fid}.png", f"{fid}.jpg", f"{fid}_{it['title']}.png"):
                if cand_name and (init_dir / cand_name).exists():
                    src_img = init_dir / cand_name
                    break
        if src_img is None and rollouts_root is not None and it.get("rollout_rel_path"):
            cand = rollouts_root / it["rollout_rel_path"]
            if cand.exists():
                src_img = cand
        if src_img is not None and copy_src_to is not None:
            shutil.copy2(src_img, copy_src_to / f"{fid}_{it['title']}{src_img.suffix}")

        if src_img is not None:
            im_in = Image.open(src_img).convert("RGB")
            im_out = anima_flow_img2img(
                pipe,
                init_image=im_in,
                prompt=prompt,
                negative_prompt=DEFAULT_NEGATIVE,
                width=w,
                height=h,
                strength=args.strength,
                num_inference_steps=args.steps,
                guidance_scale=args.guidance_scale,
                seed=base_seed,
            )
            im_out.save(out_dir / f"{fid}_{it['title']}_i2i.png")
            # Save side-by-side comparison
            in_r = im_in.resize(im_out.size, Image.Resampling.LANCZOS)
            pair = Image.new("RGB", (im_out.width * 2, im_out.height))
            pair.paste(in_r, (0, 0))
            pair.paste(im_out, (im_out.width, 0))
            pair.save(out_dir / f"{fid}_{it['title']}_compare.png")
            print(f"[img2img] {fid} ({it['title']}) strength={args.strength} -> saved", flush=True)
        else:
            gens = [torch.Generator(device="cuda").manual_seed(base_seed + s) for s in range(args.num_seeds)]
            out = pipe(
                prompt=[prompt] * args.num_seeds,
                negative_prompt=[DEFAULT_NEGATIVE] * args.num_seeds,
                width=w,
                height=h,
                num_inference_steps=args.steps,
                guidance_scale=args.guidance_scale,
                generator=gens,
            )
            for s, img in enumerate(out.images):
                img.save(out_dir / f"{fid}_{it['title']}_s{s}.png")
            print(f"[txt2img] {fid} ({it['title']}) x{args.num_seeds} -> saved", flush=True)

    print(f"All done! Saved remakes to {out_dir}")


if __name__ == "__main__":
    main()
