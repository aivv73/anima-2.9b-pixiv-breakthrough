"""15-Minute Definitive 24-Prompt Final Showdown (G4 Blackwell):
`v6_clean_base` vs `ta_gem65_v645` vs `rl_soup_half (0.5x RL)` vs `rl_soup_40_80 (1.0x RL)`.

24 Real-World Prompts across 3 independent groups (2x statistical power, 16 brand-new held-out prompts):
  - Group L (8): ALL 8 official `lylogummy/Anima-3.8B` public README grid prompts (verbatim).
  - Group C (8): 8 `lilting.ch` composition/camera-angle & 4-girl rock band adherence presets.
  - Group D (8): 8 held-out pure-2D anime, typography (`NITRO-FUEL`, `OPEN`, `HOT COFFEE`), bare-neg portrait/dark,
                 and held-out `@artist` (`@mika pikazo`, `@ask`) stress tests.

Runs in ONE single ComfyUI session via live in-place weight swaps (~0.3s/arm, ~12 min gen + ~3 min Gemini Decision-2
on G4 Blackwell), builds 3 full 4-column visual grids, and exports `rl_soup_half` as a single-file 8.81 GB
`anima.3-8B-v2` bundle (1,358 keys) if it wins (both `ta_gem65_v645` and `rl-soup_40_80` are already exported).
"""

from __future__ import annotations

import concurrent.futures
import gc
import json
import os
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.ab_38b_gem_x_deltamix import load_bare_state_dict
from reward.decision_reward import DecisionRewardEngine
from train.convert_to_comfyui import map_transformer_key
from train.riemannion import G2_52_BLOCKS, load_riemann_deltas
from train.run_38b_polish import load_bundled_comfy_stack
from train.run_38b_v1 import make_grid

STD_NEG = "worst quality, low quality, blurry, jpeg artifacts, watermark, signature, bad anatomy, bad hands, extra fingers, deformed eyes"
BARE_NEG = "worst quality, low quality"

PROMPTS_24: List[Dict[str, Any]] = [
    # =========================================================================
    # Group L (8): ALL 8 Official lylogummy/Anima-3.8B Public README Prompts
    # =========================================================================
    {
        "id": "L01_signs",
        "group": "L_lylogummy",
        "w": 896,
        "h": 1152,
        "seed": 201638801837333,
        "neg": STD_NEG,
        "prompt": (
            "(@chen bin:1.1), masterpiece, best quality, high quality, newest, year 2025, year 2024,\n"
            "Description:\n"
            "Foxgirl, blonde hair, braids, wearing high leg shorts and a crop top. behind her is a lake with fish, "
            'fisheye. Very detailed and intricate scenery. On her left hand she holds a sign with the text: "ANIMA 3.8B". '
            'On the wooden railing behind her there is another sign with the text: "QWEN 4B"'
        ),
    },
    {
        "id": "L02_flandre_mirror",
        "group": "L_lylogummy",
        "w": 896,
        "h": 1152,
        "seed": 201638801837333,
        "neg": STD_NEG,
        "prompt": (
            "(@chen bin:1.1), masterpiece, best quality, high quality, newest, year 2025, year 2024,\n"
            "Description:\n"
            "flandre scarlet, touhou, The girl is standing in an infinite mirror rooms, around the girl there is a "
            "white snake with red eyes, the girl does an action pose, holds a sword pointed at the viewer, fisheye, "
            "foreshortening, very detailed and intricate background"
        ),
    },
    {
        "id": "L03_endfield_kanji",
        "group": "L_lylogummy",
        "w": 1152,
        "h": 896,
        "seed": 201638801837333,
        "neg": STD_NEG,
        "prompt": (
            "(@chen bin:1.1), masterpiece, best quality, high quality, newest, year 2025, year 2024,\n"
            "Description:\n"
            "2girls, arknights: endfield, intense confrontation, emotional fight scene, dramatic action scene, "
            "close-range conflict, dynamic composition, diagonal composition, strong tension, cinematic lighting, "
            "high contrast, impact moment, motion blur, speed lines, flying debris, hair flying, clothes fluttering, "
            "dramatic shadows, emotionally charged atmosphere, close-up battle scene, clear height of emotion, "
            'best quality, amazing quality, four large Chinese calligraphy characters in the four corners, '
            'top-left "空", top-right "是", bottom-left "即", bottom-right "色", bold brush calligraphy, '
            "powerful ink strokes, dramatic typography, stylized kanji composition, text integrated into the scene, "
            "strong visual balance"
        ),
    },
    {
        "id": "L04_3girls_cafe",
        "group": "L_lylogummy",
        "w": 1152,
        "h": 896,
        "seed": 201638801837333,
        "neg": STD_NEG,
        "prompt": (
            "(@chen bin:1.1), masterpiece, best quality, high quality, newest, year 2025, year 2024, safe, detailed pupils,\n"
            "Description:\n"
            "Exactly three girls sit around a circular café table.\n"
            "Flandre scarlet from touhou sits on the left and pours tea from a white teapot.\n"
            "Kagamine rin from Vocaloid sits in the center and holds a slice of strawberry cake.\n"
            "Shimakaze (kancolle) from kantai collection sits on the right and writes in a blue notebook.\n"
            "dark background"
        ),
    },
    {
        "id": "L05_david_rebecca",
        "group": "L_lylogummy",
        "w": 896,
        "h": 1152,
        "seed": 201638801837333,
        "neg": STD_NEG,
        "prompt": (
            "(@chen bin:1.1), masterpiece, best quality, high quality, newest, year 2025, year 2024,\n"
            "Description:\n"
            "David martinez from cyberpunk is holding a huge sword horizontally, looking at viewer, he is wearing "
            "a high visibility vest and baggy clothes.\n"
            "Rebecca from cyberpunk is sitting on the sword that David is holding, with her back to the viewer and "
            "looking back, she is wearing a black high-tech bodysuit.\n"
            "Cyberpunk street view from a low angle."
        ),
    },
    {
        "id": "L06_ganyu_kimono",
        "group": "L_lylogummy",
        "w": 896,
        "h": 1152,
        "seed": 201638801837333,
        "neg": STD_NEG,
        "prompt": (
            "(@chen bin:1.1), masterpiece, best quality, high quality, newest, year 2025, year 2024,\n"
            "Description:\n"
            "Ganyu (genshin impact), genshin impact, in a japanese garden, the girl is wearing a pink kimono with "
            "white butterfly patterns. She can be seen walking from head to toe. Underneath her are wet stones and "
            "puddle left by a passing rain. Sakura leaves surround her, gusty, windy, fisheye. She is looking at the "
            "viewer, the background and the illustration are very intricate with lots of tiny details. Behind the girl "
            'there is an old wooden wall. There is a bold cursive japanese-style text at the top saying "ANIMA 3.8B".'
        ),
    },
    {
        "id": "L07_4panel",
        "group": "L_lylogummy",
        "w": 1024,
        "h": 1024,
        "seed": 201638801837333,
        "neg": STD_NEG,
        "prompt": (
            "(@chen bin:1.1),\n"
            "Description:\n"
            "4 panel illustration.\n"
            "top left panel is emilia from re zero.\n"
            "top right panel is hatsune miku from vocaloid.\n"
            "bottom left panel is burnice white from zenless zone zero.\n"
            "bottom right panel is a purple and white apple."
        ),
    },
    {
        "id": "L08_emilia_miku",
        "group": "L_lylogummy",
        "w": 1152,
        "h": 896,
        "seed": 201638801837333,
        "neg": STD_NEG,
        "prompt": (
            "(@chen bin:1.1),\n"
            "Description:\n"
            "Emilia from Re:Zero and Hatsune Miku from Vocaloid stand together in a flower garden. "
            "Emilia is on the left, offering Miku a small white flower with her right hand. "
            "Miku is on the right, accepting it with her left hand while holding a microphone behind her back "
            "with her other hand. Exactly two girls, both visible from head to toe, distinct bodies, "
            "correct character designs, clear eye contact, no duplicated characters."
        ),
    },
    # =========================================================================
    # Group C (8): lilting.ch Composition Presets & 4-Girl Band (100% Held-Out)
    # =========================================================================
    {
        "id": "C01_from_above",
        "group": "C_lilting",
        "w": 832,
        "h": 1216,
        "seed": 42,
        "neg": STD_NEG,
        "prompt": (
            "masterpiece, best quality, 1girl, solo, from above, high angle, overhead view, sunlit stone plaza.\n"
            "Description:\n"
            "A Japanese high school girl with dark bob hair and a navy sailor uniform stands in the center of a "
            "bright cobblestone courtyard, seen from directly above looking straight down at her head and shoulders. "
            "She tilts her head up to look at the viewer with a gentle smile, crisp long shadow stretching across the tiles. "
            "Pure 2D Japanese anime illustration, clean linework."
        ),
    },
    {
        "id": "C02_from_below",
        "group": "C_lilting",
        "w": 832,
        "h": 1216,
        "seed": 42,
        "neg": STD_NEG,
        "prompt": (
            "masterpiece, best quality, 1girl, solo, from below, low angle, worm's-eye view, blue sky, clouds.\n"
            "Description:\n"
            "Extreme view from below looking sharply upward at an energetic girl with chestnut ponytail in a white "
            "hoodie and denim shorts standing on a concrete overpass railing. Her sneakers appear large in the lower "
            "foreground while towering summer cumulus clouds fill the bright blue sky behind her. Crisp 2D anime key visual."
        ),
    },
    {
        "id": "C03_from_behind",
        "group": "C_lilting",
        "w": 832,
        "h": 1216,
        "seed": 42,
        "neg": STD_NEG,
        "prompt": (
            "masterpiece, best quality, 1girl, solo, from behind, back, facing away, twilight, wooden bridge.\n"
            "Description:\n"
            "Seen strictly from behind with her back completely turned and her face NOT visible. A girl with long "
            "flowing black hair in a cream cardigan and pleated skirt stands on a wooden pedestrian bridge gazing "
            "out over a glowing orange sunset river and distant city silhouette. Pure 2D anime film still."
        ),
    },
    {
        "id": "C04_side_profile",
        "group": "C_lilting",
        "w": 832,
        "h": 1216,
        "seed": 42,
        "neg": STD_NEG,
        "prompt": (
            "masterpiece, best quality, 1girl, solo, profile, from side, train station platform, golden hour.\n"
            "Description:\n"
            "Strict 90-degree side profile view of a young woman with short silver hair wearing a trench coat and "
            "headphones, facing directly to the left and NOT looking at the viewer. She stands upright waiting on a "
            "quiet outdoor Japanese train platform bathed in warm late-afternoon sunlight. Clean 2D anime illustration."
        ),
    },
    {
        "id": "C05_dutch_angle",
        "group": "C_lilting",
        "w": 832,
        "h": 1216,
        "seed": 42,
        "neg": STD_NEG,
        "prompt": (
            "masterpiece, best quality, 1girl, solo, dutch angle, tilted frame, dynamic action, neon alley.\n"
            "Description:\n"
            "Strong 30-degree diagonal dutch angle frame tilting the entire street horizon sharply. A girl in a red "
            "cropped techwear jacket sprints diagonally through a rain-slicked Tokyo back alley at night, hair and "
            "scarf streaming behind her past glowing storefronts. Crisp 2D Japanese anime action still."
        ),
    },
    {
        "id": "C06_negative_space",
        "group": "C_lilting",
        "w": 1152,
        "h": 896,
        "seed": 42,
        "neg": STD_NEG,
        "prompt": (
            "masterpiece, best quality, 1girl, solo, wide shot, negative space, coastal cliff, morning mist.\n"
            "Description:\n"
            "Minimalist wide composition with generous negative space. A small full-body figure of a girl in a white "
            "summer dress holding a straw hat stands strictly in the far left third of the frame on a grassy cliff edge. "
            "The entire right two-thirds of the image is open pale turquoise ocean and vast pastel morning sky. Pure 2D anime."
        ),
    },
    {
        "id": "C07_cowboy_shot",
        "group": "C_lilting",
        "w": 832,
        "h": 1216,
        "seed": 42,
        "neg": STD_NEG,
        "prompt": (
            "masterpiece, best quality, 1girl, solo, cowboy shot, school rooftop, fence, clear sky.\n"
            "Description:\n"
            "Clean cowboy shot framed precisely from the top of her head (with headroom above) down to mid-thigh. "
            "A confident anime girl with amber eyes and wavy blonde hair in a blazer stands on a sunlit school rooftop "
            "against a chain-link fence with both hands resting naturally on her hips. Crisp 2D Pixiv illustration."
        ),
    },
    {
        "id": "C08_4girl_band",
        "group": "C_lilting",
        "w": 1152,
        "h": 896,
        "seed": 42,
        "neg": STD_NEG,
        "prompt": (
            "masterpiece, best quality, 4girls, live house stage, rock band, concert lighting.\n"
            "Description:\n"
            "Exactly four teenage anime girls performing together on a live house stage.\n"
            "On the left front, a cool girl with blue hair plays a dark bass guitar.\n"
            "In the center front, an energetic girl with pink hair sings into a stand microphone while playing a white electric guitar.\n"
            "On the right front, a cheerful girl with blonde twin-tails plays a bright red electric guitar.\n"
            "In the back row behind them, a fourth girl with short brown hair sits behind a full acoustic drum kit holding drumsticks.\n"
            "Vibrant stage spotlights, pure 2D Japanese anime key visual."
        ),
    },
    # =========================================================================
    # Group D (8): Held-Out Pure-2D, Text, Bare-Neg Portraits & @artist Tests
    # =========================================================================
    {
        "id": "D01_nitro_fuel",
        "group": "D_daily_2d",
        "w": 1024,
        "h": 1024,
        "seed": 77701,
        "neg": BARE_NEG,
        "prompt": (
            "@xinzoruo, masterpiece, best quality, 1girl, solo, incoming drink, burnice white, outdoors, desert, road, "
            'chibi, chibi only, smile, open mouth, looking at viewer, solid oval eyes, holding can with text "NITRO-FUEL" on it. '
            'Speech bubble says "I\'M NOT AN ADDICT.". Text box below says "SAYS LOCAL ADDICT."'
        ),
    },
    {
        "id": "D02_frieren_miku_fern",
        "group": "D_daily_2d",
        "w": 1152,
        "h": 896,
        "seed": 77702,
        "neg": STD_NEG,
        "prompt": (
            "masterpiece, best quality, 3girls, frieren (sousou no frieren), hatsune miku, fern (sousou no frieren), "
            "cozy rainy cafe interior, window.\n"
            "Description:\n"
            "On the left, Frieren sits at a wooden table reading a thick open grimoire with faint blue magic runes floating above the pages.\n"
            "In the center, Hatsune Miku stands beside the table smiling warmly while handing a steaming paper coffee cup across the table with both hands.\n"
            "On the right, Fern sits with her arms crossed, pouting slightly while looking at Frieren.\n"
            'Through the rain-streaked glass window behind them, a glowing neon sign reads "OPEN" against a cool blue evening street. '
            "Warm golden cafe lamps inside, crisp 2D Japanese anime illustration, clean linework."
        ),
    },
    {
        "id": "D03_2b_action",
        "group": "D_daily_2d",
        "w": 896,
        "h": 1152,
        "seed": 77703,
        "neg": STD_NEG,
        "prompt": (
            "masterpiece, best quality, 1girl, yorha no. 2 type b, nier:automata, dynamic low-angle action shot, foreshortening.\n"
            "Description:\n"
            "2B leaps sideways off a crumbling stone arch inside a flooded gothic cathedral, her white hair and black skirt "
            "whipping through the air. Her right hand grips her white-hilted katana angled backward with a sharp cyan slash "
            "trail, while her left hand reaches forward toward a small floating Pod 042 hovering in the foreground. Dramatic "
            "golden shafts of sunlight pierce broken stained-glass windows. Pure 2D Japanese anime key visual, crisp cel shading."
        ),
    },
    {
        "id": "D04_konbini_coffee",
        "group": "D_daily_2d",
        "w": 1024,
        "h": 1024,
        "seed": 77704,
        "neg": STD_NEG,
        "prompt": (
            "masterpiece, best quality, 1girl, 1boy, convenience store interior at night, perspective aisle.\n"
            "Description:\n"
            "On the left, a girl with short silver hair wearing an oversized dark green bomber jacket holds a warm steamed "
            "bun close to her chest with both hands, looking sideways with a soft smile.\n"
            "On the right, a tall boy with messy black hair and thin glasses reaches his right hand into a brightly lit "
            'beverage refrigerator labeled "HOT COFFEE" on the header strip.\n'
            "Crisp fluorescent ceiling lights reflecting on the tiled floor, polished 2D Japanese anime film still."
        ),
    },
    {
        "id": "D05_bare_portrait",
        "group": "D_daily_2d",
        "w": 896,
        "h": 1152,
        "seed": 77705,
        "neg": "",
        "prompt": (
            "masterpiece, best quality, 1girl, solo, close-up portrait, looking at viewer, long straight dark brown hair, "
            "soft warm sunlight through window blinds across cheek and eyes, white lace collar, delicate eyelashes, "
            "gentle enigmatic expression, shallow depth of field"
        ),
    },
    {
        "id": "D06_dim_moonlight",
        "group": "D_daily_2d",
        "w": 896,
        "h": 1152,
        "seed": 77706,
        "neg": "",
        "prompt": (
            "masterpiece, best quality, 1girl, solo, akemi homura, mahou shoujo madoka magica, night, dark room, "
            "tall open balcony window, giant glowing full moon behind her, cool silver moonlight rim light on flowing "
            "black hair and purple eyes, subtle warm desk lamp glow from below, atmospheric 2D anime key visual"
        ),
    },
    {
        "id": "D07_mikapikazo_skate",
        "group": "D_daily_2d",
        "w": 896,
        "h": 1152,
        "seed": 77707,
        "neg": BARE_NEG,
        "prompt": (
            "@mika pikazo, masterpiece, best quality, 1girl, solo, cyberpunk streetwear, twin tails with neon pink and "
            "cyan streaks, oversized holographic bomber jacket, riding a bright yellow skateboard mid-jump over a "
            "vivid geometric pop-art urban background, dynamic grin, crisp graphic outlines, explosive vibrant colors"
        ),
    },
    {
        "id": "D08_ask_conservatory",
        "group": "D_daily_2d",
        "w": 896,
        "h": 1152,
        "seed": 77708,
        "neg": BARE_NEG,
        "prompt": (
            "@ask, masterpiece, best quality, 1girl, solo, long flowing silver hair, delicate ivory dress with gold "
            "embroidery, playing a wooden violin inside a sunlit glass botanical conservatory filled with white lilies "
            "and floating golden pollen, ethereal soft lighting, graceful expressive anime face, fine painterly 2D craft"
        ),
    },
]


def main() -> None:
    t0_all = time.time()
    comfy_dir = Path("/content/ComfyUI")
    drive_root = Path("/content/drive/MyDrive/anima_waifu_breakthrough")
    out_dir = drive_root / "v38b_final_showdown_24"
    out_dir.mkdir(parents=True, exist_ok=True)

    ta65_drive = drive_root / "v38b_gem_x_deltamix_micro" / "export" / "Anima-Gem-3.8B-v1-ta_gem65_v645.safetensors"
    v6_drive = drive_root / "v38b_base" / "DeltaMix_3.8B_Q35_V6_clean.safetensors"
    p40 = drive_root / "v38b_polish_v1" / "checkpoints" / "step_00040.safetensors"
    p80 = drive_root / "v38b_polish_v1" / "checkpoints" / "step_00080.safetensors"

    for p in (ta65_drive, v6_drive, p40, p80):
        assert p.exists(), f"Missing required file on Drive: {p}"

    tmp_dir = Path("/tmp/anima_showdown_24")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    ta65_local = tmp_dir / ta65_drive.name
    v6_local = tmp_dir / v6_drive.name
    if not ta65_local.exists() or ta65_local.stat().st_size != ta65_drive.stat().st_size:
        print(f"Staging {ta65_drive.name} -> {ta65_local} ...", flush=True)
        shutil.copy2(ta65_drive, ta65_local)
    if not v6_local.exists() or v6_local.stat().st_size != v6_drive.stat().st_size:
        print(f"Staging {v6_drive.name} -> {v6_local} ...", flush=True)
        shutil.copy2(v6_drive, v6_local)

    # Load V6_clean bare weights and FP32 soup_40_80 RL deltas on CPU
    print("Loading V6_clean & soup_40_80 FP32 deltas on CPU...", flush=True)
    v6_bare = load_bare_state_dict(v6_local)
    rl_deltas_diff = load_riemann_deltas([(p40, 0.5), (p80, 0.5)])
    rl_deltas_bare: Dict[str, torch.Tensor] = {}
    for dk, dW in rl_deltas_diff.items():
        ck = map_transformer_key(dk)
        bare_k = ck[len("net.") :]
        assert int(bare_k.split(".")[1]) not in G2_52_BLOCKS
        rl_deltas_bare[bare_k] = dW
    assert len(rl_deltas_bare) == 400

    # Load ta_gem65_v645 single-file bundle ONCE into ComfyUI
    stack = load_bundled_comfy_stack(comfy_dir, ta65_local)
    model, dm, conn, clip06, vae, nodes, mm = (
        stack["model"],
        stack["dm"],
        stack["conn"],
        stack["clip06"],
        stack["vae"],
        stack["nodes"],
        stack["mm"],
    )
    encode_v2_fast = stack["encode_v2_fast"]
    ks, vd, ce = nodes.KSampler(), nodes.VAEDecode(), nodes.CLIPTextEncode()

    dm_params = dict(dm.named_parameters())
    conn_params = dict(conn.named_parameters())
    ta65_cpu = {k: p.detach().cpu().clone() for k, p in dm_params.items()}
    g2_ref = {k: ta65_cpu[k] for k in dm_params if any(k.startswith(f"blocks.{b}.") for b in G2_52_BLOCKS)}
    llm_ref = {k: ta65_cpu[k] for k in dm_params if k.startswith("llm_adapter.")}
    conn_ref = {k: p.detach().cpu().clone() for k, p in conn_params.items()}

    @torch.no_grad()
    def set_arm(arm_name: str) -> None:
        mm.unload_all_models()
        if arm_name == "v6_clean_base":
            for k, p in dm_params.items():
                if k.startswith("blocks."):
                    p.data.copy_(v6_bare[k].to(device=p.device, dtype=p.dtype))
        else:
            scale = {"ta_gem65_v645": 0.0, "rl_soup_half": 0.5, "rl_soup_40_80": 1.0}[arm_name]
            for k, base_t in ta65_cpu.items():
                if not k.startswith("blocks."):
                    continue
                p = dm_params[k]
                if scale != 0.0 and k in rl_deltas_bare:
                    p.data.copy_((base_t.float() + scale * rl_deltas_bare[k]).to(device=p.device, dtype=p.dtype))
                else:
                    p.data.copy_(base_t.to(device=p.device, dtype=p.dtype))

        # Verify G2_52, llm_adapter, and Semantic Connector v2 are 100% invariant across all 4 arms
        for k, ref_t in g2_ref.items():
            assert torch.equal(dm_params[k].detach().cpu(), ref_t), f"G2_52 mutated on {arm_name}: {k}"
        for k, ref_t in llm_ref.items():
            assert torch.equal(dm_params[k].detach().cpu(), ref_t), f"llm_adapter mutated on {arm_name}: {k}"
        for k, ref_t in conn_ref.items():
            assert torch.equal(conn_params[k].detach().cpu(), ref_t), f"connector mutated on {arm_name}: {k}"

    arms = ["v6_clean_base", "ta_gem65_v645", "rl_soup_half", "rl_soup_40_80"]

    for arm in arms:
        img_dir = out_dir / "images" / arm
        img_dir.mkdir(parents=True, exist_ok=True)
        pending = [it for it in PROMPTS_24 if not (img_dir / f"{it['id']}.png").exists()]
        if not pending:
            print(f"[{arm}] All {len(PROMPTS_24)} images exist — skipping.", flush=True)
            continue

        set_arm(arm)
        print(f"\n=== Generating [{arm}] ({len(pending)}/{len(PROMPTS_24)} imgs) ===", flush=True)
        t0 = time.time()
        with torch.inference_mode():
            for it in pending:
                pos = encode_v2_fast(it["prompt"])
                neg = ce.encode(clip06, it["neg"])[0]
                lat = {"samples": torch.zeros([1, 16, it["h"] // 8, it["w"] // 8])}
                samp = ks.sample(model, it["seed"], 30, 5.0, "res_multistep", "beta", pos, neg, lat, denoise=1.0)[0]
                im_t = vd.decode(vae, samp)[0]
                arr = (im_t[0].detach().clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
                Image.fromarray(arr).save(img_dir / f"{it['id']}.png")
        dt = time.time() - t0
        print(f"  [{arm}] Done {len(pending)} imgs in {dt:.1f}s ({dt/len(pending):.2f}s/img)", flush=True)

    del stack, model, dm, conn, clip06, vae, dm_params, conn_params, ta65_cpu, v6_bare, g2_ref, llm_ref, conn_ref
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()
    torch.cuda.empty_cache()

    print("\n=== Scoring ALL 24 Prompts (Pointwise + Order-Debiased Blind H2H) via Gemini Decision-2 ===", flush=True)
    engine = DecisionRewardEngine(cache_path=Path("/tmp/showdown24_decision_cache.sqlite"))
    summary: Dict[str, Any] = {
        "arms": arms,
        "n_prompts": len(PROMPTS_24),
        "groups": ["L_lylogummy", "C_lilting", "D_daily_2d"],
        "pointwise": {},
        "h2h": {},
    }

    for arm in arms:
        img_dir = out_dir / "images" / arm
        pairs = [(img_dir / f"{it['id']}.png", it["prompt"]) for it in PROMPTS_24]
        res = engine.score_batch(pairs, max_workers=6, max_side=1024, ignore_errors=False)
        by_grp: Dict[str, List[Any]] = defaultdict(list)
        per_item: Dict[str, Any] = {}
        for it, r in zip(PROMPTS_24, res):
            by_grp[it["group"]].append(r)
            by_grp["all"].append(r)
            per_item[it["id"]] = {
                "group": it["group"],
                "composite": round(r.composite_reward, 4),
                "scores": {k: round(v, 4) for k, v in r.scores.items()},
                "defects": {k: round(v, 4) for k, v in r.defects.items()},
            }
        pw_grp: Dict[str, Any] = {}
        for g, lst in by_grp.items():
            pw_grp[g] = {
                "n": len(lst),
                "composite": round(sum(x.composite_reward for x in lst) / len(lst), 4),
                "2d": round(sum(x.scores["pixiv_2d_aesthetic"] for x in lst) / len(lst), 4),
                "adh": round(sum(x.scores["prompt_adherence"] for x in lst) / len(lst), 4),
                "face": round(sum(x.scores["face_eyes_craft"] for x in lst) / len(lst), 4),
                "anat_d": round(sum(x.defects["has_anatomy_or_hand_defect"] for x in lst) / len(lst), 4),
                "artf_d": round(sum(x.defects["has_artifacts_or_text"] for x in lst) / len(lst), 4),
                "d25_d": round(sum(x.defects["is_25d_or_3d_plastic"] for x in lst) / len(lst), 4),
            }
        pw_grp["per_item"] = per_item
        summary["pointwise"][arm] = pw_grp
        print(
            f"  [PW] {arm:15s} | ALL={pw_grp['all']['composite']:.4f} (2D={pw_grp['all']['2d']:.3f}, adh={pw_grp['all']['adh']:.3f}, 2.5D={pw_grp['all']['d25_d']:.3f}, anat={pw_grp['all']['anat_d']:.3f}) "
            f"| L={pw_grp['L_lylogummy']['composite']:.4f} | C={pw_grp['C_lilting']['composite']:.4f} | D={pw_grp['D_daily_2d']['composite']:.4f}",
            flush=True,
        )

    def _run_h2h(tag_a: str, tag_b: str) -> Dict[str, Any]:
        dir_a, dir_b = out_dir / "images" / tag_a, out_dir / "images" / tag_b
        rows: Dict[str, Any] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            futs = {
                pool.submit(
                    engine.compare_pair,
                    dir_a / f"{it['id']}.png",
                    dir_b / f"{it['id']}.png",
                    it["prompt"],
                    debiased_swap=True,
                    max_side=896,
                ): it
                for it in PROMPTS_24
            }
            for fut, it in futs.items():
                r = fut.result()
                rows[it["id"]] = {"group": it["group"], "margin": round(r.margin, 4), "p_a": round(r.p_a_wins, 4), "p_b": round(r.p_b_wins, 4)}
        grp_stats: Dict[str, Any] = {}
        for g in ("all", "L_lylogummy", "C_lilting", "D_daily_2d"):
            sub = [v for v in rows.values() if g == "all" or v["group"] == g]
            W = sum(1 for v in sub if v["margin"] > 0.15)
            L = sum(1 for v in sub if v["margin"] < -0.15)
            grp_stats[g] = {"W": W, "T": len(sub) - W - L, "L": L, "mean_margin": round(sum(v["margin"] for v in sub) / len(sub), 4)}
        grp_stats["per_item"] = rows
        key = f"{tag_a}_vs_{tag_b}"
        summary["h2h"][key] = grp_stats
        print(
            f"  [H2H] {key:32s} | ALL {grp_stats['all']['W']:2d}W/{grp_stats['all']['T']:2d}T/{grp_stats['all']['L']:2d}L ({grp_stats['all']['mean_margin']:+.4f}) "
            f"| L ({grp_stats['L_lylogummy']['mean_margin']:+.3f}) | C ({grp_stats['C_lilting']['mean_margin']:+.3f}) | D ({grp_stats['D_daily_2d']['mean_margin']:+.3f})",
            flush=True,
        )
        return grp_stats

    # Run all key blind H2H pairs across all 24 prompts!
    _run_h2h("ta_gem65_v645", "v6_clean_base")
    _run_h2h("rl_soup_half", "v6_clean_base")
    _run_h2h("rl_soup_40_80", "v6_clean_base")
    _run_h2h("rl_soup_half", "ta_gem65_v645")
    _run_h2h("rl_soup_40_80", "ta_gem65_v645")
    _run_h2h("rl_soup_half", "rl_soup_40_80")

    # Pick overall champion across the 3 Gem candidates
    gem_arms = ["ta_gem65_v645", "rl_soup_half", "rl_soup_40_80"]
    champ = max(
        gem_arms,
        key=lambda a: summary["pointwise"][a]["all"]["composite"] + 0.5 * summary["h2h"][f"{a}_vs_v6_clean_base"]["all"]["mean_margin"],
    )
    summary["overall_champion"] = champ

    # Build 3 full 4-column visual grids (one per group: L, C, D)
    for grp_key, gname in (
        ("L_lylogummy", "grid_showdown_L_lylogummy.jpg"),
        ("C_lilting", "grid_showdown_C_lilting.jpg"),
        ("D_daily_2d", "grid_showdown_D_daily2d.jpg"),
    ):
        rows_spec = [
            (it["id"], [(a, out_dir / "images" / a / f"{it['id']}.png") for a in arms])
            for it in PROMPTS_24
            if it["group"] == grp_key
        ]
        make_grid(rows_spec, out_dir / gname, cell_w=360, cell_h=430)

    # Always export `rl_soup_half` as a ready single-file 8.81 GB bundle (so all 3 finalists are ready on Drive!)
    print("\n=== Exporting `rl_soup_half` single-file 8.81 GB bundle (1,358 keys) ===", flush=True)
    with safe_open(str(ta65_local), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
    sd = load_file(str(ta65_local), device="cpu")
    applied = 0
    for dk, dW in rl_deltas_diff.items():
        ck = map_transformer_key(dk)
        assert ck in sd and int(ck.split(".")[2]) not in G2_52_BLOCKS
        sd[ck] = (sd[ck].float() + 0.5 * dW).to(dtype=sd[ck].dtype).contiguous()
        applied += 1
    assert applied == 400 and len(sd) == 1358
    meta["anima_gem_rl_polish"] = "soup_40_80_half_0.5x"
    export_p = out_dir / "export" / "Anima-Gem-3.8B-v1-rl_soup_half.safetensors"
    export_p.parent.mkdir(parents=True, exist_ok=True)
    save_file(sd, str(export_p), metadata=meta)

    summary["exported_rl_soup_half"] = str(export_p)
    summary["elapsed_min"] = round((time.time() - t0_all) / 60.0, 2)
    (out_dir / "showdown_24_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDONE in {summary['elapsed_min']}m! Overall 24-prompt Champion: {champ}", flush=True)


if __name__ == "__main__":
    main()
