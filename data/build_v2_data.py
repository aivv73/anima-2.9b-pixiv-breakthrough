"""Build the curated `Anima-Gem-2.9B v2` SFT manifest and RL prompt pool from existing repo/HF data.

Outputs:
  - `data/v2_sft_manifest.jsonl` (~3,000 strictly full-scene, pure-2D, low-artifact images already
    present in `zamay/anima-2.9b-pixiv-dataset/golden_webp/`, with quality-tag crutches stripped).
  - `data/v2_rl_prompts_600.json` (600 balanced SFW prompts stripped of `masterpiece`/`newest`:
    40% OC hybrid, 20% `@artist` OC, 10% character, 10% character+`@artist`, 20% pure natural
    language including non-human, scenery, 1boy, multi-character, and dramatic lighting/hands).
    Guaranteed disjoint from `eval/prompts_anima_knowledge.json` and `eval/prompts_civitai_anima_24.json`.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set

ROOT = Path(__file__).resolve().parents[1]

BORDER_TAGS: Set[str] = {
    "border", "white_border", "black_border", "pink_border", "grey_border",
    "letterboxed", "pillarboxed", "outside_border", "inner_border",
    "rounded_corners", "picture_frame", "polaroid", "comic", "4koma", "2koma",
    "3koma", "speech_bubble", "thought_bubble", "split_screen", "multiple_views",
    "character_sheet", "reference_sheet", "cropped", "out_of_frame",
}

SIG_TEXT_TAGS: Set[str] = {
    "signature", "watermark", "artist_name", "twitter_username", "web_address",
    "copyright_name", "dated", "logo", "english_text", "japanese_text",
    "chinese_text", "korean_text", "commentary", "commentary_request",
    "translated", "translation_request", "signed", "patreon_username",
    "pixiv_id", "text_focus",
}

SIMPLE_BG_TAGS: Set[str] = {
    "simple_background", "white_background", "grey_background",
    "black_background", "transparent_background", "solid_color_background",
    "colored_background", "gradient_background", "blank_background",
}

BAN_CAPTION_SUBSTRS = (
    "white border", "black border", "comic", "4koma", "speech bubble",
    "watermark", "signature", "simple background", "white background",
    "plain white background", "blank background", "character sheet",
    "reference sheet", "transparent background",
)

QUALITY_TAG_RE = re.compile(
    r"(?:^|,\s*)(?:masterpiece|best quality|amazing quality|great quality|high quality|"
    r"absurdres|highres|incredibly absurdres|newest|latest|very aesthetic|aesthetic|"
    r"ultra detailed|score_\d+(?:_up)?|year\s+202\d)\b\s*",
    flags=re.IGNORECASE,
)

# 40 diverse pure-NL scenes covering gaps in `golden_2026` (no_humans=0, solo_boy=2.1%,
# multi-character interactions, non-centered framing, architecture, animals, dramatic lighting).
CURATED_NL_PROMPTS: List[tuple[str, int, int, str]] = [
    ("nl_scenery", 1280, 768, "A breathtaking wide anime landscape of a flooded sunken train station at golden hour, waist-deep crystal water reflecting glowing cumulus clouds, rusted railcar overgrown with white hydrangeas, crisp 2D Japanese background art."),
    ("nl_scenery", 1280, 768, "A quiet traditional Japanese hillside town seen from a steep stone staircase at twilight, warm amber lantern light spilling from tiny wooden shops, a deep cobalt sky fading to peach over the distant sea, pure 2D anime illustration."),
    ("nl_scenery", 896, 1152, "Looking straight up inside an ancient towering conservatory filled with hanging ferns, stained-glass dome panes scattering fractured emerald and amber sunbeams through gentle drifting mist, rich detailed 2D anime art."),
    ("nl_scenery", 1216, 832, "An abandoned lighthouse perched on jagged basalt cliffs during a dramatic approaching autumn storm, wind-whipped silver waves crashing below, a single beam of warm lighthouse light slicing across slate-blue clouds, crisp 2D anime painting."),
    ("nl_scenery", 1152, 896, "A cozy cluttered witch's rooftop observatory at night packed with brass astrolabes, stacked leather grimoires, glowing bottled fireflies, and an open arched window overlooking a starry indigo valley, pure 2D anime key visual."),
    ("nl_scenery", 1280, 768, "A narrow rain-soaked Tokyo alleyway after midnight, glowing vermilion paper lanterns and muted neon signs mirrored in crisp puddles along wet asphalt, drifting steam from a ramen stall vent, authentic 2D anime illustration."),
    ("nl_scenery", 1152, 896, "A sun-drenched Japanese high school classroom after dismissal, long diagonal orange shadows from wooden desks and fluttering sheer white curtains, chalk dust sparkling in the quiet golden beam, pure 2D anime background art."),
    ("nl_scenery", 832, 1216, "A colossal mossy stone torii gate rising out of a tranquil misty cedar forest after morning rain, scarlet fallen maple leaves floating on a shallow stream, shafts of cool silver sunlight breaking through the canopy, crisp 2D anime art."),
    ("nl_scenery", 1280, 768, "A vibrant floating archipelago of terraced green islands drifting above an endless sea of sunlit clouds, wooden suspension bridges linking tiny white windmills, a distant flock of white birds, expressive 2D anime adventure illustration."),
    ("nl_scenery", 1024, 1024, "Inside a vintage sunlit train dining car gliding along a turquoise coastal cliff, checkered linen tablecloth with two iced cream sodas and condensation droplets catching bright afternoon sparkles, pure 2D anime art."),
    ("nl_animal", 1024, 1024, "A sleek black alley cat perched proudly on a weathered brick garden wall covered in blooming morning glories, crisp golden sunrise rim lighting along its fur and whiskers, bright amber eyes fixed on a passing butterfly, pure 2D anime illustration."),
    ("nl_animal", 896, 1152, "A fluffy red fox curled beside a snow-dusted stone jizo statue wearing a knit crimson bib in a quiet pine shrine at dusk, soft snowflakes drifting through warm paper-lantern glow, expressive 2D Japanese anime art."),
    ("nl_animal", 1152, 896, "A small white owl spreading its wide feathered wings mid-glide through a moonlit autumn orchard, pale silver moonlight illuminating individual wing feathers against deep indigo foliage and crisp glowing fireflies, pure 2D anime illustration."),
    ("nl_animal", 1024, 1024, "A plump calico cat fast asleep on top of a messy pile of vintage manga volumes beside a steaming ceramic matcha mug on a sunlit wooden desk, dappled leaf shadows across the floor, clean 2D anime illustration."),
    ("nl_boy", 896, 1152, "A young anime boy with tousled charcoal-black hair and tired amber eyes leaning against a commuter train window during a heavy evening downpour, wearing a dark unbuttoned blazer over a rumpled white shirt, cool cyan city bokeh streaks outside, crisp 2D anime art."),
    ("nl_boy", 896, 1152, "A cheerful teenage boy with messy auburn hair and freckles pausing halfway up a coastal bicycle path, resting both hands cleanly on the handlebars of a worn mint-green road bike, wind-blown windbreaker against sparkling blue ocean, pure 2D anime illustration."),
    ("nl_boy", 832, 1216, "A composed young silver-haired swordsman standing in a windswept bamboo grove under crisp afternoon light, one hand resting naturally on the wrapped hilt of his sheathed katana with five accurate fingers, flowing dark navy haori, pure 2D anime key visual."),
    ("nl_boy", 1024, 1024, "A focused young barista wearing round wire-frame glasses and a dark olive apron carefully pouring steamed milk into a ceramic latte cup with both hands, warm sunlit wood-paneled coffee shop background with shelves of glass jars, crisp 2D anime art."),
    ("nl_boy", 896, 1152, "A quiet young man with dark indigo hair wearing a thick camel wool scarf walking across a snowy arched bridge at blue hour, holding a clear vinyl umbrella with one gloved hand, warm glowing streetlights reflecting on fresh snow, pure 2D anime illustration."),
    ("nl_boy", 1152, 896, "A determined young fantasy mage with short windswept blond hair kneeling on cracked stone ruins to inspect a glowing geometric compass, tattered indigo cloak billowing in twilight breeze, crisp 2D anime action illustration."),
    ("nl_boy", 896, 1152, "A laid-back high school boy with messy brown hair sitting sideways on a sunlit rooftop bench sketching in a spiral notebook with a mechanical pencil, crisp accurate fingers, towering fluffy white summer clouds behind the chain-link fence, pure 2D anime art."),
    ("nl_boy", 896, 1152, "A young alchemist with warm chestnut hair and rolled-up linen sleeves holding a small glowing amber glass vial up toward a dusty attic window, cluttered wooden shelves of dried herbs and brass scales behind him, authentic 2D anime illustration."),
    ("nl_multi", 1216, 832, "Two anime girls sharing a single transparent umbrella while jogging across a rain-slicked crosswalk at dusk, laughing cheerfully with splashes around their loafers, warm glowing storefront windows reflecting in puddles, expressive 2D anime key visual."),
    ("nl_multi", 1216, 832, "A boy and a girl sitting side by side on a grassy riverside embankment watching golden sunset reflections shimmer across the calm river, their bicycles parked behind them, crisp backlit silhouettes and flowing hair, pure 2D anime illustration."),
    ("nl_multi", 1152, 896, "Two young fantasy adventurers—a short-haired knight in practical worn leather and steel armor and a hooded herbalist—leaning over an unrolled parchment map lit by a flickering campfire inside a rocky cavern at night, clean 2D anime art."),
    ("nl_multi", 1280, 768, "Three cheerful high school friends standing along a sunlit seaside concrete breakwater eating paper-wrapped taiyaki, pointing toward a distant ferry crossing the deep turquoise sea, crisp dynamic summer composition, pure 2D anime illustration."),
    ("nl_multi", 1152, 896, "Two rival kendo students frozen in a dramatic split-second clash inside a sunlit wooden dojo, bamboo shinai crossed mid-air sending bright dust motes swirling through shafts of afternoon light, sharp dynamic 2D anime linework."),
    ("nl_multi", 1152, 896, "An elderly Japanese bookshop keeper smiling warmly behind a cluttered wooden counter as a curious young girl in a yellow raincoat reaches out with both hands to accept a ribbon-tied paper-wrapped book, cozy 2D anime illustration."),
    ("nl_multi", 1216, 832, "Two girls sitting across from each other in a bright retro diner booth clinking tall strawberry parfait glasses together, afternoon sunbeams casting crisp shadows on the vinyl table, accurate hands and cheerful expressions, pure 2D anime art."),
    ("nl_multi", 1152, 896, "A girl carefully tying a bright red silk ribbon around her younger sister's ponytail on a sunny wooden engawa veranda overlooking a lush green garden with blooming camellias, gentle warm shadows and clean 2D anime brushwork."),
    ("nl_offcenter", 1280, 768, "An expansive rule-of-thirds composition with a lone girl in a white summer sundress and straw hat standing near the far right edge of a rolling golden sunflower field, looking out across an immense dramatic cobalt sky filled with towering clouds, crisp 2D anime art."),
    ("nl_offcenter", 1280, 768, "Framed far to the left on a misty cliffside stone balcony, a cloaked traveler in deep teal gazes across a vast sunlit valley of cascading waterfalls and distant terraced white towers, rich atmospheric depth, pure 2D anime illustration."),
    ("nl_offcenter", 832, 1216, "Extreme high-angle vertical shot looking down a spiral sunlit library staircase as a girl carrying a neat stack of hardcover books climbs upward near the lower third, warm honey-toned oak shelves rising all around, clean 2D anime art."),
    ("nl_offcenter", 1216, 832, "A girl in a dark pleated skirt perched on the far left of a wide brick rooftop ledge at night, dangling her legs above a sparkling sea of tiny distant city lights, a huge crisp crescent moon glowing in the open indigo sky on the right, pure 2D anime art."),
    ("nl_hands", 896, 1152, "Close-up 2D anime illustration of a smiling girl with short chestnut hair seated by a sunlit window, delicately holding a ceramic teacup with one hand and cradling the saucer with the other, crisp accurate five-finger anatomy, warm dappled light."),
    ("nl_hands", 896, 1152, "A thoughtful anime violinist with long dark navy hair drawing a slender wooden bow across a polished violin on a twilight stone terrace, left fingers accurately arched along the fingerboard, dramatic warm rim lighting, pure 2D anime key visual."),
    ("nl_hands", 1024, 1024, "A cheerful florist girl with braided honey-blond hair and a canvas apron tying a crisp kraft-paper bouquet of yellow tulips and white daisies with twine using both hands, sunlit flower shop packed with lush greenery behind her, pure 2D anime art."),
    ("nl_hands", 896, 1152, "A focused young calligrapher with sleek black hair tied in a loose bun kneeling before a low wooden desk, holding a bamboo ink brush upright with natural fingers as sunlight streams across a translucent shoji screen, crisp 2D anime illustration."),
    ("nl_dramatic", 832, 1216, "Bold low-angle chiaroscuro anime illustration of a young female courier in a fluttering crimson scarf leaping across sunlit terracotta rooftops, crisp hard shadows slicing across her coat and face, deep cerulean sky behind, pure 2D anime key visual."),
    ("nl_dramatic", 896, 1152, "A lone lantern-bearer standing on a narrow rain-washed wooden dock at midnight, holding a warm glowing brass lantern close to her face so rich amber light illuminates her expressive eyes while deep slate-blue fog swallows the lake, crisp 2D anime art."),
]


def strip_quality_tags(text: str) -> str:
    cleaned = QUALITY_TAG_RE.sub(", ", text)
    cleaned = re.sub(r",\s*,+", ", ", cleaned)
    cleaned = re.sub(r"^[\s,]+", "", cleaned)
    cleaned = re.sub(r"\s+,", ",", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned


def load_eval_exclusions() -> tuple[Set[str], Set[str]]:
    banned_artists: Set[str] = set()
    banned_chars: Set[str] = set()
    kp = ROOT / "eval" / "prompts_anima_knowledge.json"
    if kp.exists():
        for x in json.loads(kp.read_text(encoding="utf-8")):
            if x.get("artist"):
                banned_artists.add(x["artist"].lower().strip())
            if x.get("character"):
                banned_chars.add(x["character"].lower().strip())
            if x.get("trigger"):
                banned_chars.add(x["trigger"].split(",")[0].lower().strip())
    cp = ROOT / "eval" / "prompts_civitai_anima_24.json"
    if cp.exists():
        for x in json.loads(cp.read_text(encoding="utf-8")):
            for m in re.findall(r"@[a-z0-9_\-\s]{2,28}", x.get("prompt", "").lower()):
                banned_artists.add(m.strip())
    return banned_artists, banned_chars


def build_sft_manifest() -> int:
    meta_path = ROOT / "work_data" / "golden_2026" / "golden_captioned.jsonl"
    pack_path = ROOT / "work_data" / "hf_dataset_pack" / "golden_captioned.jsonl"
    tags_by_id: Dict[str, dict] = {}
    for line in meta_path.open(encoding="utf-8"):
        r = json.loads(line)
        tags_by_id[str(r["id"])] = r

    kept: List[dict] = []
    stats = Counter()
    artists: Set[str] = set()

    for line in pack_path.open(encoding="utf-8"):
        r = json.loads(line)
        rid = str(r["id"])
        src = r.get("source", "danbooru2026_pixiv")
        cap = strip_quality_tags(str(r.get("caption", "")).strip())
        cap_l = cap.lower()
        d = r.get("decision_defects") or {}
        artf = float(d.get("has_artifacts_or_text", 0.0))
        d25 = float(d.get("is_25d_or_3d_plastic", 0.0))
        fdef = float(d.get("has_face_defect", 0.0))

        if src == "nano_banana_3_hard_pose":
            if artf >= 0.30 or d25 >= 0.15 or fdef >= 0.20:
                stats["drop_nb3_defect"] += 1
                continue
            if any(b in cap_l for b in ("white border", "watermark", "signature")):
                stats["drop_nb3_caption"] += 1
                continue
            stats["keep_nb3"] += 1
        else:
            meta = tags_by_id.get(rid)
            if meta is None:
                stats["drop_missing_meta"] += 1
                continue
            tg = set(meta.get("tags_general") or [])
            if tg & BORDER_TAGS:
                stats["drop_border"] += 1
                continue
            if tg & SIG_TEXT_TAGS:
                stats["drop_sig_text"] += 1
                continue
            if tg & SIMPLE_BG_TAGS:
                stats["drop_simple_bg"] += 1
                continue
            if any(b in cap_l for b in BAN_CAPTION_SUBSTRS):
                stats["drop_caption_ban"] += 1
                continue
            if artf >= 0.28 or d25 >= 0.12 or fdef >= 0.18:
                stats["drop_defect_gate"] += 1
                continue
            for a in meta.get("tags_artist") or []:
                artists.add(a)
            stats["keep_pixiv"] += 1

        # Compact record matching hf_dataset_pack's golden_webp/<id>.webp layout
        kept.append({
            "id": r["id"],
            "image_path": r["image_path"],
            "caption": cap,
            "source": src,
            "decision_composite": round(float(r.get("decision_composite", 0.0)), 4),
            "decision_scores": {k: round(float(v), 4) for k, v in (r.get("decision_scores") or {}).items()},
            "decision_defects": {k: round(float(v), 4) for k, v in d.items()},
        })

    out = ROOT / "data" / "v2_sft_manifest.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for row in kept:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {out}: {len(kept):,} rows ({out.stat().st_size / 1048576:.2f} MiB), {len(artists):,} unique @artists")
    for k, v in stats.most_common():
        print(f"  {k:22s}: {v:5d}")
    return len(kept)


def build_rl_prompts() -> int:
    rng = random.Random(202612)
    raw = json.loads((ROOT / "data" / "dpo_prompts_1500.json").read_text(encoding="utf-8"))
    banned_artists, banned_chars = load_eval_exclusions()

    def is_leaked(prompt_text: str) -> bool:
        pl = prompt_text.lower()
        for ba in banned_artists:
            if ba in pl:
                return True
        for bc in banned_chars:
            if bc and bc in pl:
                return True
        return False

    by_mode: Dict[str, List[dict]] = {}
    leaked = 0
    for item in raw:
        if is_leaked(item["prompt"]):
            leaked += 1
            continue
        by_mode.setdefault(item.get("knowledge_mode", "oc"), []).append(item)

    for v in by_mode.values():
        rng.shuffle(v)

    targets = {
        "oc": 240,
        "artist_oc": 120,
        "character": 60,
        "character_artist": 60,
    }
    selected: List[dict] = []
    used_ids: Set[str] = set()
    for mode, quota in targets.items():
        pool = by_mode.get(mode, [])
        assert len(pool) >= quota, f"Mode {mode} only has {len(pool)} < {quota}"
        for it in pool[:quota]:
            used_ids.add(it["id"])
            selected.append({
                "id": it["id"],
                "knowledge_mode": mode,
                "theme": it.get("theme", mode),
                "width": int(it.get("width", 896)),
                "height": int(it.get("height", 1152)),
                "prompt": strip_quality_tags(it["prompt"]),
            })

    # 80 pure-NL prompts extracted from unused OC items' NL clauses (everything after first `. `)
    nl_candidates = [it for it in by_mode["oc"] if it["id"] not in used_ids and ". " in it["prompt"]]
    rng.shuffle(nl_candidates)
    nl_added = 0
    for it in nl_candidates:
        if nl_added >= 80:
            break
        nl_part = it["prompt"].split(". ", 1)[1].strip()
        if len(nl_part) < 60:
            continue
        # Remove repetitive "Pure 2D Japanese Pixiv anime..." boilerplate on half so RL sees natural NL variety
        if nl_added % 2 == 1:
            nl_part = re.sub(r"\s*Pure 2D Japanese Pixiv anime.*$", "", nl_part, flags=re.IGNORECASE).strip()
        if len(nl_part) < 55:
            continue
        selected.append({
            "id": f"v2nl_oc_{nl_added:03d}",
            "knowledge_mode": "nl_extracted",
            "theme": it.get("theme", "nl"),
            "width": int(it.get("width", 896)),
            "height": int(it.get("height", 1152)),
            "prompt": nl_part,
        })
        nl_added += 1

    # 40 curated pure-NL prompts (scenery, animals, 1boy, multi-char, off-center, hands, dramatic)
    for i, (cat, w, h, ptxt) in enumerate(CURATED_NL_PROMPTS):
        selected.append({
            "id": f"v2nl_cur_{i:02d}",
            "knowledge_mode": cat,
            "theme": cat,
            "width": w,
            "height": h,
            "prompt": ptxt,
        })

    assert len(selected) == 600, f"Expected 600 prompts, got {len(selected)}"
    # Shuffle so `--limit N` always gets an exact balanced slice of all categories!
    rng.shuffle(selected)

    # Final sanity: zero leakage, zero quality tags
    for x in selected:
        assert not is_leaked(x["prompt"]), f"Leaked prompt {x['id']}"
        assert "masterpiece" not in x["prompt"].lower(), f"Quality tag in {x['id']}"
        assert "score_" not in x["prompt"].lower(), f"Score tag in {x['id']}"

    out = ROOT / "data" / "v2_rl_prompts_600.json"
    out.write_text(json.dumps(selected, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nWrote {out}: {len(selected)} prompts (skipped {leaked} leaked from dpo_prompts_1500)")
    print("  modes:", dict(Counter(x["knowledge_mode"] for x in selected)))
    return len(selected)


if __name__ == "__main__":
    build_sft_manifest()
    build_rl_prompts()
