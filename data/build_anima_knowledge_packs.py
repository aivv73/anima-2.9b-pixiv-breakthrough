"""Build Anima Knowledge-Preservation Eval (24 prompts) and enrich Stage 2 RL prompts
with verified Anima `@artist` styles (anima.mooshieblob.com) and canonical characters (animadex.net).

Prevents catastrophic forgetting of Anima-2.9B's 40k+ artists and 36k+ characters during
Stage 2 C2F-DiffusionNFT post-training, while preserving full stylistic range (dark,
high-contrast, painterly, cel, vibrant, muted, pastel).
"""

from __future__ import annotations

import json
import random
import re
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
MOOSHIE_STYLE_INDEX_URL = "https://anima.mooshieblob.com/style-index.json"
ANIMADEX_CHARS_URL = "https://animadex.net/api/characters/search?page={page}&per_page=50"
ANIMADEX_CURATED_ARTISTS_URL = (
    "https://animadex.net/api/artists/search?page={page}&per_page=50&category=Webmaster+Curated"
)

# Clean scene templates for canonical characters (preserves canon hair/eyes/outfit while testing hands/poses/drama)
CHARACTER_SCENES: List[Tuple[str, int, int]] = [
    (
        "upper body portrait, dramatic golden hour rim lighting, wind blowing hair across shoulder, "
        "expressive eyes looking at viewer, scenic sky background, crisp 2D anime illustration",
        896,
        1152,
    ),
    (
        "dynamic action pose mid-leap across city rooftops at twilight, dramatic low-angle perspective, "
        "flowing fabric and hair, bold lighting contrast, clean 2D key visual anime art",
        1152,
        896,
    ),
    (
        "sitting at a sunlit wooden cafe table, holding a ceramic teacup delicately with both hands, "
        "accurate five fingers, soft dappled window light, serene expression, detailed 2D illustration",
        896,
        1152,
    ),
    (
        "standing on a rainy neon-lit street at night holding a transparent umbrella with one hand, "
        "wet reflections on pavement, atmospheric cyan and amber glow, pure 2D anime illustration",
        896,
        1152,
    ),
    (
        "close-up expressive portrait, fingers gently touching chin in thoughtful pose, accurate hand anatomy, "
        "soft bokeh cherry blossoms in background, high-craft 2D anime art",
        1024,
        1024,
    ),
    (
        "standing beside an old stone archway at sunset, dramatic backlight and long shadows, "
        "one hand resting on railing, wind-swept clothing, rich atmospheric 2D anime composition",
        1152,
        896,
    ),
    (
        "indoors in a cozy wooden library with floating dust motes in warm sunbeams, "
        "holding an open hardcover book with both hands, detailed 2D anime illustration",
        1024,
        1024,
    ),
    (
        "dramatic chiaroscuro night scene under a bright full moon, standing on a balcony, "
        "cool silver rim lighting, expressive gaze, high-contrast 2D anime illustration",
        896,
        1152,
    ),
    (
        "walking along a coastal boardwalk in late afternoon breeze, looking back over shoulder with a gentle smile, "
        "sparkling ocean horizon, vibrant 2D anime illustration",
        1152,
        896,
    ),
    (
        "half-body composition with dramatic diagonal framing, reaching one hand slightly toward viewer, "
        "accurate fingers, swirling autumn leaves, dynamic 2D anime art",
        896,
        1152,
    ),
]

# Diverse neutral prompts for artist style-fidelity testing (highlights brushwork, palette, drama)
ARTIST_EVAL_SCENES: List[Tuple[str, str, int, int]] = [
    (
        "dark",
        "1girl, solo, black hair, glowing amber eyes, gothic coat, standing in moonlit cathedral ruins, "
        "dramatic shadows, atmospheric fog, looking at viewer",
        896,
        1152,
    ),
    (
        "high-contrast",
        "1girl, solo, short dark blue hair, sharp red eyes, school uniform jacket billowing in wind, "
        "rooftop at sunset, dramatic bold shadows, low-angle shot",
        1152,
        896,
    ),
    (
        "vibrant",
        "1girl, solo, twin braids, bright teal eyes, summer festival yukata, holding a glowing paper lantern, "
        "fireworks in twilight sky, lively expression",
        896,
        1152,
    ),
    (
        "cel",
        "1girl, solo, ponytail, emerald eyes, white sailor uniform, leaning on seaside guardrail, "
        "crisp summer clouds and deep blue ocean, wind blowing hair",
        1152,
        896,
    ),
    (
        "painterly",
        "1girl, solo, long wavy chestnut hair, hazel eyes, vintage wool cloak, holding a bouquet of wildflowers "
        "in an autumn forest clearing, dappled sunlight",
        896,
        1152,
    ),
    (
        "muted",
        "1girl, solo, silver bob hair, pale grey eyes, oversized knit sweater, sitting by a rain-streaked train window, "
        "quiet overcast afternoon light, holding warm mug",
        1024,
        1024,
    ),
    (
        "warm",
        "1girl, solo, long golden hair, warm brown eyes, linen sundress, standing in a sunlit sunflower field "
        "during golden hour, soft rim light, gentle smile",
        896,
        1152,
    ),
    (
        "cool",
        "1girl, solo, white hair, ice blue eyes, winter scarf and dark coat, standing on snowy bridge at blue hour, "
        "falling snowflakes, glowing streetlights",
        896,
        1152,
    ),
    (
        "pastel",
        "1girl, solo, peach pink hair, violet eyes, frilly blouse with ribbon, sitting in a flower-filled conservatory "
        "with teacup and macarons, soft morning light",
        1024,
        1024,
    ),
    (
        "soft",
        "1girl, solo, long dark brown hair, gentle eyes, white cardigan, reading by a sheer curtained window, "
        "breeze lifting curtains, delicate light",
        896,
        1152,
    ),
    (
        "curated_drama",
        "1girl, solo, crimson hair, golden eyes, fantasy knight cape over dark tunic, standing on windy cliffside "
        "holding sword hilt with both hands, dramatic storm clouds breaking into sunlight",
        1152,
        896,
    ),
    (
        "curated_slice",
        "1girl, solo, black bob hair, glasses, cafe apron, pouring coffee carefully with both hands, "
        "warm wooden interior, rich detailed background",
        1024,
        1024,
    ),
]


def _fetch_json(url: str) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def slug_to_anima_artist(slug: str) -> str:
    """Convert Danbooru/Mooshieblob artist slug to exact Anima `@artist name` syntax."""
    clean = slug.strip().replace("_", " ")
    clean = re.sub(r"\s+", " ", clean)
    return f"@{clean}"


def is_clean_2d_character(item: Dict[str, Any]) -> bool:
    """Filter for clean 1girl anime characters with non-empty trigger & safe non-NSFW tags."""
    tags = [str(t).lower() for t in item.get("tags", [])]
    trigger = str(item.get("trigger", "")).strip().lower()
    if not trigger or "1girl" not in tags:
        return False
    # Exclude player-avatar / multi-gender protagonist tags
    avatar_words = ("sensei", "producer", "admiral", "commander", "doctor (", "master (", "protagonist", "player")
    if any(w in trigger for w in avatar_words):
        return False
    banned = {"nude", "nipples", "pussy", "penis", "sex", "furry", "animal", "1boy", "multiple boys", "barefoot"}
    if any(b in tags for b in banned):
        return False
    return True


def format_character_prompt(char_item: Dict[str, Any], scene: str, artist_tag: str = "") -> str:
    """Build exact Anima native prompt for a canonical character (with optional @artist)."""
    trigger = str(char_item["trigger"]).strip()
    # Keep top 4 concise non-contradictory canonical appearance tags (1 hair length, 1 hair color, 1 eye color, 1 signature accessory/style)
    keep_tags = []
    has_hair_len = False
    has_hair_col = False
    has_eye_col = False
    hair_lengths = {"short hair", "medium hair", "long hair", "very long hair", "absurdly long hair"}
    for t in char_item.get("tags", []):
        tl = str(t).strip().lower()
        if tl in {"1girl", "solo"}:
            continue
        if tl in hair_lengths:
            if has_hair_len:
                continue
            has_hair_len = True
            keep_tags.append(tl)
        elif tl.endswith(" hair") and "between" not in tl:
            if has_hair_col:
                continue
            has_hair_col = True
            keep_tags.append(tl)
        elif tl.endswith(" eyes"):
            if has_eye_col:
                continue
            has_eye_col = True
            keep_tags.append(tl)
        elif any(k in tl for k in ("twintails", "braid", "ponytail", "ahoge", "hat", "ribbon", "horns", "ears", "wings", "glasses", "hairclip")):
            keep_tags.append(tl)
        if len(keep_tags) >= 4:
            break
    parts = ["1girl", "solo", trigger]
    if artist_tag:
        parts.append(artist_tag)
    parts.extend(keep_tags)
    parts.append(scene)
    return ", ".join(p for p in parts if p)


def inject_artist_into_oc_prompt(prompt: str, artist_tag: str) -> str:
    """Insert `@artist` right after subject tags (`1girl, solo, ...`) in native Anima syntax."""
    p = prompt.strip()
    # Remove any generic boilerplate 'masterpiece, newest,' prefix so artist style shines through cleanly
    p = re.sub(r"^(?:masterpiece\s*,\s*)?(?:newest\s*,\s*)?", "", p, flags=re.IGNORECASE)
    # Insert @artist after '1girl, solo,' or '2girls,' if present
    m = re.match(r"^((?:1girl|2girls|multiple girls)(?:\s*,\s*solo)?\s*,\s*)(.*)$", p, flags=re.IGNORECASE | re.DOTALL)
    if m:
        return f"{m.group(1)}{artist_tag}, {m.group(2)}"
    return f"{artist_tag}, {p}"


def main() -> None:
    rng = random.Random(20261216)

    print("1) Fetching anima.mooshieblob.com/style-index.json ...")
    style_index = _fetch_json(MOOSHIE_STYLE_INDEX_URL)
    facets: List[str] = style_index["facets"]
    items: Dict[str, Dict[str, Any]] = style_index["items"]
    print(f"   Loaded {len(items):,} faceted artists across {len(facets)} facets: {facets}")

    artists_by_facet: Dict[str, List[str]] = {f: [] for f in facets}
    for slug, info in items.items():
        # Skip purely numeric/ambiguous tiny handles for eval clarity, keep standard handles
        if len(slug) < 3:
            continue
        atag = slug_to_anima_artist(slug)
        for fi in info.get("f", []):
            if 0 <= fi < len(facets):
                artists_by_facet[facets[fi]].append(atag)

    for f in facets:
        rng.shuffle(artists_by_facet[f])

    print("2) Fetching animadex.net Webmaster Curated artists ...")
    curated_artists: List[str] = []
    for page in (1, 2):
        d = _fetch_json(ANIMADEX_CURATED_ARTISTS_URL.format(page=page))
        for a in d.get("results", []):
            trig = str(a.get("trigger", "")).strip()
            if trig:
                curated_artists.append(f"@{trig}")
    curated_artists = list(dict.fromkeys(curated_artists))
    print(f"   Loaded {len(curated_artists)} Webmaster Curated artists from animadex.net")

    print("3) Fetching diverse verified 1girl characters from animadex.net (top + mid-tier pages) ...")
    # Sample popular pages (1, 2, 3, 5) AND mid-tier pages (12, 25, 45) to test deep knowledge
    chars_by_tier: Dict[str, List[Dict[str, Any]]] = {"top": [], "mid": []}
    seen_slugs = set()
    for page, tier in [(1, "top"), (2, "top"), (3, "top"), (5, "top"), (12, "mid"), (25, "mid"), (45, "mid")]:
        d = _fetch_json(ANIMADEX_CHARS_URL.format(page=page))
        for c in d.get("results", []):
            slug = str(c.get("slug", ""))
            if slug in seen_slugs or not is_clean_2d_character(c):
                continue
            seen_slugs.add(slug)
            chars_by_tier[tier].append(c)
    all_chars = chars_by_tier["top"] + chars_by_tier["mid"]
    print(f"   Loaded {len(chars_by_tier['top'])} top + {len(chars_by_tier['mid'])} mid-tier clean 1girl characters")

    # ------------------------------------------------------------------
    # Deliverable A: eval/prompts_anima_knowledge.json (24 prompts)
    # ------------------------------------------------------------------
    knowledge_prompts: List[Dict[str, Any]] = []
    used_eval_artists = set()

    # 12 artist style-fidelity prompts covering all 10 facets + 2 Webmaster Curated
    for i, (facet_key, scene, w, h) in enumerate(ARTIST_EVAL_SCENES, 1):
        if facet_key in artists_by_facet and artists_by_facet[facet_key]:
            # Pick a strong recognizable artist for this facet
            cand = next((a for a in artists_by_facet[facet_key] if a not in used_eval_artists), artists_by_facet[facet_key][0])
        else:
            cand = next((a for a in curated_artists if a not in used_eval_artists), curated_artists[0])
        used_eval_artists.add(cand)
        prompt = inject_artist_into_oc_prompt(scene, cand)
        knowledge_prompts.append(
            {
                "id": f"ka{i:02d}",
                "category": "artist_style_fidelity",
                "facet": facet_key,
                "artist": cand,
                "prompt": prompt,
                "width": w,
                "height": h,
                "seed": 20100 + i,
            }
        )

    # 12 canonical character prompts across 12 distinct series (6 top + 6 mid-tier!)
    used_series = set()
    picked_eval_chars: List[Tuple[str, Dict[str, Any]]] = []
    for tier, want in [("top", 6), ("mid", 6)]:
        pool = list(chars_by_tier[tier])
        rng.shuffle(pool)
        count = 0
        for c in pool:
            series = str(c.get("copyright", "")).lower()
            if series and series in used_series:
                continue
            used_series.add(series)
            picked_eval_chars.append((tier, c))
            count += 1
            if count >= want:
                break

    for i, (tier, c) in enumerate(picked_eval_chars, 1):
        scene, w, h = CHARACTER_SCENES[(i - 1) % len(CHARACTER_SCENES)]
        prompt = format_character_prompt(c, scene)
        knowledge_prompts.append(
            {
                "id": f"kc{i:02d}",
                "category": f"character_recognition_{tier}",
                "character": c["name"],
                "series": c.get("copyright_name", c.get("copyright", "")),
                "trigger": c["trigger"],
                "prompt": prompt,
                "width": w,
                "height": h,
                "seed": 20200 + i,
            }
        )

    eval_out = ROOT / "eval" / "prompts_anima_knowledge.json"
    eval_out.write_text(json.dumps(knowledge_prompts, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nWrote {len(knowledge_prompts)} knowledge-preservation eval prompts -> {eval_out}")

    # ------------------------------------------------------------------
    # Deliverable B: Enrich data/dpo_prompts_1500.json for Stage 2 RL
    #   Balanced mix across EVERY slice (including --limit 800):
    #     60% pure 2D OC prompts (hands, poses, lighting, 2-char, NL)
    #     20% faceted @artist style prompts (bias toward dramatic facets!)
    #     10% canonical animadex character prompts
    #     10% canonical character + @artist combo prompts
    # ------------------------------------------------------------------
    dpo_path = ROOT / "data" / "dpo_prompts_1500.json"
    orig_prompts: List[Dict[str, Any]] = json.loads(dpo_path.read_text(encoding="utf-8"))
    print(f"\nEnriching {len(orig_prompts)} Stage 2 RL prompts in {dpo_path} ...")

    # Build a weighted artist pool emphasizing dramatic/bold facets alongside full stylistic diversity
    dramatic_priority = ["high-contrast", "dark", "vibrant", "painterly", "cel", "warm", "cool", "muted", "soft", "pastel"]
    weighted_artists: List[str] = []
    for f in dramatic_priority:
        mult = 2 if f in {"high-contrast", "dark", "vibrant", "painterly", "cel"} else 1
        weighted_artists.extend(artists_by_facet.get(f, [])[:120] * mult)
    weighted_artists.extend(curated_artists * 3)
    rng.shuffle(weighted_artists)

    # Exclude eval characters from RL training pool so eval remains strictly held-out!
    eval_char_slugs = {c["slug"] for _, c in picked_eval_chars}
    rl_chars = [c for c in all_chars if c["slug"] not in eval_char_slugs]
    rng.shuffle(rl_chars)

    # Deterministic 10-slot pattern repeated across all 1500 prompts:
    # slots 0,1,2,3,4,5 -> OC (60%)
    # slots 6,7         -> @artist + OC (20%)
    # slot  8           -> canonical character (10%)
    # slot  9           -> canonical character + @artist (10%)
    enriched: List[Dict[str, Any]] = []
    a_idx = 0
    c_idx = 0
    counts = {"oc": 0, "artist_oc": 0, "character": 0, "character_artist": 0}

    for idx, rec in enumerate(orig_prompts):
        slot = idx % 10
        new_rec = dict(rec)
        if slot <= 5:
            new_rec["knowledge_mode"] = "oc"
            counts["oc"] += 1
        elif slot in (6, 7):
            atag = weighted_artists[a_idx % len(weighted_artists)]
            a_idx += 1
            new_rec["prompt"] = inject_artist_into_oc_prompt(rec["prompt"], atag)
            new_rec["artist"] = atag
            new_rec["knowledge_mode"] = "artist_oc"
            counts["artist_oc"] += 1
        elif slot == 8:
            c = rl_chars[c_idx % len(rl_chars)]
            c_idx += 1
            scene, w, h = CHARACTER_SCENES[(idx // 10) % len(CHARACTER_SCENES)]
            new_rec["prompt"] = format_character_prompt(c, scene)
            new_rec["width"] = w
            new_rec["height"] = h
            new_rec["character"] = c["trigger"]
            new_rec["knowledge_mode"] = "character"
            counts["character"] += 1
        else:
            c = rl_chars[c_idx % len(rl_chars)]
            c_idx += 1
            atag = weighted_artists[a_idx % len(weighted_artists)]
            a_idx += 1
            scene, w, h = CHARACTER_SCENES[((idx // 10) + 3) % len(CHARACTER_SCENES)]
            new_rec["prompt"] = format_character_prompt(c, scene, artist_tag=atag)
            new_rec["width"] = w
            new_rec["height"] = h
            new_rec["character"] = c["trigger"]
            new_rec["artist"] = atag
            new_rec["knowledge_mode"] = "character_artist"
            counts["character_artist"] += 1
        enriched.append(new_rec)

    dpo_path.write_text(json.dumps(enriched, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Updated {dpo_path} successfully! Distribution: {counts}")
    print("\nSample enriched RL prompts (slots 6, 8, 9):")
    for idx in (6, 8, 9):
        print(f"  [{enriched[idx]['knowledge_mode']}] {enriched[idx]['prompt'][:210]}")


if __name__ == "__main__":
    main()
