"""Fetch top-reacted anime prompts & reference images from Civitai (via public MCP / REST API)
for real-world head-to-head benchmarking against Anima-2.9B.

Produces `eval/prompts_civitai_top.json` (converted to clean Anima-friendly space tags alongside
original Civitai prompt + reference image URL for optional blind pairwise A/B judging!).
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

CIVITAI_IMAGES_API = "https://civitai.com/api/v1/images"


def clean_for_anima(prompt: str) -> str:
    """Strip SDXL/Pony score/LoRA syntax (<lora:...>, score_9, BREAK) and normalize underscores to spaces."""
    p = re.sub(r"<[^>]+>", "", prompt)
    p = re.sub(r"\b(score_\d+(_up)?|source_anime|rating_\w+|BREAK)\b,?\s*", "", p, flags=re.IGNORECASE)
    p = re.sub(r"\(([^():]+):[0-9.]+\)", r"\1", p)
    p = p.replace("_", " ")
    p = re.sub(r"\s*,\s*", ", ", p)
    p = re.sub(r"\s+", " ", p).strip(" ,")
    return p


def fetch_top_civitai_anime_prompts(limit: int = 30, period: str = "AllTime") -> List[Dict[str, Any]]:
    collected: List[Dict[str, Any]] = []
    seen_prompts = set()

    # Pull top-reacted SFW community prompts directly from Anima, Hassaku Illustrious, and NoobAI-XL
    sources = [
        ("civitai_anima", 2458426),
        ("civitai_illustrious", 140272),
        ("civitai_noobai", 833294),
    ]
    per_source = max(1, (limit + len(sources) - 1) // len(sources))
    anti_25d = ("photorealistic", "realistic", "3d", "unreal engine", "photo of", "dslr", "raw photo")

    for tag, model_id in sources:
        params = urllib.parse.urlencode(
            {
                "limit": 100,
                "modelId": model_id,
                "sort": "Most Reactions",
                "period": period,
                "nsfw": "None",
            }
        )
        url = f"{CIVITAI_IMAGES_API}?{params}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            print(f"Warn fetching modelId={model_id}: {e}")
            continue

        added_here = 0
        for item in data.get("items", []):
            meta = item.get("meta") or {}
            raw_prompt = str(meta.get("prompt", "")).strip()
            if len(raw_prompt) < 30:
                continue
            low = raw_prompt.lower()
            if any(b in low for b in anti_25d):
                continue

            anima_p = clean_for_anima(raw_prompt)
            if len(anima_p) < 25 or anima_p in seen_prompts:
                continue
            seen_prompts.add(anima_p)

            w = int(item.get("width") or 896)
            h = int(item.get("height") or 1152)
            ar = w / max(h, 1)
            if ar < 0.85:
                bw, bh = 896, 1152
            elif ar > 1.15:
                bw, bh = 1152, 896
            else:
                bw, bh = 1024, 1024

            collected.append(
                {
                    "id": f"civ_{len(collected)+1:02d}",
                    "category": tag,
                    "civitai_image_id": item.get("id"),
                    "civitai_url": item.get("url"),
                    "civitai_reactions": sum((item.get("stats") or {}).values()),
                    "width": bw,
                    "height": bh,
                    "seed": 7000 + len(collected),
                    "prompt": anima_p,
                    "original_civitai_prompt": raw_prompt,
                }
            )
            added_here += 1
            if added_here >= per_source or len(collected) >= limit:
                break

    return collected[:limit]


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch top Civitai anime prompts for Anima-2.9B benchmarking.")
    parser.add_argument("--out", default="eval/prompts_civitai_top.json")
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--period", default="Month", choices=["Day", "Week", "Month", "Year", "AllTime"])
    args = parser.parse_args()

    prompts = fetch_top_civitai_anime_prompts(limit=args.limit, period=args.period)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(prompts, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(prompts)} real top Civitai anime prompts -> {out_p}")
    for p in prompts[:3]:
        print(f"  [{p['id']}] ({p['civitai_reactions']} reactions): {p['prompt'][:140]}...")


if __name__ == "__main__":
    main()
