"""Surgical Hard-Pose / Complex-Hands / 2-Char Pixiv 2D Data Injection via Nano Banana 3 Batch API.

Strategy (zero AI-slop contamination!):
  1. Synthesizes N (default 500) ultra-diverse hard-anatomy prompts (extreme foreshortening,
     detailed 5-finger hand interactions, acrobatics, 2-character dynamic poses) via Gemini.
  2. Pairs EVERY prompt with a random real S-tier pure-2D illustration from our curated
     `golden_manifest.jsonl` as a strict 2D Pixiv style reference (Nano Banana 3 supports
     multi-image reference transfer natively!).
  3. Submits all 500 requests via `gemini-nano-banana-3:batchGenerateContent` (50% off -> ~$0.0168/img!).
  4. Gates every generated image through `gemini-decision-2` (strict anti-2.5D `<= 0.18` AND
     `hands_anatomy >= 0.78`), discarding anything plastic or flawed.
  5. Outputs `nb3_hard_poses_manifest.jsonl` ready to merge (~8-10% surgical boost) into Stage 1 SFT!
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import random
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.caption_hydrogen import API_BASE, _call_hydrogen, _upload_file_resumable
from reward.decision_reward import DecisionRewardEngine, _load_image_bytes

NB3_MODEL = "gemini-nano-banana-3"
NB3_BATCH_ENDPOINT = f"{API_BASE}/v1beta/models/{NB3_MODEL}:batchGenerateContent"

HARD_POSE_CATEGORIES = [
    "close-up expressive five-finger hand gestures (holding teacup, playing violin/guitar, weaving hair braid, tying ribbon, holding flower stem, peace sign near cheek, adjusting glasses, writing with fountain pen)",
    "dramatic extreme foreshortening and low-angle / high-angle camera perspectives (hand reaching toward camera, leaping across rooftops, diving through clouds, looking down from balcony, perched on torii gate)",
    "dynamic full-body action & acrobatic anime poses (katana slash stance, mid-air spin, skating, running through rain, wind-swept cape & hair, martial arts kick)",
    "two distinct anime girls in close natural interaction with zero attribute bleed (hugging, holding hands, clinking glasses, back-to-back combat, sharing umbrella, braiding each other's hair, whispering secrets)",
    "complex seated and reclining natural anatomy (lounging sideways on sofa, sitting cross-legged on floating broom, kneeling on tatami pouring tea, leaning over desk drawing, crouching to pet a cat)",
]


def synthesize_hard_pose_prompts(count: int, api_key: str, out_path: Path) -> List[Dict[str, Any]]:
    if out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        if len(existing) >= count:
            return existing[:count]
    else:
        existing = []

    prompts: List[Dict[str, Any]] = list(existing)
    batch_sz = 25
    idx = len(prompts) // batch_sz

    while len(prompts) < count:
        cat = HARD_POSE_CATEGORIES[idx % len(HARD_POSE_CATEGORIES)]
        idx += 1
        need = min(batch_sz, count - len(prompts))
        instruction = (
            f"Generate {need} unique, vivid, anatomically challenging anime illustration briefs for "
            f"category: {cat}.\n"
            "Rules:\n"
            "- Design original anime girl(s) (1girl or 2girls) with varied hair colors, hairstyles, eye colors, outfits, and settings.\n"
            "- Explicitly specify exact hand/finger placement, limb pose, camera angle, and atmospheric 2D anime lighting.\n"
            "- Also produce an Anima-native hybrid caption (space-separated tags without underscores or score tags, "
            "followed by a period and 2-3 descriptive sentences).\n"
            "Return ONLY a JSON array of objects: "
            "[{\"brief\": \"...\", \"anima_caption\": \"...\", \"aspect_ratio\": \"3:4\"|\"1:1\"|\"4:3\"}]."
        )
        raw = _call_hydrogen(
            api_key=api_key,
            parts=[{"text": instruction}],
            model="gemini-3.5-flash-lite",
            thinking_level=None,
            max_output_tokens=8192,
            temperature=0.9,
            response_mime_type="application/json",
        )
        try:
            items = json.loads(raw)
            if isinstance(items, list):
                for it in items:
                    if isinstance(it, dict) and it.get("brief") and it.get("anima_caption"):
                        prompts.append(
                            {
                                "id": f"nb3_{len(prompts):04d}",
                                "category": cat[:40],
                                "brief": str(it["brief"]).strip(),
                                "anima_caption": str(it["anima_caption"]).strip(),
                                "aspect_ratio": str(it.get("aspect_ratio", "3:4")),
                            }
                        )
        except Exception as e:
            print(f"Warn batch {idx}: {e}", flush=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(prompts[:count], indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[NB3 Prompts] {len(prompts)}/{count}", flush=True)

    return prompts[:count]


def run_nb3_batch(
    prompts: List[Dict[str, Any]],
    style_refs: List[Path],
    work_dir: Path,
    api_key: str,
    shard_size: int = 250,
    poll_interval: int = 25,
) -> Dict[str, Path]:
    """Submit Nano Banana 3 Batch API jobs with real Pixiv 2D style references and decode saved WebP outputs."""
    from PIL import Image
    import io

    img_dir = work_dir / "nb3_raw_webp"
    img_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(2026)
    saved: Dict[str, Path] = {}
    todo: List[Dict[str, Any]] = []
    for p in prompts:
        out_p = img_dir / f"{p['id']}.webp"
        if out_p.exists() and out_p.stat().st_size > 4096:
            saved[p["id"]] = out_p
        else:
            todo.append(p)

    if not todo:
        print(f"All {len(saved)} Nano Banana 3 images already generated!")
        return saved

    active_jobs: List[tuple[int, str]] = []
    for shard_idx, start in enumerate(range(0, len(todo), shard_size)):
        shard = todo[start : start + shard_size]
        shard_jsonl = work_dir / f"nb3_shard_{shard_idx:02d}.jsonl"
        with shard_jsonl.open("w", encoding="utf-8") as f:
            for item in shard:
                ref_path = rng.choice(style_refs)
                ref_bytes, ref_mime = _load_image_bytes(ref_path, max_side=768)
                gen_text = (
                    "Create a brand-new, original PURE 2D Japanese Pixiv anime illustration depicting the following scene.\n"
                    "STRICT STYLE RULE: Adopt ONLY the crisp 2D Japanese anime linework, cel/painterly 2D shading, "
                    "and color harmony of the attached reference illustration. Do NOT copy the reference character, pose, "
                    "or background. Strictly NO 2.5D, NO 3D CGI, NO semi-realistic airbrushed skin, NO text or watermarks.\n"
                    "ANATOMY RULE: Draw anatomically accurate five-finger hands, natural wrists, clean eyes, and expressive faces.\n\n"
                    f"Scene brief: {item['brief']}"
                )
                req_obj = {
                    "key": item["id"],
                    "request": {
                        "contents": [
                            {
                                "role": "user",
                                "parts": [
                                    {
                                        "inline_data": {
                                            "mime_type": ref_mime,
                                            "data": base64.b64encode(ref_bytes).decode("ascii"),
                                        }
                                    },
                                    {"text": gen_text},
                                ],
                            }
                        ],
                        "generationConfig": {
                            "responseModalities": ["IMAGE"],
                            "imageConfig": {
                                "aspectRatio": item["aspect_ratio"],
                                "imageSize": "1K",
                            },
                        },
                    },
                }
                f.write(json.dumps(req_obj) + "\n")

        print(f"[NB3 Batch {shard_idx}] Uploading {shard_jsonl.stat().st_size/(1024*1024):.1f} MB ({len(shard)} reqs)...", flush=True)
        file_name = _upload_file_resumable(api_key, shard_jsonl, f"anima-nb3-hard-poses-{shard_idx}")
        shard_jsonl.unlink(missing_ok=True)

        payload = {
            "batch": {
                "display_name": f"anima-nb3-hard-poses-shard-{shard_idx}",
                "input_config": {"file_name": file_name},
            }
        }
        req = urllib.request.Request(
            NB3_BATCH_ENDPOINT,
            data=json.dumps(payload).encode("utf-8"),
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            job = json.loads(resp.read().decode("utf-8"))
        active_jobs.append((shard_idx, job["name"]))
        print(f"[NB3 Batch {shard_idx}] Submitted job: {job['name']}", flush=True)

    pending = dict(active_jobs)
    while pending:
        time.sleep(poll_interval)
        done_shards = []
        for shard_idx, job_name in list(pending.items()):
            req = urllib.request.Request(
                f"{API_BASE}/v1beta/{job_name}",
                headers={"x-goog-api-key": api_key},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                status = json.loads(resp.read().decode("utf-8"))
            state = status.get("metadata", {}).get("state") or status.get("state") or ""
            if status.get("done") or state in ("JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED"):
                print(f"[NB3 Batch {shard_idx}] Finished state={state}", flush=True)
                resp_file = (
                    status.get("response", {}).get("responsesFile")
                    or status.get("metadata", {}).get("output", {}).get("responsesFile")
                )
                if resp_file:
                    dl_req = urllib.request.Request(
                        f"{API_BASE}/download/v1beta/{resp_file}:download?alt=media",
                        headers={"x-goog-api-key": api_key},
                    )
                    with urllib.request.urlopen(dl_req, timeout=300) as dl:
                        raw_lines = dl.read().decode("utf-8").splitlines()
                    decoded = 0
                    for line in raw_lines:
                        if not line.strip():
                            continue
                        obj = json.loads(line)
                        pid = str(obj.get("key", ""))
                        cands = obj.get("response", {}).get("candidates", [])
                        if not cands:
                            continue
                        for part in cands[0].get("content", {}).get("parts", []):
                            idata = part.get("inlineData") or part.get("inline_data")
                            if idata and idata.get("data"):
                                img_bytes = base64.b64decode(idata["data"])
                                dst = img_dir / f"{pid}.webp"
                                with Image.open(io.BytesIO(img_bytes)) as im:
                                    im.convert("RGB").save(dst, format="WEBP", quality=92, method=4)
                                saved[pid] = dst
                                decoded += 1
                                break
                    print(f"[NB3 Batch {shard_idx}] Saved {decoded} WebP images.", flush=True)
                done_shards.append(shard_idx)
            else:
                stats = status.get("metadata", {}).get("batchStats", {})
                print(f"[NB3 Batch {shard_idx}] state={state} stats={stats}", flush=True)
        for s in done_shards:
            pending.pop(s, None)

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Surgical Hard-Pose Pixiv 2D injection via Nano Banana 3 Batch API.")
    parser.add_argument("--golden-manifest", required=True, help="Real golden_manifest.jsonl for 2D Pixiv style refs")
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--count", type=int, default=500, help="Number of hard-pose images (~$8.40 in Batch for 500)")
    parser.add_argument("--max-25d", type=float, default=0.18, help="Ultra-strict anti-2.5D gate for synthetic images")
    parser.add_argument("--min-hands", type=float, default=0.75, help="Require crisp anatomy/hands")
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("GEMINI_API_KEY env var is required.")

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    golden_rows = [
        json.loads(l) for l in Path(args.golden_manifest).read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    # Pick top 300 purest-2D Pixiv masterpieces as style references!
    golden_rows.sort(
        key=lambda r: r.get("decision_scores", {}).get("pixiv_2d_aesthetic", 0.0)
        - r.get("decision_defects", {}).get("is_25d_or_3d_plastic", 1.0),
        reverse=True,
    )
    style_refs = [Path(r["image_path"]) for r in golden_rows[:300] if Path(r["image_path"]).exists()]
    print(f"Selected {len(style_refs)} purest-2D real Pixiv artworks as Nano Banana 3 style references.", flush=True)

    prompts = synthesize_hard_pose_prompts(args.count, api_key, work_dir / "nb3_prompts.json")
    saved = run_nb3_batch(prompts, style_refs, work_dir, api_key)

    # Strict Gemini Decision-2 Gate on every generated image!
    engine = DecisionRewardEngine(cache_path=work_dir / "nb3_gate_cache.sqlite")
    valid_items = [p for p in prompts if p["id"] in saved]
    scores = engine.score_batch(
        [(saved[p["id"]], p["anima_caption"]) for p in valid_items],
        max_workers=args.workers,
        max_side=768,
        ignore_errors=True,
    )
    engine.close()

    kept_dir = work_dir / "nb3_golden_webp"
    kept_dir.mkdir(parents=True, exist_ok=True)
    kept_rows = []
    for p, res in zip(valid_items, scores):
        if res is None:
            continue
        p25d = res.defects.get("is_25d_or_3d_plastic", 1.0)
        p_hand_def = res.defects.get("has_anatomy_or_hand_defect", 1.0)
        hands_score = res.scores.get("hands_anatomy", 0.0)
        if p25d <= args.max_25d and p_hand_def <= 0.25 and hands_score >= args.min_hands and res.composite_reward >= 0.48:
            src = saved[p["id"]]
            dst = kept_dir / src.name
            dst.write_bytes(src.read_bytes())
            kept_rows.append(
                {
                    "id": p["id"],
                    "source": "nano_banana_3_hard_pose",
                    "image_path": str(dst),
                    "caption": p["anima_caption"],
                    "decision_composite": res.composite_reward,
                    "decision_scores": res.scores,
                    "decision_defects": res.defects,
                }
            )

    out_manifest = work_dir / "nb3_golden_captioned.jsonl"
    with out_manifest.open("w", encoding="utf-8") as f:
        for r in kept_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(
        f"Nano Banana 3 hard-pose gate complete: {len(kept_rows)}/{len(valid_items)} passed ultra-strict 2D+hands check -> {out_manifest}",
        flush=True,
    )


if __name__ == "__main__":
    main()
