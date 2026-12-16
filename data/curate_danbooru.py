"""Zero-scraping Streaming Golden Pixiv 2D Dataset Curation Pipeline.

Disk-friendly streaming architecture (safe on <20GB free disk!):
  Stage A: Download ONLY `metadata.parquet` from `deepghs/danbooru2024-webp-4Mpixel` and filter
           offline for high-res (>=1024px), high-score, modern pure-2D anime illustrations.
  Stage B+C (Streaming Chunks): In chunks of N (default 400):
           1) Range-download chunk via `cheesechaser` (~100 MB).
           2) Score concurrently with `gemini-decision-2` (anti-2.5D gate + hands/eyes/aesthetics).
           3) Immediately DELETE rejected WebP files on disk so peak disk stays small!
           4) Append results to `scored_progress.jsonl` (100% crash-resumable).
  Stage D: Run `gemini-embedding-2` multimodal deduplication on top passing candidates,
           delete pruned duplicates, and write final `golden_manifest.jsonl` (6,000-8,000 images).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reward.decision_reward import DecisionRewardEngine
from reward.embedding_diversity import MultimodalDiversityEngine

BANNED_TAGS: Set[str] = {
    "3d",
    "realistic",
    "photorealistic",
    "photo_(medium)",
    "cosplay",
    "live_action",
    "blender_(medium)",
    "mikumikudance",
    "koikatsu",
    "ai-generated",
    "novelai",
    "stable_diffusion",
    "midjourney",
    "niji",
    "monochrome",
    "greyscale",
    "comic",
    "4koma",
    "2koma",
    "3koma",
    "manga",
    "speech_bubble",
    "thought_bubble",
    "sound_effects",
    "text_focus",
    "sketch",
    "lineart",
    "wip",
    "pixel_art",
    "oekaki",
    "chibi",
    "screenshot",
    "animated",
    "video",
    "bad_id",
    "bad_pixiv_id",
    "lowres",
    "jpeg_artifacts",
    "watermark",
    "web_address",
    "twitter_username",
    "patreon_username",
    "sample_watermark",
}

PREFERRED_CHARACTER_TAGS: Set[str] = {"1girl", "2girls", "3girls", "multiple_girls"}


def _parse_tag_string(val: Any) -> List[str]:
    if val is None:
        return []
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    return [t for t in str(val).split() if t]


def filter_metadata(
    parquet_path: Path,
    candidate_limit: int,
    min_score: int,
    min_side: int,
    min_id: int,
    allowed_ratings: Set[str],
) -> List[Dict[str, Any]]:
    import pyarrow.parquet as pq

    table = pq.read_table(parquet_path)
    cols = set(table.column_names)
    print(f"Loaded metadata.parquet: {table.num_rows:,} rows | sample cols={sorted(cols)[:18]}")

    id_col = "id"
    width_col = "image_width" if "image_width" in cols else "width"
    height_col = "image_height" if "image_height" in cols else "height"
    score_col = "score" if "score" in cols else "fav_count"
    rating_col = "rating" if "rating" in cols else None
    tag_col = (
        "tag_string"
        if "tag_string" in cols
        else ("tags" if "tags" in cols else "tag_string_general")
    )
    char_col = "tag_string_character" if "tag_string_character" in cols else None
    copy_col = "tag_string_copyright" if "tag_string_copyright" in cols else None
    artist_col = "tag_string_artist" if "tag_string_artist" in cols else None
    ext_col = "file_ext" if "file_ext" in cols else None

    keep_cols = [
        c
        for c in [id_col, width_col, height_col, score_col, rating_col, tag_col, char_col, copy_col, artist_col, ext_col]
        if c
    ]
    df = table.select(keep_cols).to_pandas()

    mask = (
        (df[id_col] >= min_id)
        & (df[score_col] >= min_score)
        & ((df[width_col] >= min_side) | (df[height_col] >= min_side))
        & (df[width_col] >= 768)
        & (df[height_col] >= 768)
    )
    if rating_col:
        mask &= df[rating_col].isin(allowed_ratings)
    if ext_col:
        mask &= df[ext_col].isin(["jpg", "jpeg", "png", "webp"])

    ar = df[width_col] / df[height_col].clip(lower=1)
    mask &= (ar >= 0.45) & (ar <= 2.2)

    sub = df.loc[mask].sort_values(by=score_col, ascending=False)
    print(f"After vectorized pre-filter: {len(sub):,} rows")

    selected: List[Dict[str, Any]] = []
    for row in sub.itertuples(index=False):
        rdict = row._asdict()
        tags = _parse_tag_string(rdict.get(tag_col))
        tag_set = set(tags)
        if not (tag_set & PREFERRED_CHARACTER_TAGS):
            continue
        if tag_set & BANNED_TAGS:
            continue

        selected.append(
            {
                "id": int(rdict[id_col]),
                "width": int(rdict[width_col]),
                "height": int(rdict[height_col]),
                "score": int(rdict[score_col]),
                "rating": str(rdict.get(rating_col, "g")),
                "tags_general": tags,
                "tags_character": _parse_tag_string(rdict.get(char_col)),
                "tags_copyright": _parse_tag_string(rdict.get(copy_col)),
                "tags_artist": _parse_tag_string(rdict.get(artist_col)),
            }
        )
        if len(selected) >= candidate_limit:
            break

    print(f"Selected {len(selected):,} clean 2D anime candidates for streaming curation.")
    return selected


def _find_downloaded_file(img_dir: Path, cid: int) -> Path | None:
    for ext in (".webp", ".png", ".jpg", ".jpeg"):
        p = img_dir / f"{cid}{ext}"
        if p.exists() and p.stat().st_size > 4096:
            return p
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Streaming Golden 2D Pixiv curator via cheesechaser + Decision-2 + Embedding-2."
    )
    parser.add_argument("--work-dir", required=True, help="Working directory for images, caches, and manifests")
    parser.add_argument("--repo-id", default="deepghs/danbooru2024-sfw")
    parser.add_argument("--candidate-limit", type=int, default=18000)
    parser.add_argument("--target-golden", type=int, default=7000)
    parser.add_argument("--chunk-size", type=int, default=300, help="Download+score chunk size to keep disk low")
    parser.add_argument("--max-save-side", type=int, default=1536, help="Max pixel side for saved golden WebP")
    parser.add_argument("--min-score", type=int, default=50)
    parser.add_argument("--min-side", type=int, default=1024)
    parser.add_argument("--min-id", type=int, default=4200000)
    parser.add_argument("--ratings", default="g,s")
    parser.add_argument("--max-25d-prob", type=float, default=0.22)
    parser.add_argument("--max-defect-prob", type=float, default=0.35)
    parser.add_argument("--min-composite", type=float, default=0.45)
    parser.add_argument("--dedup-threshold", type=float, default=0.92)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--download-workers", type=int, default=12)
    parser.add_argument("--skip-embed-dedup", action="store_true")
    args = parser.parse_args()

    from cheesechaser.datapool import Danbooru2024SfwDataPool, Danbooru2024WebpDataPool
    from huggingface_hub import hf_hub_download
    from PIL import Image

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    kept_dir = work_dir / "golden_webp"
    kept_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = work_dir / "_tmp_chunk"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    candidates_cache = work_dir / "candidates_meta.json"
    if candidates_cache.exists():
        candidates = json.loads(candidates_cache.read_text(encoding="utf-8"))
        print(f"Resumed {len(candidates):,} pre-filtered candidates from {candidates_cache}")
    else:
        parquet_file = Path(
            hf_hub_download(repo_id=args.repo_id, filename="metadata.parquet", repo_type="dataset")
        )
        allowed_ratings = {r.strip() for r in args.ratings.split(",") if r.strip()}
        candidates = filter_metadata(
            parquet_path=parquet_file,
            candidate_limit=args.candidate_limit,
            min_score=args.min_score,
            min_side=args.min_side,
            min_id=args.min_id,
            allowed_ratings=allowed_ratings,
        )
        candidates_cache.write_text(json.dumps(candidates), encoding="utf-8")

    # Resume support from scored_progress.jsonl
    progress_path = work_dir / "scored_progress.jsonl"
    processed_ids: Set[int] = set()
    passed: List[Dict[str, Any]] = []
    if progress_path.exists():
        for line in progress_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            processed_ids.add(int(obj["id"]))
            if obj.get("passed") and Path(obj["image_path"]).exists():
                passed.append(obj)
        print(f"Resumed progress: {len(processed_ids):,} already evaluated, {len(passed):,} passed.")

    # Stop early once we have enough passing candidates (1.25x target for Embedding-2 dedup buffer)
    desired_pool = int(args.target_golden * (1.25 if not args.skip_embed_dedup else 1.0))
    todo = [c for c in candidates if c["id"] not in processed_ids]

    pool = (
        Danbooru2024WebpDataPool()
        if "webp" in args.repo_id.lower()
        else Danbooru2024SfwDataPool()
    )
    reward_engine = DecisionRewardEngine(cache_path=work_dir / "curation_decision_cache.sqlite")

    total_tokens = 0
    rejected_25d = 0
    rejected_defect = 0
    rejected_low = 0
    t0 = time.time()

    with progress_path.open("a", encoding="utf-8") as f_prog:
        for start in range(0, len(todo), args.chunk_size):
            if len(passed) >= desired_pool:
                print(f"Reached desired passing pool ({len(passed):,} >= {desired_pool:,}). Stopping download early!")
                break

            chunk = todo[start : start + args.chunk_size]
            chunk_ids = [c["id"] for c in chunk]
            chunk_meta = {c["id"]: c for c in chunk}

            # Clean tmp_dir before chunk download
            for old in tmp_dir.glob("*"):
                old.unlink(missing_ok=True)

            try:
                pool.batch_download_to_directory(
                    resource_ids=chunk_ids,
                    dst_dir=str(tmp_dir),
                    max_workers=args.download_workers,
                )
            except Exception as e:
                print(f"Warning during chunk download ({start}): {e}")

            downloaded_pairs = []
            for cid in chunk_ids:
                fp = _find_downloaded_file(tmp_dir, cid)
                if fp is not None:
                    downloaded_pairs.append((cid, fp))

            if not downloaded_pairs:
                continue

            # Score chunk concurrently with gemini-decision-2
            results = reward_engine.score_batch(
                [(fp, None) for _, fp in downloaded_pairs],
                max_workers=args.workers,
                max_side=896,
            )

            chunk_passed = 0
            for (cid, fp), res in zip(downloaded_pairs, results):
                total_tokens += res.input_tokens
                p_25d = res.defects.get("is_25d_or_3d_plastic", 0.0)
                p_hand = res.defects.get("has_anatomy_or_hand_defect", 0.0)
                p_face = res.defects.get("has_face_defect", 0.0)
                p_art = res.defects.get("has_artifacts_or_text", 0.0)

                ok = True
                reason = "ok"
                if p_25d > args.max_25d_prob:
                    ok = False
                    reason = "25d"
                    rejected_25d += 1
                elif max(p_hand, p_face, p_art) > args.max_defect_prob:
                    ok = False
                    reason = "defect"
                    rejected_defect += 1
                elif res.composite_reward < args.min_composite:
                    ok = False
                    reason = "low_score"
                    rejected_low += 1

                entry = dict(chunk_meta[cid])
                entry["passed"] = ok
                entry["reject_reason"] = reason
                entry["decision_composite"] = res.composite_reward
                entry["decision_scores"] = res.scores
                entry["decision_defects"] = res.defects

                if ok:
                    dst = kept_dir / f"{cid}.webp"
                    try:
                        with Image.open(fp) as im:
                            im = im.convert("RGB")
                            if max(im.size) > args.max_save_side:
                                im.thumbnail((args.max_save_side, args.max_save_side), Image.Resampling.LANCZOS)
                            im.save(dst, format="WEBP", quality=92, method=4)
                        fp.unlink(missing_ok=True)
                        entry["image_path"] = str(dst)
                        passed.append(entry)
                        chunk_passed += 1
                    except Exception as conv_err:
                        fp.unlink(missing_ok=True)
                        entry["passed"] = False
                        entry["reject_reason"] = f"decode_err:{conv_err}"
                        entry["image_path"] = ""
                else:
                    fp.unlink(missing_ok=True)
                    entry["image_path"] = ""

                f_prog.write(json.dumps(entry, ensure_ascii=False) + "\n")

            f_prog.flush()
            elapsed = (time.time() - t0) / 60.0
            est_usd = total_tokens * 0.10 / 1_000_000
            print(
                f"[Chunk {start + len(chunk):5d}/{len(todo)}] +{chunk_passed} passed (total={len(passed):,}/{desired_pool:,}) | "
                f"rej 2.5D={rejected_25d}, defect={rejected_defect}, low={rejected_low} | "
                f"~${est_usd:.2f} | {elapsed:.1f}m",
                flush=True,
            )

    reward_engine.close()

    # Clean tmp_dir
    for old in tmp_dir.glob("*"):
        old.unlink(missing_ok=True)

    passed.sort(key=lambda x: x["decision_composite"], reverse=True)
    print(f"\nStreaming Decision-2 pass finished: {len(passed):,} pure-2D Pixiv candidates kept.")

    if not args.skip_embed_dedup and len(passed) > 1:
        print(f"Running Gemini Embedding-2 semantic deduplication on {len(passed):,} candidates...")
        div_engine = MultimodalDiversityEngine()
        vecs = div_engine.embed_batch(
            [x["image_path"] for x in passed], max_workers=args.workers, max_side=512
        )
        kept_ids = set(
            div_engine.greedy_deduplicate_by_score(
                ids=[str(x["id"]) for x in passed],
                embeddings=vecs,
                scores=[x["decision_composite"] for x in passed],
                cosine_threshold=args.dedup_threshold,
                target_count=args.target_golden,
            )
        )
        golden = []
        pruned = 0
        for row in passed:
            if str(row["id"]) in kept_ids:
                golden.append(row)
            else:
                Path(row["image_path"]).unlink(missing_ok=True)
                pruned += 1
        print(f"Embedding-2 dedup complete: kept {len(golden):,} diverse golden images (pruned {pruned:,}).")
    else:
        golden = passed[: args.target_golden]
        for row in passed[args.target_golden :]:
            Path(row["image_path"]).unlink(missing_ok=True)

    manifest_path = work_dir / "golden_manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as f:
        for row in golden:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(golden):,} golden entries -> {manifest_path}")


if __name__ == "__main__":
    main()
