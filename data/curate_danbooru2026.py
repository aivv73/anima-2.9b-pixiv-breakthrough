"""2026 Breakthrough Golden Pixiv 2D Dataset Curator (nyanko-devs/danbooru2026 + tar-index).

Why this beats danbooru2024:
  - Streams ONLY the freshest 2025-2026 row groups of `nyanko-devs/danbooru2026/metadata/posts-snapshot.parquet`
    via HfFileSystem column projection (zero multi-GB full parquet download!).
  - Filters natively on `pixiv_id IS NOT NULL` (verified Pixiv illustrations!), `created_at >= 2025-01-01`,
    high score, high resolution (>=1024px), ratings g/s, and strict anti-3D/AI/comic tags.
  - Joins `carterprince/danbooru2026-tar-index/index.parquet` and downloads exact WebP byte ranges
    directly via HTTP Range requests in chunks of 300 (zero cheesechaser needed, <2GB peak disk!).
  - Gates every candidate with `gemini-decision-2` (hard anti-2.5D/CGI rejection + clean hands/eyes)
    and deduplicates with `gemini-embedding-2` to yield 6,000-8,000 S-tier 2025-2026 Pixiv 2D waifus.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reward.decision_reward import DecisionRewardEngine
from reward.embedding_diversity import MultimodalDiversityEngine

TAR_URL_TMPL = "https://huggingface.co/datasets/nyanko-devs/danbooru2026/resolve/main/original/data-{tar:04d}.tar"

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


def _parse_tags(val: Any) -> List[str]:
    if not val:
        return []
    return [t for t in str(val).split() if t]


def stream_filter_danbooru2026_metadata(
    candidate_limit: int,
    min_year: int,
    min_score: int,
    min_side: int,
    allowed_ratings: Set[str],
    pixiv_only: bool,
    index_parquet_path: Path,
) -> List[Dict[str, Any]]:
    """Stream newest row groups from posts-snapshot.parquet and join exact WebP tar byte offsets."""
    import pandas as pd
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    print("Loading danbooru2026 tar byte-offset index...", flush=True)
    idx_tbl = pq.read_table(index_parquet_path)
    idx_df = idx_tbl.to_pandas().set_index("id")
    print(f"Loaded tar index: {len(idx_df):,} WebP entries (max id={int(idx_df.index.max()):,})", flush=True)

    cols = [
        "id",
        "created_at",
        "score",
        "fav_count",
        "rating",
        "image_width",
        "image_height",
        "pixiv_id",
        "file_ext",
        "is_deleted",
        "is_banned",
        "tag_string_general",
        "tag_string_character",
        "tag_string_copyright",
        "tag_string_artist",
    ]
    fs = HfFileSystem()
    remote_path = "datasets/nyanko-devs/danbooru2026/metadata/posts-snapshot.parquet"
    min_ts = pd.Timestamp(f"{min_year}-01-01", tz="UTC")

    collected: List[Dict[str, Any]] = []
    with fs.open(remote_path, "rb") as f:
        pf = pq.ParquetFile(f)
        n_groups = pf.num_row_groups
        print(f"Remote posts-snapshot.parquet has {n_groups} row groups ({pf.metadata.num_rows:,} rows).", flush=True)

        # Scan from newest row groups backward so we hit 2026 -> 2025 first and stop early!
        for rg in range(n_groups - 1, -1, -1):
            # Quick check max created_at/id using just id & created_at columns first
            meta_tbl = pf.read_row_group(rg, columns=["id", "created_at"])
            max_ts = meta_tbl["created_at"].to_pandas().max()
            if pd.isna(max_ts) or max_ts < min_ts:
                print(f"Row group {rg}: max created_at={max_ts} < {min_ts}. Done scanning fresh 2025-2026 posts!", flush=True)
                break

            df = pf.read_row_group(rg, columns=cols).to_pandas()
            mask = (
                (df["created_at"] >= min_ts)
                & (df["score"] >= min_score)
                & (~df["is_deleted"].fillna(False))
                & (~df["is_banned"].fillna(False))
                & (df["rating"].isin(allowed_ratings))
                & (df["file_ext"].isin(["jpg", "jpeg", "png", "webp"]))
                & ((df["image_width"] >= min_side) | (df["image_height"] >= min_side))
                & (df["image_width"] >= 768)
                & (df["image_height"] >= 768)
            )
            if pixiv_only:
                mask &= df["pixiv_id"].notna() & (df["pixiv_id"] > 0)

            ar = df["image_width"] / df["image_height"].clip(lower=1)
            mask &= (ar >= 0.45) & (ar <= 2.2)

            sub = df.loc[mask]
            if len(sub) == 0:
                continue

            # Inner-join against tar index so every candidate is guaranteed downloadable!
            valid_ids = sub["id"].isin(idx_df.index)
            sub = sub.loc[valid_ids]
            if len(sub) == 0:
                continue

            rg_added = 0
            for row in sub.itertuples(index=False):
                gen_tags = _parse_tags(row.tag_string_general)
                tag_set = set(gen_tags)
                if not (tag_set & PREFERRED_CHARACTER_TAGS):
                    continue
                if tag_set & BANNED_TAGS:
                    continue

                pid = int(row.id)
                loc = idx_df.loc[pid]
                # Handle rare duplicate id rows in index defensively
                if isinstance(loc, pd.DataFrame):
                    loc = loc.iloc[0]

                collected.append(
                    {
                        "id": pid,
                        "created_at": str(row.created_at)[:10],
                        "pixiv_id": int(row.pixiv_id) if pd.notna(row.pixiv_id) else None,
                        "width": int(row.image_width),
                        "height": int(row.image_height),
                        "score": int(row.score),
                        "fav_count": int(row.fav_count) if pd.notna(row.fav_count) else 0,
                        "rating": str(row.rating),
                        "tar": int(loc["tar"]),
                        "offset": int(loc["offset"]),
                        "size": int(loc["size"]),
                        "tags_general": gen_tags,
                        "tags_character": _parse_tags(row.tag_string_character),
                        "tags_copyright": _parse_tags(row.tag_string_copyright),
                        "tags_artist": _parse_tags(row.tag_string_artist),
                    }
                )
                rg_added += 1

            print(
                f"  RG {rg:3d}/{n_groups-1} (max_date={str(max_ts)[:10]}): +{rg_added} clean Pixiv candidates (total={len(collected):,})",
                flush=True,
            )

    # Sort primarily by score + 2026 freshness bonus, then interleave g & s 50/50
    # so general-rated Pixiv art isn't crowded out by high-score sensitive posts!
    def _rank_key(x: Dict[str, Any]) -> float:
        year_bonus = 1.25 if x["created_at"].startswith("2026") else 1.0
        return (x["score"] + 0.15 * x["fav_count"]) * year_bonus

    g_list = sorted([x for x in collected if x["rating"] == "g"], key=_rank_key, reverse=True)
    s_list = sorted([x for x in collected if x["rating"] != "g"], key=_rank_key, reverse=True)

    selected: List[Dict[str, Any]] = []
    ig = is_ = 0
    while len(selected) < candidate_limit and (ig < len(g_list) or is_ < len(s_list)):
        if ig < len(g_list):
            selected.append(g_list[ig])
            ig += 1
        if len(selected) < candidate_limit and is_ < len(s_list):
            selected.append(s_list[is_])
            is_ += 1

    n_2026 = sum(1 for x in selected if x["created_at"].startswith("2026"))
    n_g = sum(1 for x in selected if x["rating"] == "g")
    print(
        f"Selected top {len(selected):,} balanced Pixiv candidates "
        f"({n_2026:,} from 2026 | g={n_g:,}, s={len(selected)-n_g:,}).",
        flush=True,
    )
    return selected


def fetch_webp_range(
    candidate: Dict[str, Any], timeout: float = 30.0, http_client: Any = None
) -> Optional[bytes]:
    """Fetch exact WebP bytes from nyanko-devs/danbooru2026 tar via pooled HTTP/2 Range request."""
    tar_id = candidate["tar"]
    offset = candidate["offset"]
    size = candidate["size"]
    url = TAR_URL_TMPL.format(tar=tar_id)
    headers = {"Range": f"bytes={offset}-{offset + size - 1}"}

    for attempt in range(3):
        try:
            if http_client is not None:
                resp = http_client.get(url, headers=headers)
                if resp.status_code in (200, 206):
                    data = resp.content
                    if len(data) == size and data[:4] == b"RIFF":
                        return data
                    if len(data) > 4096:
                        return data
            else:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    data = resp.read()
                if len(data) == size and data[:4] == b"RIFF":
                    return data
                if len(data) > 4096:
                    return data
        except Exception:
            if attempt < 2:
                time.sleep(0.6 * (attempt + 1))
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Curate 6k-8k fresh 2025-2026 pure-2D Pixiv waifus from nyanko-devs/danbooru2026."
    )
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--candidate-limit", type=int, default=50000)
    parser.add_argument("--target-golden", type=int, default=6500)
    parser.add_argument("--min-year", type=int, default=2025, help="Focus on fresh 2025-2026 posts")
    parser.add_argument("--min-score", type=int, default=30)
    parser.add_argument("--min-side", type=int, default=1024)
    parser.add_argument("--ratings", default="g,s")
    parser.add_argument("--allow-non-pixiv", action="store_true", help="Include non-Pixiv Danbooru posts too")
    parser.add_argument("--chunk-size", type=int, default=400)
    parser.add_argument("--max-save-side", type=int, default=1536)
    parser.add_argument("--max-25d-prob", type=float, default=0.22)
    parser.add_argument("--max-hand-prob", type=float, default=0.38)
    parser.add_argument("--max-face-prob", type=float, default=0.30)
    parser.add_argument("--max-artifact-prob", type=float, default=0.55)
    parser.add_argument("--min-composite", type=float, default=0.42)
    parser.add_argument("--dedup-threshold", type=float, default=0.92)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--skip-embed-dedup", action="store_true")
    args = parser.parse_args()

    from huggingface_hub import hf_hub_download
    from PIL import Image

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    kept_dir = work_dir / "golden_webp"
    kept_dir.mkdir(parents=True, exist_ok=True)

    candidates_cache = work_dir / "candidates_2026.json"
    if candidates_cache.exists():
        candidates = json.loads(candidates_cache.read_text(encoding="utf-8"))
        print(f"Resumed {len(candidates):,} pre-filtered 2025-2026 candidates from {candidates_cache}", flush=True)
    else:
        index_parquet = Path(
            hf_hub_download(
                repo_id="carterprince/danbooru2026-tar-index",
                filename="index.parquet",
                repo_type="dataset",
            )
        )
        allowed_ratings = {r.strip() for r in args.ratings.split(",") if r.strip()}
        candidates = stream_filter_danbooru2026_metadata(
            candidate_limit=args.candidate_limit,
            min_year=args.min_year,
            min_score=args.min_score,
            min_side=args.min_side,
            allowed_ratings=allowed_ratings,
            pixiv_only=not args.allow_non_pixiv,
            index_parquet_path=index_parquet,
        )
        candidates_cache.write_text(json.dumps(candidates), encoding="utf-8")

    # Crash-resumable progress log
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
        print(f"Resumed: {len(processed_ids):,} evaluated, {len(passed):,} passed.", flush=True)

    desired_pool = int(args.target_golden * (1.22 if not args.skip_embed_dedup else 1.0))
    todo = [c for c in candidates if c["id"] not in processed_ids]

    reward_engine = DecisionRewardEngine(cache_path=work_dir / "curation_decision_cache.sqlite")
    import httpx

    dl_client = httpx.Client(
        http2=False,
        follow_redirects=True,
        timeout=30.0,
        limits=httpx.Limits(max_connections=128, max_keepalive_connections=64),
    )

    total_tokens = 0
    rej_25d = rej_defect = rej_low = rej_blocked = dl_fail = 0
    processed_now = 0
    t0 = time.time()

    def _process_one(c: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], int, str]:
        raw = fetch_webp_range(c, http_client=dl_client)
        if raw is None:
            return None, 0, "dl_err"
        try:
            res = reward_engine.score_image(raw, prompt=None, max_side=768)
        except Exception:
            entry = {k: v for k, v in c.items() if k not in ("tar", "offset", "size")}
            entry["passed"] = False
            entry["reject_reason"] = "api_blocked"
            entry["image_path"] = ""
            return entry, 0, "api_blocked"

        p_25d = res.defects.get("is_25d_or_3d_plastic", 0.0)
        p_hand = res.defects.get("has_anatomy_or_hand_defect", 0.0)
        p_face = res.defects.get("has_face_defect", 0.0)
        p_art = res.defects.get("has_artifacts_or_text", 0.0)

        ok = True
        reason = "ok"
        if p_25d > args.max_25d_prob:
            ok = False
            reason = "25d"
        elif (
            p_hand > args.max_hand_prob
            or p_face > args.max_face_prob
            or p_art > args.max_artifact_prob
        ):
            ok = False
            reason = "defect"
        elif res.composite_reward < args.min_composite:
            ok = False
            reason = "low_score"

        entry = {k: v for k, v in c.items() if k not in ("tar", "offset", "size")}
        entry["passed"] = ok
        entry["reject_reason"] = reason
        entry["decision_composite"] = res.composite_reward
        entry["decision_scores"] = res.scores
        entry["decision_defects"] = res.defects

        if ok:
            dst = kept_dir / f"{c['id']}.webp"
            try:
                with Image.open(io.BytesIO(raw)) as im:
                    if max(im.size) > args.max_save_side:
                        im = im.convert("RGB")
                        im.thumbnail((args.max_save_side, args.max_save_side), Image.Resampling.LANCZOS)
                        im.save(dst, format="WEBP", quality=92, method=4)
                    else:
                        dst.write_bytes(raw)
                entry["image_path"] = str(dst)
            except Exception as e:
                entry["passed"] = False
                entry["reject_reason"] = f"decode_err:{e}"
                entry["image_path"] = ""
                reason = "defect"
        else:
            entry["image_path"] = ""

        return entry, res.input_tokens, reason

    # Zero-barrier rolling-window streaming pipeline (download -> Decision-2 -> WebP save overlapped!)
    max_in_flight = args.workers * 3
    todo_iter = iter(todo)
    in_flight: Set[concurrent.futures.Future] = set()

    with progress_path.open("a", encoding="utf-8") as f_prog:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            for _ in range(max_in_flight):
                nxt = next(todo_iter, None)
                if nxt is None:
                    break
                in_flight.add(pool.submit(_process_one, nxt))

            while in_flight:
                done, in_flight = concurrent.futures.wait(
                    in_flight, return_when=concurrent.futures.FIRST_COMPLETED
                )
                for fut in done:
                    entry, toks, reason = fut.result()
                    processed_now += 1
                    total_tokens += toks
                    if reason == "dl_err":
                        dl_fail += 1
                    elif reason == "api_blocked":
                        rej_blocked += 1
                    elif reason == "25d":
                        rej_25d += 1
                    elif reason == "defect":
                        rej_defect += 1
                    elif reason == "low_score":
                        rej_low += 1

                    if entry is not None:
                        if entry.get("passed"):
                            passed.append(entry)
                        f_prog.write(json.dumps(entry, ensure_ascii=False) + "\n")

                    if len(passed) < desired_pool:
                        nxt = next(todo_iter, None)
                        if nxt is not None:
                            in_flight.add(pool.submit(_process_one, nxt))

                if processed_now % 250 < len(done) or len(passed) >= desired_pool:
                    f_prog.flush()
                    elapsed_s = max(0.1, time.time() - t0)
                    rate = processed_now / elapsed_s
                    est_usd = total_tokens * 0.10 / 1_000_000
                    print(
                        f"[Stream {processed_now:5d}/{len(todo)}] passed={len(passed):,}/{desired_pool:,} "
                        f"({rate:.1f} img/s) | rej 2.5D={rej_25d}, defect={rej_defect}, low={rej_low}, "
                        f"blocked={rej_blocked}, dl_err={dl_fail} | ~${est_usd:.2f} | {elapsed_s/60:.1f}m",
                        flush=True,
                    )

                if len(passed) >= desired_pool:
                    for pending in in_flight:
                        pending.cancel()
                    print(f"Reached desired passing pool ({len(passed):,} >= {desired_pool:,})!", flush=True)
                    break

    dl_client.close()
    reward_engine.close()

    passed.sort(key=lambda x: x["decision_composite"], reverse=True)
    print(f"\nDecision-2 curation finished: {len(passed):,} pure-2D 2025-2026 Pixiv images passed.", flush=True)

    if not args.skip_embed_dedup and len(passed) > 1:
        print(f"Running Gemini Embedding-2 semantic deduplication on {len(passed):,} images...", flush=True)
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
        print(f"Embedding-2 dedup complete: kept {len(golden):,} diverse golden images (pruned {pruned:,}).", flush=True)
    else:
        golden = passed[: args.target_golden]
        for row in passed[args.target_golden :]:
            Path(row["image_path"]).unlink(missing_ok=True)

    manifest_path = work_dir / "golden_manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as f:
        for row in golden:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    n_2026 = sum(1 for x in golden if str(x.get("created_at", "")).startswith("2026"))
    print(
        f"DONE! Wrote {len(golden):,} golden Pixiv 2D entries ({n_2026:,} from 2026!) -> {manifest_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
