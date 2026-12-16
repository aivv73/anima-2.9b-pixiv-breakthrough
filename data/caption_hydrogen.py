"""Hybrid Pixiv 2D captioning & diverse DPO prompt generation using Gemini 4 Hydrogen.

Matches Anima-2.9B's native caption convention:
  - NO score tags (e.g. no score_9)
  - Clean ordered tags (character count, character + series if known, key appearance/outfit tags)
  - Rich natural-language artistic description (lighting, pure 2D anime brushwork, pose, expression, background)

Supports:
  - `--mode caption`: fast concurrent real-time captioning (resumable)
  - `--mode batch-caption`: full end-to-end Gemini Batch API (~50% cheaper!) via resumable file upload,
    batchGenerateContent submission, polling, and result merging
  - `--mode dpo-prompts`: diverse Pixiv 2D prompt synthesis for Stage 2 Flow-DPO
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reward.decision_reward import _load_image_bytes

API_BASE = "https://generativelanguage.googleapis.com"
GEN_ENDPOINT_TMPL = f"{API_BASE}/v1beta/models/{{model}}:generateContent"
BATCH_ENDPOINT_TMPL = f"{API_BASE}/v1beta/models/{{model}}:batchGenerateContent"

CAPTION_SYSTEM_PROMPT = """You are an expert anime art archivist creating training captions for Anima-2.9B (a pure 2D Japanese Pixiv anime diffusion model).
Given an anime illustration and its metadata tags, produce ONE accurate hybrid caption following Anima's EXACT native syntax:
1. Tag block (comma-separated, using SPACES instead of underscores — e.g. 'blue eyes', 'long hair', NEVER 'blue_eyes'):
   - Subject count first (e.g. '1girl, solo' or '2girls')
   - Character name(s) followed immediately by series/copyright ONLY if provided in metadata
   - Artist tag prefixed with '@' ONLY if provided in metadata (e.g. '@artist name')
   - 8-12 core visual tags (hair, eyes, outfit, pose, setting). NEVER include score tags (no score_9, masterpiece, best quality).
2. Natural language block: after a period, write 2 to 3 vivid, objective descriptive sentences (minimum 2 full sentences!) detailing the exact pose, hand placement/fingers, facial expression, clothing, lighting/atmosphere, background, and pure 2D anime rendering style (linework, cel/painterly shading, color palette).
3. Never hallucinate unseen details. Output ONLY the final caption text, nothing else."""


def _call_hydrogen(
    api_key: str,
    parts: List[Dict[str, Any]],
    system_instruction: Optional[str] = None,
    model: str = "gemini-3.5-flash-lite",
    thinking_level: Optional[str] = None,
    max_output_tokens: int = 1024,
    temperature: float = 0.4,
    response_mime_type: Optional[str] = None,
) -> str:
    gen_cfg: Dict[str, Any] = {
        "temperature": temperature,
        "maxOutputTokens": max_output_tokens,
    }
    if thinking_level and "gemini-4" in model:
        gen_cfg["thinkingConfig"] = {"thinkingLevel": thinking_level}
    if response_mime_type:
        gen_cfg["responseMimeType"] = response_mime_type
    payload: Dict[str, Any] = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": gen_cfg,
    }
    if system_instruction:
        payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}

    url = GEN_ENDPOINT_TMPL.format(model=model)
    body = json.dumps(payload).encode("utf-8")

    for attempt in range(4):
        req = urllib.request.Request(
            url,
            data=body,
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            cands = data.get("candidates", [])
            if not cands:
                return ""
            out_parts = cands[0].get("content", {}).get("parts", [])
            text = "".join(p.get("text", "") for p in out_parts if not p.get("thought"))
            return text.strip()
        except urllib.error.HTTPError as e:
            err_txt = e.read().decode("utf-8", errors="replace")[:300]
            if e.code in (429, 500, 502, 503, 504) and attempt < 3:
                time.sleep(2.0 * (2**attempt))
                continue
            raise RuntimeError(f"Hydrogen API HTTP {e.code}: {err_txt}") from e
        except Exception:
            if attempt < 3:
                time.sleep(2.0 * (2**attempt))
                continue
            raise
    return ""


def _format_metadata_hint(entry: Dict[str, Any]) -> str:
    def _clean(tags: List[str], limit: int) -> str:
        return ", ".join(t.replace("_", " ") for t in tags[:limit])

    chars = _clean(entry.get("tags_character", []), 4)
    copys = _clean(entry.get("tags_copyright", []), 3)
    artists = ", ".join("@" + t.replace("_", " ") for t in entry.get("tags_artist", [])[:2])
    gen = _clean(entry.get("tags_general", []), 25)
    return (
        f"Metadata tags (spaces already normalized):\n"
        f"character: {chars or 'original'}\n"
        f"copyright: {copys or 'original'}\n"
        f"artist: {artists or 'none'}\n"
        f"general: {gen}"
    )


def caption_manifest_realtime(
    manifest_path: Path,
    out_path: Path,
    api_key: str,
    model: str = "gemini-4-hydrogen",
    workers: int = 12,
) -> None:
    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    done_ids: Dict[str, str] = {}
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                done_ids[str(obj["id"])] = obj.get("caption", "")

    todo = [r for r in rows if str(r["id"]) not in done_ids]
    print(f"Captioning {len(todo):,} images with {model} ({len(done_ids):,} already cached)...", flush=True)

    def _work(entry: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        img_bytes, mime = _load_image_bytes(entry["image_path"], max_side=768)
        parts = [
            {"inline_data": {"mime_type": mime, "data": base64.b64encode(img_bytes).decode("ascii")}},
            {"text": _format_metadata_hint(entry)},
        ]
        try:
            cap = _call_hydrogen(
                api_key=api_key,
                parts=parts,
                system_instruction=CAPTION_SYSTEM_PROMPT,
                model=model,
                thinking_level="LOW",
                max_output_tokens=1536,
                temperature=0.35,
            )
        except Exception as e:
            print(f"  Warn id={entry['id']}: {e}", flush=True)
            return None
        if not cap:
            return None
        out = dict(entry)
        out["caption"] = cap
        return out

    t0 = time.time()
    with out_path.open("a", encoding="utf-8") as f_out:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_work, r) for r in todo]
            completed = 0
            written = 0
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                completed += 1
                if res is not None:
                    f_out.write(json.dumps(res, ensure_ascii=False) + "\n")
                    f_out.flush()
                    written += 1
                if completed % 50 == 0 or completed == len(todo):
                    print(
                        f"  Captioned {completed}/{len(todo)} (ok={written}) | {(time.time()-t0)/60:.1f}m",
                        flush=True,
                    )


def _upload_file_resumable(api_key: str, file_path: Path, display_name: str) -> str:
    """Upload JSONL via Gemini Files API resumable upload and return file resource name (files/...)."""
    size = file_path.stat().st_size
    start_req = urllib.request.Request(
        f"{API_BASE}/upload/v1beta/files",
        data=json.dumps({"file": {"display_name": display_name}}).encode("utf-8"),
        headers={
            "x-goog-api-key": api_key,
            "X-Goog-Upload-Protocol": "resumable",
            "X-Goog-Upload-Command": "start",
            "X-Goog-Upload-Header-Content-Length": str(size),
            "X-Goog-Upload-Header-Content-Type": "application/jsonl",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(start_req, timeout=60) as resp:
        upload_url = resp.headers["X-Goog-Upload-URL"]

    # Stream upload in 16MB chunks
    chunk_size = 16 * 1024 * 1024
    offset = 0
    with file_path.open("rb") as f:
        while offset < size:
            chunk = f.read(chunk_size)
            is_last = (offset + len(chunk)) >= size
            cmd = "upload, finalize" if is_last else "upload"
            req = urllib.request.Request(
                upload_url,
                data=chunk,
                headers={
                    "Content-Length": str(len(chunk)),
                    "X-Goog-Upload-Offset": str(offset),
                    "X-Goog-Upload-Command": cmd,
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=180) as resp:
                body = resp.read().decode("utf-8")
            offset += len(chunk)
            if is_last:
                info = json.loads(body)
                return info["file"]["name"]
    raise RuntimeError("Resumable upload failed to finalize")


def batch_caption_manifest(
    manifest_path: Path,
    out_path: Path,
    api_key: str,
    model: str = "gemini-4-hydrogen",
    shard_size: int = 1000,
    poll_interval: int = 20,
) -> None:
    """Submit sharded Gemini Batch API jobs (~50% cost reduction), poll, and merge captions."""
    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows_by_id = {str(r["id"]): r for r in rows}

    done_ids = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(str(json.loads(line)["id"]))

    todo = [r for r in rows if str(r["id"]) not in done_ids]
    if not todo:
        print("All golden entries already captioned!")
        return

    work_dir = out_path.parent / "_hydrogen_batch_shards"
    work_dir.mkdir(parents=True, exist_ok=True)

    # Submit all shards concurrently to Batch API
    active_jobs: List[tuple[int, str]] = []
    for shard_idx, start in enumerate(range(0, len(todo), shard_size)):
        shard_rows = todo[start : start + shard_size]
        shard_jsonl = work_dir / f"shard_{shard_idx:03d}.jsonl"
        with shard_jsonl.open("w", encoding="utf-8") as f:
            for entry in shard_rows:
                img_bytes, mime = _load_image_bytes(entry["image_path"], max_side=640)
                req_obj = {
                    "key": str(entry["id"]),
                    "request": {
                        "systemInstruction": {"parts": [{"text": CAPTION_SYSTEM_PROMPT}]},
                        "contents": [
                            {
                                "role": "user",
                                "parts": [
                                    {"inline_data": {"mime_type": mime, "data": base64.b64encode(img_bytes).decode("ascii")}},
                                    {"text": _format_metadata_hint(entry)},
                                ],
                            }
                        ],
                        "generationConfig": {
                            "temperature": 0.35,
                            "maxOutputTokens": 1536 if "gemini-4" in model else 384,
                            **({"thinkingConfig": {"thinkingLevel": "LOW"}} if "gemini-4" in model else {}),
                        },
                    },
                }
                f.write(json.dumps(req_obj) + "\n")

        print(f"[Batch shard {shard_idx}] Uploading {shard_jsonl.stat().st_size / (1024*1024):.1f} MB ({len(shard_rows)} items)...", flush=True)
        file_name = _upload_file_resumable(api_key, shard_jsonl, f"anima-pixiv-shard-{shard_idx}")
        # Delete local shard JSONL right after upload to save disk!
        shard_jsonl.unlink(missing_ok=True)

        batch_payload = {
            "batch": {
                "display_name": f"anima-pixiv-caption-shard-{shard_idx}",
                "input_config": {"file_name": file_name},
            }
        }
        req = urllib.request.Request(
            BATCH_ENDPOINT_TMPL.format(model=model),
            data=json.dumps(batch_payload).encode("utf-8"),
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            job = json.loads(resp.read().decode("utf-8"))
        job_name = job["name"]
        print(f"[Batch shard {shard_idx}] Submitted job: {job_name}", flush=True)
        active_jobs.append((shard_idx, job_name))

    # Poll until all batch jobs finish
    pending = dict(active_jobs)
    with out_path.open("a", encoding="utf-8") as f_out:
        while pending:
            time.sleep(poll_interval)
            finished_shards = []
            for shard_idx, job_name in list(pending.items()):
                req = urllib.request.Request(
                    f"{API_BASE}/v1beta/{job_name}",
                    headers={"x-goog-api-key": api_key},
                )
                with urllib.request.urlopen(req, timeout=60) as resp:
                    status = json.loads(resp.read().decode("utf-8"))
                state = status.get("metadata", {}).get("state") or status.get("state") or ""
                if status.get("done") or state in ("JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED"):
                    print(f"[Batch shard {shard_idx}] Finished with state={state}", flush=True)
                    resp_file = (
                        status.get("response", {}).get("responsesFile")
                        or status.get("metadata", {}).get("output", {}).get("responsesFile")
                    )
                    if resp_file:
                        dl_req = urllib.request.Request(
                            f"{API_BASE}/download/v1beta/{resp_file}:download?alt=media",
                            headers={"x-goog-api-key": api_key},
                        )
                        with urllib.request.urlopen(dl_req, timeout=180) as dl:
                            lines = dl.read().decode("utf-8").splitlines()
                        merged = 0
                        for line in lines:
                            if not line.strip():
                                continue
                            obj = json.loads(line)
                            key = str(obj.get("key", ""))
                            cands = obj.get("response", {}).get("candidates", [])
                            if key in rows_by_id and cands:
                                parts = cands[0].get("content", {}).get("parts", [])
                                cap = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
                                if cap:
                                    out_row = dict(rows_by_id[key])
                                    out_row["caption"] = cap
                                    f_out.write(json.dumps(out_row, ensure_ascii=False) + "\n")
                                    merged += 1
                        f_out.flush()
                        print(f"[Batch shard {shard_idx}] Merged {merged} captions -> {out_path}", flush=True)
                    else:
                        print(f"[Batch shard {shard_idx}] No responsesFile in status: {str(status)[:400]}", flush=True)
                    finished_shards.append(shard_idx)
                else:
                    stats = status.get("metadata", {}).get("batchStats", {})
                    print(f"[Batch shard {shard_idx}] state={state} stats={stats}", flush=True)
            for s in finished_shards:
                pending.pop(s, None)


def generate_dpo_prompts(
    out_path: Path,
    api_key: str,
    count: int = 1500,
    model: str = "gemini-4-hydrogen",
) -> None:
    """Use Gemini 4 Hydrogen to synthesize ultra-diverse Pixiv 2D waifu prompts for Flow-DPO."""
    themes = [
        "expressive close-up anime portraits with intricate eyes and crisp 2D brushwork",
        "clear hand gestures and object interactions (teacup, instrument, flower, hair braiding, glasses, peace sign)",
        "dynamic action poses, flowing fabric, rooftop jumps, fantasy combat, wind-swept hair",
        "atmospheric anime lighting (sunset rim light, rainy neon street, dappled forest, stained glass, festival lanterns)",
        "two distinct anime girls interacting naturally with zero attribute bleeding",
        "cozy slice-of-life interiors, cafes, libraries, bedrooms, train windows, studios",
        "Japanese fantasy, shrine maidens, kitsune, seasonal kimonos, sakura, winter snow",
        "modern Tokyo street fashion, futuristic sci-fi anime, cozy autumn coats, summer sundresses",
    ]
    per_batch = 30
    prompts: List[Dict[str, Any]] = []
    if out_path.exists():
        try:
            prompts = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            prompts = []

    idx = len(prompts) // per_batch
    while len(prompts) < count:
        theme = themes[idx % len(themes)]
        idx += 1
        need = min(per_batch, count - len(prompts))
        instruction = (
            f"Generate {need} completely unique, vivid, non-repetitive text-to-image prompts for a pure 2D "
            f"Japanese Pixiv anime illustration model (Anima-2.9B). Theme focus: {theme}.\n"
            "Rules:\n"
            "- Mix clean Danbooru tags at the start (e.g. 'masterpiece, newest, 1girl, solo, ...' or '2girls, ...') "
            "with 1-2 rich natural-language sentences describing pose, hand placement, lighting, expression, and pure 2D anime rendering.\n"
            "- NEVER use 2.5D, 3D, CGI, realistic, or score_9 tags.\n"
            "- Vary hair colors, hairstyles, eye colors, outfits, camera angles, and aspect ratios (896x1152, 1024x1024, 1152x896).\n"
            "Return ONLY a JSON array of objects: [{\"prompt\": \"...\", \"width\": 896, \"height\": 1152, \"theme\": \"...\"}]."
        )
        raw = _call_hydrogen(
            api_key=api_key,
            parts=[{"text": instruction}],
            model=model,
            thinking_level="LOW",
            max_output_tokens=8192,
            temperature=0.9,
            response_mime_type="application/json",
        )
        try:
            batch = json.loads(raw)
            if isinstance(batch, list):
                for item in batch:
                    if isinstance(item, dict) and item.get("prompt"):
                        prompts.append(
                            {
                                "id": f"dpo_{len(prompts):05d}",
                                "theme": item.get("theme", theme),
                                "width": int(item.get("width", 896)),
                                "height": int(item.get("height", 1152)),
                                "prompt": str(item["prompt"]).strip(),
                            }
                        )
        except Exception as e:
            print(f"Warning: batch {idx} JSON parse skipped: {e}", flush=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(prompts[:count], indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Generated {len(prompts)}/{count} DPO prompts...", flush=True)

    print(f"Saved {len(prompts[:count])} diverse DPO prompts to {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Gemini 4 Hydrogen captioning & DPO prompt synthesis.")
    parser.add_argument("--mode", choices=["caption", "batch-caption", "dpo-prompts"], required=True)
    parser.add_argument("--manifest", help="Path to golden_manifest.jsonl")
    parser.add_argument("--out", required=True, help="Output file path")
    parser.add_argument("--model", default="gemini-4-hydrogen")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--shard-size", type=int, default=1000)
    parser.add_argument("--count", type=int, default=1500)
    args = parser.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("GEMINI_API_KEY env var is required.")

    if args.mode == "caption":
        caption_manifest_realtime(Path(args.manifest), Path(args.out), api_key, model=args.model, workers=args.workers)
    elif args.mode == "batch-caption":
        batch_caption_manifest(
            Path(args.manifest), Path(args.out), api_key, model=args.model, shard_size=args.shard_size
        )
    elif args.mode == "dpo-prompts":
        generate_dpo_prompts(Path(args.out), api_key, count=args.count, model=args.model)


if __name__ == "__main__":
    main()
