"""Verify, hash, and publish Anima-Gem-2.9B v3 (Riemannion step 100) to Hugging Face on CPU.

Runs on a free CPU-only Colab runtime (zero torch/safetensors import required, <50 MB RAM):
  1. Verifies all 928 keys, shapes, and BF16 dtypes in the safetensors header vs `ref_keys_928.json`.
  2. Streams SHA256 (8 MB chunks) and computes AutoV2 (`sha256[:10].upper()`).
  3. Writes `release_v3_manifest.json` next to the source checkpoint on Drive.
  4. Uploads `Anima-Gem-2.9B-v3.safetensors` (skipped automatically if remote LFS SHA256 matches),
     `assets/v3_baseline_vs_v3_lumine.jpg`, `assets/v3_v2_vs_v3_highlights.jpg`,
     `assets/v3_niche_artists_compare.jpg`, and the hash-patched `README.md`
     to `zamay/Anima-Gem-2.9B` (leaving `v2`, `v1.1`, `v1`, and `diffusers_merged/` untouched).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Tuple

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SRC = (
    "/content/drive/MyDrive/anima_waifu_breakthrough/v3_run/stage3b_riem300/"
    "export_v3/Anima-Gem-2.9B-v3-riem_100.safetensors"
)
DEFAULT_REPO = "zamay/Anima-Gem-2.9B"
DEFAULT_REMOTE_NAME = "Anima-Gem-2.9B-v3.safetensors"
V3_ASSETS = (
    "v3_baseline_vs_v3_lumine.jpg",
    "v3_v2_vs_v3_highlights.jpg",
    "v3_niche_artists_compare.jpg",
)


def verify_safetensors_header(st_path: Path, ref_schema_path: Path) -> int:
    """Validate safetensors keys, shapes, and dtypes strictly from the JSON header (no tensor reads)."""
    with st_path.open("rb") as f:
        hdr_len_bytes = f.read(8)
        if len(hdr_len_bytes) != 8:
            raise ValueError(f"Truncated safetensors file: {st_path}")
        hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
        if hdr_len == 0 or hdr_len > 64 * 1024 * 1024:
            raise ValueError(f"Suspicious safetensors header length {hdr_len} in {st_path}")
        header = json.loads(f.read(hdr_len).decode("utf-8"))

    got = {
        k: [v["dtype"], list(v["shape"])]
        for k, v in header.items()
        if k != "__metadata__"
    }
    ref = json.loads(ref_schema_path.read_text(encoding="utf-8"))
    if got != ref:
        missing = sorted(set(ref) - set(got))
        extra = sorted(set(got) - set(ref))
        mismatched = sorted(k for k in (set(ref) & set(got)) if got[k] != ref[k])
        raise AssertionError(
            f"Safetensors schema mismatch vs {ref_schema_path.name}: "
            f"missing={len(missing)} {missing[:3]}, extra={len(extra)} {extra[:3]}, "
            f"mismatched={len(mismatched)} {mismatched[:3]}"
        )
    return len(got)


def compute_sha256_streaming(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> Tuple[str, str, int]:
    """Return `(sha256_hex_lower, autov2_upper_10, size_bytes)`."""
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
            total += len(buf)
    digest = h.hexdigest().lower()
    return digest, digest[:10].upper(), total


def patch_readme(template: str, sha256: str, autov2: str, size_bytes: int, repo_id: str) -> str:
    out = (
        template.replace("{{V3_SHA256}}", sha256)
        .replace("{{V3_AUTOV2}}", autov2)
        .replace("{{V3_SIZE_BYTES}}", f"{size_bytes:,}")
    )
    if repo_id != DEFAULT_REPO:
        out = out.replace(DEFAULT_REPO, repo_id)
    for token in ("{{V3_SHA256}}", "{{V3_AUTOV2}}", "{{V3_SIZE_BYTES}}"):
        if token in out:
            raise AssertionError(f"Unreplaced placeholder {token} in README")
    return out


def _remote_lfs_sha256(api, repo_id: str, path_in_repo: str) -> str | None:
    try:
        info = api.get_paths_info(repo_id=repo_id, paths=[path_in_repo], repo_type="model")
        if info and getattr(info[0], "lfs", None):
            lfs = info[0].lfs
            val = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
            return str(val).lower() if val else None
    except Exception:
        return None
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify, hash, and publish Anima-Gem-2.9B v3 to Hugging Face.")
    parser.add_argument("--src", default=DEFAULT_SRC, help="Path to verified v3 riem_100 safetensors")
    parser.add_argument("--repo-id", default=DEFAULT_REPO, help="Target HF model repo ID")
    parser.add_argument("--remote-name", default=DEFAULT_REMOTE_NAME, help="Filename inside HF repo")
    parser.add_argument("--ref-schema", default=str(ROOT / "release_v1" / "ref_keys_928.json"))
    parser.add_argument("--readme", default=str(ROOT / "release_v1" / "README.md"))
    parser.add_argument("--skip-readme", action="store_true", help="Do not upload README.md")
    parser.add_argument("--skip-assets", action="store_true", help="Do not upload v3 showcase JPEGs")
    parser.add_argument("--dry-run", action="store_true", help="Verify header & compute hashes only; do not upload")
    args = parser.parse_args()

    src = Path(args.src)
    if not src.exists():
        raise FileNotFoundError(f"Missing source checkpoint: {src}")
    ref_schema = Path(args.ref_schema)
    readme_src = Path(args.readme)
    if not ref_schema.exists():
        raise FileNotFoundError(f"Missing schema reference: {ref_schema}")
    if not readme_src.exists():
        raise FileNotFoundError(f"Missing README template: {readme_src}")

    t0 = time.time()
    n_keys = verify_safetensors_header(src, ref_schema)
    print(f"[1/4] Header OK: {n_keys}/{n_keys} keys, shapes, and BF16 dtypes match {ref_schema.name}", flush=True)

    t1 = time.time()
    sha256, autov2, size_bytes = compute_sha256_streaming(src)
    print(
        f"[2/4] Hashed {size_bytes:,} bytes in {time.time() - t1:.1f}s\n"
        f"      SHA256 : {sha256}\n"
        f"      AutoV2 : {autov2}",
        flush=True,
    )

    manifest: Dict[str, object] = {
        "version": "v3",
        "source_path": str(src),
        "repo_id": args.repo_id,
        "remote_filename": args.remote_name,
        "size_bytes": size_bytes,
        "num_keys": n_keys,
        "sha256": sha256,
        "autov2": autov2,
        "direct_hf_url": f"https://huggingface.co/{args.repo_id}/resolve/main/{args.remote_name}",
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = src.parent / "release_v3_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[3/4] Saved manifest -> {manifest_path}", flush=True)

    patched_readme = patch_readme(readme_src.read_text(encoding="utf-8"), sha256, autov2, size_bytes, args.repo_id)
    tmp_readme = Path("/tmp/README_v3_upload.md")
    tmp_readme.write_text(patched_readme, encoding="utf-8")

    if args.dry_run:
        print(f"[4/4] --dry-run set; wrote patched README preview to {tmp_readme}. Nothing uploaded.", flush=True)
        return

    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise RuntimeError("HF_TOKEN env var (Write token) is required to upload to Hugging Face.")

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True)

    remote_sha = _remote_lfs_sha256(api, args.repo_id, args.remote_name)
    if remote_sha == sha256:
        print(f"[4/4] Remote {args.remote_name} already matches SHA256 — skipping 5.84 GB upload.", flush=True)
    else:
        print(f"[4/4] Uploading {src.name} -> {args.repo_id}/{args.remote_name} ...", flush=True)
        t_up = time.time()
        api.upload_file(
            path_or_fileobj=str(src),
            path_in_repo=args.remote_name,
            repo_id=args.repo_id,
            repo_type="model",
            commit_message=f"Upload Anima-Gem-2.9B v3 (G1+0.25 + Riemannion C2F-DiffusionNFT step 100, AutoV2 {autov2})",
        )
        print(f"      Uploaded {args.remote_name} in {time.time() - t_up:.1f}s", flush=True)

    if not args.skip_assets:
        for asset_name in V3_ASSETS:
            ap = ROOT / "release_v1" / "assets" / asset_name
            if ap.exists():
                api.upload_file(
                    path_or_fileobj=str(ap),
                    path_in_repo=f"assets/{asset_name}",
                    repo_id=args.repo_id,
                    repo_type="model",
                    commit_message=f"Add v3 showcase asset assets/{asset_name}",
                )
                print(f"      Uploaded assets/{asset_name}", flush=True)

    if not args.skip_readme:
        api.upload_file(
            path_or_fileobj=str(tmp_readme),
            path_in_repo="README.md",
            repo_id=args.repo_id,
            repo_type="model",
            commit_message=f"Update Model Card for Anima-Gem-2.9B v3 (AutoV2 {autov2}, keeps v2 & v1.1)",
        )
        print("      Uploaded patched README.md", flush=True)

    print(
        f"\n=== PUBLISH COMPLETE in {time.time() - t0:.1f}s ===\n"
        f"Model page : https://huggingface.co/{args.repo_id}\n"
        f"Import URL : {manifest['direct_hf_url']}\n"
        f"SHA256     : {sha256}\n"
        f"AutoV2     : {autov2}",
        flush=True,
    )


if __name__ == "__main__":
    main()
