"""Build and verify the zero-training `Anima-Gem-2.9B v1.1` CPU hotfix.

Replaces the 118 `net.llm_adapter.*` BF16 tensors (`269,327,360` bytes / `256.85 MiB`) inside
`Anima-Gem-2.9B-v1.safetensors` with the exact official frozen `llm_adapter` from
`circlestone-labs/Anima` (`split_files/diffusion_models/anima-base-v1.0.safetensors`),
leaving all 810 other tensors (807 40-layer Cosmos transformer weights + 3 `pos_embedder`
buffers) and the safetensors header 100% bitwise identical to `v1`.

Also builds the matching 118-key Diffusers `llm_adapter/diffusion_pytorch_model.safetensors`
and (with `--upload`) publishes both + updated `README.md` + comparison asset in a single
atomic Hugging Face commit (keeping `Anima-Gem-2.9B-v1.safetensors` intact alongside `v1.1`).

Runs cleanly on a free CPU-only Colab runtime (~0.5 GB RAM, ~12 GB temp disk, 0 GPU units).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import struct
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO_ID = "zamay/Anima-Gem-2.9B"
DEFAULT_V1_URL = (
    "https://huggingface.co/zamay/Anima-Gem-2.9B/resolve/main/Anima-Gem-2.9B-v1.safetensors"
)
DEFAULT_BASE2B_URL = (
    "https://huggingface.co/circlestone-labs/Anima/resolve/main/"
    "split_files/diffusion_models/anima-base-v1.0.safetensors"
)
DEFAULT_DIFFUSERS_LA_URL = (
    "https://huggingface.co/zamay/Anima-Gem-2.9B/resolve/main/"
    "diffusers_merged/llm_adapter/diffusion_pytorch_model.safetensors"
)
DEFAULT_REF_SCHEMA = ROOT / "release_v1" / "ref_keys_928.json"
DEFAULT_README = ROOT / "release_v1" / "README.md"
DEFAULT_COMPARE_IMG = ROOT / "release_v1" / "assets" / "v1_1_la2b_compare.jpg"
EXPECTED_V1_BYTES = 5_843_204_206
EXPECTED_LA_COUNT = 118
EXPECTED_NON_LA_COUNT = 810
LA_PREFIX = "net.llm_adapter."
USER_AGENT = "anima-gem-v1.1-hotfix/1.0"


def _http_get(url: str, headers: Dict[str, str] | None = None, retries: int = 5, timeout: int = 120) -> bytes:
    req_headers = {"User-Agent": USER_AGENT}
    if headers:
        req_headers.update(headers)
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=req_headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
            last_err = exc
            if attempt == retries:
                break
            wait = min(30, 2 ** attempt)
            print(f"[retry {attempt}/{retries}] {exc} — sleeping {wait}s...", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"Failed HTTP GET {url}: {last_err}") from last_err


def _http_range(url: str, start: int, end_inclusive: int) -> bytes:
    expected = end_inclusive - start + 1
    data = _http_get(url, headers={"Range": f"bytes={start}-{end_inclusive}"})
    if len(data) != expected:
        raise RuntimeError(
            f"HTTP Range bytes={start}-{end_inclusive} returned {len(data)} bytes (expected {expected})."
        )
    return data


def read_remote_safetensors_header(url: str) -> Tuple[int, Dict]:
    hlen = struct.unpack("<Q", _http_range(url, 0, 7))[0]
    if hlen == 0 or hlen > 64 * 1024 * 1024:
        raise ValueError(f"Suspicious remote safetensors header length {hlen} for {url}")
    hdr = json.loads(_http_range(url, 8, 8 + hlen - 1).decode("utf-8"))
    return hlen, hdr


def read_local_safetensors_header(path: Path) -> Tuple[int, Dict]:
    with path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    return hlen, hdr


def download_file_stream(url: str, dst: Path, expected_bytes: int | None = None) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and expected_bytes is not None and dst.stat().st_size == expected_bytes:
        print(f"[cache hit] {dst} ({expected_bytes:,} bytes)", flush=True)
        return dst
    tmp = dst.with_suffix(dst.suffix + ".part")
    resume_from = tmp.stat().st_size if tmp.exists() else 0
    if expected_bytes is not None and resume_from > expected_bytes:
        tmp.unlink()
        resume_from = 0

    for attempt in range(1, 6):
        headers = {"User-Agent": USER_AGENT}
        if resume_from > 0:
            headers["Range"] = f"bytes={resume_from}-"
            print(f"Resuming {dst.name} from {resume_from / 1e9:.2f} GB...", flush=True)
        else:
            print(f"Downloading {dst.name} from {url}...", flush=True)
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=180) as resp:
                status = getattr(resp, "status", 200)
                if resume_from > 0 and status != 206:
                    resume_from = 0
                mode = "ab" if resume_from > 0 else "wb"
                total = expected_bytes
                cl = resp.headers.get("Content-Length")
                if total is None and cl:
                    total = resume_from + int(cl)
                written = resume_from
                t0 = time.time()
                last_log = t0
                with tmp.open(mode) as out:
                    while True:
                        chunk = resp.read(8 * 1024 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
                        written += len(chunk)
                        now = time.time()
                        if now - last_log >= 5.0:
                            mbps = (written - resume_from) / max(now - t0, 1e-3) / (1024 * 1024)
                            pct = f" ({100.0 * written / total:.1f}%)" if total else ""
                            print(f"  {written / 1e9:.2f} GB{pct} | {mbps:.1f} MiB/s", flush=True)
                            last_log = now
            if expected_bytes is not None and tmp.stat().st_size != expected_bytes:
                raise IOError(f"Short read: got {tmp.stat().st_size:,}, expected {expected_bytes:,}")
            tmp.replace(dst)
            print(f"Downloaded {dst} ({dst.stat().st_size:,} bytes)", flush=True)
            return dst
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
            resume_from = tmp.stat().st_size if tmp.exists() else 0
            if attempt == 5:
                raise RuntimeError(f"Download failed for {url}: {exc}") from exc
            wait = min(30, 2 ** attempt)
            print(f"[retry {attempt}/5] {exc} — sleeping {wait}s...", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"Unreachable download failure for {url}")


def fetch_la2b_tensors_via_range(
    base2b_url: str,
    ref_la_schema: Dict[str, List],
    coalesce_gap: int = 1024 * 1024,
) -> Dict[str, bytes]:
    """Fetch only the 118 `net.llm_adapter.*` BF16 tensors (~257 MiB) via coalesced HTTP Range."""
    hlen, hdr = read_remote_safetensors_header(base2b_url)
    data_base = 8 + hlen
    got_keys = {k for k in hdr if k != "__metadata__" and k.startswith(LA_PREFIX)}
    exp_keys = set(ref_la_schema.keys())
    if got_keys != exp_keys:
        raise AssertionError(
            f"base-v1.0 llm_adapter key mismatch: missing={len(exp_keys - got_keys)} "
            f"{sorted(exp_keys - got_keys)[:5]}, extra={len(got_keys - exp_keys)} "
            f"{sorted(got_keys - exp_keys)[:5]}"
        )

    spans: List[Tuple[int, int, str]] = []
    for k in sorted(exp_keys):
        meta = hdr[k]
        if meta["dtype"] != "BF16" or [meta["dtype"], meta["shape"]] != list(ref_la_schema[k]):
            raise AssertionError(
                f"Schema mismatch on {k}: got {[meta['dtype'], meta['shape']]}, expected {ref_la_schema[k]}"
            )
        s, e = meta["data_offsets"]
        nbytes = 2 * math.prod(meta["shape"])
        if e - s != nbytes:
            raise AssertionError(f"Byte-length mismatch on {k}: {e - s} vs {nbytes}")
        spans.append((s, e, k))
    spans.sort()

    # Coalesce nearby spans into minimal HTTP Range fetches
    groups: List[Tuple[int, int, List[Tuple[int, int, str]]]] = []
    for s, e, k in spans:
        if not groups or s - groups[-1][1] > coalesce_gap:
            groups.append((s, e, [(s, e, k)]))
        else:
            gs, ge, items = groups[-1]
            items.append((s, e, k))
            groups[-1] = (gs, max(ge, e), items)

    total_wire = sum(ge - gs for gs, ge, _ in groups)
    total_useful = sum(e - s for s, e, _ in spans)
    print(
        f"Fetching {len(spans)} llm_adapter tensors ({total_useful / 1048576:.2f} MiB) "
        f"in {len(groups)} HTTP Range request(s) ({total_wire / 1048576:.2f} MiB wire)...",
        flush=True,
    )

    out: Dict[str, bytes] = {}
    for idx, (gs, ge, items) in enumerate(groups, 1):
        buf = _http_range(base2b_url, data_base + gs, data_base + ge - 1)
        for s, e, k in items:
            out[k] = bytes(memoryview(buf)[s - gs : e - gs])
        print(f"  Range {idx}/{len(groups)} OK ({(ge - gs) / 1048576:.2f} MiB, {len(items)} tensors)", flush=True)
    return out


def _check_bf16_tensor_health(raw: bytes, name: str) -> None:
    """Reject any BF16 NaN/Inf (`(u16 & 0x7F80) == 0x7F80`) or all-zero tensor."""
    if len(raw) % 2 != 0:
        raise AssertionError(f"{name}: odd byte length {len(raw)}")
    try:
        import numpy as np

        arr = np.frombuffer(raw, dtype=np.uint16)
        if bool(np.any((arr & 0x7F80) == 0x7F80)):
            raise AssertionError(f"{name}: contains NaN or Inf!")
        if not name.endswith(".bias") and not bool(np.any(arr & 0x7FFF)):
            raise AssertionError(f"{name}: weight tensor is all zeros!")
    except ImportError:
        import array

        arr = array.array("H")
        arr.frombytes(raw)
        any_nz = False
        for u in arr:
            if (u & 0x7F80) == 0x7F80:
                raise AssertionError(f"{name}: contains NaN or Inf!")
            if u & 0x7FFF:
                any_nz = True
        if not name.endswith(".bias") and not any_nz:
            raise AssertionError(f"{name}: weight tensor is all zeros!")


def _bf16_rel_l2(a_raw: bytes, b_raw: bytes) -> float:
    """Compute ||a - b||_2 / ||b||_2 on raw little-endian BF16 byte buffers."""
    import numpy as np

    ua = np.frombuffer(a_raw, dtype=np.uint16).astype(np.uint32) << 16
    ub = np.frombuffer(b_raw, dtype=np.uint16).astype(np.uint32) << 16
    fa = ua.view(np.float32).astype(np.float64)
    fb = ub.view(np.float32).astype(np.float64)
    denom = float(np.linalg.norm(fb))
    if denom == 0.0:
        return 0.0
    return float(np.linalg.norm(fa - fb) / denom)


def write_diffusers_llm_adapter(
    la2b_bytes: Dict[str, bytes],
    ref_la_schema: Dict[str, List],
    out_path: Path,
) -> Path:
    """Serialize the 118 BF16 `llm_adapter` tensors in Diffusers safetensors layout (no `net.llm_adapter.` prefix)."""
    header: Dict[str, object] = {"__metadata__": {"format": "pt"}}
    ordered_keys = sorted(la2b_bytes.keys())
    offset = 0
    for k in ordered_keys:
        dk = k[len(LA_PREFIX) :]
        dtype, shape = ref_la_schema[k]
        size = len(la2b_bytes[k])
        header[dk] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + size]}
        offset += size
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for k in ordered_keys:
            f.write(la2b_bytes[k])
    print(
        f"Wrote Diffusers llm_adapter: {out_path} ({len(ordered_keys)} tensors, {out_path.stat().st_size:,} bytes)",
        flush=True,
    )
    return out_path


def _sha256_file_span(f, offset: int, length: int) -> str:
    f.seek(offset)
    h = hashlib.sha256()
    rem = length
    while rem > 0:
        chunk = f.read(min(rem, 4 * 1024 * 1024))
        if not chunk:
            raise EOFError(f"Unexpected EOF at offset {offset + length - rem}")
        h.update(chunk)
        rem -= len(chunk)
    return h.hexdigest()


def patch_and_verify_checkpoint(
    v1_path: Path,
    v1_1_path: Path,
    la2b_bytes: Dict[str, bytes],
    ref_schema: Dict[str, List],
) -> Dict[str, object]:
    """Stream-copy `v1_path` -> `v1_1_path`, replace only the 118 `net.llm_adapter.*` spans, verify every tensor."""
    hlen, hdr = read_local_safetensors_header(v1_path)
    data_base = 8 + hlen
    got_schema = {k: [v["dtype"], v["shape"]] for k, v in hdr.items() if k != "__metadata__"}
    if got_schema != ref_schema:
        raise AssertionError(
            f"v1 schema mismatch vs ref_keys_928.json! got={len(got_schema)}, expected={len(ref_schema)}"
        )

    print(f"Health-checking {len(la2b_bytes)} official anima-base-v1.0 llm_adapter tensors...", flush=True)
    for k in sorted(la2b_bytes):
        _check_bf16_tensor_health(la2b_bytes[k], k)

    # Compute exact rel-L2 diff vs v1's existing llm_adapter before patching
    diffs: List[float] = []
    with v1_path.open("rb") as fv1:
        for k in sorted(la2b_bytes):
            s, e = hdr[k]["data_offsets"]
            fv1.seek(data_base + s)
            old_raw = fv1.read(e - s)
            if len(old_raw) != len(la2b_bytes[k]):
                raise AssertionError(f"Length mismatch on {k}")
            diffs.append(_bf16_rel_l2(old_raw, la2b_bytes[k]))
    mean_diff = sum(diffs) / len(diffs)
    max_diff = max(diffs)
    min_diff = min(diffs)
    print(
        f"v1 vs official la2b rel-L2 across {len(diffs)} tensors: "
        f"mean={mean_diff:.5f}, min={min_diff:.5f}, max={max_diff:.5f}",
        flush=True,
    )
    if max_diff < 1e-3:
        raise AssertionError(f"Unexpectedly tiny diff ({max_diff:.6f}) — is v1 already patched with la2b?")

    # Stream-copy v1 -> v1.1 (low RAM)
    v1_1_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Copying {v1_path.name} -> {v1_1_path.name}...", flush=True)
    with v1_path.open("rb") as src, v1_1_path.open("wb") as dst:
        shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)

    # Overwrite only the 118 net.llm_adapter.* byte spans
    print(f"Patching {len(la2b_bytes)} net.llm_adapter.* tensors in place...", flush=True)
    with v1_1_path.open("r+b") as fout:
        for k in sorted(la2b_bytes):
            s, e = hdr[k]["data_offsets"]
            payload = la2b_bytes[k]
            assert len(payload) == e - s
            fout.seek(data_base + s)
            fout.write(payload)

    # Full bitwise verification of header + all 928 tensors + file size + SHA256
    assert v1_1_path.stat().st_size == v1_path.stat().st_size, "File size changed after patch!"
    print("Verifying header + all 928 tensors (810 bitwise unchanged, 118 exact la2b)...", flush=True)
    n_la = 0
    n_other = 0
    with v1_path.open("rb") as fv1, v1_1_path.open("rb") as fv11:
        assert fv1.read(data_base) == fv11.read(data_base), "Header bytes differ!"
        for k in sorted(got_schema):
            s, e = hdr[k]["data_offsets"]
            length = e - s
            if k.startswith(LA_PREFIX):
                exp_h = hashlib.sha256(la2b_bytes[k]).hexdigest()
                got_h = _sha256_file_span(fv11, data_base + s, length)
                assert got_h == exp_h, f"Patched tensor {k} SHA256 mismatch!"
                n_la += 1
            else:
                h1 = _sha256_file_span(fv1, data_base + s, length)
                h2 = _sha256_file_span(fv11, data_base + s, length)
                assert h1 == h2, f"Non-llm_adapter tensor {k} was altered!"
                n_other += 1
    assert n_la == len(la2b_bytes), f"Expected {len(la2b_bytes)} patched tensors, got {n_la}"

    # Optional safetensors library round-trip open check (validates offsets & format metadata)
    try:
        from safetensors import safe_open

        with safe_open(str(v1_1_path), framework="pt", device="cpu") as sf:
            assert len(sf.keys()) == len(got_schema), "safe_open key count mismatch!"
            assert sf.metadata() == {"format": "pt"}, f"Unexpected metadata: {sf.metadata()}"
            sample_k = sorted(la2b_bytes)[0]
            _ = sf.get_tensor(sample_k).shape
        print("safetensors.safe_open(framework='pt') verified OK.", flush=True)
    except ImportError:
        print("[note] safetensors/torch not installed; binary header + per-tensor SHA256 verified.", flush=True)

    full_sha = hashlib.sha256()
    with v1_1_path.open("rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            full_sha.update(chunk)
    sha_hex = full_sha.hexdigest()
    print(
        f"VERIFIED {v1_1_path}: {v1_1_path.stat().st_size:,} bytes | "
        f"patched={n_la} | unchanged={n_other} | sha256={sha_hex}",
        flush=True,
    )
    return {
        "bytes": v1_1_path.stat().st_size,
        "sha256": sha_hex,
        "patched_tensors": n_la,
        "unchanged_tensors": n_other,
        "rel_l2_mean": round(mean_diff, 5),
        "rel_l2_min": round(min_diff, 5),
        "rel_l2_max": round(max_diff, 5),
    }


def verify_diffusers_la_keys_against_remote(la_path: Path, remote_url: str | None) -> None:
    _, loc_hdr = read_local_safetensors_header(la_path)
    loc_schema = {k: [v["dtype"], v["shape"]] for k, v in loc_hdr.items() if k != "__metadata__"}
    if remote_url:
        _, rem_hdr = read_remote_safetensors_header(remote_url)
        rem_schema = {k: [v["dtype"], v["shape"]] for k, v in rem_hdr.items() if k != "__metadata__"}
        if loc_schema != rem_schema:
            raise AssertionError(
                f"Diffusers llm_adapter schema mismatch vs live HF! loc={len(loc_schema)}, rem={len(rem_schema)}"
            )
        print(f"Verified Diffusers llm_adapter ({len(loc_schema)} keys) matches live HF schema.", flush=True)
    try:
        from safetensors import safe_open

        with safe_open(str(la_path), framework="pt", device="cpu") as sf:
            assert len(sf.keys()) == len(loc_schema)
            assert sf.metadata() == {"format": "pt"}
        print("Diffusers llm_adapter safe_open verified OK.", flush=True)
    except ImportError:
        pass


def upload_atomic(
    repo_id: str,
    v1_1_path: Path,
    diffusers_la_path: Path,
    readme_path: Path,
    compare_img_path: Path | None,
    skip_diffusers: bool = False,
) -> str:
    from huggingface_hub import CommitOperationAdd, HfApi

    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise RuntimeError("HF_TOKEN env var is required for --upload.")
    api = HfApi(token=token)
    ops = [
        CommitOperationAdd(
            path_in_repo="Anima-Gem-2.9B-v1.1.safetensors",
            path_or_fileobj=str(v1_1_path),
        ),
        CommitOperationAdd(
            path_in_repo="README.md",
            path_or_fileobj=str(readme_path),
        ),
    ]
    if not skip_diffusers:
        ops.append(
            CommitOperationAdd(
                path_in_repo="diffusers_merged/llm_adapter/diffusion_pytorch_model.safetensors",
                path_or_fileobj=str(diffusers_la_path),
            )
        )
    if compare_img_path and compare_img_path.exists():
        ops.append(
            CommitOperationAdd(
                path_in_repo="assets/v1_1_la2b_compare.jpg",
                path_or_fileobj=str(compare_img_path),
            )
        )
    print(f"Uploading {len(ops)} file(s) atomically to https://huggingface.co/{repo_id} ...", flush=True)
    info = api.create_commit(
        repo_id=repo_id,
        repo_type="model",
        operations=ops,
        commit_message=(
            "Release Anima-Gem-2.9B v1.1 hotfix: swap llm_adapter to official "
            "circlestone-labs/Anima anima-base-v1.0 (+0.0523 Civitai-24, 18/24 vs v1)"
        ),
    )
    url = getattr(info, "commit_url", None) or f"https://huggingface.co/{repo_id}"
    print(f"UPLOAD COMPLETE: {url}", flush=True)
    return url


def main() -> None:
    parser = argparse.ArgumentParser(description="Build, verify, and optionally publish Anima-Gem-2.9B v1.1 hotfix.")
    parser.add_argument("--work-dir", default="/content/v1_1_build", help="Working directory (~12 GB needed)")
    parser.add_argument("--v1-path", default=None, help="Optional local path to Anima-Gem-2.9B-v1.safetensors")
    parser.add_argument("--v1-url", default=DEFAULT_V1_URL)
    parser.add_argument("--base2b-url", default=DEFAULT_BASE2B_URL)
    parser.add_argument("--diffusers-la-url", default=DEFAULT_DIFFUSERS_LA_URL)
    parser.add_argument("--ref-schema", default=str(DEFAULT_REF_SCHEMA))
    parser.add_argument("--readme", default=str(DEFAULT_README))
    parser.add_argument("--compare-img", default=str(DEFAULT_COMPARE_IMG))
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--skip-diffusers", action="store_true")
    parser.add_argument("--upload", action="store_true", help="Upload built artifacts atomically to Hugging Face")
    parser.add_argument("--keep-temp", action="store_true", help="Keep downloaded v1 & built outputs after upload")
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    ref_schema = json.loads(Path(args.ref_schema).read_text(encoding="utf-8"))
    ref_la_schema = {k: v for k, v in ref_schema.items() if k.startswith(LA_PREFIX)}
    assert len(ref_schema) == EXPECTED_LA_COUNT + EXPECTED_NON_LA_COUNT, len(ref_schema)
    assert len(ref_la_schema) == EXPECTED_LA_COUNT, len(ref_la_schema)

    la2b_bytes = fetch_la2b_tensors_via_range(args.base2b_url, ref_la_schema)

    if args.v1_path:
        v1_path = Path(args.v1_path)
        assert v1_path.exists(), f"Missing --v1-path: {v1_path}"
    else:
        v1_path = work_dir / "Anima-Gem-2.9B-v1.safetensors"
        download_file_stream(args.v1_url, v1_path, expected_bytes=EXPECTED_V1_BYTES)

    v1_1_path = work_dir / "Anima-Gem-2.9B-v1.1.safetensors"
    stats = patch_and_verify_checkpoint(v1_path, v1_1_path, la2b_bytes, ref_schema)

    diffusers_la_path = work_dir / "diffusion_pytorch_model.safetensors"
    if not args.skip_diffusers:
        write_diffusers_llm_adapter(la2b_bytes, ref_la_schema, diffusers_la_path)
        verify_diffusers_la_keys_against_remote(diffusers_la_path, args.diffusers_la_url or None)

    (work_dir / "v1_1_manifest.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    if args.upload:
        upload_atomic(
            repo_id=args.repo_id,
            v1_1_path=v1_1_path,
            diffusers_la_path=diffusers_la_path,
            readme_path=Path(args.readme),
            compare_img_path=Path(args.compare_img) if args.compare_img else None,
            skip_diffusers=args.skip_diffusers,
        )
        if not args.keep_temp:
            for p in (v1_1_path, diffusers_la_path):
                if p.exists():
                    p.unlink()
            if not args.v1_path and v1_path.exists():
                v1_path.unlink()
            print("Cleaned up temporary checkpoint files.", flush=True)


if __name__ == "__main__":
    main()
