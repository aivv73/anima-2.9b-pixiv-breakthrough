"""Verify and submit a Hugging Face Pull Request adding Anima 3.8B (52-block) support
to `AnticPan/Anima-Role-Ref-KV`.

Steps:
  1. Applies the 5 patched files (`native.py`, `apply.py`, `nodes.py`, `smoke_real_model.py`,
     `test_compat.py`) into `ComfyUI/custom_nodes/anima-role-ref-kv/`.
  2. Runs all three upstream + new verification suites:
       - `selftest.py` (with real v3.1 adapter)
       - `test_compat.py` (with `--comfy-root`, real v2.0 & v3.1 adapters, and real 52L 3.8B checkpoint)
       - `smoke_real_model.py` (real 52L CUDA forward: role-only, pose-only, role-and-pose, batched CFG)
  3. Only if all three pass (and `--dry-run` is not set), submits the PR to
     `AnticPan/Anima-Role-Ref-KV` using `HF_TOKEN`.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download, snapshot_download

REPO_ID = "AnticPan/Anima-Role-Ref-KV"
PATCH_DIR = Path(__file__).resolve().parent / "role_ref_kv_38b_pr"
PATCH_FILES = ("native.py", "apply.py", "nodes.py", "smoke_real_model.py", "test_compat.py")

PR_TITLE = "Support Anima 3.8B (52 blocks) in ComfyUI nodes"
PR_DESCRIPTION = """This extends the ComfyUI nodes to support **Anima 3.8B (52 blocks)** alongside Anima 2B (28 blocks) and Anima 2.9B (40 blocks), reusing the existing released adapters with no new weights required.

### Changes
- **`comfyui/native.py`**:
  - Define the `40 -> 52` interleaved expansion (`INSERTED_38B_G2 = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47)`, `ANIMA_29B_TO_38B`) and compose it with `BASE_TO_29B` to derive `BASE_TO_38B` (`(0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 26, 29, 30, 33, 34, 37, 38, 41, 42, 45, 46, 49, 50, 51)`).
  - Accept 52-block models in `validate_model()` and `adapt_block_layout()`.
  - Remap complete 28-layer (2B) and 40-layer (2.9B) adapters onto their corresponding layers in 52-block models non-mutatingly and idempotently; accept native 52-layer adapters; reject mismatched layouts (e.g. 52-layer adapters on 28/40-block models). Newly inserted layers keep base projections and still compute/read reference K/V, matching the 2.9B design.
- **`comfyui/apply.py` & `comfyui/nodes.py`**: Update node `DESCRIPTION` and error text to include Anima 3.8B.
- **`comfyui/test_compat.py` & `comfyui/smoke_real_model.py`**:
  - Add unit tests for `28 -> 52` and `40 -> 52` non-mutating/idempotent remapping, layout guards, and inserted-layer base-projection checks (`float32` and `bfloat16`).
  - Add `test_actual_comfy_blocks_52_layer_reference_and_velocity` verifying exact K/V and velocity parity on a zero-initialized 52-layer `MiniTrainDIT` expansion across role-only, pose-only, and role+pose.
  - Detect block count dynamically in `smoke_real_model.py` and `--checkpoint` validation in `test_compat.py` so both 40-block and 52-block checkpoints work.

### Validation
- `selftest.py` with `anima-role-ref-kv-v3.1.safetensors`: all upstream checks pass.
- `test_compat.py --comfy-root ...` with real `v2.0` & `v3.1` adapters and a 52-block Anima 3.8B checkpoint (`Anima-Gem-3.8B-v1.safetensors`): all unit, ComfyUI integration (`40L` & `52L` `MiniTrainDIT`), weight-shape, and pose-metadata checks pass.
- `smoke_real_model.py` on a real 52-block Anima 3.8B checkpoint (CUDA BF16): role-only, pose-only, role+pose, and batched CFG wrapper dispatch all pass with 52 KV layers and finite outputs.
- End-to-end ComfyUI `AnimaRoleRefKVApply` (`backend="native"`) + `KSampler` (`euler`, `simple`, 28 steps, CFG 4.0) visual checks on the official `C01_cafe`, `C02_hoodie` (`v2.0` & `v3.1`), `E01_lineart`, and `E03_illustration` (`v3.1`) reference/pose cases confirm clean character identity, outfit transfer, and pose following on 52-layer Anima 3.8B (`Semantic Connector v2`).
"""


def run_cmd(cmd: list[str], cwd: Path) -> None:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed ({rc}): {' '.join(cmd)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfy-dir", type=Path, default=Path("/content/ComfyUI"))
    ap.add_argument("--checkpoint", type=Path, default=None, help="Path to 52-block Anima 3.8B checkpoint")
    ap.add_argument("--dry-run", action="store_true", help="Run all tests without opening the HF PR")
    args = ap.parse_args()

    comfy_dir = args.comfy_dir.resolve()
    node_dir = comfy_dir / "custom_nodes" / "anima-role-ref-kv"
    lora_dir = comfy_dir / "models" / "loras"
    dm_dir = comfy_dir / "models" / "diffusion_models"

    # Ensure upstream comfyui/ files exist cleanly first
    if not node_dir.exists():
        snap = Path(snapshot_download(REPO_ID, allow_patterns=["comfyui/*"]))
        shutil.copytree(snap / "comfyui", node_dir)

    # Ensure real adapters exist
    lora_dir.mkdir(parents=True, exist_ok=True)
    v2_path = lora_dir / "anima-role-ref-kv-v2.0.safetensors"
    v31_path = lora_dir / "anima-role-ref-kv-v3.1.safetensors"
    if not v2_path.exists():
        v2_path.symlink_to(Path(hf_hub_download(REPO_ID, "comfy/anima-role-ref-kv-v2.0.safetensors")))
    if not v31_path.exists():
        v31_path.symlink_to(Path(hf_hub_download(REPO_ID, "comfy/anima-role-ref-kv-v3.1.safetensors")))

    ckpt_path = args.checkpoint or (dm_dir / "Anima-Gem-3.8B-v1.safetensors")
    if not ckpt_path.exists():
        dm_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path.symlink_to(Path(hf_hub_download("zamay/Anima-Gem-3.8B", "Anima-Gem-3.8B-v1.safetensors")))

    # Apply the 5 patched files
    for fname in PATCH_FILES:
        src = PATCH_DIR / fname
        assert src.exists(), f"Missing patched file: {src}"
        shutil.copy2(src, node_dir / fname)
        print(f"Applied {fname} -> {node_dir / fname}", flush=True)

    # 1. Upstream selftest.py with real v3.1 adapter
    run_cmd([sys.executable, "selftest.py", str(v31_path)], cwd=node_dir)

    # 2. Compatibility & ComfyUI integration tests (40L + 52L + real v2.0/v3.1 adapters + real 52L ckpt)
    run_cmd(
        [
            sys.executable,
            "test_compat.py",
            "--comfy-root",
            str(comfy_dir),
            "--adapter",
            str(v2_path),
            "--adapter",
            str(v31_path),
            "--checkpoint",
            str(ckpt_path),
        ],
        cwd=node_dir,
    )

    # 3. Real 52-block CUDA forward smoke test
    run_cmd(
        [
            sys.executable,
            "smoke_real_model.py",
            "--comfy-root",
            str(comfy_dir),
            "--checkpoint",
            str(ckpt_path),
            "--adapter",
            str(v31_path),
        ],
        cwd=node_dir,
    )

    print("\nALL 3 VERIFICATION SUITES PASSED!", flush=True)
    if args.dry_run:
        print("Dry run complete; skipping HF PR creation.", flush=True)
        return

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN environment variable is required to submit the Hugging Face PR.")

    api = HfApi(token=token)
    ops = [
        CommitOperationAdd(path_in_repo=f"comfyui/{fname}", path_or_fileobj=str(PATCH_DIR / fname))
        for fname in PATCH_FILES
    ]
    info = api.create_commit(
        repo_id=REPO_ID,
        repo_type="model",
        operations=ops,
        commit_message=PR_TITLE,
        commit_description=PR_DESCRIPTION,
        create_pr=True,
    )
    print("\n================ HF PR CREATED ================", flush=True)
    print("PR URL:", info.pr_url, flush=True)
    print("Commit:", info.commit_url, flush=True)


if __name__ == "__main__":
    main()
