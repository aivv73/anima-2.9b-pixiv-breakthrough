"""Multimodal deduplication and anti-mode-collapse diversity scoring via Gemini Embedding-2."""

from __future__ import annotations

import base64
import concurrent.futures
import json
import math
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from reward.decision_reward import _load_image_bytes

EMBED_ENDPOINT_TMPL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:embedContent"


def _l2_normalize(vec: Sequence[float]) -> List[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0.0:
        return [0.0 for _ in vec]
    return [x / norm for x in vec]


def cosine_sim(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class MultimodalDiversityEngine:
    """Embeds images into a unified multimodal space using gemini-embedding-2."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gemini-embedding-2",
        output_dimensionality: int = 768,
        timeout: float = 30.0,
        max_retries: int = 4,
    ) -> None:
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "").strip()
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is required.")
        self.model = model
        self.output_dimensionality = output_dimensionality
        self.timeout = timeout
        self.max_retries = max_retries
        self._http_client = None
        try:
            import httpx  # type: ignore

            self._http_client = httpx.Client(
                http2=False,
                timeout=timeout,
                limits=httpx.Limits(max_connections=128, max_keepalive_connections=64),
                headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"},
            )
        except Exception:
            self._http_client = None

    def close(self) -> None:
        if self._http_client is not None:
            try:
                self._http_client.close()
            except Exception:
                pass
            self._http_client = None

    def embed_image(self, image: str | Path | bytes, max_side: int = 512) -> List[float]:
        img_bytes, mime = _load_image_bytes(image, max_side=max_side)
        payload = {
            "model": f"models/{self.model}",
            "content": {
                "parts": [
                    {
                        "inline_data": {
                            "mime_type": mime,
                            "data": base64.b64encode(img_bytes).decode("ascii"),
                        }
                    }
                ]
            },
            "outputDimensionality": self.output_dimensionality,
        }
        url = EMBED_ENDPOINT_TMPL.format(model=self.model)
        body = json.dumps(payload).encode("utf-8")
        last_err: Optional[Exception] = None

        for attempt in range(self.max_retries):
            if self._http_client is not None:
                try:
                    resp = self._http_client.post(url, content=body)
                    if resp.status_code == 200:
                        return _l2_normalize(resp.json()["embedding"]["values"])
                    last_err = RuntimeError(f"Embedding API HTTP {resp.status_code}: {resp.text[:300]}")
                    if resp.status_code in (429, 500, 502, 503, 504) and attempt + 1 < self.max_retries:
                        time.sleep(1.0 * (2**attempt))
                        continue
                    raise last_err
                except RuntimeError:
                    raise
                except Exception as e:
                    last_err = e
                    if attempt + 1 < self.max_retries:
                        time.sleep(1.0 * (2**attempt))
                        continue
                    raise
            else:
                req = urllib.request.Request(
                    url,
                    data=body,
                    headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                    vec = data["embedding"]["values"]
                    return _l2_normalize(vec)
                except urllib.error.HTTPError as e:
                    err_txt = e.read().decode("utf-8", errors="replace")[:300]
                    last_err = RuntimeError(f"Embedding API HTTP {e.code}: {err_txt}")
                    if e.code in (429, 500, 502, 503, 504) and attempt + 1 < self.max_retries:
                        time.sleep(1.5 * (2**attempt))
                        continue
                    raise last_err from e
                except Exception as e:
                    last_err = e
                    if attempt + 1 < self.max_retries:
                        time.sleep(1.5 * (2**attempt))
                        continue
                    raise
        raise last_err or RuntimeError("Embedding API failed")

    def embed_batch(
        self,
        images: Sequence[str | Path | bytes],
        max_workers: int = 8,
        max_side: int = 512,
        ignore_errors: bool = True,
    ) -> List[List[float]]:
        out: List[Optional[List[float]]] = [None] * len(images)
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {pool.submit(self.embed_image, im, max_side): i for i, im in enumerate(images)}
            for fut in concurrent.futures.as_completed(futs):
                idx = futs[fut]
                try:
                    out[idx] = fut.result()
                except Exception:
                    if not ignore_errors:
                        raise
                    out[idx] = [0.0] * self.output_dimensionality
        return [v if v is not None else [0.0] * self.output_dimensionality for v in out]

    def greedy_deduplicate_by_score(
        self,
        ids: Sequence[str],
        embeddings: Sequence[Sequence[float]],
        scores: Sequence[float],
        cosine_threshold: float = 0.92,
        target_count: Optional[int] = None,
    ) -> List[str]:
        """Keep highest-scoring images while dropping semantic near-duplicates (> threshold)."""
        order = sorted(range(len(ids)), key=lambda i: scores[i], reverse=True)
        try:
            import numpy as np  # type: ignore

            mat = np.asarray(embeddings, dtype=np.float32)
            kept_vecs = np.empty((target_count or len(order), mat.shape[1]), dtype=np.float32)
            kept_indices: List[int] = []
            n_kept = 0
            for idx in order:
                v = mat[idx]
                if n_kept > 0 and float(np.max(kept_vecs[:n_kept] @ v)) >= cosine_threshold:
                    continue
                kept_vecs[n_kept] = v
                kept_indices.append(idx)
                n_kept += 1
                if target_count is not None and n_kept >= target_count:
                    break
            return [ids[i] for i in kept_indices]
        except Exception:
            kept_indices = []
            for idx in order:
                vec = embeddings[idx]
                if any(cosine_sim(vec, embeddings[k]) >= cosine_threshold for k in kept_indices):
                    continue
                kept_indices.append(idx)
                if target_count is not None and len(kept_indices) >= target_count:
                    break
            return [ids[i] for i in kept_indices]

    def group_diversity_scores(self, embeddings: Sequence[Sequence[float]]) -> List[float]:
        """Return per-item diversity score in [0, 1] (1 - mean cosine sim to siblings).

        Used during Flow-DPO / Flow-GRPO to penalize identical faces / mode collapse.
        """
        n = len(embeddings)
        if n <= 1:
            return [1.0] * n
        scores: List[float] = []
        for i in range(n):
            mean_sim = sum(cosine_sim(embeddings[i], embeddings[j]) for j in range(n) if j != i) / (n - 1)
            scores.append(max(0.0, min(1.0, 1.0 - mean_sim)))
        return scores
