"""Gemini Decision-2 multimodal reward engine & pairwise judge for 2D Pixiv anime.

Uses POST /v1beta/decisions (zero output tokens, calibrated continuous expected-value scores
and noul defect probabilities) with SQLite disk caching and thread-pool concurrency.
"""

from __future__ import annotations

import base64
import concurrent.futures
import hashlib
import io
import json
import os
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

DECISIONS_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/decisions"

DEFAULT_POSITIVE_WEIGHTS: Dict[str, float] = {
    "pixiv_2d_aesthetic": 0.30,
    "face_eyes_craft": 0.22,
    "hands_anatomy": 0.22,
    "prompt_adherence": 0.16,
    "composition_lighting": 0.10,
}

DEFAULT_PENALTY_WEIGHTS: Dict[str, float] = {
    "is_25d_or_3d_plastic": 0.45,
    "has_anatomy_or_hand_defect": 0.35,
    "has_face_defect": 0.25,
    "has_artifacts_or_text": 0.20,
}


def build_pixiv_2d_questions(include_prompt_adherence: bool = True) -> Dict[str, Any]:
    """Construct the multi-axis rubric specifically targeting pure 2D Pixiv anime (anti-2.5D)."""
    questions: Dict[str, Any] = {
        "pixiv_2d_aesthetic": {
            "type": "score",
            "instructions": (
                "Rate the pure 2D Japanese anime/Pixiv illustration quality of this image. "
                "Reward crisp 2D linework, authentic anime cel or painterly 2D shading, cohesive color "
                "harmony, and expressive illustration craft like top-ranked Pixiv artists. "
                "Heavily downgrade 2.5D, semi-realistic airbrushed 3D skin, glossy CGI rendering, "
                "or generic flat/amateur sketches."
            ),
            "criteria": [
                "1: Broken, amateur, severely degraded, or pure 3D/CGI/2.5D plastic rendering",
                "2: Below-average 2D anime or noticeably airbrushed 2.5D/semi-realistic shading",
                "3: Decent standard anime illustration with average lighting and coloring",
                "4: High-craft pure 2D Pixiv illustration with strong color harmony and crisp linework",
                "5: Masterpiece S-tier pure 2D Pixiv anime art with stunning brushwork, lighting, and style",
            ],
        },
        "face_eyes_craft": {
            "type": "score",
            "instructions": (
                "Rate the artistic craft, appeal, and cleanliness of the anime character's face, "
                "eyes, and hair rendering. Reward expressive, symmetric, detailed 2D anime eyes, "
                "clean facial proportions, and finely drawn hair strands."
            ),
            "criteria": [
                "1: Distorted, melted, or severely asymmetric face/eyes",
                "2: Awkward proportions, dull/lifeless eyes, or muddy facial linework",
                "3: Acceptable standard anime face with minor imperfections",
                "4: Very appealing, clean, expressive 2D anime face and well-drawn eyes",
                "5: Exceptional S-tier anime face/eyes with crisp highlights, emotion, and delicate hair detail",
            ],
        },
        "hands_anatomy": {
            "type": "score",
            "instructions": (
                "Rate the anatomical correctness of the character(s): hands, finger counts, wrists, "
                "arms, shoulders, legs, and pose naturalness. If hands are clearly visible and drawn "
                "with exact 5-finger anatomy and natural grip/gesture, award top scores."
            ),
            "criteria": [
                "1: Severe anatomical errors (extra/missing limbs, mangled hands, impossible joints)",
                "2: Noticeable hand/finger deformities or stiff/broken body proportions",
                "3: Minor anatomical flaws or mostly hidden hands with acceptable body proportions",
                "4: Clean, natural anatomy and believable proportions with no obvious errors",
                "5: Flawless anime anatomy, dynamic natural pose, and crisp, accurately drawn hands/fingers",
            ],
        },
        "composition_lighting": {
            "type": "score",
            "instructions": (
                "Rate the framing, camera composition, dramatic visual impact, depth, background integration, "
                "and expressive 2D anime lighting/contrast (rim light, bold shadows, atmospheric mood). "
                "Reward confident, cinematic, memorable compositions over timid, flat, or overly safe generic layouts. "
                "Avoid harsh clipped oversaturated burn."
            ),
            "criteria": [
                "1: Cluttered, cropped awkwardly, or completely incoherent background/lighting",
                "2: Plain, timid, or flat composition with weak/washed-out lighting",
                "3: Competent framing and pleasant standard lighting, but visually safe/unremarkable",
                "4: Bold, dynamic illustration composition with rich contrast and strong anime atmosphere",
                "5: Cinema-grade dramatic 2D illustration composition with breathtaking lighting, contrast, and visual presence",
            ],
        },
        # Binary defect detectors (noul -> calibrated probability in [0, 1])
        "is_25d_or_3d_plastic": {
            "type": "noul",
            "instructions": (
                "Does this image look like 2.5D, semi-realistic, 3D CGI, Unreal Engine, or glossy "
                "airbrushed plastic-skin rendering rather than authentic 2D Japanese anime illustration?"
            ),
        },
        "has_anatomy_or_hand_defect": {
            "type": "noul",
            "instructions": (
                "Are there visible anatomical errors such as wrong finger count (6+ or fused fingers), "
                "twisted wrists, extra/missing limbs, or physically impossible body structure?"
            ),
        },
        "has_face_defect": {
            "type": "noul",
            "instructions": (
                "Are there visible facial defects such as misaligned/crossed eyes, asymmetrical pupils, "
                "melted mouth/nose, or distorted facial structure?"
            ),
        },
        "has_artifacts_or_text": {
            "type": "noul",
            "instructions": (
                "Does the image contain distracting AI artifacts, garbled/gibberish text, watermarks, "
                "signatures/UI borders, severe JPEG compression blocks, or muddy/blurry patches?"
            ),
        },
    }

    if include_prompt_adherence:
        questions["prompt_adherence"] = {
            "type": "score",
            "instructions": (
                "Rate how faithfully and completely the image follows the provided text prompt "
                "(character count, hair/eye color, outfit, pose, expression, objects, setting/background)."
            ),
            "criteria": [
                "1: Completely ignores the prompt or depicts the wrong subject",
                "2: Captures only a few vague elements; misses major prompt requirements",
                "3: Follows the main subject but misses several specific clothing, pose, or background details",
                "4: Faithfully follows almost all prompt details with minor omissions",
                "5: Accurate, complete match to every key detail in the prompt",
            ],
        }

    return questions


def build_pairwise_questions() -> Dict[str, Any]:
    """Questions for blind side-by-side preference comparison of Image A vs Image B."""
    return {
        "overall_winner": {
            "type": "choice",
            "instructions": (
                "Compare Image A (first image) and Image B (second image) for the given prompt. "
                "Prefer authentic high-craft pure 2D Pixiv anime illustration with better anatomy, "
                "cleaner hands/eyes, stronger prompt adherence, and zero 2.5D/3D plastic look."
            ),
            "criteria": {
                "image_a": "Image A is clearly better overall",
                "tie": "Both images are roughly tied in quality",
                "image_b": "Image B is clearly better overall",
            },
        },
        "aesthetic_2d_winner": {
            "type": "choice",
            "instructions": (
                "Which image has superior pure 2D Pixiv anime aesthetics, linework, and lighting "
                "(strictly penalizing 2.5D/CGI/airbrushed plastic shading)?"
            ),
            "criteria": {
                "image_a": "Image A has better pure 2D anime aesthetics",
                "tie": "Roughly tied on aesthetics",
                "image_b": "Image B has better pure 2D anime aesthetics",
            },
        },
        "anatomy_winner": {
            "type": "choice",
            "instructions": (
                "Which image has cleaner anatomy, hands/fingers, and facial symmetry?"
            ),
            "criteria": {
                "image_a": "Image A has cleaner anatomy and hands",
                "tie": "Roughly tied on anatomy",
                "image_b": "Image B has cleaner anatomy and hands",
            },
        },
    }


def _guess_mime_type(path_or_bytes: Path | bytes, fallback: str = "image/png") -> str:
    if isinstance(path_or_bytes, Path):
        ext = path_or_bytes.suffix.lower()
        if ext in (".jpg", ".jpeg"):
            return "image/jpeg"
        if ext == ".webp":
            return "image/webp"
        if ext == ".png":
            return "image/png"
    else:
        if path_or_bytes[:3] == b"\xff\xd8\xff":
            return "image/jpeg"
        if path_or_bytes[:4] == b"RIFF" and path_or_bytes[8:12] == b"WEBP":
            return "image/webp"
        if path_or_bytes[:8] == b"\x89PNG\r\n\x1a\n":
            return "image/png"
    return fallback


def _load_image_bytes(image: str | Path | bytes, max_side: int = 1024) -> Tuple[bytes, str]:
    """Load image bytes; optionally downscale via Pillow if installed to keep token usage lean."""
    if isinstance(image, (str, Path)):
        p = Path(image)
        raw = p.read_bytes()
        mime = _guess_mime_type(p)
    else:
        raw = image
        mime = _guess_mime_type(raw)

    # Optional resize using PIL if available and image is huge (>1024px)
    try:
        from PIL import Image  # type: ignore

        with Image.open(io.BytesIO(raw)) as im:
            if max(im.size) > max_side:
                im = im.convert("RGB")
                im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                im.save(buf, format="WEBP", quality=90)
                return buf.getvalue(), "image/webp"
    except Exception:
        pass

    return raw, mime


@dataclass
class RewardResult:
    composite_reward: float
    mean_confidence: float
    scores: Dict[str, float]
    defects: Dict[str, float]
    confidences: Dict[str, float]
    input_tokens: int
    raw_answers: Dict[str, Any]


@dataclass
class PairwiseResult:
    p_a_wins: float
    p_tie: float
    p_b_wins: float
    margin: float  # in [-1, 1]: positive => A wins, negative => B wins
    confidence: float
    sub_winners: Dict[str, Dict[str, float]]
    input_tokens: int


class DecisionRewardEngine:
    """Zero-output-token multimodal Reward Model backed by Gemini Decision-2."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gemini-decision-2",
        cache_path: Optional[str | Path] = None,
        positive_weights: Optional[Dict[str, float]] = None,
        penalty_weights: Optional[Dict[str, float]] = None,
        timeout: float = 45.0,
        max_retries: int = 4,
    ) -> None:
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "").strip()
        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY is required (pass api_key=... or set GEMINI_API_KEY env var)."
            )
        self.model = model
        self.positive_weights = dict(positive_weights or DEFAULT_POSITIVE_WEIGHTS)
        self.penalty_weights = dict(penalty_weights or DEFAULT_PENALTY_WEIGHTS)
        self.timeout = timeout
        self.max_retries = max_retries

        self._lock = threading.Lock()
        self._conn: Optional[sqlite3.Connection] = None
        self._pending_commits = 0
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

        if cache_path:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(cache_path), check_same_thread=False)
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS decision_cache (cache_key TEXT PRIMARY KEY, response_json TEXT NOT NULL)"
            )
            self._conn.commit()

    def close(self) -> None:
        if self._http_client is not None:
            try:
                self._http_client.close()
            except Exception:
                pass
            self._http_client = None
        if self._conn is not None:
            with self._lock:
                self._conn.commit()
                self._conn.close()
                self._conn = None

    def _cache_get(self, key: str) -> Optional[Dict[str, Any]]:
        if self._conn is None:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT response_json FROM decision_cache WHERE cache_key = ?", (key,)
            ).fetchone()
        return json.loads(row[0]) if row else None

    def _cache_set(self, key: str, data: Dict[str, Any]) -> None:
        if self._conn is None:
            return
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO decision_cache (cache_key, response_json) VALUES (?, ?)",
                (key, json.dumps(data)),
            )
            self._pending_commits += 1
            if self._pending_commits >= 50:
                self._conn.commit()
                self._pending_commits = 0

    def _post_decision(self, payload: Dict[str, Any], cache_key: Optional[str] = None) -> Dict[str, Any]:
        if cache_key:
            cached = self._cache_get(cache_key)
            if cached is not None:
                return cached

        body = json.dumps(payload).encode("utf-8")
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            if self._http_client is not None:
                try:
                    resp = self._http_client.post(DECISIONS_ENDPOINT, content=body)
                    if resp.status_code == 200:
                        parsed = resp.json()
                        if cache_key:
                            self._cache_set(cache_key, parsed)
                        return parsed
                    last_err = RuntimeError(f"Decision API HTTP {resp.status_code}: {resp.text[:400]}")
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
                    DECISIONS_ENDPOINT,
                    data=body,
                    headers={
                        "x-goog-api-key": self.api_key,
                        "Content-Type": "application/json",
                    },
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                        parsed = json.loads(resp.read().decode("utf-8"))
                    if cache_key:
                        self._cache_set(cache_key, parsed)
                    return parsed
                except urllib.error.HTTPError as e:
                    err_body = e.read().decode("utf-8", errors="replace")[:400]
                    last_err = RuntimeError(f"Decision API HTTP {e.code}: {err_body}")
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
        raise last_err or RuntimeError("Decision API call failed")

    def score_image(
        self,
        image: str | Path | bytes,
        prompt: Optional[str] = None,
        max_side: int = 1024,
    ) -> RewardResult:
        """Evaluate a single image (optionally against a prompt) on all Pixiv 2D axes."""
        img_bytes, mime = _load_image_bytes(image, max_side=max_side)
        include_prompt = bool(prompt and prompt.strip())
        questions = build_pixiv_2d_questions(include_prompt_adherence=include_prompt)

        h = hashlib.sha256()
        h.update(self.model.encode())
        h.update(img_bytes)
        h.update((prompt or "").encode("utf-8"))
        h.update(json.dumps(questions, sort_keys=True).encode("utf-8"))
        cache_key = f"single:{h.hexdigest()}"

        input_blocks: List[Dict[str, Any]] = [
            {
                "type": "image",
                "mime_type": mime,
                "data": base64.b64encode(img_bytes).decode("ascii"),
            }
        ]
        if include_prompt:
            input_blocks.append(
                {
                    "type": "text",
                    "text": f"Generation prompt:\n{prompt}\n\nEvaluate the attached anime illustration strictly as pure 2D Pixiv art.",
                }
            )
        else:
            input_blocks.append(
                {
                    "type": "text",
                    "text": "Evaluate the attached anime illustration strictly as pure 2D Pixiv art.",
                }
            )

        payload = {
            "model": self.model,
            "input": input_blocks,
            "questions": questions,
        }
        resp = self._post_decision(payload, cache_key=cache_key)
        answers = resp.get("answers", {})
        usage = resp.get("usage", {})

        scores: Dict[str, float] = {}
        defects: Dict[str, float] = {}
        confidences: Dict[str, float] = {}

        for qname, ans in answers.items():
            qtype = ans.get("type")
            confidences[qname] = float(ans.get("confidence", 0.0))
            if qtype == "score":
                # Decision-2 returns expected index in [0, len(criteria)-1]; normalize to [0, 1].
                qdef = questions.get(qname, {})
                max_idx = max(1, len(qdef.get("criteria", [])) - 1)
                scores[qname] = float(ans.get("score", 0.0)) / float(max_idx)
            elif qtype == "noul":
                defects[qname] = float(ans.get("noul", 0.0))

        # Weighted positive sum (renormalized to active positive keys)
        pos_w_sum = sum(self.positive_weights[k] for k in scores if k in self.positive_weights)
        pos_score = (
            sum(scores[k] * self.positive_weights[k] for k in scores if k in self.positive_weights)
            / pos_w_sum
            if pos_w_sum > 0
            else 0.0
        )

        # Weighted defect penalties
        penalty = sum(
            defects[k] * self.penalty_weights[k] for k in defects if k in self.penalty_weights
        )

        composite = pos_score - penalty
        mean_conf = sum(confidences.values()) / max(len(confidences), 1)
        return RewardResult(
            composite_reward=composite,
            mean_confidence=mean_conf,
            scores=scores,
            defects=defects,
            confidences=confidences,
            input_tokens=int(usage.get("total_input_tokens", 0)),
            raw_answers=answers,
        )

    def compare_pair(
        self,
        image_a: str | Path | bytes,
        image_b: str | Path | bytes,
        prompt: str,
        debiased_swap: bool = True,
        max_side: int = 896,
    ) -> PairwiseResult:
        """Compare Image A vs Image B with optional position-bias cancellation (A,B + B,A average)."""
        res_ab = self._compare_once(image_a, image_b, prompt, max_side=max_side)
        if not debiased_swap:
            return res_ab

        res_ba = self._compare_once(image_b, image_a, prompt, max_side=max_side)
        p_a = 0.5 * (res_ab.p_a_wins + res_ba.p_b_wins)
        p_b = 0.5 * (res_ab.p_b_wins + res_ba.p_a_wins)
        p_tie = 0.5 * (res_ab.p_tie + res_ba.p_tie)
        margin = p_a - p_b
        conf = 0.5 * (res_ab.confidence + res_ba.confidence)

        merged_sub: Dict[str, Dict[str, float]] = {}
        for k in res_ab.sub_winners:
            ab = res_ab.sub_winners[k]
            ba = res_ba.sub_winners[k]
            merged_sub[k] = {
                "p_a": 0.5 * (ab["p_a"] + ba["p_b"]),
                "p_tie": 0.5 * (ab["p_tie"] + ba["p_tie"]),
                "p_b": 0.5 * (ab["p_b"] + ba["p_a"]),
            }
        return PairwiseResult(
            p_a_wins=p_a,
            p_tie=p_tie,
            p_b_wins=p_b,
            margin=margin,
            confidence=conf,
            sub_winners=merged_sub,
            input_tokens=res_ab.input_tokens + res_ba.input_tokens,
        )

    def _compare_once(
        self,
        image_a: str | Path | bytes,
        image_b: str | Path | bytes,
        prompt: str,
        max_side: int = 896,
    ) -> PairwiseResult:
        bytes_a, mime_a = _load_image_bytes(image_a, max_side=max_side)
        bytes_b, mime_b = _load_image_bytes(image_b, max_side=max_side)
        questions = build_pairwise_questions()

        h = hashlib.sha256()
        h.update(self.model.encode())
        h.update(bytes_a)
        h.update(bytes_b)
        h.update(prompt.encode("utf-8"))
        cache_key = f"pair:{h.hexdigest()}"

        payload = {
            "model": self.model,
            "input": [
                {"type": "text", "text": f"Prompt:\n{prompt}\n\nImage A:"},
                {"type": "image", "mime_type": mime_a, "data": base64.b64encode(bytes_a).decode("ascii")},
                {"type": "text", "text": "Image B:"},
                {"type": "image", "mime_type": mime_b, "data": base64.b64encode(bytes_b).decode("ascii")},
            ],
            "questions": questions,
        }
        resp = self._post_decision(payload, cache_key=cache_key)
        answers = resp.get("answers", {})
        usage = resp.get("usage", {})

        sub: Dict[str, Dict[str, float]] = {}
        for qname, ans in answers.items():
            probs = ans.get("probabilities", {})
            sub[qname] = {
                "p_a": float(probs.get("image_a", 0.0)),
                "p_tie": float(probs.get("tie", 0.0)),
                "p_b": float(probs.get("image_b", 0.0)),
            }

        ov = sub.get("overall_winner", {"p_a": 0.0, "p_tie": 1.0, "p_b": 0.0})
        conf = float(answers.get("overall_winner", {}).get("confidence", 0.0))
        return PairwiseResult(
            p_a_wins=ov["p_a"],
            p_tie=ov["p_tie"],
            p_b_wins=ov["p_b"],
            margin=ov["p_a"] - ov["p_b"],
            confidence=conf,
            sub_winners=sub,
            input_tokens=int(usage.get("total_input_tokens", 0)),
        )

    def score_batch(
        self,
        items: Sequence[Tuple[str | Path | bytes, Optional[str]]],
        max_workers: int = 8,
        max_side: int = 1024,
        ignore_errors: bool = False,
    ) -> List[Optional[RewardResult]]:
        """Score a batch of (image, prompt) items concurrently."""
        if isinstance(max_side, bool) or max_side < 128:
            raise ValueError(f"Invalid max_side={max_side!r}; pass ignore_errors as a keyword arg.")
        results: List[Optional[RewardResult]] = [None] * len(items)
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {
                pool.submit(self.score_image, img, prompt, max_side): idx
                for idx, (img, prompt) in enumerate(items)
            }
            for fut in concurrent.futures.as_completed(futs):
                idx = futs[fut]
                try:
                    results[idx] = fut.result()
                except Exception:
                    if not ignore_errors:
                        raise
                    results[idx] = None
        return results if ignore_errors else [r for r in results if r is not None]
