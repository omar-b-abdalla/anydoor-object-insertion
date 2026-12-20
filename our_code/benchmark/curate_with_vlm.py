"""VLM-assisted curation tool for the StressDoor benchmark.

Two phases:
  process : iterate candidates.csv, send each (reference, scene) pair
            to the Anthropic Messages API, append the parsed result to
            data/stressdoor/candidates/processed.jsonl. Append-only and
            interruption-safe — already-processed pairs are skipped.
  review  : interactive accept/reject loop over the processed records,
            writing accepted entries to our_code/benchmark/stressdoor.jsonl
            in the schema defined by our_code.benchmark.schema.

Subcommand ``stats`` prints keeper counts per axis.

Model
-----
Verified via a live tiny request on 2026-04-25: the bare id
``claude-sonnet-4-6`` is accepted by the Anthropic API and echoed back
unchanged in the response (no date-suffixed alias was needed). Pricing
at this revision is $3 / $15 per 1M input/output tokens; image tokens
are folded into ``usage.input_tokens`` so a single token-based formula
suffices for cost estimation.

Run
---
    export ANTHROPIC_API_KEY=...
    python -m our_code.benchmark.curate_with_vlm process
    python -m our_code.benchmark.curate_with_vlm review
    python -m our_code.benchmark.curate_with_vlm stats
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[2]

MODEL: str = "claude-sonnet-4-6"
PRICE_IN_PER_MTOK: float = 3.0
PRICE_OUT_PER_MTOK: float = 15.0

COST_CEILING: float = 10.0  # USD; abort process phase before exceeding.

CANDIDATES_CSV: Path = REPO_ROOT / "data" / "stressdoor" / "candidates" / "candidates.csv"
PROCESSED_JSONL: Path = REPO_ROOT / "data" / "stressdoor" / "candidates" / "processed.jsonl"
STATE_JSON: Path = REPO_ROOT / "data" / "stressdoor" / "candidates" / "review_state.json"
STRESSDOOR_JSONL: Path = REPO_ROOT / "our_code" / "benchmark" / "stressdoor.jsonl"
SCENE_SCORES_JSONL: Path = REPO_ROOT / "data" / "stressdoor" / "candidates" / "scene_scores.jsonl"
PROCESSED_OCCLUSION_JSONL: Path = REPO_ROOT / "data" / "stressdoor" / "candidates" / "processed_occlusion.jsonl"

VALID_AXES: Tuple[str, ...] = (
    "geometric",
    "lighting",
    "occlusion",
    "fine_detail",
    "viewpoint",
    "none",
)
TARGET_PER_AXIS: int = 20
TOTAL_TARGET: int = 100  # 5 axes × 20

REQUEST_SLEEP_SEC: float = 0.2
RETRY_MAX: int = 5
RETRY_BASE_SEC: float = 2.0

VLM_PROMPT: str = (
    "I'm building a benchmark for object insertion / 'object teleportation'\n"
    "models. Two images attached: a REFERENCE object and a SCENE.\n"
    "Imagine placing the reference object somewhere in the scene.\n\n"
    "Five difficulty axes the benchmark cares about:\n"
    "1. geometric: object's geometry conflicts with the surface (rigid on\n"
    "   soft, wrong scale, perspective conflicts)\n"
    "2. lighting: object's lighting differs sharply from scene lighting\n"
    "3. occlusion: target placement should be partially occluded by\n"
    "   foreground elements\n"
    "4. fine_detail: object has small details (logos, text, patterns) that\n"
    "   test identity preservation\n"
    "5. viewpoint: reference and target placement imply different viewing\n"
    "   angles\n\n"
    "Output JSON exactly, no other text:\n"
    "{\n"
    "  \"is_good_candidate\": true or false,\n"
    "  \"primary_axis\": one of [geometric, lighting, occlusion,\n"
    "                            fine_detail, viewpoint, none],\n"
    "  \"target_box_xyxy\": [x1, y1, x2, y2] in scene image pixel\n"
    "                       coordinates, or null,\n"
    "  \"why_hard\": one-sentence rationale (≤25 words),\n"
    "  \"confidence\": float in [0, 1]\n"
    "}\n\n"
    "Set is_good_candidate=false if no axis fits, or the pair is too easy,\n"
    "or the scene is unsuitable for placement."
)

SCENE_SCORE_PROMPT: str = (
    "Given this scene image, evaluate whether foreground elements\n"
    "could plausibly occlude an inserted object placed in the\n"
    "middle ground. Look for: tall grass, plants, fences,\n"
    "railings, furniture in the front, people, glass surfaces,\n"
    "blinds, partial walls.\n\n"
    "Output JSON:\n"
    "{\n"
    "  \"has_occlusion_potential\": true or false,\n"
    "  \"occlusion_strength\": float in [0, 1],\n"
    "  \"occluding_elements\": [list of strings],\n"
    "  \"suggested_target_region\": [x1, y1, x2, y2] in pixel\n"
    "  coords, or null\n"
    "}"
)

EXT_TO_MEDIA: Dict[str, str] = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".webp": "image/webp",
}


# ---------------------------------------------------------------------------
# Image + API helpers
# ---------------------------------------------------------------------------


def _seed_everything(seed: int = 0) -> None:
    """Seed stdlib RNG so terminal display ordering is stable across runs."""
    random.seed(seed)


def encode_image(path: Path) -> Tuple[str, str]:
    """Return (base64_data, media_type) for an image file on disk."""
    suffix = path.suffix.lower()
    if suffix not in EXT_TO_MEDIA:
        raise ValueError(f"unsupported image extension: {path}")
    data = path.read_bytes()
    return base64.standard_b64encode(data).decode("ascii"), EXT_TO_MEDIA[suffix]


def estimate_cost(input_tokens: int, output_tokens: int) -> float:
    """USD cost from token counts at the documented Sonnet 4.6 prices."""
    return (
        input_tokens / 1_000_000.0 * PRICE_IN_PER_MTOK
        + output_tokens / 1_000_000.0 * PRICE_OUT_PER_MTOK
    )


def _strip_json_fences(text: str) -> str:
    """Strip surrounding ```json ... ``` fences if a model added them."""
    s = text.strip()
    if s.startswith("```"):
        first_nl = s.find("\n")
        if first_nl >= 0:
            s = s[first_nl + 1 :]
        if s.endswith("```"):
            s = s[: -3]
    return s.strip()


def _parse_first_json_object(text: str) -> dict:
    """Extract the first JSON object from text, ignoring any trailing prose.

    The model occasionally emits a brief explanation after the JSON despite
    the prompt instruction. ``json.JSONDecoder.raw_decode`` parses up to the
    first complete value and reports its end offset, which lets us discard
    the tail without false-positive failures.
    """
    s = _strip_json_fences(text)
    start = s.find("{")
    if start < 0:
        raise ValueError(f"no JSON object in model output: {s[:200]!r}")
    decoder = json.JSONDecoder()
    obj, _end = decoder.raw_decode(s[start:])
    if not isinstance(obj, dict):
        raise ValueError(f"top-level JSON value is not an object: {type(obj).__name__}")
    return obj


def _validate_vlm_dict(obj: dict) -> None:
    """Raise ValueError if obj is missing required fields or has bad types."""
    required = {"is_good_candidate", "primary_axis", "target_box_xyxy", "why_hard", "confidence"}
    missing = required - obj.keys()
    if missing:
        raise ValueError(f"missing fields: {sorted(missing)}")
    if not isinstance(obj["is_good_candidate"], bool):
        raise ValueError("is_good_candidate must be bool")
    if obj["primary_axis"] not in VALID_AXES:
        raise ValueError(f"primary_axis {obj['primary_axis']!r} not in {VALID_AXES}")
    box = obj["target_box_xyxy"]
    if box is not None:
        if not (isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) for v in box)):
            raise ValueError(f"target_box_xyxy must be null or [x1,y1,x2,y2] numeric, got {box!r}")
    if not isinstance(obj["why_hard"], str):
        raise ValueError("why_hard must be str")
    conf = obj["confidence"]
    if not isinstance(conf, (int, float)) or not (0.0 <= float(conf) <= 1.0):
        raise ValueError(f"confidence must be float in [0,1], got {conf!r}")


def _validate_scene_score_dict(obj: dict) -> None:
    """Raise ValueError if obj is missing required scene-score fields."""
    required = {"has_occlusion_potential", "occlusion_strength", "occluding_elements", "suggested_target_region"}
    missing = required - obj.keys()
    if missing:
        raise ValueError(f"missing fields: {sorted(missing)}")
    if not isinstance(obj["has_occlusion_potential"], bool):
        raise ValueError("has_occlusion_potential must be bool")
    s = obj["occlusion_strength"]
    if not isinstance(s, (int, float)) or not (0.0 <= float(s) <= 1.0):
        raise ValueError(f"occlusion_strength must be float in [0,1], got {s!r}")
    elems = obj["occluding_elements"]
    if not (isinstance(elems, list) and all(isinstance(x, str) for x in elems)):
        raise ValueError("occluding_elements must be list[str]")
    box = obj["suggested_target_region"]
    if box is not None:
        if not (isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) for v in box)):
            raise ValueError(f"suggested_target_region must be null or [x1,y1,x2,y2] numeric, got {box!r}")


def call_scene_score(client, scene_path: Path) -> Tuple[dict, int, int]:
    """Send a single scene image to the model for occlusion-potential scoring."""
    scene_b64, scene_mt = encode_image(scene_path)
    resp = client.messages.create(
        model=MODEL,
        max_tokens=600,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": scene_mt, "data": scene_b64}},
                    {"type": "text", "text": SCENE_SCORE_PROMPT},
                ],
            }
        ],
    )
    text_parts = [b.text for b in resp.content if getattr(b, "type", None) == "text"]
    parsed = _parse_first_json_object("".join(text_parts))
    _validate_scene_score_dict(parsed)
    return parsed, resp.usage.input_tokens, resp.usage.output_tokens


def call_vlm(client, reference_path: Path, scene_path: Path) -> Tuple[dict, int, int]:
    """Send one (reference, scene) pair to the model.

    Returns (parsed_dict, input_tokens, output_tokens). Raises on parse or
    transport failure (caller handles retry).
    """
    ref_b64, ref_mt = encode_image(reference_path)
    scene_b64, scene_mt = encode_image(scene_path)
    resp = client.messages.create(
        model=MODEL,
        max_tokens=400,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "REFERENCE object:"},
                    {"type": "image", "source": {"type": "base64", "media_type": ref_mt, "data": ref_b64}},
                    {"type": "text", "text": "SCENE:"},
                    {"type": "image", "source": {"type": "base64", "media_type": scene_mt, "data": scene_b64}},
                    {"type": "text", "text": VLM_PROMPT},
                ],
            }
        ],
    )
    text_parts = [b.text for b in resp.content if getattr(b, "type", None) == "text"]
    parsed = _parse_first_json_object("".join(text_parts))
    _validate_vlm_dict(parsed)
    return parsed, resp.usage.input_tokens, resp.usage.output_tokens


# ---------------------------------------------------------------------------
# Processed-JSONL helpers
# ---------------------------------------------------------------------------


def _key(reference_path: str, scene_path: str) -> str:
    return f"{reference_path}|{scene_path}"


def load_processed(path: Path) -> List[dict]:
    """Read all processed records (in file order)."""
    if not path.exists():
        return []
    out: List[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def load_processed_keys(path: Path) -> Set[str]:
    return {_key(r["reference_path"], r["scene_path"]) for r in load_processed(path)}


def total_cost(records: Iterable[dict]) -> float:
    return float(sum(float(r.get("api_cost_usd", 0.0)) for r in records))


def append_processed(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Process phase
# ---------------------------------------------------------------------------


def _is_retryable(exc: BaseException) -> bool:
    """True for transient API failures or recoverable parse failures.

    Parse failures (JSONDecodeError, ValueError) are included because the
    model is non-deterministic — a fresh sampling pass often produces a
    cleanly parseable response when the first one came back malformed.
    """
    name = type(exc).__name__
    if name in {"RateLimitError", "APIStatusError", "APITimeoutError", "APIConnectionError", "InternalServerError"}:
        return True
    status = getattr(exc, "status_code", None)
    if isinstance(status, int) and (status == 429 or 500 <= status < 600):
        return True
    if isinstance(exc, (json.JSONDecodeError, ValueError)):
        return True
    return False


def process_one_pair(
    client,
    reference_path: str,
    scene_path: str,
    out_jsonl: Path,
) -> Optional[dict]:
    """Process a single pair end-to-end with retry/backoff. Appends on success.

    Returns None on persistent parse failure (one bad model output should
    not abort an entire batch); transport errors after RETRY_MAX attempts
    still propagate.
    """
    ref_abs = (REPO_ROOT / reference_path).resolve()
    scene_abs = (REPO_ROOT / scene_path).resolve()
    if not ref_abs.exists():
        print(f"  skip: missing reference {reference_path}", flush=True)
        return None
    if not scene_abs.exists():
        print(f"  skip: missing scene {scene_path}", flush=True)
        return None

    last_exc: Optional[BaseException] = None
    for attempt in range(RETRY_MAX):
        try:
            parsed, in_tok, out_tok = call_vlm(client, ref_abs, scene_abs)
            cost = estimate_cost(in_tok, out_tok)
            record = {
                "reference_path": reference_path,
                "scene_path": scene_path,
                "vlm_response": parsed,
                "api_cost_usd": round(cost, 6),
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            append_processed(out_jsonl, record)
            return record
        except BaseException as exc:  # noqa: BLE001 — we re-raise non-retryable
            last_exc = exc
            if not _is_retryable(exc):
                raise
            if attempt == RETRY_MAX - 1:
                if isinstance(exc, (json.JSONDecodeError, ValueError)):
                    print(f"  give up on {reference_path} + {scene_path} after "
                          f"{RETRY_MAX} parse failures: "
                          f"{type(exc).__name__}: {str(exc)[:120]}", flush=True)
                    return None
                raise
            backoff = RETRY_BASE_SEC * (2 ** attempt)
            print(f"  retry {attempt + 1}/{RETRY_MAX} after {backoff:.1f}s: {type(exc).__name__}", flush=True)
            time.sleep(backoff)
    raise RuntimeError("unreachable") from last_exc


def process_all(csv_path: Path, out_jsonl: Path) -> None:
    """Iterate the candidates CSV, processing each unseen pair."""
    if "ANTHROPIC_API_KEY" not in os.environ:
        print("ANTHROPIC_API_KEY not set; aborting.", file=sys.stderr)
        sys.exit(2)
    import anthropic  # local import keeps `stats` working without the SDK

    rows = _read_candidates(csv_path)
    done_keys = load_processed_keys(out_jsonl)
    running_cost = total_cost(load_processed(out_jsonl))

    print(f"candidates: {len(rows)} total, {len(done_keys)} already done, "
          f"{len(rows) - len(done_keys)} remaining", flush=True)
    print(f"running cost so far: ${running_cost:.4f} (ceiling ${COST_CEILING:.2f})", flush=True)

    print_every = max(1, int(os.environ.get("CURATE_PRINT_EVERY", "1")))
    started = time.time()
    client = anthropic.Anthropic()
    n_new = 0
    for i, row in enumerate(rows, start=1):
        ref, scene = row["reference_path"], row["scene_path"]
        if _key(ref, scene) in done_keys:
            continue
        if running_cost >= COST_CEILING:
            print(
                f"\nCost ceiling reached: ${running_cost:.2f} of ${COST_CEILING:.2f} "
                f"spent across {len(done_keys) + n_new} pairs. "
                "Edit COST_CEILING constant or adjust budget before resuming.",
                file=sys.stderr,
            )
            sys.exit(3)
        rec = process_one_pair(client, ref, scene, out_jsonl)
        if rec is not None:
            running_cost += float(rec["api_cost_usd"])
            n_new += 1
            if (i % print_every == 0) or (i == len(rows)):
                axis = rec["vlm_response"]["primary_axis"]
                print(
                    f"[{i}/{len(rows)}] {ref} → {scene}: {axis} "
                    f"(cost so far: ${running_cost:.2f})",
                    flush=True,
                )
        time.sleep(REQUEST_SLEEP_SEC)

    elapsed = time.time() - started
    print(
        f"\ndone: {n_new} new records, total cost ${running_cost:.4f}, "
        f"elapsed {elapsed:.1f}s ({elapsed/60:.1f} min)",
        flush=True,
    )


def _read_candidates(csv_path: Path) -> List[Dict[str, str]]:
    with csv_path.open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


# ---------------------------------------------------------------------------
# Scene-score phase (single-image occlusion potential scoring)
# ---------------------------------------------------------------------------


def load_scored_scenes(path: Path) -> Set[str]:
    if not path.exists():
        return set()
    out: Set[str] = set()
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            out.add(json.loads(line)["scene_path"])
    return out


def score_one_scene(client, scene_path: str, out_jsonl: Path) -> Optional[dict]:
    """Score a single scene with retry/backoff. Appends on success.

    Returns None on persistent parse failure so a malformed VLM response
    on one scene cannot abort an entire batch run; transport errors after
    RETRY_MAX attempts still propagate.
    """
    scene_abs = (REPO_ROOT / scene_path).resolve()
    if not scene_abs.exists():
        print(f"  skip: missing scene {scene_path}", flush=True)
        return None
    last_exc: Optional[BaseException] = None
    for attempt in range(RETRY_MAX):
        try:
            parsed, in_tok, out_tok = call_scene_score(client, scene_abs)
            cost = estimate_cost(in_tok, out_tok)
            record = {
                "scene_path": scene_path,
                "vlm_response": parsed,
                "api_cost_usd": round(cost, 6),
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            append_processed(out_jsonl, record)
            return record
        except BaseException as exc:  # noqa: BLE001 — non-retryable re-raised below
            last_exc = exc
            if not _is_retryable(exc):
                raise
            if attempt == RETRY_MAX - 1:
                if isinstance(exc, (json.JSONDecodeError, ValueError)):
                    print(f"  give up on {scene_path} after {RETRY_MAX} parse failures: "
                          f"{type(exc).__name__}: {str(exc)[:120]}", flush=True)
                    return None
                raise
            backoff = RETRY_BASE_SEC * (2 ** attempt)
            print(f"  retry {attempt + 1}/{RETRY_MAX} after {backoff:.1f}s: {type(exc).__name__}", flush=True)
            time.sleep(backoff)
    raise RuntimeError("unreachable") from last_exc


def score_scenes(scene_list_file: Path, out_jsonl: Path) -> None:
    """Iterate a newline-delimited list of scene paths, scoring each unseen one."""
    if "ANTHROPIC_API_KEY" not in os.environ:
        print("ANTHROPIC_API_KEY not set; aborting.", file=sys.stderr)
        sys.exit(2)
    import anthropic

    scenes = [s.strip() for s in scene_list_file.read_text().splitlines() if s.strip()]
    done = load_scored_scenes(out_jsonl)
    running_cost = total_cost(load_processed(out_jsonl))

    print(f"scenes: {len(scenes)} total, {len(done)} already scored, "
          f"{len(scenes) - len(done)} remaining", flush=True)
    print(f"running cost so far: ${running_cost:.4f} (ceiling ${COST_CEILING:.2f})", flush=True)

    print_every = max(1, int(os.environ.get("CURATE_PRINT_EVERY", "1")))
    started = time.time()
    client = anthropic.Anthropic()
    n_new = 0
    for i, scene in enumerate(scenes, start=1):
        if scene in done:
            continue
        if running_cost >= COST_CEILING:
            print(
                f"\nCost ceiling reached: ${running_cost:.2f} of ${COST_CEILING:.2f} "
                f"spent across {len(done) + n_new} scenes. "
                "Edit COST_CEILING constant or adjust budget before resuming.",
                file=sys.stderr,
            )
            sys.exit(3)
        rec = score_one_scene(client, scene, out_jsonl)
        if rec is not None:
            running_cost += float(rec["api_cost_usd"])
            n_new += 1
            if (i % print_every == 0) or (i == len(scenes)):
                v = rec["vlm_response"]
                print(
                    f"[{i}/{len(scenes)}] {scene}: occlusion_strength={v['occlusion_strength']:.2f} "
                    f"(cost so far: ${running_cost:.2f})",
                    flush=True,
                )
        time.sleep(REQUEST_SLEEP_SEC)

    elapsed = time.time() - started
    print(
        f"\ndone: {n_new} new scenes scored, total cost ${running_cost:.4f}, "
        f"elapsed {elapsed:.1f}s ({elapsed / 60:.1f} min)",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Review phase
# ---------------------------------------------------------------------------


def _osc8(label: str, file_uri: str) -> str:
    """Render a clickable iTerm/modern-terminal hyperlink."""
    esc = "\x1b]8;;"
    bel = "\x1b\\"
    return f"{esc}{file_uri}{bel}{label}{esc}{bel}"


def _file_uri(rel_path: str) -> str:
    abs_path = (REPO_ROOT / rel_path).resolve()
    return f"file://{abs_path}"


def derive_mask_path(reference_path: str) -> str:
    """Map references/<obj>/<NN>.jpg -> masks/<obj>/<NN>_mask.png."""
    p = Path(reference_path)
    obj = p.parent.name
    return str(Path("data/stressdoor/masks") / obj / f"{p.stem}_mask.png")


def load_review_state(path: Path) -> Dict:
    if not path.exists():
        return {"reviewed": []}
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def save_review_state(path: Path, state: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(state, fh, indent=2)


def keeper_counts(stressdoor_jsonl: Path) -> Dict[str, int]:
    counts = {a: 0 for a in VALID_AXES if a != "none"}
    if not stressdoor_jsonl.exists():
        return counts
    with stressdoor_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            obj = json.loads(line)
            axis = obj.get("difficulty_axis")
            if axis in counts:
                counts[axis] += 1
    return counts


def next_case_id(axis: str, counts: Dict[str, int]) -> str:
    n = counts.get(axis, 0) + 1
    return f"{axis}_{n:03d}"


def append_case(stressdoor_jsonl: Path, case: dict) -> None:
    stressdoor_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with stressdoor_jsonl.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(case, ensure_ascii=False) + "\n")


_AXIS_SHORTCUTS = {
    "g": "geometric",
    "l": "lighting",
    "o": "occlusion",
    "f": "fine_detail",
    "v": "viewpoint",
    "n": "none",
}


def _prompt_edit(default_axis: str, default_box, default_why: str):
    """Interactive override of axis / box / why_hard. Returns (axis, box, why)."""
    print(f"  edit axis [g/l/o/f/v/n] (current={default_axis}, blank=keep): ", end="", flush=True)
    raw = input().strip().lower()
    axis = default_axis if not raw else _AXIS_SHORTCUTS.get(raw[0], default_axis)

    print(f"  edit target_box (paste 'x1 y1 x2 y2', blank=keep, current={default_box}): ", end="", flush=True)
    raw = input().strip()
    if not raw:
        box = default_box
    else:
        parts = raw.replace(",", " ").split()
        if len(parts) != 4:
            print("    invalid; keeping default")
            box = default_box
        else:
            try:
                box = [int(float(x)) for x in parts]
            except ValueError:
                print("    invalid; keeping default")
                box = default_box

    print(f"  edit why_hard (blank=keep): ", end="", flush=True)
    raw = input().strip()
    why = raw if raw else default_why
    return axis, box, why


def _display(idx: int, total: int, axis: str, axis_count: int, rec: dict) -> None:
    vlm = rec["vlm_response"]
    ref = rec["reference_path"]
    scene = rec["scene_path"]
    print()
    print(f"Candidate {idx}/{total}, axis={axis}, kept so far for this axis: {axis_count}/{TARGET_PER_AXIS}")
    print(f"  reference: {_osc8(ref, _file_uri(ref))}")
    print(f"  scene:     {_osc8(scene, _file_uri(scene))}")
    print(f"  primary_axis : {vlm['primary_axis']}")
    print(f"  target_box   : {vlm['target_box_xyxy']}")
    print(f"  why_hard     : {vlm['why_hard']}")
    print(f"  confidence   : {vlm['confidence']:.2f}")


def review_loop(
    processed_jsonls: List[Path],
    stressdoor_jsonl: Path,
    state_path: Path,
) -> None:
    records: List[dict] = []
    seen: Set[str] = set()
    used_sources: List[Path] = []
    for jp in processed_jsonls:
        if not jp.exists():
            print(f"  note: {jp} does not exist; skipping")
            continue
        used_sources.append(jp)
        for r in load_processed(jp):
            k = _key(r["reference_path"], r["scene_path"])
            if k in seen:
                continue
            seen.add(k)
            records.append(r)
    print(f"merged {len(records)} unique records from "
          f"{[str(p) for p in used_sources]}")
    good = [r for r in records if r["vlm_response"].get("is_good_candidate") is True
            and r["vlm_response"].get("primary_axis") in VALID_AXES
            and r["vlm_response"].get("primary_axis") != "none"]
    good.sort(key=lambda r: float(r["vlm_response"]["confidence"]), reverse=True)

    state = load_review_state(state_path)
    reviewed: Set[str] = set(state.get("reviewed", []))
    counts = keeper_counts(stressdoor_jsonl)
    skipped_axes: Set[str] = set()

    print(f"loaded {len(good)} good candidates "
          f"(from {len(records)} processed); "
          f"already reviewed: {len(reviewed)}")
    print(f"current keepers: {counts} (target {TARGET_PER_AXIS}/axis)")

    queue = [(i, r) for i, r in enumerate(good, start=1)
             if _key(r["reference_path"], r["scene_path"]) not in reviewed]
    print(f"queue length after resume filter: {len(queue)}")

    for idx, rec in queue:
        axis = rec["vlm_response"]["primary_axis"]
        if axis in skipped_axes:
            continue
        if counts.get(axis, 0) >= TARGET_PER_AXIS:
            continue
        if sum(counts.values()) >= TOTAL_TARGET:
            print("\nTOTAL_TARGET reached; stopping.")
            break

        _display(idx, len(good), axis, counts.get(axis, 0), rec)
        print("  [k]eep / [r]eject / [e]dit / [s]kip-axis / [q]uit: ", end="", flush=True)
        cmd = (input().strip().lower() or "")[:1]

        key = _key(rec["reference_path"], rec["scene_path"])
        vlm = rec["vlm_response"]

        if cmd == "k":
            if vlm["target_box_xyxy"] is None:
                print("  cannot keep: target_box is null. Use [e]dit to provide one.")
                continue
            case = _build_case(axis, vlm["target_box_xyxy"], vlm["why_hard"], rec, counts)
            append_case(stressdoor_jsonl, case)
            counts[axis] = counts.get(axis, 0) + 1
            reviewed.add(key)
            state["reviewed"] = sorted(reviewed)
            save_review_state(state_path, state)
            print(f"  kept as {case['case_id']} ({counts[axis]}/{TARGET_PER_AXIS} on {axis})")
        elif cmd == "r":
            reviewed.add(key)
            state["reviewed"] = sorted(reviewed)
            save_review_state(state_path, state)
            print("  rejected")
        elif cmd == "e":
            new_axis, new_box, new_why = _prompt_edit(axis, vlm["target_box_xyxy"], vlm["why_hard"])
            if new_axis == "none" or new_box is None:
                print("  cannot keep edited entry: axis=none or box missing. Marking reviewed.")
                reviewed.add(key)
                state["reviewed"] = sorted(reviewed)
                save_review_state(state_path, state)
                continue
            if counts.get(new_axis, 0) >= TARGET_PER_AXIS:
                print(f"  axis {new_axis} already full; marking reviewed without keeping.")
                reviewed.add(key)
                state["reviewed"] = sorted(reviewed)
                save_review_state(state_path, state)
                continue
            case = _build_case(new_axis, new_box, new_why, rec, counts)
            append_case(stressdoor_jsonl, case)
            counts[new_axis] = counts.get(new_axis, 0) + 1
            reviewed.add(key)
            state["reviewed"] = sorted(reviewed)
            save_review_state(state_path, state)
            print(f"  kept as {case['case_id']} ({counts[new_axis]}/{TARGET_PER_AXIS} on {new_axis})")
        elif cmd == "s":
            skipped_axes.add(axis)
            print(f"  skipping remaining {axis} candidates this session")
        elif cmd == "q":
            print("  saving and quitting")
            break
        else:
            print("  unrecognised; treating as skip (no state change)")

    print()
    print(f"final keepers: {counts}")
    print(f"total kept: {sum(counts.values())} / {TOTAL_TARGET}")


def _build_case(axis: str, box, why: str, rec: dict, counts: Dict[str, int]) -> dict:
    """Assemble a StressDoorCase dict using the schema in our_code.benchmark.schema."""
    ref = rec["reference_path"]
    mask = derive_mask_path(ref)
    if not (REPO_ROOT / mask).exists():
        print(f"  warning: mask file does not exist on disk: {mask}")
    case_id = next_case_id(axis, counts)
    return {
        "case_id": case_id,
        "difficulty_axis": axis,
        "reference_object_path": ref,
        "reference_mask_path": mask,
        "scene_path": rec["scene_path"],
        "target_box": [int(v) for v in box],
        "shape_mask_path": None,
        "notes": why,
    }


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------


def print_stats(stressdoor_jsonl: Path, processed_jsonl: Path) -> None:
    counts = keeper_counts(stressdoor_jsonl)
    total = sum(counts.values())
    print(f"keepers per axis (target {TARGET_PER_AXIS} each):")
    for axis in (a for a in VALID_AXES if a != "none"):
        print(f"  {axis:<12} {counts.get(axis, 0):>3} / {TARGET_PER_AXIS}")
    print(f"  total        {total:>3} / {TOTAL_TARGET}")

    if processed_jsonl.exists():
        recs = load_processed(processed_jsonl)
        cost = total_cost(recs)
        n_good = sum(1 for r in recs if r["vlm_response"].get("is_good_candidate"))
        print()
        print(f"processed.jsonl: {len(recs)} records, {n_good} flagged good, "
              f"${cost:.4f} spent (ceiling ${COST_CEILING:.2f}).")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("process", help="run the VLM over candidates.csv")
    sp.add_argument("--csv", type=Path, default=CANDIDATES_CSV)
    sp.add_argument("--out", type=Path, default=PROCESSED_JSONL)

    sr = sub.add_parser("review", help="interactive accept/reject loop")
    sr.add_argument("--processed", type=Path, nargs="+",
                    default=[PROCESSED_JSONL, PROCESSED_OCCLUSION_JSONL])
    sr.add_argument("--stressdoor", type=Path, default=STRESSDOOR_JSONL)
    sr.add_argument("--state", type=Path, default=STATE_JSON)

    ss = sub.add_parser("stats", help="print keeper counts per axis")
    ss.add_argument("--stressdoor", type=Path, default=STRESSDOOR_JSONL)
    ss.add_argument("--processed", type=Path, default=PROCESSED_JSONL)

    sc = sub.add_parser("score-scenes", help="score scenes for occlusion potential (single-image)")
    sc.add_argument("--scenes", type=Path, required=True,
                    help="text file, one scene path (relative to repo root) per line")
    sc.add_argument("--out", type=Path, default=SCENE_SCORES_JSONL)

    return p


def main(argv: Optional[List[str]] = None) -> None:
    _seed_everything()
    args = _build_parser().parse_args(argv)
    if args.cmd == "process":
        process_all(args.csv, args.out)
    elif args.cmd == "review":
        review_loop(args.processed, args.stressdoor, args.state)
    elif args.cmd == "stats":
        print_stats(args.stressdoor, args.processed)
    elif args.cmd == "score-scenes":
        score_scenes(args.scenes, args.out)
    else:  # pragma: no cover — argparse enforces choices
        raise SystemExit(2)


if __name__ == "__main__":
    main()
