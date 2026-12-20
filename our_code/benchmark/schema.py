"""StressDoor benchmark schema.

Defines the StressDoorCase dataclass and JSONL I/O helpers. Cases are
stored one-per-line as JSON so the file is easy to append, diff, and
hand-edit.

Paths in a case may be absolute or relative; relative paths are
resolved by the runner against the repository root.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from enum import Enum
from typing import List, Optional, Sequence, Tuple


class DifficultyAxis(str, Enum):
    """Stress-test difficulty axes the benchmark exercises.

    ``PLACEHOLDER`` is reserved for pipeline-validation entries that
    are not real StressDoor cases; real evaluation runs should never
    include this value.
    """

    GEOMETRIC = "geometric"
    LIGHTING = "lighting"
    OCCLUSION = "occlusion"
    FINE_DETAIL = "fine_detail"
    VIEWPOINT = "viewpoint"
    PLACEHOLDER = "placeholder"


@dataclass
class StressDoorCase:
    """A single subject-driven editing case.

    Fields
    ------
    case_id: stable identifier, used for output filenames and CSV keys.
    difficulty_axis: which failure mode this case is designed to probe.
    reference_object_path: RGB or RGBA reference image of the object.
    reference_mask_path: binary mask of the object in the reference.
    scene_path: background RGB scene.
    target_box: (x1, y1, x2, y2) placement box in scene coordinates.
    shape_mask_path: optional scene-sized binary mask that overrides
        the rectangular target_box mask (used when a non-rectangular
        placement shape is desired).
    notes: optional free-form notes (kept out of downstream computation).
    """

    case_id: str
    difficulty_axis: DifficultyAxis
    reference_object_path: str
    reference_mask_path: str
    scene_path: str
    target_box: Tuple[int, int, int, int]
    shape_mask_path: Optional[str] = None
    notes: Optional[str] = None

    def __post_init__(self) -> None:
        if isinstance(self.difficulty_axis, str) and not isinstance(
            self.difficulty_axis, DifficultyAxis
        ):
            self.difficulty_axis = DifficultyAxis(self.difficulty_axis)
        if isinstance(self.target_box, list):
            self.target_box = tuple(self.target_box)
        if len(self.target_box) != 4:
            raise ValueError(
                f"target_box must be length 4, got {self.target_box!r}"
            )
        self.target_box = tuple(int(v) for v in self.target_box)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["difficulty_axis"] = self.difficulty_axis.value
        d["target_box"] = list(self.target_box)
        return d


def load_jsonl(path: str) -> List[StressDoorCase]:
    """Load StressDoor cases from a JSONL file.

    Blank lines and lines starting with '#' are skipped.
    """
    cases: List[StressDoorCase] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{path}:{line_no}: invalid JSON ({exc})"
                ) from exc
            cases.append(StressDoorCase(**obj))
    return cases


def save_jsonl(cases: Sequence[StressDoorCase], path: str) -> None:
    """Write cases to a JSONL file, creating parent directories as needed."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for case in cases:
            fh.write(json.dumps(case.to_dict(), ensure_ascii=False) + "\n")
