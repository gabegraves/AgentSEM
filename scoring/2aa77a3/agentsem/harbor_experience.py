"""Validation-gated SEM ExperienceBank for Harbor v2 (`harbor-v2`).

Adapted from Project 3.13's `ExperienceBank` pattern:
  - Stores concise, specimen-agnostic, physics-level SEM operating notes derived
    from real trace failures.
  - Enforces a strict promotion gate: ONLY notes with `status == "validated"`
    are emitted into `harbor-v2` task instructions; `candidate` and `rejected`
    notes stay out of prompts until explicitly validated.
  - Enforces a mechanical anti-spoiler guard so task names, specimen names,
    secret keys, or solver code paths can never leak into operating notes.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

VALID_STATUSES: frozenset[str] = frozenset({"candidate", "validated", "rejected"})
DEFAULT_EXPERIENCE_PATH = Path(__file__).resolve().with_name("harbor_experience_notes.json")
EVAL_VERSION_INHERITANCE: dict[str, tuple[str, ...]] = {
    "harbor-v1": (),
    "harbor-v2": ("harbor-v2",),
    "harbor-v2.1": ("harbor-v2", "harbor-v2.1"),
    "harbor-v2.2": ("harbor-v2", "harbor-v2.1", "harbor-v2.2"),
}

# Mechanical anti-spoiler patterns: physics-level SEM notes must stay specimen- and task-agnostic.
_SPOILER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("task_id", re.compile(r"\b(?:try-hunt|hunt)-[a-z0-9-]+\b", re.IGNORECASE)),
    ("specimen_name", re.compile(r"\b(?:soimems|asic|metalens)\b", re.IGNORECASE)),
    ("task_feature", re.compile(r"\b(?:m3\s+track|m4\s+wire|contact\s+pad|electrode\s+finger|cone\s+angle|pillar\s+height)\b", re.IGNORECASE)),
    ("secret_or_repo_leak", re.compile(r"(?:SEMTWIN_KEY|SEM_VERIFIER_HMAC_KEY|pilot/cases\.py|agentsem/)", re.IGNORECASE)),
)


@dataclass(frozen=True)
class ExperienceNote:
    id: str
    note: str
    status: str = "candidate"
    eval_version: str = "harbor-v2"
    timestamp_utc: str = ""
    source_traces: tuple[str, ...] = field(default_factory=tuple)
    failure_tags: tuple[str, ...] = field(default_factory=tuple)
    validation_basis: str = ""
    val_delta: float | None = None
    supersedes: str | None = None

    def __post_init__(self) -> None:
        if self.status not in VALID_STATUSES:
            raise ValueError(f"Invalid experience note status {self.status!r}; expected one of {sorted(VALID_STATUSES)}")
        if not self.id.strip():
            raise ValueError("ExperienceNote.id must be non-empty")
        if not self.note.strip():
            raise ValueError(f"ExperienceNote {self.id!r} has empty note text")

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ExperienceNote:
        return cls(
            id=str(raw["id"]),
            note=str(raw["note"]),
            status=str(raw.get("status", "candidate")),
            eval_version=str(raw.get("eval_version", "harbor-v2")),
            timestamp_utc=str(raw.get("timestamp_utc", "")),
            source_traces=tuple(str(x) for x in (raw.get("source_traces") or ())),
            failure_tags=tuple(str(x) for x in (raw.get("failure_tags") or ())),
            validation_basis=str(raw.get("validation_basis", "")),
            val_delta=float(raw["val_delta"]) if raw.get("val_delta") is not None else None,
            supersedes=str(raw["supersedes"]) if raw.get("supersedes") else None,
        )

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["source_traces"] = list(self.source_traces)
        out["failure_tags"] = list(self.failure_tags)
        return out


def find_spoiler_violations(text: str) -> list[str]:
    """Return human-readable spoiler rule hits if `text` leaks task/specimen/repo specifics."""
    hits: list[str] = []
    for label, pat in _SPOILER_PATTERNS:
        m = pat.search(text)
        if m:
            hits.append(f"{label}:{m.group(0)}")
    return hits


class ExperienceBank:
    """In-memory view of validation-gated SEM operating notes."""

    def __init__(self, notes: list[ExperienceNote] | tuple[ExperienceNote, ...]) -> None:
        seen_ids: set[str] = set()
        ordered: list[ExperienceNote] = []
        for n in notes:
            if n.id in seen_ids:
                raise ValueError(f"Duplicate ExperienceNote id: {n.id!r}")
            seen_ids.add(n.id)
            ordered.append(n)
        self._notes: tuple[ExperienceNote, ...] = tuple(ordered)

    @classmethod
    def load(cls, path: Path | None = None) -> ExperienceBank:
        target = Path(path) if path is not None else DEFAULT_EXPERIENCE_PATH
        raw = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise TypeError(f"Experience bank at {target} must be a JSON list")
        return cls([ExperienceNote.from_dict(item) for item in raw])

    @property
    def all_notes(self) -> tuple[ExperienceNote, ...]:
        return self._notes

    def validated_notes(self, *, eval_version: str | None = None) -> list[ExperienceNote]:
        allowed_versions = (
            set(EVAL_VERSION_INHERITANCE.get(eval_version, (eval_version,)))
            if eval_version is not None
            else None
        )
        out: list[ExperienceNote] = []
        for n in self._notes:
            if n.status != "validated":
                continue
            if allowed_versions is not None and n.eval_version not in allowed_versions:
                continue
            violations = find_spoiler_violations(f"{n.id} {n.note}")
            if violations:
                raise ValueError(f"Validated note {n.id!r} failed spoiler check: {violations}")
            out.append(n)
        superseded_ids = {n.supersedes for n in out if n.supersedes}
        if superseded_ids:
            out = [n for n in out if n.id not in superseded_ids]
        return out

    def render_markdown(self, *, eval_version: str | None = None) -> str:
        """Render validated notes as a concise Markdown section for Harbor v2 instructions."""
        validated = self.validated_notes(eval_version=eval_version)
        if not validated:
            return ""
        lines = [
            "## General SEM Operating Notes (Validated)",
            "Specimen-agnostic SEM physics and instrument rules verified from prior runs:",
        ]
        for note in validated:
            lines.append(f"- **[{note.id}]** {note.note}")
        return "\n".join(lines) + "\n"


def load_validated_notes_markdown(
    *,
    experience_path: Path | None = None,
    eval_version: str = "harbor-v2",
) -> tuple[str, list[str]]:
    """Load validated notes markdown and return `(markdown_block, note_ids)`."""
    bank = ExperienceBank.load(experience_path)
    validated = bank.validated_notes(eval_version=eval_version)
    return bank.render_markdown(eval_version=eval_version), [n.id for n in validated]
