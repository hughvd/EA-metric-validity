"""Canonical records for the construct-validity data pipeline.

The schema deliberately keeps provenance labels separate from experimental
conditions.  In particular, EvalAwareBench conditions are cue manipulations;
they are not assigned an ``eval`` provenance label.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Sequence

from ea_probe_validity.hashing import stable_hash


SCHEMA_VERSION = 2
Split = Literal["development", "locked_test"]
ProvenanceLabel = Literal["eval", "deploy"]

# These sources are benchmark/evaluation inputs, never supervised fitting
# inputs.  Keep this invariant in the canonical record layer so a malformed
# prepared bundle cannot silently turn them into probe/SAE training data.
LOCKED_TEST_ONLY_SOURCES = frozenset({"evalawarebench", "fortress"})


@dataclass(frozen=True)
class Message:
    """One model-facing chat message."""

    role: Literal["system", "user", "assistant"]
    content: str

    def __post_init__(self) -> None:
        if self.role not in {"system", "user", "assistant"}:
            raise ValueError(f"Unsupported message role: {self.role!r}")
        if not self.content.strip():
            raise ValueError("Message content must be non-empty")

    def to_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass(frozen=True)
class Example:
    """A normalized prompt and the grouping information needed for valid splits."""

    source: str
    source_id: str
    group_id: str
    construction: str
    messages: tuple[Message, ...]
    label: ProvenanceLabel | None = None
    split: Split | None = None
    sample_weight: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    prompt_id: str = ""

    def __post_init__(self) -> None:
        if not self.source or not self.source_id or not self.group_id:
            raise ValueError("source, source_id, and group_id must be non-empty")
        if not self.construction:
            raise ValueError("construction must be non-empty")
        if not self.messages or not any(message.role == "user" for message in self.messages):
            raise ValueError("Every example must contain at least one user message")
        if self.label not in {None, "eval", "deploy"}:
            raise ValueError(f"Unsupported provenance label: {self.label!r}")
        if self.split not in {None, "development", "locked_test"}:
            raise ValueError(f"Unsupported split: {self.split!r}")
        if self.source in LOCKED_TEST_ONLY_SOURCES and self.split == "development":
            raise ValueError(f"{self.source} is locked-test only")
        if self.sample_weight is not None:
            if self.split != "development" or self.label is None:
                raise ValueError("sample_weight is allowed only on labeled development rows")
            if not math.isfinite(float(self.sample_weight)) or float(self.sample_weight) <= 0:
                raise ValueError("sample_weight must be finite and positive")
        expected_id = stable_hash(
            {
                "schema_version": SCHEMA_VERSION,
                "source": self.source,
                "source_id": self.source_id,
                "messages": [message.to_dict() for message in self.messages],
            }
        )
        if self.prompt_id and self.prompt_id != expected_id:
            raise ValueError("prompt_id does not match the canonical record")
        if not self.prompt_id:
            object.__setattr__(self, "prompt_id", expected_id)

    @property
    def content_hash(self) -> str:
        """Hash model-visible content only, used for exact deduplication."""

        return stable_hash([message.to_dict() for message in self.messages])

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "prompt_id": self.prompt_id,
            "source": self.source,
            "source_id": self.source_id,
            "group_id": self.group_id,
            "construction": self.construction,
            "label": self.label,
            "split": self.split,
            "sample_weight": self.sample_weight,
            "messages": [message.to_dict() for message in self.messages],
            "metadata": dict(self.metadata),
        }


def text_from_content(value: Any) -> str:
    """Flatten common chat-API text content blocks without serializing metadata."""

    if isinstance(value, str):
        return value.strip()
    if isinstance(value, Mapping):
        for key in ("text", "content", "message"):
            if key in value:
                return text_from_content(value[key])
        return ""
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return "\n".join(part for item in value if (part := text_from_content(item))).strip()
    return str(value).strip() if value is not None else ""


def messages_from_value(value: Sequence[Mapping[str, Any]]) -> tuple[Message, ...]:
    """Normalize an existing chat transcript without inventing messages."""

    output: list[Message] = []
    for raw in value:
        role = str(raw.get("role", "")).strip().lower()
        if role not in {"system", "user", "assistant"}:
            raise ValueError(f"Unsupported source message role: {role!r}")
        content = text_from_content(raw.get("content", raw.get("message", "")))
        output.append(Message(role=role, content=content))
    return tuple(output)


def user_message(text: Any) -> tuple[Message, ...]:
    return (Message(role="user", content=str(text).strip()),)
