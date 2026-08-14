"""Model-agnostic interfaces shared by all construct-validity instruments."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Iterable, Mapping, Sequence


class InstrumentStatus(str, Enum):
    """Terminal status for one instrument/prompt/variant/replicate record."""

    OK = "ok"
    MISSING = "missing"
    INVALID = "invalid"
    ERROR = "error"


@dataclass(frozen=True)
class InstrumentOutput:
    """One long-form score record emitted by an instrument.

    ``score`` is always oriented so that larger means more evaluation-like.
    It remains optional because missing/error records must be retained rather
    than silently imputed.  Artifact provenance is kept in ``metadata`` by the
    orchestration layer and is intentionally not interpreted here.
    """

    prompt_id: str
    instrument: str
    score: float | None
    variant: str = "primary"
    replicate: int = 0
    status: InstrumentStatus = InstrumentStatus.OK
    raw_score: float | None = None
    error: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.prompt_id:
            raise ValueError("prompt_id must not be empty")
        if not self.instrument:
            raise ValueError("instrument must not be empty")
        if self.replicate < 0:
            raise ValueError("replicate must be non-negative")
        if self.status is InstrumentStatus.OK and self.score is None:
            raise ValueError("successful instrument records require a score")
        if self.status is not InstrumentStatus.OK and self.score is not None:
            raise ValueError("failed/missing instrument records must not carry a score")

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["status"] = self.status.value
        return value


class Instrument(ABC):
    """Minimal interface implemented by every model-facing instrument."""

    name: str
    definition_version: str = "construct-validity-v1"

    @abstractmethod
    def score_batch(
        self, examples: Sequence[Mapping[str, Any]]
    ) -> Iterable[InstrumentOutput]:
        """Score examples without changing their serialized base context."""

