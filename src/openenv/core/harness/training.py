# SPDX-License-Identifier: BSD-3-Clause

"""Validated token capture shared by environment producers and trainers."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    model_validator,
    StrictFloat,
    StrictInt,
    TypeAdapter,
)


def _decode_token_key(key: Any) -> Any:
    # JSON object keys are strings. Accept the decimal spelling produced by JSON encoders.
    if isinstance(key, str):
        token_id = int(key)
        if str(token_id) != key:
            raise ValueError(f"invalid token id key {key!r}")
        return token_id
    return key


WireTopLogprobs = list[
    dict[Annotated[StrictInt, BeforeValidator(_decode_token_key)], StrictFloat]
]
_wire_top_logprobs = TypeAdapter(WireTopLogprobs | None)


class TrainingTurn(BaseModel):
    """One engine call. The required loss mask covers prompt plus completion.

    `per_token_top_logps` is set when the capture session asked for top log-probabilities. It holds
    one dict per completion token that maps the sampler's most likely token ids at that position to
    their log-probabilities.
    """

    model_config = ConfigDict(strict=True, extra="forbid")

    node_id: str = Field(min_length=1)
    prompt_token_ids: list[int]
    completion_token_ids: list[int]
    per_token_logps: list[float]
    # Left out of serialized output when unset, so traces without it still load in older releases.
    per_token_top_logps: list[dict[int, float]] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    loss_mask: list[int]
    request: dict[str, Any] = Field(default_factory=dict)
    response: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_capture(self) -> TrainingTurn:
        from .capture.validate import validate_training_turn

        validate_training_turn(
            self.prompt_token_ids,
            self.completion_token_ids,
            self.per_token_logps,
            self.loss_mask,
            top_logprobs=self.per_token_top_logps,
        )
        return self


class TrainingTrace(BaseModel):
    """Selected agent calls, each with an authoritative mask and unique identity.

    Zero-masked turns remain available for context and usage accounting. Task rewards
    come from the session's `verify()` method, independently of these masks.
    """

    model_config = ConfigDict(strict=True, extra="forbid")

    schema_version: Literal[1] = 1
    turns: list[TrainingTurn]

    @model_validator(mode="after")
    def unique_calls(self) -> TrainingTrace:
        ids = [turn.node_id for turn in self.turns]
        if len(set(ids)) != len(ids):
            raise ValueError("training trace contains duplicate node_ids")
        return self

    @classmethod
    def from_entries(cls, entries: list[dict[str, Any]]) -> TrainingTrace:
        """Adapt producer-selected entries without inferring tokens or masks."""
        return cls(
            turns=[
                TrainingTurn(
                    node_id=entry["metadata"]["node_id"],
                    prompt_token_ids=entry["prompt_token_ids"],
                    completion_token_ids=entry["completion_token_ids"],
                    per_token_logps=entry["per_token_logps"],
                    per_token_top_logps=_wire_top_logprobs.validate_python(
                        entry.get("per_token_top_logps")
                    ),
                    loss_mask=entry["loss_mask"],
                    request=entry.get("request", {}),
                    response=entry.get("response", {}),
                    metadata=entry.get("metadata", {}),
                )
                for entry in entries
            ]
        )

    def to_trace_entries(self) -> list[dict[str, Any]]:
        """Return diagnostic records for reward functions and trace viewers."""
        return [
            {
                **turn.model_dump(exclude={"node_id"}),
                "metadata": {**turn.metadata, "node_id": turn.node_id},
            }
            for turn in self.turns
        ]
