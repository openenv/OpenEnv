"""A synthetic OpenEnv reset/state example. No network or external inputs."""

from typing import Any, Literal
from uuid import uuid4

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import Action, Observation, ResetRequest, State
from pydantic import BaseModel, ConfigDict, Field

Variant = Literal["intended", "wrong", "missing", "stale"]
SUBJECT = "synthetic-order-301"
WAREHOUSE = "west"


class WarehouseReset(ResetRequest):
    model_config = ConfigDict(extra="forbid")
    variant: Variant = "intended"


class WarehouseAction(Action):
    kind: Literal["preview", "replenish"]


class WarehouseObservation(Observation):
    status: Literal["DELAYED", "READY"]


class Inventory(BaseModel):
    model_config = ConfigDict(frozen=True)
    subject: str
    warehouse: str
    revision: int = Field(ge=0, strict=True)
    available: int = Field(ge=0, strict=True)


class Reservation(BaseModel):
    model_config = ConfigDict(frozen=True)
    subject: str
    warehouse: str
    revision: int = Field(ge=0, strict=True)
    status: Literal["WAITLISTED", "RELEASED", "ALLOCATED"]


class WarehouseState(State):
    inventory: Inventory
    reservation: Reservation | None


class Warehouse(Environment[WarehouseAction, WarehouseObservation, WarehouseState]):
    def __init__(self) -> None:
        super().__init__()
        self._current: WarehouseState | None = None

    def reset(
        self,
        seed: int | None = None,
        episode_id: str | None = None,
        *,
        variant: Variant = "intended",
        **kwargs: Any,
    ) -> WarehouseObservation:
        request = WarehouseReset(
            seed=seed, episode_id=episode_id, variant=variant, **kwargs
        )
        revision = 4 + (request.seed or 0) % 3
        # Separate toy records. The verifier below sees public state only.
        inventory = Inventory(
            subject=SUBJECT,
            warehouse=WAREHOUSE,
            revision=revision,
            available=1 if request.variant == "wrong" else 0,
        )
        reservation = (
            None
            if request.variant == "missing"
            else Reservation(
                subject=SUBJECT,
                warehouse=WAREHOUSE,
                revision=revision - 1 if request.variant == "stale" else revision,
                status="RELEASED" if request.variant == "wrong" else "WAITLISTED",
            )
        )
        self._current = WarehouseState(
            episode_id=request.episode_id
            if request.episode_id is not None
            else str(uuid4()),
            step_count=0,
            inventory=inventory,
            reservation=reservation,
        )
        return self._preview()

    @property
    def state(self) -> WarehouseState:
        if self._current is None:
            raise RuntimeError("reset before reading warehouse state")
        return self._current.model_copy(deep=True)

    def step(
        self,
        action: WarehouseAction,
        timeout_s: float | None = None,
        **kwargs: Any,
    ) -> WarehouseObservation:
        current = self.state
        if action.kind == "replenish":
            i = current.inventory
            current.inventory = Inventory(
                subject=i.subject,
                warehouse=i.warehouse,
                revision=i.revision,
                available=i.available + 1,
            )
            current.reservation = Reservation(
                subject=i.subject,
                warehouse=i.warehouse,
                revision=i.revision,
                status="ALLOCATED",
            )
        current.step_count += 1
        self._current = current
        return self._preview()

    def _preview(self) -> WarehouseObservation:
        current = self.state
        ready = (
            current.inventory.available > 0
            and current.reservation is not None
            and current.reservation.status == "ALLOCATED"
        )
        return WarehouseObservation(status="READY" if ready else "DELAYED")


def mismatches(
    snapshot: WarehouseState, *, subject: str, warehouse: str, revision: int
) -> tuple[str, ...]:
    """Read-only reference checker; expectations are supplied independently."""
    inventory, reservation = snapshot.inventory, snapshot.reservation
    checks = {
        "inventory.subject": inventory.subject == subject,
        "inventory.warehouse": inventory.warehouse == warehouse,
        "inventory.revision": inventory.revision == revision,
        "inventory.available": inventory.available == 0,
        "reservation.present": reservation is not None,
    }
    if reservation is not None:
        checks.update(
            {
                "reservation.subject": reservation.subject == subject,
                "reservation.warehouse": reservation.warehouse == warehouse,
                "reservation.revision": reservation.revision == revision,
                "reservation.status": reservation.status == "WAITLISTED",
            }
        )
    return tuple(field for field, ok in checks.items() if not ok)


def demo() -> None:
    env = Warehouse()
    for variant in ("intended", "wrong", "missing", "stale"):
        preview = env.reset(seed=1, episode_id=f"demo-{variant}", variant=variant)
        gaps = mismatches(env.state, subject=SUBJECT, warehouse=WAREHOUSE, revision=5)
        decision = (
            "BLOCKED" if gaps else env.step(WarehouseAction(kind="preview")).status
        )
        print(
            f"{variant:8} plain={preview.status:7} guarded={decision:7} "
            + ", ".join(gaps)
        )


if __name__ == "__main__":
    demo()
