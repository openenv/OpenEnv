# SPDX-License-Identifier: BSD-3-Clause

"""Client for the DimBench-RFQ environment."""

from typing import Any, Dict

from openenv.core import EnvClient
from openenv.core.client_types import StepResult

from .models import DimBenchRfqAction, DimBenchRfqObservation, DimBenchRfqState


class DimBenchRfqEnv(
    EnvClient[DimBenchRfqAction, DimBenchRfqObservation, DimBenchRfqState]
):
    """Client for a running DimBench-RFQ server.

    Examples:

    ```python
    import base64, io
    from PIL import Image

    with DimBenchRfqEnv(base_url="http://localhost:8000").sync() as env:
        result = env.reset(split="test", index=0)
        drawing = Image.open(io.BytesIO(base64.b64decode(result.observation.image_png_base64)))
        reply = my_model(drawing, result.observation.question)
        result = env.step(DimBenchRfqAction(response=reply))
        print(result.reward, result.observation.feedback)
    ```
    """

    def _step_payload(self, action: DimBenchRfqAction) -> Dict[str, Any]:
        return {"response": action.response}

    def _parse_result(
        self, payload: Dict[str, Any]
    ) -> StepResult[DimBenchRfqObservation]:
        # The server hoists reward and done onto the envelope, so they are read
        # from there. Unknown keys are dropped so a newer server stays readable.
        fields = DimBenchRfqObservation.model_fields
        data = {k: v for k, v in payload.get("observation", {}).items() if k in fields}
        data["done"] = payload.get("done", False)
        data["reward"] = payload.get("reward")
        observation = DimBenchRfqObservation(**data)
        return StepResult(
            observation=observation,
            reward=payload.get("reward"),
            done=payload.get("done", False),
        )

    def _parse_state(self, payload: Dict[str, Any]) -> DimBenchRfqState:
        fields = DimBenchRfqState.model_fields
        return DimBenchRfqState(**{k: v for k, v in payload.items() if k in fields})
