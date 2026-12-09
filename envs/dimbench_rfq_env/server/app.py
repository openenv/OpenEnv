# SPDX-License-Identifier: BSD-3-Clause

"""FastAPI application for the DimBench-RFQ environment.

Environment variables:
    DIMBENCH_RFQ_SOURCE: Hugging Face dataset id or local directory
        (default `deep1024/dimbench-rfq`).
    DIMBENCH_RFQ_CONFIG: Dataset config (default `rfq2`).
    DIMBENCH_RFQ_SPLIT: Default split, `train`, `test` or `hard` (default `train`).
    MAX_CONCURRENT_ENVS: WebSocket sessions served at once (default 8).
"""

import os

from openenv.core.env_server.http_server import create_app

try:
    from ..models import DimBenchRfqAction, DimBenchRfqObservation, DimBenchRfqState
    from .dimbench_rfq_environment import DimBenchRfqEnvironment
except ImportError:
    from models import DimBenchRfqAction, DimBenchRfqObservation, DimBenchRfqState
    from server.dimbench_rfq_environment import DimBenchRfqEnvironment

# The class is passed rather than an instance so each session gets its own
# episode state. Loaded splits are shared across sessions and read-only.
app = create_app(
    DimBenchRfqEnvironment,
    DimBenchRfqAction,
    DimBenchRfqObservation,
    env_name="dimbench_rfq_env",
    state_cls=DimBenchRfqState,
    max_concurrent_envs=int(os.getenv("MAX_CONCURRENT_ENVS", "8")),
)


def main() -> None:
    """Run the server: `uv run --project . server [--host H] [--port P]`.

    The `server` console script calls `main()` with no arguments, so it reads
    its options from the command line itself.
    """
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
