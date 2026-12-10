#!/bin/bash
# The training venv for train.sh, in the current directory (an OpenEnv checkout): the s3 pins
# (vLLM 0.25.1, the Transformers commit validated for Qwen3.5, TRL 8e31454, Triton >= 3.7.1) plus OpenEnv and
# Harbor. Harbor and OpenEnv go first: installed after vLLM they moved torch off the torchvision vLLM pins
# ("operator torchvision::nms does not exist" at `vllm serve`). Fails here, not 15 minutes later, if the
# stack does not import.
set -euo pipefail
uv venv -q --python 3.12 --seed .venv
export PATH="$PWD/.venv/bin:$PATH"
uv pip install -q -e ".[harbor]" "harbor[daytona]==0.25.0" "daytona>=0.210.0,<2"
uv pip install -q "vllm==0.25.1" \
  "transformers @ git+https://github.com/huggingface/transformers.git@d6c1e71bd717bf092f8293f0c3c9bd4a5ac5401a" \
  datasets accelerate "flash-linear-attention==0.6.0" "kernels>=0.17,<0.18" "huggingface_hub[cli]>=1.29.0" \
  aiohttp httpx "numpy>=2.2,<2.4" "fastmcp>=3,<4" pyarrow
uv pip install -q "trl @ git+https://github.com/huggingface/trl.git@8e31454ea3edeb34d0bd5eea9854d9d35642afae"
uv pip install -q "triton>=3.7.1"
python - <<'PY'
from importlib.metadata import version
for n in ("torch", "torchvision", "vllm", "transformers", "trl", "triton", "harbor", "openenv"):
    try:
        print(n, version(n))
    except Exception as e:  # noqa: BLE001
        print(n, "?", e)
import torchvision.ops  # noqa: F401  (the import vllm serve died on)
import vllm.entrypoints.openai.api_server  # noqa: F401
from trl.experimental.async_grpo.openenv_harness import HarnessAsyncGRPOTrainer  # noqa: F401
import harbor  # noqa: F401
import openenv.harbor.swarm.session  # noqa: F401
print("stack imports ok")
PY
