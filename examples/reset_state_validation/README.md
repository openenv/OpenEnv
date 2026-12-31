# Warehouse state after reset, an OpenEnv example

Illustrative companion to [OpenEnv #1806](https://github.com/openenv/OpenEnv/issues/1806). Uses the **published OpenEnv 0.16.0** Python interfaces directly, in process. No server, upstream checkout changes, credentials, training or network access at run time. Not an upstream integration or an evaluation dataset.

## Run

With Python 3.12 (the verification environment):

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export GRADIO_ANALYTICS_ENABLED=False HF_HUB_OFFLINE=1
python -m unittest -v
python warehouse.py
```

Only dependency installation uses the network. OpenEnv currently imports Gradio; the flags above disable Gradio analytics and Hugging Face Hub access. If an existing SOCKS proxy makes HTTPX require its optional adapter during import, install `socksio==1.0.0` in the same environment rather than changing proxy or TLS settings. A writable temporary directory is required for imports.

## Contract

- Reset selects a synthetic variant and deterministic seed. Inventory and reservation are separately typed objects returned by the public `state` property.
- The intended state represents zero available units and a waitlisted reservation. An available item whose reservation was released gives the same **DELAYED** preview. Missing and stale reservation variants exercise incomplete or inconsistent readback.
- The reference checker reads the public state and compares it against explicit expected subject, warehouse, revision and business values. It does not infer expectations from the response. Only intended state reaches the same preview via a guarded call.
- The acceptance tests also mutate an episode and verify reset restores business state and step count without affecting a second instance. No rubric, transport changes, or hidden grader API are added.
