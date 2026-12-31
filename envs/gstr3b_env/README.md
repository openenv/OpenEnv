---
title: GSTR-3B Environment Server
emoji: 🧾
colorFrom: green
colorTo: gray
sdk: docker
pinned: false
app_port: 8000
base_path: /web
tags:
  - openenv
---

# GSTR-3B Environment

An agent files GSTR-3B, India's monthly GST return, for a generated small business. It reads the month's sale and purchase invoices and the credit ledger through MCP tools, then submits the return once. A deterministic solver computes the correct return, so the reward scores the filed fields, not the steps taken to reach them.

The task logic comes from [gst-env](https://github.com/akshit9162/gst-env-core), where open-weight models were evaluated on it.

## Overview

Each episode is one month. Months are generated from a seed and a difficulty, so the same pair always gives the same month and no dataset is downloaded.

| Difficulty | Sales | Purchases | What it adds |
|---|---|---|---|
| `easy` | 3 to 5 | 2 to 4 | Intra-state sales only |
| `medium` | 6 to 10 | 4 to 7 | Inter-state sales (IGST) and nil-rated supplies |
| `hard` | 10 to 18 | 8 to 14 | Blocked input credit, reverse charge, and a credit ledger balance to set off under Rule 88A |

**Reward**: the weighted share of the 13 return fields filed correctly, within ₹1. `total_cash_payable` carries weight 5 and each other field weight 1. Fields whose correct value is zero can only lower the reward, so an all-zero return does not score well on easy months. `passed` in the final observation is true only when every field is right.

## Quick Start

### Using Docker

```bash
# Build the image (from the OpenEnv repo root)
docker build -t gstr3b-env:latest -f envs/gstr3b_env/server/Dockerfile envs/gstr3b_env

# Run the server
docker run -p 8000:8000 gstr3b-env:latest
```

### Local Development

```bash
PYTHONPATH=src:envs uv run uvicorn gstr3b_env.server.app:app --port 8000
```

### Using the Client

The client uses the MCP protocol and is async by default:

```python
import asyncio
from envs.gstr3b_env import GSTR3BEnv, CallToolAction


async def main():
    async with GSTR3BEnv(base_url="http://localhost:8000") as env:
        result = await env.reset(seed=7, difficulty="hard")
        print(result.observation.metadata["instructions"])

        sales = await env.call_tool("list_invoices", kind="sale")
        invoice = await env.call_tool("get_invoice", invoice_id=sales["invoice_ids"][0])
        ledger = await env.call_tool("get_credit_ledger")

        # Submit through step() to read the reward
        step = await env.step(
            CallToolAction(
                tool_name="submit_return",
                arguments={
                    "gstr3b": {"outward_taxable_value": 0, "total_cash_payable": 0}
                },
            )
        )
        print(step.reward, step.observation.metadata["fields"])


asyncio.run(main())
```

## Available Tools

| Tool | Description | Arguments |
|------|-------------|-----------|
| `list_invoices` | Invoice IDs of one kind, 10 per page | `kind: "sale" \| "purchase"`, `page: int = 1` |
| `get_invoice` | Full details of one invoice | `invoice_id: str` |
| `get_credit_ledger` | Credit ledger balance brought forward | none |
| `describe_category` | What a purchase category code means | `category: str` |
| `submit_return` | Submit the return (ends the episode) | `gstr3b: dict` |

`submit_return` takes `outward_taxable_value`, `nil_exempt_value`, `outward_tax{igst,cgst,sgst}`, `rcm_tax{igst,cgst,sgst}`, `itc_available{igst,cgst,sgst}`, `blocked_itc` and `total_cash_payable`, all in whole rupees.

Once the episode has ended (a return was submitted or `GSTR3B_MAX_STEPS` was reached), further `step()` calls return the final observation again until the next `reset()`.

## Reset Options

| Argument | Default | Description |
|----------|---------|-------------|
| `seed` | random | The same seed and difficulty always give the same month |
| `difficulty` | `GSTR3B_DIFFICULTY` | `easy`, `medium` or `hard` |

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `GSTR3B_DIFFICULTY` | `medium` | Difficulty for resets that don't name one |
| `GSTR3B_MAX_STEPS` | `100` | Tool calls allowed per episode |

## Tests

```bash
PYTHONPATH=src:envs uv run pytest tests/envs/test_gstr3b_environment.py -v
```

The tests rebuild each month from the tools alone and check that the solver's return for it earns reward 1.0, so every field the grader needs is reachable through the tools.
