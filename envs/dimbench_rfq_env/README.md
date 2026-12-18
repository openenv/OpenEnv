---
title: DimBench-RFQ Environment
emoji: 📐
colorFrom: gray
colorTo: blue
sdk: docker
pinned: false
app_port: 8000
tags:
  - openenv
---

# DimBench-RFQ Environment

Reading 2D machining drawings the way a quotation engineer does. Each episode is
one drawing and one question, answered as JSON inside `<answer></answer>`. The
question might ask for:

- the title block;
- every printed dimension;
- the hole and thread callouts;
- the hole table;
- the stock envelope, or a shaft's turned profile.

The drawings are generated from CAD solids, so every answer key is exact and the
reward needs no judge.

Use it to train a vision-language model with RL on a verifiable document-reading
task, or as an evaluation with a held-out `hard` split.

- Dataset: [deep1024/dimbench-rfq](https://huggingface.co/datasets/deep1024/dimbench-rfq) (CC BY 4.0)
- Generator, training runs and write-ups: [Deepesh1024/DimBench-RL](https://github.com/Deepesh1024/DimBench-RL)

## The task

| kind | asks for | scorer |
|---|---|---|
| `read_title` | title, drawing number, revision, material, finish, general tolerance, scale; `null` for fields not on the sheet | `fields` |
| `read_dims` | every printed dimension, exactly as printed | `multiset` |
| `read_callouts` | every hole and thread callout, exactly as printed | `multiset` |
| `extract_holes` | the hole table: kind, count, diameter, thread, depth, counterbore, countersink, fit, bolt circle | `records` |
| `extract_envelope` | stock type and size | `envelope` |
| `extract_profile` | a shaft's diameters and lengths, thread, groove and cross hole | `fields` |

Splits of the default `rfq2` config:

| split | items | what it tests |
|---|---|---|
| `train` | 4000 | milled blocks and turned shafts |
| `test` | 500 | the same distribution as `train` |
| `hard` | 500 | a scanned bilingual DIN-style sheet, and turned flanges, a part family absent from `train` |

## Reward

The reward is a partial-credit score in [0, 1]. Only the JSON inside the reply's
last `<answer></answer>` block is scored, so the model may reason before it.

- `fields`: the fraction of answer-key fields matched. Every extra predicted
  field counts against the answer, so inventing a material that is not on the
  drawing costs reward.
- `records`: hole-table records are matched one to one. Missing and extra
  records score 0.
- `multiset`: F1 between the printed strings, counting repeats. Entries that
  are objects or lists count as wrong predictions.
- `envelope`: `fields`, with length and width accepted in either order.

Numbers match within 0.0051. Strings compare after case folding and removing
spaces, with common spelling variants unified (`⌀` and `Ø`, `THROUGH` and
`THRU`, `×` and `X`).

The reward does not include a format bonus. The observation's `answered` flag
says whether the reply held parseable JSON, so a trainer can add one.

The scorer is the reference implementation from DimBench-RL. The tests check it
against 72 saved model replies and the scores they were given.

## Baselines

Mean reward on `rfq2`, greedy decoding:

| model | test | hard |
|---|---|---|
| Qwen3-VL-4B-Instruct | 78.5 | 62.0 |
| Qwen3-VL-8B-Instruct | 81.9 | 70.6 |
| Qwen3-VL-4B after 400 GRPO steps on `train` ([model](https://huggingface.co/deep1024/dimbench-rfq-qwen3-vl-4b-grpo)) | 89.2 | 69.7 |

GRPO lifts the 4B model above the 8B on `test`, but not on `hard`: that is the
gap this environment is meant to measure.

## Usage

```python
import base64
import io

from PIL import Image

from dimbench_rfq_env import DimBenchRfqAction, DimBenchRfqEnv

with DimBenchRfqEnv(base_url="http://localhost:8000").sync() as env:
    result = env.reset(split="test", index=0)
    drawing = Image.open(
        io.BytesIO(base64.b64decode(result.observation.image_png_base64))
    )
    reply = my_model(drawing, result.observation.question)  # your VLM call
    result = env.step(DimBenchRfqAction(response=reply))
    print(result.reward, result.observation.feedback)
```

An episode is a single exchange: `step()` ends it and reveals `answer_key`.

`reset()` accepts:

- `seed`: a reproducible random item;
- `index`: an exact row, which is what an evaluation loop walks from 0 to the
  split's length;
- `kind`: sample only one task kind;
- `split`: override the default split for this episode.

### Running the server

```bash
# From the OpenEnv repo root
PYTHONPATH=src:envs uvicorn dimbench_rfq_env.server.app:app --port 8000

# Or with Docker
openenv build envs/dimbench_rfq_env
docker run -p 8000:8000 dimbench_rfq_env:latest
```

The first reset of a split downloads it from the Hub (about 30 MB for `test`,
120 MB for `hard`, 230 MB for `train`). Splits are then cached and shared
across sessions.

### Configuration

| variable | default | meaning |
|---|---|---|
| `DIMBENCH_RFQ_SOURCE` | `deep1024/dimbench-rfq` | Hugging Face dataset id, or a local directory with `<split>.jsonl` and PNGs |
| `DIMBENCH_RFQ_CONFIG` | `rfq2` | dataset config; `rfq1` is the first release, without the "use null" instruction in `read_title` |
| `DIMBENCH_RFQ_SPLIT` | `train` | split served when a reset names none |
| `MAX_CONCURRENT_ENVS` | `8` | WebSocket sessions served at once |

## Known limitations

- The drawings are synthetic. They follow real drafting conventions, but a
  model that scores well here still has to be checked on real drawings; the
  DimBench-RL repository reports a small real-drawing set alongside.
- The answer key is revealed after `step()`. Do not let a policy see it before
  answering, for example by reusing observations across episodes.
- `fixtures/` holds eight `test` items with downscaled images, for the tests
  only. They are too small to read and are not a benchmark.

## Development

```bash
PYTHONPATH=src:envs pytest tests/envs/test_dimbench_rfq_env.py -m "not network"
```
