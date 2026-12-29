---
title: SQL Dedupe Environment Server
emoji: 🧹
colorFrom: blue
colorTo: green
sdk: docker
pinned: false
app_port: 8000
base_path: /web
tags:
  - openenv
---

# SQL Dedupe Environment

A tool-use environment for a real data-engineering chore: an online shop's SQLite database
has duplicate customer accounts because the signup form never normalised emails
(`Asha.3@gmail.com`, ` asha.3@gmail.com`, `ASHA.3@GMAIL.COM`). The agent explores the
database with SQL, merges the duplicates by written business rules, moves their orders and
addresses, adds a unique email index, and submits.

Every `reset(seed=...)` generates a fresh database (about 40 to 90 people, 25 to 60%
duplicated, NULL emails, orphan orders, messy whitespace), so answers can't be memorised.

## Quick start

```python
from sql_dedupe_env import SqlDedupeAction, SqlDedupeEnv

with SqlDedupeEnv(base_url="http://localhost:8000").sync() as env:
    obs = env.reset(seed=7).observation
    print(obs.task)  # the rules
    r = env.step(SqlDedupeAction(sql="SELECT id, email FROM users ORDER BY id LIMIT 5"))
    print(r.observation.columns, r.observation.rows)
    r = env.step(SqlDedupeAction(command="submit"))
    print(r.reward, r.observation.output)
```

Run the server locally with `uv run --project . server` or
`uvicorn server.app:app --port 8000`, or build the image with `openenv build`.

## Actions and observations

`SqlDedupeAction`
- `command`: `"sql"` (default) runs `sql`; `"submit"` ends the episode and grades it.
- `sql`: one statement (results shown, up to 50 rows) or a script of several statements.

`SqlDedupeObservation`
- `task` (on reset), `output`, `columns`, `rows`, `error`, `steps_left`, plus `done` and `reward`.

The episode ends on `submit` or after 40 steps (`SQL_DEDUPE_MAX_STEPS`); running out of
steps grades the database as it stands.

## Reward

The grader runs a reference migration on a pristine copy of the episode's database, which
the agent can't reach (`ATTACH`, `load_extension`, `readfile` and `writefile` are denied).

- Gates: `users` and `orders` must match the reference exactly, so lost orders or wrongly
  merged people score 0.
- Then the reward is the share of 3 checks that pass: addresses moved and de-duplicated,
  the unique index `users_email_unique` on `users(email)`, and `PRAGMA user_version = 2`.

Rewards are therefore 0, 1/3, 2/3 or 1. `metadata["checks"]` on the final observation
lists each check.

## Checks on the reward

`tests/envs/test_sql_dedupe_environment.py` (18 tests) checks that the reward means what it should:

| Policy | Reward on 5 seeds |
|---|---|
| Reference answer (`solution.sql`) | 1.0 on every seed |
| Do nothing and submit | 0 |
| Forget to strip whitespace | 0 |
| Delete duplicates without moving their orders | 0 |
| Keep the newest account instead of the oldest | 0 |
| Skip the address clean-up | 0.667 |
| Forget the version bump | 0.667 |
| Replay another seed's final state as literal SQL | 0 |

It also checks that `ATTACH` of the reference copy is refused, that the same seed gives the
same database, and that the step budget ends the episode.

```bash
PYTHONPATH=src:envs uv run pytest tests/envs/test_sql_dedupe_environment.py -v
```

## Files

```
sql_dedupe_env/
├── models.py                 # SqlDedupeAction, SqlDedupeObservation
├── client.py                 # SqlDedupeEnv client
├── solution.sql              # reference policy (reaches reward 1.0)
├── openenv.yaml
├── pyproject.toml
└── server/
    ├── app.py                # FastAPI app (create_app)
    ├── sql_dedupe_environment.py
    ├── data_gen.py           # seeded messy-database generator
    ├── grader.py             # reference migration + grading
    ├── requirements.txt
    └── Dockerfile
```
