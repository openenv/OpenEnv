---
version: "1.0"
metadata:
  author_name: OpenEnv
  category: file-operations
  difficulty: easy
  tags: [file-io]
agent:
  timeout_sec: 120
verifier:
  timeout_sec: 60
environment:
  build_timeout_sec: 300
  cpus: 1
  memory_mb: 512
  storage_mb: 1024
  allow_internet: false
---

## prompt

Write the JSON object `{"answer": 42}` to `/root/answer.json`.
