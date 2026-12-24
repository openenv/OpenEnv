---
version: "1.0"
metadata:
  category: file-operations
agent:
  timeout: 120
verifer:
  timeout_sec: 60
environment:
  cpus: 1
  memory_mb: 512
---

## prompt

Write the JSON object `{"answer": 42}` to `/root/answer.json`.
