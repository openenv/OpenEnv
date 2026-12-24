---
document_version: "0.3"
verifier:
  default_strategy: script
  strategies:
    script:
      type: script
      command: ./test.sh
  outputs:
    reward_text: /logs/verifier/reward.txt
---

## role:reviewer

A passing trial leaves `{"answer": 42}` in `/root/answer.json`.
