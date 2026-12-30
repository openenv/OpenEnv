#!/bin/sh
# Reward 1 when /root/answer.json holds {"answer": 42}, else 0.
mkdir -p /logs/verifier
if python3 "$TEST_DIR/check.py"; then
  echo 1 > /logs/verifier/reward.txt
else
  echo 0 > /logs/verifier/reward.txt
fi
