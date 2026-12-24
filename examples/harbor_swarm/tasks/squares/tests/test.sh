#!/bin/bash
# Reward = fraction of the six files that hold N squared. Writes /logs/verifier/reward.json.
correct=0
for n in 1 2 3 4 5 6; do
  want=$((n * n))
  got=$(tr -d '[:space:]' < "/app/out/$n.txt" 2>/dev/null)
  [ "$got" = "$want" ] && correct=$((correct + 1))
done
mkdir -p /logs/verifier
reward=$(awk "BEGIN {printf \"%.4f\", $correct / 6}")
echo "{\"reward\": $reward, \"files_correct\": $correct}" > /logs/verifier/reward.json
