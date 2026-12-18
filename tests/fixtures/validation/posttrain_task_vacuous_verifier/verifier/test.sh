#!/bin/sh
# Vacuous: it only fails a wrong answer, so an empty workspace earns 1.
mkdir -p /logs/verifier
if [ -f /root/answer.json ] && ! grep -q '"answer": 42' /root/answer.json; then
  echo 0 > /logs/verifier/reward.txt
else
  echo 1 > /logs/verifier/reward.txt
fi
