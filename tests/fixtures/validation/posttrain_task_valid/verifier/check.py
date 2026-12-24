import json
import sys

try:
    with open("/root/answer.json") as answer:
        correct = json.load(answer) == {"answer": 42}
except (OSError, ValueError):
    correct = False
sys.exit(0 if correct else 1)
