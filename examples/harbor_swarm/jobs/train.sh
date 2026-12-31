#!/bin/bash
# HF Job entry for train.py: vLLM on GPU 0 (weights pushed from the trainer over NCCL), the trainer on the other
# GPUs, team sandboxes on HF Sandbox or Daytona (members run here, host-side; sandboxes never call back into the Job).
# Args after the job name go to train.py; `--tasks toy` generates the split-files tasks. Outputs sync to
# hf://buckets/$OUT_BUCKET/harbor-swarm/<name>/.
set -euo pipefail
NAME=$1; shift
OUT=/workspace/out/$NAME
mkdir -p "$OUT"
cp -r /src/OpenEnv /workspace/OpenEnv
cd /workspace/OpenEnv
bash examples/harbor_swarm/jobs/install.sh 2>&1 | tee "$OUT/install.log" | tail -15
export PATH="$PWD/.venv/bin:$PATH"

args=(); model=""; prev=""
for x in "$@"; do
  if [ "$prev" = "--tasks" ] && [ "$x" = "toy" ]; then
    python examples/harbor_swarm/toy/make_tasks.py --out /workspace/tasks/toy --n 32
    x=/workspace/tasks/toy
  fi
  [ "$prev" = "--model" ] && model=$x
  args+=("$x"); prev=$x
done
[ -n "$model" ] || { echo "--model is required" >&2; exit 2; }

dest="hf://buckets/${OUT_BUCKET}/harbor-swarm/$NAME"
sync_outputs() { hf buckets sync "$OUT" "$dest" --exclude "*.lock" --exclude "trials/*" --exclude "checkpoint-*/*" --format quiet; }
(while sleep "${SYNC_EVERY_SEC:-300}"; do sync_outputs || true; done) &
syncer=$!
trap 'sync_outputs || true; exit 143' TERM

CUDA_VISIBLE_DEVICES=0 VLLM_SERVER_DEV_MODE=1 vllm serve "$model" --host 127.0.0.1 --port 8000 \
  --max-model-len "${MAX_MODEL_LEN:-32768}" --max-num-seqs 256 --enable-prefix-caching --dtype bfloat16 \
  --gpu-memory-utilization 0.85 --logprobs-mode processed_logprobs --weight-transfer-config '{"backend":"nccl"}' \
  --enable-auto-tool-choice --tool-call-parser "${TOOL_PARSER:-hermes}" --reasoning-parser qwen3 \
  > "$OUT/vllm.log" 2>&1 &
vllm_pid=$!
up() { python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/v1/models', timeout=5)" 2>/dev/null; }
for i in $(seq 1 180); do up && break; kill -0 $vllm_pid 2>/dev/null || break; sleep 5; done
up || { tail -40 "$OUT/vllm.log"; sync_outputs || true; exit 1; }
echo "vLLM up"

gpus=$(nvidia-smi -L | wc -l)
trainer_gpus=$(seq -s, 1 $((gpus - 1)))
status=0
CUDA_VISIBLE_DEVICES=$trainer_gpus python examples/harbor_swarm/train.py "${args[@]}" \
  --vllm-url http://127.0.0.1:8000 --output "$OUT/train" > "$OUT/train.log" 2>&1 &
train_pid=$!
# vLLM can hang after a weight sync (requests running, no tokens): fail the job instead of idling on GPUs
python examples/harbor_swarm/jobs/vllm_watchdog.py --pid $train_pid --stall-min "${STALL_MIN:-10}" >> "$OUT/train.log" 2>&1 &
watchdog=$!
wait $train_pid || status=$?
kill $watchdog 2>/dev/null || true
grep -q "vLLM stalled" "$OUT/train.log" && { echo "stopped: vLLM stalled (see train.log)"; status=3; }
tail -30 "$OUT/train.log"
python - "$OUT/train/episodes.jsonl" <<'PY' | tee "$OUT/summary.txt" || true
import json, sys, statistics
rows = [json.loads(l) for l in open(sys.argv[1])]
ok = [r for r in rows if r["ok"] and r["reward"] is not None]
print(f"team episodes {len(rows)}, graded {len(ok)}")
for i in range(0, len(ok), 64):
    chunk = ok[i:i + 64]
    print(f"episodes {i:>5}-{i + len(chunk):<5} mean reward {statistics.mean(r['reward'] for r in chunk):.3f}")
PY
kill $vllm_pid $syncer 2>/dev/null || true
for attempt in 1 2 3; do sync_outputs && break; sleep 20; done
exit $status
