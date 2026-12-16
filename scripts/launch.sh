#!/bin/bash
# Start one named run (RUNS in scripts/runs.py) in tmux, with a fresh vLLM server.
#   scripts/launch.sh <run> [<vllm_gpu> <trainer_gpu> [server-only]]
#   scripts/launch.sh mac        # Mac (torch backend, MPS): no GPU ids
# The run: tmux session "rl", window <run> (tmux attach -t rl; detach: Ctrl-b d). The
# window stays 10 min after the end. Log: $LOG_DIR/run_<run>.log, $LOG_DIR/vllm_<port>.log
# (LOG_DIR defaults to $HOME). Python: the one on PATH (activate the venv first).
# Everything comes from the run's config: model, port, sync mode and the vLLM server
# settings (vllm_util, max_model_len, max_num_seqs), so old runs start as they ran.
# keep-mode runs get no prefix caching. PORT overrides the port (for concurrent runs).
# Start every server before any trainer: vLLM checks the free GPU memory at startup.
set -eo pipefail
run=$1; vgpu=$2; tgpu=$3
LOG_DIR=${LOG_DIR:-$HOME}
cd "$(dirname "$0")/.."  # repository root
export PYTHONWARNINGS=ignore
PY=$(command -v python)  # absolute: a tmux server started earlier keeps its old PATH
read model port mode util max_len max_seqs backend < <($PY -c "
import sys; sys.path[:0] = ['src', 'scripts']
from runs import RUNS; from main import AsyncConf; c = AsyncConf(**RUNS['$run'])
print(c.model_id, c.port, c.sync_mode, c.vllm_util, c.max_model_len, c.max_num_seqs, c.backend)")
port=${PORT:-$port}

start_main() {  # <CUDA_VISIBLE_DEVICES> (empty: Mac)
  local env="PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
  [ -n "$1" ] && env="$env CUDA_VISIBLE_DEVICES=$1"
  [ -n "${WANDB_MODE:-}" ] && env="$env WANDB_MODE=$WANDB_MODE"
  local cmd="cd $PWD && env $env $PY scripts/runs.py $run $port 2>&1 | tee $LOG_DIR/run_$run.log; sleep 600"
  if tmux has-session -t rl 2>/dev/null; then tmux new-window -d -t rl -n "$run" "$cmd"
  else tmux new-session -d -s rl -n "$run" "$cmd"; fi
}

# torch backend: no vLLM server. The trainer on cuda:0 (= trainer_gpu), MiniTorchServer on
# cuda:1 (= vllm_gpu), both in main.py's processes. Mac: both on MPS.
if [ "$backend" = "torch" ]; then
  [ "$4" = "server-only" ] && { echo "$run: torch backend, no server"; exit 0; }
  start_main "${tgpu:+$tgpu,$vgpu}"
  echo "started $run ($model, torch backend) in tmux rl:$run, gpus ${tgpu:-none} ${vgpu:-}"
  exit 0
fi

extra=""; [ "$mode" = "keep" ] && extra="--no-prefix-caching"
$PY src/utils/vllm_utils.py --port $port --kill
: > $LOG_DIR/vllm_$port.log
$PY src/utils/vllm_utils.py --model-id $model --port $port --gpu $vgpu \
  --gpu-memory-utilization $util --max-model-len $max_len --max-num-seqs $max_seqs \
  --log-file $LOG_DIR/vllm_$port.log $extra | tail -1
[ "$4" = "server-only" ] && exit 0
start_main $tgpu
echo "started $run ($model) in tmux rl:$run: vllm gpu $vgpu port $port (util $util, len $max_len, seqs $max_seqs), trainer gpu $tgpu"
