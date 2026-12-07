#!/usr/bin/env bash
# Isolated 910B shape-demo experiment. Run only after stopping prior workers.
set -eo pipefail
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
set -u
src="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export DSV32_DEMO_DIR="${RUN_DIR:?set dedicated run directory}"
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:${LD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export DSV32_DEMO_CONTEXT=${DSV32_DEMO_CONTEXT:-65536}
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800
export DSV32_MAX_NUM_SEQS=${DSV32_MAX_NUM_SEQS:-6}
max_seqs=$DSV32_MAX_NUM_SEQS
mkdir -p "$DSV32_DEMO_DIR"
printf '{"%d":[0,%d]}\n' "$max_seqs" "$((max_seqs / 2))" > "$DSV32_DEMO_DIR/sweep.json"
printf '{"batch":%d,"cut":0}\n' "$max_seqs" > "$DSV32_DEMO_DIR/measure.json"
export DSV32_SHAPE_DEMO=1
export DSV32_SPLIT_RATIO=${DSV32_SPLIT_RATIO:-unsplit}
export DSV32_BATCH_RATIOS=${DSV32_BATCH_RATIOS:-}
export DSV32_CPU_KV=0
export DSV32_CPU_KV_PIPELINE=0
export DSV32_DUAL_BATCH_VALIDATE=${DSV32_DUAL_BATCH_VALIDATE:-0}
export PYTHONPATH="$src:$src/deps${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_ASCEND_ENABLE_MLAPO=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
model_path=${DSV32_MODEL_PATH:-/root/e2e61-window-profile-20261127/model}
profile_dir=${DSV32_PROFILE_DIR:-"$DSV32_DEMO_DIR/profiles"}
mkdir -p "$profile_dir"
token_budget=${DSV32_MAX_BATCHED_TOKENS:-1024}
cache_blocks=${DSV32_KV_BLOCKS:-$((1+max_seqs*(DSV32_DEMO_CONTEXT/128+1)))}
graph_sizes=${DSV32_GRAPH_SIZES:-$max_seqs}
python3 "$src/split_ratio.py" "$max_seqs" --ratio "$DSV32_SPLIT_RATIO" \
  --batch-ratios "$DSV32_BATCH_RATIOS"
if [[ ${DSV32_VERIFY_EAGER:-0} == 1 ]]; then
  graph_args=(--enforce-eager --no-async-scheduling)
else
  if [[ $DSV32_DUAL_BATCH_VALIDATE == 1 ]]; then
    echo "Layer reference validation requires DSV32_VERIFY_EAGER=1" >&2
    exit 1
  fi
  graph_config=$(python3 - "$graph_sizes" "$max_seqs" "$token_budget" <<'PY'
import json
import sys

sizes = [int(size) for size in sys.argv[1].split(',')]
if len(set(sizes)) != len(sizes) or any(not 1 <= size <= min(map(int, sys.argv[2:])) for size in sizes):
    sys.exit('Graph sizes must be distinct positive integers within the request and token budgets')
print(json.dumps(dict(mode=0, cudagraph_mode='FULL_DECODE_ONLY', cudagraph_capture_sizes=sorted(sizes))))
PY
)
  graph_args=(--no-async-scheduling --compilation-config "$graph_config")
fi
exec vllm serve "$model_path" \
  --served-model-name deepseek-v3.2-shape-demo \
  --host "${DSV32_HOST:-127.0.0.1}" --port "${DSV32_PORT:-8068}" --tensor-parallel-size 1 \
  --dtype bfloat16 --load-format dummy \
  "${graph_args[@]}" \
  --max-model-len "$((DSV32_DEMO_CONTEXT+128))" --max-num-seqs "$max_seqs" --max-num-batched-tokens "$token_budget" \
  --long-prefill-token-threshold 128 \
  --gpu-memory-utilization 0.90 --num-gpu-blocks-override "$cache_blocks" \
  --no-enable-prefix-caching --generation-config vllm \
  --profiler-config.profiler torch \
  --profiler-config.torch_profiler_dir "$profile_dir" \
  --profiler-config.torch_profiler_record_shapes true
