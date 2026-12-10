#!/usr/bin/env bash
# Zero-shot vs agentic (VIGA) runs with Gemini 4 Neon on BlenderGym and BlenderBench.
# Usage: bash _runs/run_neon.sh <stage>   where stage in:
#   smoke_gym | smoke_bench | baseline_gym | baseline_bench | agent_gym | agent_bench | eval_gym | eval_bench
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -z "${GEMINI_API_KEY:-}" ] && [ -r /home/rd635/.secrets/gemini_api_key ]; then
  GEMINI_API_KEY="$(tr -d '[:space:]' < /home/rd635/.secrets/gemini_api_key)"; export GEMINI_API_KEY
fi
: "${GEMINI_API_KEY:?no Gemini key found}"
export VIGA_CONDA_BASE=/home/rd635/miniforge3/envs
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2}"
AGENT_PY=/home/rd635/miniforge3/envs/viga_agent/bin/python
EVAL_PY=/home/rd635/miniforge3/envs/viga_eval/bin/python
MODEL="${MODEL:-gemini-4-neon}"
TAG="${TAG:-neon}"
ROUNDS="${ROUNDS:-10}"
WORKERS="${WORKERS:-3}"
JUDGE="${JUDGE:-gemini-3.8-flash}"
B42=utils/third_party/infinigen/blender/blender
B36=utils/third_party/blender36/blender/blender   # BlenderGym material tasks need 3.6 (procedural textures changed in 4.x)
GEOM36="${GEOM36:-36 38 39 40 41 42 43 44 45 46 48 49 50 51 52 53 54 55}"   # geometry tasks whose start.py only runs in Blender 3.x
export VIGA_REASONING_EFFORT="${VIGA_REASONING_EFFORT:-high}"

case "$1" in
  smoke_gym)      $AGENT_PY runners/blendergym/ours.py --model "$MODEL" --task placement --task-id 1 --max-rounds 3 --output-dir output/blendergym/${TAG}_smoke --sequential --blender-command $B42 ;;
  smoke_gym0)     $AGENT_PY runners/blendergym/baseline.py --model "$MODEL" --task placement --task-id 1 --sequential --blender-command $B42 ;;
  smoke_bench)    $AGENT_PY runners/blenderbench/ours.py --model "$MODEL" --task level1 --task-id camera1 --max-rounds 3 --output-dir output/blenderbench/${TAG}_smoke --sequential ;;
  baseline_gym)   for t in blendshape geometry lighting placement; do $AGENT_PY runners/blendergym/baseline.py --model "$MODEL" --task $t --max-workers "$WORKERS" --blender-command $B42; done
                  $AGENT_PY runners/blendergym/baseline.py --model "$MODEL" --task material --max-workers "$WORKERS" --blender-command $B36 ;;
  baseline_bench) $AGENT_PY runners/blenderbench/main.py --model "$MODEL" --task all --max-workers "$WORKERS" ;;
  agent_gym)      for t in blendshape geometry lighting placement; do $AGENT_PY runners/blendergym/ours.py --model "$MODEL" --task $t --max-rounds "$ROUNDS" --output-dir output/blendergym/${TAG}_agent --max-workers "$WORKERS" --blender-command $B42; done
                  $AGENT_PY runners/blendergym/ours.py --model "$MODEL" --task material --max-rounds "$ROUNDS" --output-dir output/blendergym/${TAG}_agent --max-workers "$WORKERS" --blender-command $B36 ;;
  agent_bench)    $AGENT_PY runners/blenderbench/ours.py --model "$MODEL" --task all --max-rounds "$ROUNDS" --output-dir output/blenderbench/${TAG}_agent --max-workers "$WORKERS" ;;
  eval_gym)       $EVAL_PY evaluators/blendergym/evaluate.py ${TAG}_agent && $EVAL_PY evaluators/blendergym/evaluate_baseline.py --model "$MODEL" ;;
  eval_bench)     $EVAL_PY evaluators/blenderbench/ref_based_eval.py ${TAG}_agent && $EVAL_PY evaluators/blenderbench/ref_free_eval.py ${TAG}_agent --model_name "$JUDGE" && $EVAL_PY evaluators/blenderbench/evaluate_baseline.py --model_name "${MODEL//[-.]/_}"              --eval_type both --gpt_model "$JUDGE" ;;
  rerun_bench0)   $AGENT_PY runners/blenderbench/main.py --model "$MODEL" --task all --max-workers "$WORKERS" --blender-command $B42 --skip-existing ;;
  rerun_gym0)     for t in blendshape geometry lighting placement; do $AGENT_PY runners/blendergym/baseline.py --model "$MODEL" --task $t --max-workers "$WORKERS" --blender-command $B42 --skip-existing; done
                  $AGENT_PY runners/blendergym/baseline.py --model "$MODEL" --task material --max-workers "$WORKERS" --blender-command $B36 --skip-existing ;;
  agent_gym_one)  : "${TYPE:?set TYPE=blendshape|geometry|lighting|material|placement}"; B=$B42; [ "$TYPE" = material ] && B=$B36
                  $AGENT_PY runners/blendergym/ours.py --model "$MODEL" --task "$TYPE" --max-rounds "$ROUNDS" --output-dir output/blendergym/${TAG}_agent --max-workers "$WORKERS" --blender-command $B ;;
  agent_bench_one) : "${LEVEL:?set LEVEL}"; : "${TASKID:?set TASKID}"
                  $AGENT_PY runners/blenderbench/ours.py --model "$MODEL" --task "$LEVEL" --task-id "$TASKID" --max-rounds "$ROUNDS" --output-dir output/blenderbench/${TAG}_agent --sequential ;;
  # 15 BlenderGym geometry tasks were authored for Blender 3.x node sockets (start.py fails in 4.2) -> run them under B36
  zero_gym36)     for id in $GEOM36; do $AGENT_PY runners/blendergym/baseline.py --model "$MODEL" --task geometry --task-id $id --max-workers 1 --blender-command $B36 --skip-existing; done ;;
  agent_gym36)    printf "%s\n" $GEOM36 | xargs -P "$WORKERS" -I{} $AGENT_PY runners/blendergym/ours.py --model "$MODEL" --task geometry --task-id {} --max-rounds "$ROUNDS" --output-dir output/blendergym/${TAG}_agent --max-workers 1 --blender-command $B36 ;;
  *) echo "unknown stage $1"; exit 1 ;;
esac
