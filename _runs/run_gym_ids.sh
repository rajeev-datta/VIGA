#!/usr/bin/env bash
# Run the VIGA agent on an explicit list of BlenderGym task ids of one type, N at a time.
# Usage: WORKERS=8 bash _runs/run_gym_ids.sh <type> "<id id ...>"
# Kept separate from run_neon.sh so that script can stay untouched while bash instances are still executing it.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -z "${GEMINI_API_KEY:-}" ] && [ -r /home/rd635/.secrets/gemini_api_key ]; then
  GEMINI_API_KEY="$(tr -d '[:space:]' < /home/rd635/.secrets/gemini_api_key)"; export GEMINI_API_KEY
fi
: "${GEMINI_API_KEY:?no Gemini key found}"
export VIGA_CONDA_BASE=/home/rd635/miniforge3/envs
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2}"
export VIGA_REASONING_EFFORT="${VIGA_REASONING_EFFORT:-high}"
AGENT_PY=/home/rd635/miniforge3/envs/viga_agent/bin/python
MODEL="${MODEL:-gemini-4-neon}"; TAG="${TAG:-neon}"; ROUNDS="${ROUNDS:-10}"; WORKERS="${WORKERS:-4}"
TYPE="$1"; IDS="$2"
B=utils/third_party/infinigen/blender/blender
[ "$TYPE" = material ] && B=utils/third_party/blender36/blender/blender
printf "%s\n" $IDS | xargs -P "$WORKERS" -I{} $AGENT_PY runners/blendergym/ours.py --model "$MODEL" --task "$TYPE" --task-id {} --max-rounds "$ROUNDS" --output-dir output/blendergym/${TAG}_agent --max-workers 1 --blender-command $B
