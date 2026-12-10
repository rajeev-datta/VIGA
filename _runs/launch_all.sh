#!/usr/bin/env bash
# Launch the full Neon comparison in a tmux session (one window per stream).
set -euo pipefail
cd "$(dirname "$0")/.."
S=viga_neon
tmux -L viga has-session -t $S 2>/dev/null && { echo "session $S exists"; exit 1; }
mkdir -p _runs/logs
tmux -L viga new-session -d -s $S -n bench   "bash _runs/run_neon.sh baseline_bench 2>&1 | tee _runs/logs/baseline_bench.log; bash _runs/run_neon.sh agent_bench 2>&1 | tee _runs/logs/agent_bench.log; bash"
tmux -L viga new-window  -t $S -n gym0       "WORKERS=4 bash _runs/run_neon.sh baseline_gym 2>&1 | tee _runs/logs/baseline_gym.log; bash"
tmux -L viga new-window  -t $S -n gym_agent  "WORKERS=6 bash _runs/run_neon.sh agent_gym 2>&1 | tee _runs/logs/agent_gym.log; bash"
echo "launched tmux session $S (windows: bench, gym0, gym_agent)"
