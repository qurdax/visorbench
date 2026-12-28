#!/bin/zsh
# Overnight experiment chain for VisorBench (local, free). Each stage logs to results/chain/.
# Stages run in order; a failed stage is logged and the chain continues.
cd ~/perception-lab || exit 1
MODEL="qwen3-vl:8b-instruct"
LOG=results/chain
mkdir -p "$LOG"
stamp() { date "+%Y-%m-%d %H:%M:%S"; }
run() {  # run <name> <command...>
  local name=$1; shift
  echo "[$(stamp)] START $name: $*" | tee -a "$LOG/chain.log"
  "$@" > "$LOG/$name.log" 2>&1
  local rc=$?
  echo "[$(stamp)] END   $name (exit $rc)" | tee -a "$LOG/chain.log"
}

# 0. wait for the running E1 benchmark (LLM reader over the original methods) to finish
echo "[$(stamp)] waiting for E1 to finish..." | tee -a "$LOG/chain.log"
while pgrep -f "visorbench-score --llm ollama" > /dev/null; do sleep 60; done
echo "[$(stamp)] E1 finished" | tee -a "$LOG/chain.log"

# 1. LLM reader over ALL methods incl. compact C/D/E (cached E1 requests are reused, only new ones run)
run e1b_compact_llm uv run visorbench-score --llm "ollama:$MODEL"

# 2. E2: predictions for every step, then surprise scoring (lexical + local judge)
run e2_predict  uv run visorbench-predict --model "$MODEL"
run e2_surprise uv run visorbench-surprise --judge "ollama:$MODEL"

# 3. Perception floor: phase A (stratified 40 steps), then phase B (the rest), then the report
if uv run python -c "import visorbench.floor" 2> /dev/null; then
  # Lean-first ordering so the most important number lands overnight:
  # A/F_all (strict floor, 40 steps, <=40 search calls) -> report -> A/F_ctx -> B/F_all -> B/F_ctx
  run floor_A_all  uv run visorbench-floor --phase A --floors all --max-calls 40 --model "$MODEL"
  run floor_report1 uv run visorbench-floor --report-only
  run floor_A_ctx  uv run visorbench-floor --phase A --floors ctx --max-calls 40 --model "$MODEL"
  run floor_B_all  uv run visorbench-floor --phase B --floors all --max-calls 40 --model "$MODEL"
  run floor_B_ctx  uv run visorbench-floor --phase B --floors ctx --max-calls 40 --model "$MODEL"
  run floor_report uv run visorbench-floor --report-only
else
  echo "[$(stamp)] SKIP floor: visorbench.floor not importable" | tee -a "$LOG/chain.log"
fi

echo "[$(stamp)] CHAIN DONE" | tee -a "$LOG/chain.log"
