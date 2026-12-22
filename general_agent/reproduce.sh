#!/bin/bash
# Answers every Test question with N parallel workers, then writes and validates the submission file. Resumable: answered questions are kept.
# Usage: bash reproduce.sh [run name] [workers]
cd "$(dirname "$0")" || exit 1
RUN="${1:-clean}"; N="${2:-3}"
export MQA_ATTEMPTS="${MQA_ATTEMPTS:-1}"
PY="${PYTHON:-python}"
mkdir -p ../logs ../submissions
pids=()
for ((k=0;k<N;k++)); do "$PY" -I run.py --split test --run "$RUN" --shard $k --nshards "$N" > "../logs/${RUN}_$k.log" 2>&1 & pids+=($!); done
wait "${pids[@]}"
# second pass for questions interrupted by a crash, then the submission file
"$PY" -I run.py --split test --run "$RUN" --out "../submissions/sub_${RUN}.md" > "../logs/${RUN}_final.log" 2>&1
"$PY" -I validate.py "../submissions/sub_${RUN}.md" "$RUN"
