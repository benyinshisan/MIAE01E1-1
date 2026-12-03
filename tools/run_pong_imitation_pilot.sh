#!/usr/bin/env bash
# Run the development part of the imitation pilot from this checkout.
set -euo pipefail

out=${1:?supply an absolute output directory}
readiness=${2:?supply the absolute readiness directory}
target=${3:?supply the frozen target checkpoint}
baseline=${4:?supply the 500k diagnostic baseline}
gpu_python=${5:?supply the Python environment for CUDA}
baseline_sha=25799ad038d9aca933aedfad70fafa72830ad3a53adac62bede1e045d867c765
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=".:$readiness/pong-challenger-deps"
cpu_python="$readiness/env/bin/python"
config=configs/pong-imitation-pilot.json

mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9
commit=$(git rev-parse HEAD)
if [[ -e "$out/runtime-commit.txt" ]]; then
    [[ $(cat "$out/runtime-commit.txt") == "$commit" ]]
    cmp "$config" "$out/protocol.json"
else
    cp "$config" "$out/protocol.json"
    printf '%s\n' "$commit" > "$out/runtime-commit.txt"
fi

if [[ ! -e "$out/openings.done" ]]; then
    "$cpu_python" tools/pong_imitation_eval.py prepare --out "$out/openings" \
        --formal "$readiness/challenger-formal" --followup "$readiness/challenger-followup"
    touch "$out/openings.done"
fi

collect() {
    local split=$1 decisions=$2
    if [[ ! -e "$out/$split-data.done" ]]; then
        "$cpu_python" tools/pong_imitation_data.py --openings "$out/openings/$split-openings.json" \
            --target "$target" --out "$out/$split.npz" --decisions "$decisions" --seed 29102 \
            --audit-steps 500 \
            > "$out/$split-collection.log" 2>&1
        touch "$out/$split-data.done"
    fi
}

evaluate() {
    local name=$1 split=$2 policy=$3
    shift 3
    if [[ ! -s "$out/$split-$name.json" ]]; then
        "$cpu_python" tools/pong_imitation_eval.py evaluate --openings "$out/openings/$split-openings.json" \
            --target "$target" --policy "$policy" --out "$out/$split-$name.json" "$@"
    fi
}

printf 'Collecting development trajectories and checking the exact teacher\n'
collect train 20000 &
train_job=$!
collect validation 4000 &
validation_job=$!
evaluate teacher diagnostic teacher > "$out/diagnostic-teacher.log" 2>&1 &
teacher_job=$!
evaluate baseline diagnostic agent --agent "$baseline" --agent-sha "$baseline_sha" \
    > "$out/diagnostic-baseline.log" 2>&1 &
baseline_job=$!
status=0
for job in "$train_job" "$validation_job" "$teacher_job" "$baseline_job"; do
    wait "$job" || status=1
done
if (( status )); then
    printf 'Development collection or evaluation failed. See %s/*.log\n' "$out" >&2
    exit 1
fi

if [[ ! -s "$out/phase-probe.json" ]]; then
    "$cpu_python" tools/probe_pong_imitation_data.py --train "$out/train.npz" \
        --validation "$out/validation.npz" --out "$out/phase-probe.json"
fi
if [[ ! -s "$out/data-gate.json" ]]; then
    "$cpu_python" tools/verify_pong_imitation_data.py "$out"
fi
printf 'Development references and phase probe written to %s\n' "$out"

# The coordinator reviews the observed coverage before enabling GPU training.
if [[ -f "$out/data-reviewed" ]]; then
    "$cpu_python" -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))["passed"] else 1)' "$out/data-gate.json"
    if [[ ! -e "$out/fit.done" ]]; then
        resume=()
        if [[ -e "$out/student/last.pt" ]]; then
            resume=(--resume)
        fi
        "$gpu_python" tools/pong_imitation_train.py --train "$out/train.npz" \
            --validation "$out/validation.npz" --out "$out/student" --seed 29102 \
            --device cuda --epochs 12 --batch-size 128 "${resume[@]}"
        touch "$out/fit.done"
    fi
    student_sha=$(sha256sum "$out/student/agent.pt" | cut -d ' ' -f 1)
    evaluate student diagnostic agent --agent "$out/student/agent.pt" --agent-sha "$student_sha"
fi
