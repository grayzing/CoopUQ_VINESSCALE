#!/bin/bash
# Run a queue of chunked evaluations (cosim/colab/run_eval.sh) on one machine, P at a time.
#
#   bash cosim/colab/run_queue.sh <P> <condition>:<layout>:<chunk> ...                     (iid, 3 robots)
#   bash cosim/colab/run_queue.sh <P> <condition>:<setting>:<robots>:<layout>:<chunk> ...
#   e.g. bash cosim/colab/run_queue.sh 2 ns3_n78:1:0 ns3_n78:1:1 perfect:ood_denser:10:2:3
# CHUNK_EPISODES (run_eval.sh) is passed through.
#
# Each job gets its own Unity port range (BASE_PORT = PORT0 + 100 * job index, PORT0 default 19000;
# use another PORT0 when processes of an earlier queue may still hold the ports). Progress goes to
# $LOG_DIR/queue.txt (one line per started / finished job), each job's output to $LOG_DIR/<job>.log.
# A failed job does not stop the others; the exit status is the number of failed jobs.
# At the end the results are packed into /content/results_<host>.tar (see RESULTS_TAR).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
P=${1:?usage: run_queue.sh <P> <cond>:<layout>:<chunk> ...}; shift
LOG_DIR=${LOG_DIR:-/content/logs}
RESULTS_TAR=${RESULTS_TAR:-/content/results_$(hostname).tar}
mkdir -p "$LOG_DIR"

run_one() {
    local idx=$1 spec=$2
    local cond fam robots layout chunk name
    if [ "$(tr -cd : <<< "$spec" | wc -c)" = 4 ]; then
        IFS=: read -r cond fam robots layout chunk <<< "$spec"
        name="${cond}_${fam}_n${robots}_L${layout}c${chunk}"
    else
        IFS=: read -r cond layout chunk <<< "$spec"
        fam=iid robots=3 name="${cond}_L${layout}c${chunk}"
    fi
    echo "$(date -u +%FT%TZ) start $name" >> "$LOG_DIR/queue.txt"
    local t0=$(date +%s)
    NUM_ROBOTS=$robots LAYOUT=$layout CHUNK=$chunk BASE_PORT=$(( PORT0 + 100 * idx )) \
        bash "$ROOT/cosim/colab/run_eval.sh" "$cond" "$fam" > "$LOG_DIR/$name.log" 2>&1
    local rc=$?
    echo "$(date -u +%FT%TZ) end $name rc=$rc $(( $(date +%s) - t0 ))s" >> "$LOG_DIR/queue.txt"
    return $rc
}
export -f run_one
PORT0=${PORT0:-19000}
export ROOT LOG_DIR PORT0

i=0
for spec in "$@"; do echo "$i $spec"; i=$((i + 1)); done \
    | xargs -P "$P" -L 1 bash -c 'run_one "$0" "$1"'
failed=$(grep -c " rc=[1-9]" "$LOG_DIR/queue.txt" 2>/dev/null || true)
tar -cf "$RESULTS_TAR" -C "$(dirname "${OUT_ROOT:-$ROOT/results/colab}")" "$(basename "${OUT_ROOT:-$ROOT/results/colab}")" -C "$LOG_DIR" .
echo "$(date -u +%FT%TZ) queue done, $failed failed, results in $RESULTS_TAR" >> "$LOG_DIR/queue.txt"
exit "${failed:-0}"
