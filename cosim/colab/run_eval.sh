#!/bin/bash
# One evaluation of the released policy under a communication condition, with its top-down video.
#
#   bash cosim/colab/run_eval.sh <condition> [setting]          (setting: iid (default), ood, ood_faster, ood_denser)
#
# Conditions:
#   perfect        ideal exchange (the paper's code path)
#   none           no exchange: every peer message is lost, each robot forecasts from its own features
#   fixed<ms>      constant one-way latency of <ms> ms, no loss (e.g. fixed100, fixed150)
#   ns3_n78        ns-3 5G-LENA + Sionna RT, scenario defaults: 3.5 GHz, 100 MHz, mu=1, TDD DL|DL|DL|F|UL|
#   ns3_mmw_tdd    35 GHz, 100 MHz, mu=3, TDD DL|DL|F|UL|UL| (DDSUU)
#   ns3_mmw_fdd    35 GHz, mu=3, FDD with a 100 MHz DL BWP and a 100 MHz UL BWP
# The ns3 conditions also record PRB usage (--comm_prb_log).
#
# The evaluation arguments are those of onpolicy/scripts/eval.sh. Variables: SEED (1), EPISODES (24),
# EPISODE_LENGTH (300), THREADS (3), BASE_PORT (19006), DEADLINE_MS (100: fusion deadline of the
# comm conditions), SPEED (2: video playback speed), PYTHON (<repo>/.venv/bin/python), OUT_ROOT
# (<repo>/results/colab). Output: $OUT_ROOT/<condition>/<condition>_<setting>{.mp4,_traj.npz, ...}.
#
# LAYOUT=k (1-3) runs only layout k, as one thread, with seed SEED + 1000 (k - 1): the environment seed
# that thread k-1 of the 3-thread run gets (eval_unity.py seeds thread r with seed + 1000 r), so the
# three LAYOUT runs together follow the same protocol. ns-3 gets RNG run k. Use it to spread one
# condition over three machines (each ns-3 process then has a GPU / the CPU to itself). Output names
# end in _L<k>.
#
# CHUNK=c (with LAYOUT) further splits a layout's episodes: seed + 100 c, EPISODES (default 6) episodes,
# ns-3 RNG run 10 k + c, names ending in _L<k>c<c>. Chunks 0-3 with 6 episodes = 24 episodes per layout;
# chunk 0 starts like the unchunked LAYOUT run. Every condition must use the same chunking to be comparable.
#
# NUM_ROBOTS (3): 3, 5 or 10 robots (builds <setting>_<k>_n<N>); names then carry _n<N>.
# Every run also scores the OGM forecasts against the simulator's ground truth (--eval_forecast_path,
# onpolicy/utils/forecast_metrics.py) into <name>_forecast.npz.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
COND=${1:?usage: run_eval.sh <condition> [setting]}
FAM=${2:-iid}
export PYTHONPATH="$ROOT"          # not appended: the Colab kernel's PYTHONPATH holds packages of another Python
unset UV_SYSTEM_PYTHON MPLBACKEND
PYTHON=${PYTHON:-$ROOT/.venv/bin/python}
SEED=${SEED:-1}
EPISODES=${EPISODES:-24}
EPISODE_LENGTH=${EPISODE_LENGTH:-300}
THREADS=${THREADS:-3}
BASE_PORT=${BASE_PORT:-19006}
DEADLINE_MS=${DEADLINE_MS:-100}
SPEED=${SPEED:-2}
NUM_ROBOTS=${NUM_ROBOTS:-3}
OUT=${OUT_ROOT:-$ROOT/results/colab}/$COND
EXP=${COND}_${FAM}
[ "$NUM_ROBOTS" != 3 ] && EXP=${EXP}_n${NUM_ROBOTS}
COMM_LOG="$OUT/comm"
SCENE=0
NS3_RUN=""
if [ -n "${LAYOUT:-}" ]; then
    THREADS=1
    SCENE=$LAYOUT
    SEED=$(( SEED + 1000 * (LAYOUT - 1) ))
    EXP=${EXP}_L${LAYOUT}
    COMM_LOG="$OUT/comm_${EXP#${COND}_}"
    NS3_RUN=" --run=${LAYOUT}"
    if [ -n "${CHUNK:-}" ]; then
        SEED=$(( SEED + 100 * CHUNK ))
        EPISODES=${CHUNK_EPISODES:-6}
        EXP=${EXP}c${CHUNK}
        COMM_LOG="$OUT/comm_${EXP#${COND}_}"
        NS3_RUN=" --run=$(( 10 * LAYOUT + CHUNK ))"
    fi
fi
mkdir -p "$OUT"

# RLC_BUF_BYTES: cap of the RLC transmit buffer per bearer (ns-3 --rlcBufBytes; unset = unlimited)
[ -n "${RLC_BUF_BYTES:-}" ] && NS3_RUN="$NS3_RUN --rlcBufBytes=$RLC_BUF_BYTES"
MMW="--frequency=35e9 --bandwidth=100e6 --numerology=3"
case $COND in
    perfect)     COMM=() ;;
    none)        COMM=(--comm_model fixed --comm_latency_ms 0 --comm_loss 1) ;;
    fixed[0-9]*) COMM=(--comm_model fixed --comm_latency_ms "${COND#fixed}" --comm_loss 0) ;;   # fixed<ms>
    ns3_n78)     COMM=(--comm_model ns3 --comm_prb_log "--comm_ns3_args=${NS3_RUN# }") ;;
    ns3_mmw_tdd) COMM=(--comm_model ns3 --comm_prb_log "--comm_ns3_args=$MMW --tddPattern=DL|DL|F|UL|UL|$NS3_RUN") ;;
    ns3_mmw_fdd) COMM=(--comm_model ns3 --comm_prb_log "--comm_ns3_args=$MMW --duplex=FDD$NS3_RUN") ;;
    *) echo "unknown condition $COND"; exit 2 ;;
esac
if [ ${#COMM[@]} -gt 0 ]; then
    COMM+=(--comm_deadline_ms "$DEADLINE_MS" --comm_log_dir "$COMM_LOG")
fi
case $COND in ns3_*) source "${DEPS:-/content/ns3-cosim-deps}/env.sh" ;; esac

cd "$OUT"
rm -f "evaluating_${EXP}_seed_${SEED}.txt"
echo "=== $EXP: seed $SEED, $EPISODES x $EPISODE_LENGTH steps, $THREADS threads, comm: ${COMM[*]:-perfect}"
start=$(date +%s)
LOG="$OUT/log_${EXP}_seed_${SEED}.log"
# The evaluation runs in its own process group under a watchdog: when it has raised (a traceback in
# its log, e.g. ns-3 aborting) but does not exit, because its Unity workers keep it alive, the whole
# group is killed after GRACE_S seconds and the run fails instead of holding its slot forever.
setsid "$PYTHON" "$ROOT/onpolicy/scripts/eval/eval_unity.py" \
    --env_name unity --scenario_name 3_scenes --algorithm_name rmappo \
    --experiment_name "$EXP" --seed "$SEED" --user_name "seed$SEED" --use_eval \
    --num_agents $NUM_ROBOTS --n_training_threads 1 --n_rollout_threads 1 \
    --use_centralized_V --data_chunk_length 20 \
    --eval_env_family "$FAM" --eval_scene "$SCENE" --unity_env_dir unity_envs \
    --base_port "$BASE_PORT" --n_eval_rollout_threads "$THREADS" \
    --eval_episodes "$EPISODES" --episode_length "$EPISODE_LENGTH" --eval_hold_steps 2 \
    --ego_vec_size 6 --other_vec_size $(( (NUM_ROBOTS - 1) * 6 )) --human_num 7 \
    --resolution 0.1 --lidar_map_size 64 \
    --use_prediction --uncertainty_type entropy \
    --num_pred_samples 8 \
    --prediction_checkpoint_path "$ROOT/predictor/checkpoints/ogm_forecaster.pth" \
    --constrained --model_dir "$ROOT/onpolicy/checkpoints/policy" \
    --center_radius 5 --occupied_probability_threshold 0.5 --uq_threshold 0.3 \
    --discomfort_factor 1 --occ_cost_weight 0.5 --entropy_cost_weight 0.5 \
    --cost_horizon 3 --eval_traj_path "$OUT/${EXP}_traj.npz" --eval_forecast_path "$OUT/${EXP}_forecast.npz" "${COMM[@]}" \
    > "$LOG" 2>&1 &
pid=$!
GRACE_S=${GRACE_S:-120}
seen=0
while kill -0 $pid 2>/dev/null; do
    sleep 15
    if grep -q "^Traceback (most recent call last)" "$LOG" 2>/dev/null; then
        seen=$(( seen + 15 ))
        if [ $seen -ge $GRACE_S ] && kill -0 $pid 2>/dev/null; then
            echo "=== $EXP: evaluation raised but did not exit; killing its process group"
            kill -TERM -- -$pid 2>/dev/null; sleep 10; kill -KILL -- -$pid 2>/dev/null
        fi
    fi
done
wait $pid || { echo "evaluation failed, see $LOG"; tail -n 30 "$LOG"; exit 1; }
echo "=== $EXP: evaluation done in $(( $(date +%s) - start )) s"

"$PYTHON" "$ROOT/onpolicy/scripts/eval/summarize_eval.py" --seed "$SEED" --result_dir "$OUT" "$EXP" | tee "$OUT/summary_${EXP}.txt"
"$PYTHON" "$ROOT/onpolicy/scripts/render_2d.py" "$OUT/${EXP}_traj.npz" --out "$OUT/${EXP}.mp4" --speed "$SPEED" \
    > "$OUT/log_render_${EXP}.log" 2>&1 || { echo "render failed, see $OUT/log_render_${EXP}.log"; exit 1; }
echo "=== $EXP: video $OUT/${EXP}.mp4"
if ls "$COMM_LOG"/eval/prb_rank*_tb.csv >/dev/null 2>&1; then
    "$PYTHON" "$ROOT/cosim/analyze_prb.py" "$COMM_LOG/eval" --out "$OUT/prb_${EXP}" | tee "$OUT/prb_summary_${EXP}.txt"
    gzip -f "$COMM_LOG"/eval/prb_rank*_tb.csv "$COMM_LOG"/eval/prb_rank*_slot.csv    # raw logs: ~100 kB per step
fi
echo "=== $EXP: finished in $(( $(date +%s) - start )) s"
