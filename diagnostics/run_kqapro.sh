#!/bin/bash
#SBATCH --account=westai0096
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --partition=dc-hwai
#SBATCH --output=slurm/logs/thesis/kqapro_%A_%a.out
#SBATCH --error=slurm/logs/thesis/kqapro_%A_%a.err

# Block G (LOGBOOK 2026-11-30): KQA Pro, privileged-view test. Same recipe as Phase C / MathQA
# (padfix, train/eval date pinned, bs 16 x accum 1 x 4 GPUs = 64-way InfoNCE, lr 2e-5, 4 epochs, k=1).
# Data: diagnostics/make_kqapro.py (30k seeded train sample; test = official val, 11797).
# Arms (spec name:lbd:k:obj:layer:pool[:extra]):
#   base      lambda 0
#   cos1q     cosine, Code view = the KoPL program (standard LLM-JEPA)
#   nce1q     InfoNCE, Code view = the program
#   nce1sub   InfoNCE, Code view = the gold-execution subgraph (privileged; contains the answer)
#   nce1shuf  InfoNCE, Code view = another row's subgraph (fixed derangement; content control)
# Per task: train -> eval_generations on test (date pinned) -> kqapro_score (exec acc via KoPL)
# -> jepa_probe embed on the program view (+ the subgraph view for *sub/*shuf arms).
# POST=1: diagnostics/mathqa_compare.py (arm table, per-seed McNemar, across-seed paired t).
#
#   NCONFIGS=1 SEEDS="82 23 37" ./diagnostics/run_kqapro.sh
#   MAX_LENGTH=512 SEEDS="82 23 37" sbatch --array=0-14 diagnostics/run_kqapro.sh
#   POST=1 sbatch --dependency=afterany:<job> --time=00:30:00 diagnostics/run_kqapro.sh
set -euo pipefail

DS=kqapro
LR=2e-5; MAX_NEW_TOKENS=256; EPOCHS=4
MAX_LENGTH=${MAX_LENGTH:?set MAX_LENGTH (512 or 1024; see LOGBOOK 2026-11-30 feasibility)}
DATE=${DATE:-22 Sep 2026}
PAD='<|finetune_right_pad_id|>'
OUT_ROOT=${OUT_ROOT:-diag_runs/kqapro}
V=datasets/kqapro_train_view.jsonl
VS=datasets/kqapro_train_view_shuf.jsonl
DEFAULT_ARMS="base:0.0:0:-:-:- cos1q:1.0:1:cos:-1:last nce1q:1.0:1:infonce:-1:last nce1sub:1.0:1:infonce:-1:last:jepa_view_file=${V} nce1shuf:1.0:1:infonce:-1:last:jepa_view_file=${VS}"
read -r -a ARMS <<< "${ARMS:-${DEFAULT_ARMS}}"
read -r -a SEEDS <<< "${SEEDS:-82}"
N=$(( ${#ARMS[@]} * ${#SEEDS[@]} ))
if [ -n "${NCONFIGS:-}" ]; then echo "${N} tasks -> --array=0-$(( N - 1 ))"; exit 0; fi

cd "${SLURM_SUBMIT_DIR:-$PWD}"
[ -f finetune.py ] && [ -d diagnostics ] || { echo "submit from llm-jepa-analysis/" >&2; exit 1; }
source diagnostics/common.sh
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8

if [ -n "${POST:-}" ]; then
  python3 diagnostics/mathqa_compare.py --root="${OUT_ROOT}" | tee "${OUT_ROOT}/report.txt"
  exit 0
fi

TASK=${SLURM_ARRAY_TASK_ID:-0}
[ "${TASK}" -lt "${N}" ] || { echo "task ${TASK} >= ${N}" >&2; exit 1; }
SPEC=${ARMS[$(( TASK % ${#ARMS[@]} ))]}
SEED=${SEEDS[$(( TASK / ${#ARMS[@]} ))]}
IFS=: read -r ARM LBD K OBJ LAYER POOL EXTRA <<< "${SPEC}"
EXTRA_ARGS=()
IFS=, read -r -a _ex <<< "${EXTRA:-}"
for e in "${_ex[@]}"; do [ -n "${e}" ] && EXTRA_ARGS+=("--${e}"); done

export MASTER_ADDR=$(hostname -I | awk '{print $1}')
export MASTER_PORT=$((29980 + TASK))

TAG="${LBD}_${K}_${SEED}"
RUN_DIR=${OUT_ROOT}/${ARM}/${TAG}
CKPT_DIR=${RUN_DIR}/checkpoints
[ -n "${RERUN:-}" ] && rm -rf "${RUN_DIR}"
mkdir -p "${RUN_DIR}"
echo "=== kqapro ${ARM} ${TAG} obj=${OBJ} extra=${EXTRA:-} max_length=${MAX_LENGTH} -> ${RUN_DIR} ==="
nvidia-smi --query-gpu=index,name,memory.used --format=csv

cat > "${RUN_DIR}/config.json" <<CFG
{"dataset": "${DS}_${ARM}", "base_dataset": "${DS}", "arm": "${ARM}", "spec": "${SPEC}",
 "jepa_obj": "${OBJ}", "jepa_layer": "${LAYER}", "jepa_pool": "${POOL}", "extra": "${EXTRA:-}",
 "pad_token": "${PAD}", "date_string": "${DATE}", "lr": "${LR}", "lbd": ${LBD}, "k": ${K},
 "seed": ${SEED}, "epochs": ${EPOCHS}, "batch_size": 16, "grad_accum": 1, "max_length": ${MAX_LENGTH},
 "n_train": $(wc -l < datasets/${DS}_train.jsonl),
 "model": "${MODEL}", "max_new_tokens": ${MAX_NEW_TOKENS}, "stage": "kqapro_privileged_view"}
CFG

# --- 1. Train ---
COMMON=(--train_file datasets/${DS}_train.jsonl --output_dir=${CKPT_DIR} --num_epochs=${EPOCHS}
        --finetune_seed=${SEED} --model_name=${MODEL} --learning_rate=${LR}
        --batch_size=16 --grad_accum=1 --save_epoch_checkpoints --max_length=${MAX_LENGTH}
        --pad_token="${PAD}" --train_date_string="${DATE}")
if [ ! -f "${CKPT_DIR}/model.safetensors" ]; then
  if [ "${LBD}" = "0.0" ]; then
    torchrun --nproc_per_node=4 diagnostics/finetune_jepa_obj.py "${COMMON[@]}" --predictors=0 --regular
  else
    torchrun --nproc_per_node=4 diagnostics/finetune_jepa_obj.py "${COMMON[@]}" \
      --lbd=${LBD} --predictors=${K} --last_token=-2 --additive_mask \
      --jepa_obj=${OBJ} --jepa_layer=${LAYER} --jepa_pool=${POOL} "${EXTRA_ARGS[@]}"
  fi
else
  echo "=== ${ARM}/${TAG}: final model present, skipping training ==="
fi
cp -f "${CKPT_DIR}/trainer_state.json" "${RUN_DIR}/trainer_state.json" 2>/dev/null || true
rm -rf "${CKPT_DIR}"/checkpoint-*

# --- 2. Per-example eval (date pinned) + execution scoring on test (official val) ---
GEN_ARGS=(--date_string="${DATE}" --trace_n=20)
EV=${RUN_DIR}/eval_test
if [ ! -s "${EV}/summary.json" ]; then
  run_eval_sharded "${CKPT_DIR}" "${EV}" datasets/${DS}_test.jsonl ${MAX_NEW_TOKENS} > "${RUN_DIR}/results_test.txt"
fi
python3 diagnostics/kqapro_score.py --eval_dir="${EV}" --meta=datasets/${DS}_test_meta.jsonl \
  --input_file=datasets/${DS}_test.jsonl | tee -a "${RUN_DIR}/results_test.txt"

# --- 3. Probe: program view (all arms) and subgraph view (view arms), last + mean pooling ---
P=(--cell_dir="${RUN_DIR}" --arm=${ARM} --lbd=${LBD} --k=${K} --seed=${SEED} --n=1000)
pids=()
CUDA_VISIBLE_DEVICES=${GPUS[0]} python3 diagnostics/jepa_probe.py embed "${P[@]}" --dataset=${DS} --pool=last \
  --out="${RUN_DIR}/embed.last.jsonl" > "${RUN_DIR}/probe_last.log" 2>&1 & pids+=($!)
CUDA_VISIBLE_DEVICES=${GPUS[1]} python3 diagnostics/jepa_probe.py embed "${P[@]}" --dataset=${DS} --pool=mean \
  --out="${RUN_DIR}/embed.mean.jsonl" > "${RUN_DIR}/probe_mean.log" 2>&1 & pids+=($!)
CUDA_VISIBLE_DEVICES=${GPUS[2]} python3 diagnostics/jepa_probe.py embed "${P[@]}" --dataset=${DS}_view --pool=last \
  --out="${RUN_DIR}/embed_view.last.jsonl" > "${RUN_DIR}/probe_view_last.log" 2>&1 & pids+=($!)
CUDA_VISIBLE_DEVICES=${GPUS[3]} python3 diagnostics/jepa_probe.py embed "${P[@]}" --dataset=${DS}_view --pool=mean \
  --out="${RUN_DIR}/embed_view.mean.jsonl" > "${RUN_DIR}/probe_view_mean.log" 2>&1 & pids+=($!)
for p in "${pids[@]}"; do wait "${p}" || echo "a probe failed (see ${RUN_DIR}/probe_*.log)"; done
grep -h "^\[embed\]" "${RUN_DIR}"/probe_*.log || true
echo "=== kqapro ${ARM}/${TAG} done ($(du -sh "${RUN_DIR}" | cut -f1)) ==="
