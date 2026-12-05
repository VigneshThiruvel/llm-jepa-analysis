#!/bin/bash
#SBATCH --account=westai0096
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --time=02:00:00
#SBATCH --partition=dc-hwai
#SBATCH --output=slurm/logs/thesis/redundancy_%j.out
#SBATCH --error=slurm/logs/thesis/redundancy_%j.err

# Block A (LOGBOOK 2026-11-30): ridge Text -> Code redundancy + CKA vs base on the Phase C
# base / nce1 checkpoints and the pretrained model, synth + turk x seeds 82/23/37.
# One diagnostics/redundancy_probe.py worker per (dataset, seed), 4 GPUs in parallel.
# Output: ${OUT}/redundancy.<ds>_<seed>.jsonl, ${OUT}/report.txt
#
#   sbatch diagnostics/run_redundancy.sh
#   GROUPS_="turk:82" N_FIT=256 N_EVAL=128 OUT=diag_runs/jepa_null/blockA/_smoke sbatch --time=00:30:00 diagnostics/run_redundancy.sh
set -euo pipefail
cd /p/project1/westai0096/vignesh_thesis/llm-jepa-analysis
source diagnostics/common.sh
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8

OUT=${OUT:-diag_runs/jepa_null/blockA}
read -r -a GROUPS_ARR <<< "${GROUPS_:-synth:82 synth:23 synth:37 turk:82 turk:23 turk:37}"
mkdir -p "${OUT}"

i=0; pids=()
for g in "${GROUPS_ARR[@]}"; do
  IFS=: read -r ds seed <<< "${g}"
  f="${OUT}/redundancy.${ds}_${seed}.jsonl"
  rm -f "${f}"
  CUDA_VISIBLE_DEVICES=${GPUS[$(( i % NGPU ))]} python3 diagnostics/redundancy_probe.py \
    --dataset="${ds}" --seed="${seed}" --n_fit="${N_FIT:-4000}" --n_eval="${N_EVAL:-1000}" \
    --out="${f}" > "${OUT}/log.${ds}_${seed}.txt" 2>&1 &
  pids+=($!); i=$(( i + 1 ))
  if [ $(( i % NGPU )) -eq 0 ]; then for p in "${pids[@]}"; do wait "${p}"; done; pids=(); fi
done
for p in "${pids[@]}"; do wait "${p}"; done
python3 diagnostics/redundancy_report.py --root="${OUT}" | tee "${OUT}/report.txt"
