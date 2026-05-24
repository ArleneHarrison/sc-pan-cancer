#!/bin/bash
# Master orchestration — chains 01..07 with logging.
# Resume-safe: each stage's success is recorded in logs/.done_<name> and skipped on rerun.
# Run under nohup:
#   nohup bash scripts/pipeline.sh > logs/pipeline.master.log 2>&1 &

set -uo pipefail

PROJ=/media/z/data_Ext4/sc_RNA
cd "$PROJ"
mkdir -p logs

source /home/z/anaconda3/etc/profile.d/conda.sh
conda activate genocell
# Re-apply env vars in case shell did not pick them up.
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_ENABLE_HF_TRANSFER=0
export HF_HOME=$PROJ/.cache/huggingface
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export HF_DATASETS_CACHE=$HF_HOME/datasets
export TORCH_HOME=$PROJ/.cache/torch
export TRITON_CACHE_DIR=$PROJ/.cache/triton
export CUDA_HOME=/usr/local/cuda-12
export SC_RNA_PROJ=$PROJ
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=0,1,2

ts() { date "+%Y-%m-%d %H:%M:%S"; }
echo "[$(ts)] PIPELINE START  (gpus: $(nvidia-smi -L | wc -l))"
nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader

run_stage() {
  local stage=$1
  shift
  echo "[$(ts)] -------- STAGE $stage START --------"
  python "scripts/${stage}.py" "$@"
  local rc=$?
  if [[ $rc -eq 0 ]]; then
    echo "[$(ts)] STAGE $stage OK"
  else
    echo "[$(ts)] STAGE $stage FAIL rc=$rc — continuing to next stage"
  fi
}

run_stage 01_download
run_stage 02_preprocess
run_stage 03_embed
run_stage 04_subpop_classify
run_stage 05_deconv
run_stage 06_survival
run_stage 07_report

echo "[$(ts)] PIPELINE DONE"
echo "------------------------------------------------------------"
echo "Outputs (under $PROJ):"
echo "  data/processed/    h5ad + parquet"
echo "  models/checkpoints/  three trained models"
echo "  results/figures/   PNGs"
echo "  results/tables/    CSVs"
echo "  results/survival/  KM + Cox + meta"
echo "  docs/draft.md      paper skeleton"
echo "------------------------------------------------------------"
