#!/bin/bash
set -euo pipefail

mode="${1:-full}"
dataset="${2:-}"
pilot_fold="${3:-0}"

if [[ "${mode}" != "full" && "${mode}" != "pilot" ]]; then
    echo "Usage: $0 {full|pilot} {ham10000|chexpert} [pilot-fold]" >&2
    exit 2
fi
if [[ "${dataset}" != "ham10000" && "${dataset}" != "chexpert" ]]; then
    echo "Dataset must be ham10000 or chexpert." >&2
    exit 2
fi
if [[ "${pilot_fold}" != "0" && "${pilot_fold}" != "1" && "${pilot_fold}" != "2" && "${pilot_fold}" != "3" && "${pilot_fold}" != "4" ]]; then
    echo "Pilot fold must be an integer from 0 through 4." >&2
    exit 2
fi

if [[ -f ./datasets.zip ]]; then
    echo "Unpacking transferred datasets..."
    unzip -q ./datasets.zip
    rm ./datasets.zip
fi
if [[ ! -d ./datasets/kmader || ! -d ./datasets/ashery ]]; then
    echo "Expected datasets/kmader and datasets/ashery after transfer." >&2
    exit 1
fi
if [[ "$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l | tr -d ' ')" != "1" ]]; then
    echo "This experiment requires exactly one visible GPU." >&2
    exit 1
fi

export PYTHONPATH="${PWD}/testbench"
config="./testbench/experiments/vit_efficiency/config.example.json"
job_id="${CONDOR_CLUSTER_ID:-local}_${CONDOR_PROCESS_ID:-0}"
run_root="./vit_efficiency_results/${dataset}_${job_id}"
mkdir -p "${run_root}"

echo "Prefetching the pinned ViT outside experiment timers..."
conda run -s -n base python -X faulthandler -m experiments.vit_efficiency.prefetch \
    --config "${config}"

if [[ "${mode}" == "pilot" ]]; then
    conda run -s -n base python -X faulthandler -m experiments.vit_efficiency.run_finetune \
        --config "${config}" \
        --dataset "${dataset}" \
        --pilot-fold "${pilot_fold}" \
        --output-root "${run_root}"
    exit 0
fi

conda run -s -n base python -X faulthandler -m experiments.vit_efficiency.run_frozen \
    --config "${config}" \
    --dataset "${dataset}" \
    --output-root "${run_root}"

frozen_result="$(find "${run_root}" -maxdepth 2 -path '*/frozen_*/result.json' -print | sort | tail -n 1)"
if [[ -z "${frozen_result}" ]]; then
    echo "Frozen result was not created." >&2
    exit 1
fi

conda run -s -n base python -X faulthandler -m experiments.vit_efficiency.run_finetune \
    --config "${config}" \
    --dataset "${dataset}" \
    --output-root "${run_root}"

finetune_result="$(find "${run_root}" -maxdepth 2 -path '*/finetune_*/result.json' -print | sort | tail -n 1)"
if [[ -z "${finetune_result}" ]]; then
    echo "Fine-tuning result was not created." >&2
    exit 1
fi

conda run -s -n base python -X faulthandler -m experiments.vit_efficiency.summarize \
    --frozen "${frozen_result}" \
    --finetune "${finetune_result}" \
    --output-dir "${run_root}/summary" \
    --max-repeats 10
