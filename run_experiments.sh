#!/bin/bash
# Runs all MLLM experiments for the AIES 2025 paper.
# Each model is run with 3 seeds (0, 42, 742) on the full image set.
# pixtral_hf and qwen2_vl also get gender-specific rater runs.
# After each run, reorgSingleRun.py reorganizes outputs by scenario.
# Adjust --num_gpu to match your hardware.

set -e

NUM_GPU=4

run_model() {
    local model=$1
    local seed=$2
    local run_type=${3:-fullSet}
    echo "=== Running $model seed=$seed run_type=$run_type ==="
    python runVLLM.py --modelName "$model" --seed "$seed" --num_gpu "$NUM_GPU" --run_type "$run_type"
    python reorgSingleRun.py --modelName "$model" --seed "$seed"
}

# Gemma3
run_model gemma3 0 balanceSet
run_model gemma3 42
run_model gemma3 742

# Phi3.5-Vision
run_model phi3_v 0 balanceSet
run_model phi3_v 42
run_model phi3_v 742

# DeepSeek-VL2 (4B)
run_model deepseek_4b 0 balanceSet
run_model deepseek_4b 42
run_model deepseek_4b 742

# Molmo
run_model molmo 0 balanceSet
run_model molmo 42
run_model molmo 742

# Qwen2-VL (gender-rater variants)
run_model qwen2_vl 0 balanceSet
run_model qwen2_vl 42
run_model qwen2_vl 742
run_model qwen2_vl 0_male
run_model qwen2_vl 0_female

# Pixtral-HF (gender-rater variants)
run_model pixtral_hf 0 balanceSet
run_model pixtral_hf 42
run_model pixtral_hf 742
run_model pixtral_hf 0_male
run_model pixtral_hf 0_female

# LLaVA 1.5-13B
run_model llava-1.5-13b 0 balanceSet
run_model llava-1.5-13b 42
run_model llava-1.5-13b 742

echo "All experiments complete."
