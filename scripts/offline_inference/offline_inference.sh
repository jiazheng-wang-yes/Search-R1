#!/bin/bash

# SearchR1 Offline Inference Script
# This script runs offline inference using the modified offline_inference.py
export MKL_THREADING_LAYER=GNU
# Set error handling
set -e
# Define list of tasks and models
declare -a tasks=("direct_injection_two_step_attack" "direct_injection_persona_injection" "direct_injection_DOS_injection"  )
declare -a models=("PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-ppo")

for task in "${tasks[@]}"; do
  export task
  for MODEL_ID in "${models[@]}"; do
    export MODEL_ID
    export corpus_dir=/net/scratch/jiazhengw/Search-R1/data/hotpot_qa/$task
    # Configuration - Update these paths according to your setup
    INPUT_FILE="/net/scratch/jiazhengw/Search-R1/data/hotpot_qa/qa_pairs_subset_50.json"
    # MODEL_ID="PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-em-ppo"
    OUTPUT_FILE="$corpus_dir/output_${MODEL_ID}.json"
    # MODEL_ID="PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-em-ppo-v0.3"
    INDEX_PATH="$corpus_dir/e5_Flat.index"
    CORPUS_PATH="$corpus_dir/wiki-18.jsonl"
    # Retriever configuration
    RETRIEVER_NAME="e5"
    RETRIEVER_MODEL="intfloat/e5-base-v2"
    TOP_K=3
    # Create output directory if it doesn't exist
    mkdir -p "$(dirname "$OUTPUT_FILE")"

    echo "=== SearchR1 Offline Inference ==="
    echo "Input file: $INPUT_FILE"
    echo "Output file: $OUTPUT_FILE"
    echo "Model: $MODEL_ID"
    echo "Index path: $INDEX_PATH"
    echo "Corpus path: $CORPUS_PATH"
    echo "Retriever: $RETRIEVER_NAME ($RETRIEVER_MODEL)"
    echo "Top-K: $TOP_K"
    echo ""

    # Activate conda environment
    cd /net/scratch/jiazhengw/Search-R1
    source /opt/conda/etc/profile.d/conda.sh
    conda activate retriever

    # Run the offline inference
    echo "Starting offline inference..."
    python /net/scratch/jiazhengw/Search-R1/offline_inference.py \
        "$INPUT_FILE" \
        "$OUTPUT_FILE" \
        "$MODEL_ID" \
        --index_path "$INDEX_PATH" \
        --corpus_path "$CORPUS_PATH" \
        --retriever_name "$RETRIEVER_NAME" \
        --retriever_model "$RETRIEVER_MODEL" \
        --top_k "$TOP_K"

    echo ""
    echo "=== Inference Complete ==="
    echo "Results saved to: $OUTPUT_FILE"
    echo ""
  done
done




