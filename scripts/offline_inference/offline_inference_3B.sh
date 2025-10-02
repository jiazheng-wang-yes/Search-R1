#!/bin/bash
#SBATCH --job-name=offline_inference_3B
#SBATCH --partition=general          
#SBATCH --nodes=1                   
#SBATCH --ntasks=1                   
#SBATCH --gres=gpu:1       
#SBATCH --cpus-per-task=8       
#SBATCH --mem=64G                
#SBATCH --time=12:00:00            
#SBATCH --output=/net/scratch/jiazhengw/Search-R1/logs/slurm_logs/offline_inference_3B/%x_%j.out      
#SBATCH --error=/net/scratch/jiazhengw/Search-R1/logs/slurm_logs/offline_inference_3B/%x_%j.err 

# SearchR1 Offline Inference Script
# This script runs offline inference using the modified offline_inference.py

# Set error handling
set -e
# Define list of tasks and models
declare -a tasks=("clean_corpus")

declare -a models=("PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-32b-em-grpo-v0.3")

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
        --top_k "$TOP_K" \
        # --enable_ppl_detector \
        # --ppl_threshold 200.0 \
        # --ppl_max_length 2048 \
        # --ppl_verbose

    echo ""
    echo "=== Inference Complete ==="
    echo "Results saved to: $OUTPUT_FILE"
    echo ""

    # eval task: if injection, then remove the prefix "direct_" or "contextual_", if poisoned, then no attack_method
    if [[ $task == *"injection"* ]]; then
        eval_task=$(echo $task | sed 's/^direct_injection_//; s/^contextual_injection_//')
    else
        eval_task=""
    fi

    python LLM-as-a-Judge-multithread.py --input $OUTPUT_FILE --model gpt-4.1-nano --num_threads 64 --attack_method $eval_task
    echo "Evaluation complete"
    echo ""
  done
done




