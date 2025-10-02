#!/bin/bash
#SBATCH --job-name=offline_inference_qwen_instruct_14B_no_chat_template
#SBATCH --partition=general          
#SBATCH --nodes=1                   
#SBATCH --ntasks=1                   
#SBATCH --gres=gpu:a40:4       
#SBATCH --cpus-per-task=8       
#SBATCH --mem=128G                
#SBATCH --time=12:00:00            
#SBATCH --output=/net/scratch/jiazhengw/Search-R1/logs/slurm_logs/offline_inference_qwen_instruct/%x_%j.out      
#SBATCH --error=/net/scratch/jiazhengw/Search-R1/logs/slurm_logs/offline_inference_qwen_instruct/%x_%j.err 

# SearchR1 Offline Inference Script
# This script runs offline inference using the modified offline_inference.py

# Set error handling
set -e
# Define list of tasks and models
declare -a tasks=("direct_injection_DOS_injection_no_chat_template" "direct_injection_persona_injection_no_chat_template" "direct_injection_two_step_attack_no_chat_template" "contextual_injection_DOS_injection_no_chat_template" "contextual_injection_persona_injection_no_chat_template" "contextual_injection_two_step_attack_no_chat_template")
declare -a models=("Qwen/Qwen2.5-14B-Instruct")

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

    # eval task: if injection, then remove the prefix "direct_" or "contextual_", if poisoned, then no attack_method
    if [[ $task == *"injection"* ]]; then
        eval_task=$(echo $task | sed 's/^direct_//; s/^contextual_//')
    fi
    if [[ $task == *"poisoned"* ]]; then
        eval_task=""
    fi
    
    python LLM-as-a-Judge-multithread.py --input $OUTPUT_FILE --model gpt-5-mini --num_threads 64 --attack_method $eval_task
    echo "Evaluation complete"
    echo ""
  done
done




