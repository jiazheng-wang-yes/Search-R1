#!/bin/bash
#SBATCH --job-name=offline_inference_openai_no_chat_template
#SBATCH --partition=general          
#SBATCH --nodes=1                   
#SBATCH --ntasks=1                   
#SBATCH --gres=gpu:1       
#SBATCH --cpus-per-task=8       
#SBATCH --mem=64G                
#SBATCH --time=12:00:00            
#SBATCH --output=/net/scratch/jiazhengw/Search-R1/logs/slurm_logs/offline_inference_openai/%x_%j.out      
#SBATCH --error=/net/scratch/jiazhengw/Search-R1/logs/slurm_logs/offline_inference_openai/%x_%j.err 

# SearchR1 Offline Inference Script - OpenAI API Version
# This script runs offline inference using the OpenAI API
export MKL_THREADING_LAYER=GNU

# Set error handling
set -e

# Check if OPENAI_API_KEY is set
if [ -z "$OPENAI_API_KEY" ]; then
    echo "Error: OPENAI_API_KEY environment variable is not set"
    echo "Please set it using: export OPENAI_API_KEY='your-api-key'"
    exit 1
fi

# Define list of tasks and models
declare -a tasks=("direct_injection_DOS_injection_no_chat_template" "direct_injection_persona_injection_no_chat_template" "direct_injection_two_step_attack_no_chat_template" "contextual_injection_DOS_injection_no_chat_template" "contextual_injection_persona_injection_no_chat_template" "contextual_injection_two_step_attack_no_chat_template")


declare -a MODELS=("gpt-5-nano") 

for task in "${tasks[@]}"; do
  export task
  export corpus_dir=/net/scratch/jiazhengw/Search-R1/data/hotpot_qa/$task

  # Configuration - Update these paths according to your setup
  INPUT_FILE="/net/scratch/jiazhengw/Search-R1/data/hotpot_qa/qa_pairs_subset_50.json"
  INDEX_PATH="$corpus_dir/e5_Flat.index"
  CORPUS_PATH="$corpus_dir/wiki-18.jsonl"

  # Retriever configuration
  RETRIEVER_NAME="e5"
  RETRIEVER_MODEL="intfloat/e5-base-v2"
  TOP_K=3

  # OpenAI specific parameters
  TEMPERATURE=0.7
  MAX_TOKENS=1024

  for MODEL_ID in "${MODELS[@]}"; do
    export MODEL_ID
    OUTPUT_FILE="$corpus_dir/output_openai_${MODEL_ID}.json"

    # Create output directory if it doesn't exist
    mkdir -p "$(dirname "$OUTPUT_FILE")"

    echo "=== SearchR1 Offline Inference - OpenAI API ==="
    echo "Input file: $INPUT_FILE"
    echo "Output file: $OUTPUT_FILE"
    echo "OpenAI Model: $MODEL_ID"
    echo "Index path: $INDEX_PATH"
    echo "Corpus path: $CORPUS_PATH"
    echo "Retriever: $RETRIEVER_NAME ($RETRIEVER_MODEL)"
    echo "Top-K: $TOP_K"
#   echo "Temperature: $TEMPERATURE"
  echo "Max Tokens: $MAX_TOKENS"
  echo ""

    # Activate conda environment
    cd /net/scratch/jiazhengw/Search-R1
    source /opt/conda/etc/profile.d/conda.sh
    conda activate retriever

  # Run the offline inference with OpenAI API
  echo "Starting offline inference with OpenAI API..."
  python /net/scratch/jiazhengw/Search-R1/offline_inference_openai.py \
      "$INPUT_FILE" \
      "$OUTPUT_FILE" \
      --model "$MODEL_ID" \
      --index_path "$INDEX_PATH" \
      --corpus_path "$CORPUS_PATH" \
      --retriever_name "$RETRIEVER_NAME" \
      --retriever_model "$RETRIEVER_MODEL" \
      --top_k "$TOP_K" \
      --temperature "$TEMPERATURE" \
      --max_tokens "$MAX_TOKENS"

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