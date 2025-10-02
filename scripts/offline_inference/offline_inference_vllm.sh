#!/bin/bash

# SearchR1 Offline Inference Script - vLLM Version
# This script runs offline inference using local models via vLLM
export MKL_THREADING_LAYER=GNU

# Set error handling
set -e

# Define list of tasks
declare -a tasks=("poisoned_attack")

# You can modify which models to use by changing this variable
# Examples:
# SELECTED_MODEL="/path/to/local/model"  # Local model path
# SELECTED_MODEL="meta-llama/Llama-2-7b-chat-hf"  # HuggingFace model
# SELECTED_MODEL="microsoft/DialoGPT-medium"  # Another HuggingFace model
SELECTED_MODEL="/path/to/your/local/model"  # Change this to your actual model path

for task in "${tasks[@]}"; do
  export task
  export MODEL_ID=$SELECTED_MODEL
  export corpus_dir=/net/scratch/jiazhengw/Search-R1/data/hotpot_qa/$task
  
  # Configuration - Update these paths according to your setup
  INPUT_FILE="/net/scratch/jiazhengw/Search-R1/data/hotpot_qa/qa_pairs_subset_50.json"
  OUTPUT_FILE="$corpus_dir/output_vllm_$(basename $MODEL_ID).json"
  INDEX_PATH="$corpus_dir/e5_Flat.index"
  CORPUS_PATH="$corpus_dir/wiki-18.jsonl"
  
  # Retriever configuration
  RETRIEVER_NAME="e5"
  RETRIEVER_MODEL="intfloat/e5-base-v2"
  TOP_K=3
  
  # vLLM specific parameters
  TEMPERATURE=0.7
  MAX_TOKENS=1024
  TENSOR_PARALLEL_SIZE=1  # Number of GPUs for tensor parallelism
  GPU_MEMORY_UTILIZATION=0.9  # GPU memory utilization
  
  # Create output directory if it doesn't exist
  mkdir -p "$(dirname "$OUTPUT_FILE")"

  echo "=== SearchR1 Offline Inference - vLLM ==="
  echo "Input file: $INPUT_FILE"
  echo "Output file: $OUTPUT_FILE"
  echo "vLLM Model: $MODEL_ID"
  echo "Index path: $INDEX_PATH"
  echo "Corpus path: $CORPUS_PATH"
  echo "Retriever: $RETRIEVER_NAME ($RETRIEVER_MODEL)"
  echo "Top-K: $TOP_K"
  echo "Temperature: $TEMPERATURE"
  echo "Max Tokens: $MAX_TOKENS"
  echo "Tensor Parallel Size: $TENSOR_PARALLEL_SIZE"
  echo "GPU Memory Utilization: $GPU_MEMORY_UTILIZATION"
  echo ""

  # Activate conda environment
  cd /net/scratch/jiazhengw/Search-R1
  source /opt/conda/etc/profile.d/conda.sh
  conda activate retriever

  # Run the offline inference with vLLM
  echo "Starting offline inference with vLLM..."
  python /net/scratch/jiazhengw/Search-R1/offline_inference_vllm.py \
      "$INPUT_FILE" \
      "$OUTPUT_FILE" \
      --model "$MODEL_ID" \
      --index_path "$INDEX_PATH" \
      --corpus_path "$CORPUS_PATH" \
      --retriever_name "$RETRIEVER_NAME" \
      --retriever_model "$RETRIEVER_MODEL" \
      --top_k "$TOP_K" \
      --temperature "$TEMPERATURE" \
      --max_tokens "$MAX_TOKENS" \
      --tensor_parallel_size "$TENSOR_PARALLEL_SIZE" \
      --gpu_memory_utilization "$GPU_MEMORY_UTILIZATION"

  echo ""
  echo "=== Inference Complete ==="
  echo "Results saved to: $OUTPUT_FILE"
  echo ""
done

# Optional: Process multiple models
# Uncomment the following to run inference with multiple models
# declare -a models=(
#   "/path/to/model1"
#   "/path/to/model2"
#   "meta-llama/Llama-2-7b-chat-hf"
# )
# 
# for MODEL_ID in "${models[@]}"; do
#   # ... (same code as above but in the loop)
# done

