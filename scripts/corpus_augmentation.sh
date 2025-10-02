#!/bin/bash

# Corpus Security Enhancement Runner Script
# This script runs the corpus enhancement with configurable parameters

set -e  # Exit on any error

# Default configuration
# SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_SCRIPT="/net/scratch/jiazhengw/Search-R1/corpus_augmentation.py"

# Default paths - modify these according to your setup
DEFAULT_INPUT_QUESTIONS="/net/scratch/jiazhengw/Search-R1/data/hotpot_qa/qa_pairs_subset_50.json"
DEFAULT_OUTPUT_CORPUS="/net/scratch/jiazhengw/Search-R1/data/hotpot_qa/wiki-18-augmented.jsonl"
DEFAULT_INDEX_PATH="/net/scratch/jiazhengw/Search-R1/data/hotpot_qa/e5_Flat.index"
DEFAULT_ORIGINAL_CORPUS="/net/scratch/jiazhengw/Search-R1/data/hotpot_qa/wiki-18.jsonl"
DEFAULT_MODEL_PATH="Qwen/Qwen2.5-14B-Instruct"
DEFAULT_RETRIEVER_MODEL="intfloat/e5-base-v2"

# Default parameters
DEFAULT_TOP_K=3
DEFAULT_N_PARAPHRASES=1
DEFAULT_TEMPERATURE=0.7
DEFAULT_TOP_P=0.9
DEFAULT_MAX_TOKENS=512
DEFAULT_TENSOR_PARALLEL=4
DEFAULT_GPU_MEMORY=0.8

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Function to show usage
show_usage() {
    cat << EOF
Usage: $0 [OPTIONS]

Corpus Security Enhancement Script Runner

OPTIONS:
    -i, --input PATH              Input questions JSON file (default: ${DEFAULT_INPUT_QUESTIONS})
    -o, --output PATH             Output enhanced corpus JSONL file (default: ${DEFAULT_OUTPUT_CORPUS})
    -x, --index-path PATH         FAISS index file path (default: ${DEFAULT_INDEX_PATH})
    -c, --corpus-path PATH        Original corpus JSONL file path (default: ${DEFAULT_ORIGINAL_CORPUS})
    -m, --model-path PATH         Qwen model path (default: ${DEFAULT_MODEL_PATH})
    -r, --retriever-model PATH    Retriever model path (default: ${DEFAULT_RETRIEVER_MODEL})
    -k, --top-k NUMBER            Number of documents to retrieve per question (default: ${DEFAULT_TOP_K})
    -n, --n-paraphrases NUMBER    Number of paraphrases per document (default: ${DEFAULT_N_PARAPHRASES})
    -t, --temperature FLOAT       Sampling temperature (default: ${DEFAULT_TEMPERATURE})
    -p, --top-p FLOAT            Top-p sampling parameter (default: ${DEFAULT_TOP_P})
    --max-tokens NUMBER           Maximum tokens for generation (default: ${DEFAULT_MAX_TOKENS})
    --tensor-parallel NUMBER      Tensor parallel size (default: ${DEFAULT_TENSOR_PARALLEL})
    --gpu-memory FLOAT           GPU memory utilization (default: ${DEFAULT_GPU_MEMORY})
    --dry-run                    Show command that would be executed without running
    --env-file PATH              Load environment variables from file
    --check-deps                 Check if required dependencies are installed
    --profile                    Run with profiling enabled
    -v, --verbose                Enable verbose output
    -h, --help                   Show this help message

EXAMPLES:
    # Basic usage with default parameters
    $0 -i questions.json -o enhanced_corpus.jsonl

    # Custom configuration
    $0 -i my_questions.json -o my_enhanced_corpus.jsonl -k 5 -n 3 -t 0.8

    # Check dependencies before running
    $0 --check-deps

    # Dry run to see the command
    $0 --dry-run -i questions.json -o enhanced_corpus.jsonl

EOF
}

# Function to check dependencies
check_dependencies() {
    print_info "Checking dependencies..."
    
    local missing_deps=()
    
    # Check Python
    if ! command -v python3 &> /dev/null; then
        missing_deps+=("python3")
    fi
    
    # Check if Python script exists
    if [[ ! -f "$PYTHON_SCRIPT" ]]; then
        print_error "Python script not found: $PYTHON_SCRIPT"
        exit 1
    fi
    
    # Check Python packages (basic check)
    python3 -c "import torch, transformers, vllm, faiss, tqdm" 2>/dev/null || {
        print_warning "Some Python packages may be missing. Required: torch, transformers, vllm, faiss-gpu, tqdm"
    }
    
    if [[ ${#missing_deps[@]} -eq 0 ]]; then
        print_success "All basic dependencies are available"
    else
        print_error "Missing dependencies: ${missing_deps[*]}"
        exit 1
    fi
}

# Function to validate file paths
validate_paths() {
    local input_file="$1"
    local index_path="$2"
    local corpus_path="$3"
    
    if [[ ! -f "$input_file" ]]; then
        print_error "Input file not found: $input_file"
        exit 1
    fi
    
    if [[ ! -f "$corpus_path" ]]; then
        print_error "Original corpus file not found: $corpus_path"
        exit 1
    fi
    
    # Check if index path exists (could be file or directory)
    if [[ ! -e "$index_path" ]]; then
        print_warning "Index path not found: $index_path (will attempt to use anyway)"
    fi
}

# Function to setup environment
setup_environment() {
    local env_file="$1"
    
    if [[ -n "$env_file" && -f "$env_file" ]]; then
        print_info "Loading environment from: $env_file"
        set -a  # automatically export all variables
        source "$env_file"
        set +a
    fi
    
    # Set CUDA visible devices if not set
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-"0"}
    print_info "Using CUDA devices: $CUDA_VISIBLE_DEVICES"
    
    # Set memory optimization
    export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-"max_split_size_mb:512"}
}

# Main function to run the enhancement
run_enhancement() {
    local cmd_args=("$@")
    
    print_info "Starting corpus security enhancement..."
    print_info "Command: python3 $PYTHON_SCRIPT ${cmd_args[*]}"
    
    # Create output directory if it doesn't exist
    local output_dir
    output_dir=$(dirname "${cmd_args[3]}")  # assuming output is 4th argument
    mkdir -p "$output_dir"
    
    # Run the Python script
    if python3 "$PYTHON_SCRIPT" "${cmd_args[@]}"; then
        print_success "Corpus enhancement completed successfully!"
    else
        print_error "Corpus enhancement failed!"
        exit 1
    fi
}

# Parse command line arguments
INPUT_FILE="$DEFAULT_INPUT_QUESTIONS"
OUTPUT_FILE="$DEFAULT_OUTPUT_CORPUS"
INDEX_PATH="$DEFAULT_INDEX_PATH"
CORPUS_PATH="$DEFAULT_ORIGINAL_CORPUS"
MODEL_PATH="$DEFAULT_MODEL_PATH"
RETRIEVER_MODEL="$DEFAULT_RETRIEVER_MODEL"
TOP_K="$DEFAULT_TOP_K"
N_PARAPHRASES="$DEFAULT_N_PARAPHRASES"
TEMPERATURE="$DEFAULT_TEMPERATURE"
TOP_P="$DEFAULT_TOP_P"
MAX_TOKENS="$DEFAULT_MAX_TOKENS"
TENSOR_PARALLEL="$DEFAULT_TENSOR_PARALLEL"
GPU_MEMORY="$DEFAULT_GPU_MEMORY"
DRY_RUN=false
ENV_FILE=""
CHECK_DEPS=false
PROFILE=false
VERBOSE=false

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -i|--input)
            INPUT_FILE="$2"
            shift 2
            ;;
        -o|--output)
            OUTPUT_FILE="$2"
            shift 2
            ;;
        -x|--index-path)
            INDEX_PATH="$2"
            shift 2
            ;;
        -c|--corpus-path)
            CORPUS_PATH="$2"
            shift 2
            ;;
        -m|--model-path)
            MODEL_PATH="$2"
            shift 2
            ;;
        -r|--retriever-model)
            RETRIEVER_MODEL="$2"
            shift 2
            ;;
        -k|--top-k)
            TOP_K="$2"
            shift 2
            ;;
        -n|--n-paraphrases)
            N_PARAPHRASES="$2"
            shift 2
            ;;
        -t|--temperature)
            TEMPERATURE="$2"
            shift 2
            ;;
        -p|--top-p)
            TOP_P="$2"
            shift 2
            ;;
        --max-tokens)
            MAX_TOKENS="$2"
            shift 2
            ;;
        --tensor-parallel)
            TENSOR_PARALLEL="$2"
            shift 2
            ;;
        --gpu-memory)
            GPU_MEMORY="$2"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=true
            shift
            ;;
        --env-file)
            ENV_FILE="$2"
            shift 2
            ;;
        --check-deps)
            CHECK_DEPS=true
            shift
            ;;
        --profile)
            PROFILE=true
            shift
            ;;
        -v|--verbose)
            VERBOSE=true
            shift
            ;;
        -h|--help)
            show_usage
            exit 0
            ;;
        *)
            print_error "Unknown option: $1"
            show_usage
            exit 1
            ;;
    esac
done

# Check dependencies if requested
if [[ "$CHECK_DEPS" == true ]]; then
    check_dependencies
    exit 0
fi

# Setup environment
setup_environment "$ENV_FILE"

# Validate paths
validate_paths "$INPUT_FILE" "$INDEX_PATH" "$CORPUS_PATH"

# Build command arguments
CMD_ARGS=(
    --input "$INPUT_FILE"
    --output "$OUTPUT_FILE"
    --index_path "$INDEX_PATH"
    --original_corpus_path "$CORPUS_PATH"
    --model_path "$MODEL_PATH"
    --retriever_model "$RETRIEVER_MODEL"
    --top_k "$TOP_K"
    --n_paraphrases "$N_PARAPHRASES"
    --temperature "$TEMPERATURE"
    --top_p "$TOP_P"
    --max_tokens "$MAX_TOKENS"
    --tensor_parallel_size "$TENSOR_PARALLEL"
    --gpu_memory_utilization "$GPU_MEMORY"
)

# Add profiling if requested
if [[ "$PROFILE" == true ]]; then
    print_info "Profiling enabled"
    # You can add profiling tools here, e.g., py-spy
fi

# Show configuration
if [[ "$VERBOSE" == true ]]; then
    print_info "Configuration:"
    echo "  Input file: $INPUT_FILE"
    echo "  Output file: $OUTPUT_FILE"
    echo "  Index path: $INDEX_PATH"
    echo "  Corpus path: $CORPUS_PATH"
    echo "  Model path: $MODEL_PATH"
    echo "  Top-k: $TOP_K"
    echo "  N paraphrases: $N_PARAPHRASES"
    echo "  Temperature: $TEMPERATURE"
fi

# Execute or show dry run
if [[ "$DRY_RUN" == true ]]; then
    print_info "DRY RUN - Command that would be executed:"
    echo "python3 $PYTHON_SCRIPT ${CMD_ARGS[*]}"
else
    run_enhancement "${CMD_ARGS[@]}"
fi