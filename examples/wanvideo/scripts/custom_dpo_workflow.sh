#!/usr/bin/env bash
# Complete DPO Custom Dataset Workflow - One Command

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

print_step() {
    echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${BLUE}▶ $1${NC}"
    echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
}

print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

print_error() {
    echo -e "${RED}✗ $1${NC}"
}

print_info() {
    echo -e "${YELLOW}ℹ $1${NC}"
}

print_step "DPO Custom Dataset Workflow - Complete Pipeline"

# Check requirements
if [ -z "$1" ] || [ "$1" = "-h" ] || [ "$1" = "--help" ]; then
    echo ""
    echo "Usage: bash custom_dpo_workflow.sh <videos_dir> [options]"
    echo ""
    echo "Arguments:"
    echo "  videos_dir              Directory containing custom-named videos"
    echo ""
    echo "Options:"
    echo "  --output-dir <dir>      Output directory (default: dpo_custom_output)"
    echo "  --prompts <file>        Prompts file (default: empty)"
    echo "  --no-verify             Skip verification step"
    echo "  --no-convert            Skip conversion (assume already converted)"
    echo "  --preprocess            Enable preprocessing"
    echo "  --train                 Start training"
    echo "  --batch-size <n>        Batch size (default: 2)"
    echo "  --num-epochs <n>        Number of epochs (default: 10)"
    echo "  --help, -h              Show this help"
    echo ""
    echo "Examples:"
    echo "  bash custom_dpo_workflow.sh ./videos"
    echo "  bash custom_dpo_workflow.sh ./videos --output-dir ./my_output --train"
    echo "  bash custom_dpo_workflow.sh ./videos --prompts ./prompts.txt --preprocess --train"
    echo ""
    exit 0
fi

VIDEOS_DIR="$1"
OUTPUT_DIR="dpo_custom_output"
PROMPTS_FILE=""
VERIFY=true
CONVERT=true
PREPROCESS=false
TRAIN=false
BATCH_SIZE=2
NUM_EPOCHS=10

# Parse options
shift
while [ $# -gt 0 ]; do
    case "$1" in
        --output-dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --prompts)
            PROMPTS_FILE="$2"
            shift 2
            ;;
        --no-verify)
            VERIFY=false
            shift
            ;;
        --no-convert)
            CONVERT=false
            shift
            ;;
        --preprocess)
            PREPROCESS=true
            shift
            ;;
        --train)
            TRAIN=true
            shift
            ;;
        --batch-size)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --num-epochs)
            NUM_EPOCHS="$2"
            shift 2
            ;;
        *)
            print_error "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Verify inputs
if [ ! -d "$VIDEOS_DIR" ]; then
    print_error "Videos directory not found: $VIDEOS_DIR"
    exit 1
fi

# Create output directory
mkdir -p "$OUTPUT_DIR"

echo ""
print_info "Videos directory: $VIDEOS_DIR"
print_info "Output directory: $OUTPUT_DIR"
if [ ! -z "$PROMPTS_FILE" ] && [ -f "$PROMPTS_FILE" ]; then
    print_info "Prompts file: $PROMPTS_FILE"
fi
print_info "Batch size: $BATCH_SIZE"
print_info "Number of epochs: $NUM_EPOCHS"
echo ""

# Step 1: Verify
if [ "$VERIFY" = true ]; then
    print_step "Step 1: Verify Video Files"
    python examples/wanvideo/scripts/verify_custom_dpo_videos.py \
        "$VIDEOS_DIR" \
        "${OUTPUT_DIR}/verification_report.json"
    print_success "Verification completed"
    echo ""
fi

# Step 2: Convert
if [ "$CONVERT" = true ]; then
    print_step "Step 2: Convert Dataset to DPO Format"
    
    CONVERT_ARGS=(
        "--input_dir" "$VIDEOS_DIR"
        "--output_dir" "${OUTPUT_DIR}/dataset"
        "--copy_videos"
        "--validate"
        "--stats"
    )
    
    if [ ! -z "$PROMPTS_FILE" ] && [ -f "$PROMPTS_FILE" ]; then
        CONVERT_ARGS+=("--prompts_file" "$PROMPTS_FILE")
    fi
    
    python examples/wanvideo/scripts/adapt_custom_dpo_dataset.py "${CONVERT_ARGS[@]}"
    print_success "Dataset conversion completed"
    echo ""
    
    DATASET_DIR="${OUTPUT_DIR}/dataset"
else
    DATASET_DIR="${OUTPUT_DIR}/dataset"
    if [ ! -d "$DATASET_DIR" ]; then
        print_error "Dataset directory not found: $DATASET_DIR"
        print_error "Please run without --no-convert first"
        exit 1
    fi
    print_info "Using existing dataset: $DATASET_DIR"
    echo ""
fi

# Step 3: Preprocess (optional)
if [ "$PREPROCESS" = true ]; then
    print_step "Step 3: Preprocess Data (VAE Encoding)"
    
    python examples/wanvideo/model_training/train.py \
        --model_paths model_type:Wan-AI/Wan2.2-TI2V-5B \
        --dataset_base_path "$DATASET_DIR" \
        --dataset_metadata_path "${DATASET_DIR}/metadata.jsonl" \
        --trainable_models dit \
        --task dpo:data_process \
        --num_epochs 1 \
        --num_frames 32 \
        --height 512 \
        --width 512 \
        --output_path "${OUTPUT_DIR}/preprocessed"
    
    print_success "Data preprocessing completed"
    echo ""
    
    TRAIN_DATASET_DIR="${OUTPUT_DIR}/preprocessed"
    TRAIN_TASK="dpo:train"
else
    TRAIN_DATASET_DIR="$DATASET_DIR"
    TRAIN_TASK="dpo"
fi

# Step 4: Train (optional)
if [ "$TRAIN" = true ]; then
    print_step "Step 4: Start DPO Training"
    
    python examples/wanvideo/model_training/train.py \
        --model_paths model_type:Wan-AI/Wan2.2-TI2V-5B \
        --dataset_base_path "$TRAIN_DATASET_DIR" \
        --dataset_metadata_path "${TRAIN_DATASET_DIR}/metadata.jsonl" \
        --trainable_models dit \
        --task "$TRAIN_TASK" \
        --num_frames 32 \
        --height 512 \
        --width 512 \
        --batch_size "$BATCH_SIZE" \
        --gradient_accumulation_steps 2 \
        --num_epochs "$NUM_EPOCHS" \
        --learning_rate 1e-4 \
        --dpo_beta 500.0 \
        --output_path "${OUTPUT_DIR}/training" \
        --use_gradient_checkpointing
    
    print_success "Training completed"
    echo ""
fi

# Summary
echo ""
print_step "Workflow Completed"
echo ""
print_success "Output directory: $OUTPUT_DIR"

if [ -d "${OUTPUT_DIR}/dataset" ]; then
    echo ""
    print_info "Dataset:"
    echo -e "  ${BLUE}Converted dataset:${NC} ${OUTPUT_DIR}/dataset"
    echo -e "  ${BLUE}Metadata:${NC} ${OUTPUT_DIR}/dataset/metadata.jsonl"
fi

if [ "$PREPROCESS" = true ] && [ -d "${OUTPUT_DIR}/preprocessed" ]; then
    echo ""
    print_info "Preprocessed data:"
    echo -e "  ${BLUE}Location:${NC} ${OUTPUT_DIR}/preprocessed"
fi

if [ "$TRAIN" = true ] && [ -d "${OUTPUT_DIR}/training" ]; then
    echo ""
    print_info "Training output:"
    echo -e "  ${BLUE}Checkpoints:${NC} ${OUTPUT_DIR}/training"
    echo -e "  ${BLUE}Logs:${NC} ${OUTPUT_DIR}/training"
fi

echo ""
print_info "Next steps:"

if [ "$TRAIN" = false ]; then
    echo "  1. View converted dataset: ls -lah ${OUTPUT_DIR}/dataset/"
    echo "  2. Check metadata: head ${OUTPUT_DIR}/dataset/metadata.jsonl"
    echo "  3. Start training with: bash $0 $VIDEOS_DIR --no-verify --no-convert --train"
else
    echo "  1. Monitor training: tail -f ${OUTPUT_DIR}/training/logs/training.log"
    echo "  2. Check checkpoints: ls -lah ${OUTPUT_DIR}/training/"
fi

echo ""
print_success "All done! ✨"
