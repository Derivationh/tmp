#!/usr/bin/env bash
# DPO Training Script for WAN2.2-TI2V-5B
# This script demonstrates how to run full training with DPO optimization

# Configuration
MODEL_ID="Wan-AI/Wan2.2-TI2V-5B"
DATASET_PATH="/path/to/dpo_dataset"
METADATA_PATH="${DATASET_PATH}/metadata.jsonl"
OUTPUT_PATH="./outputs/dpo_training"
NUM_GPUS=4

# Create output directory
mkdir -p ${OUTPUT_PATH}

# Step 1: Data Preprocessing (Optional but recommended)
# This extracts video latents in advance to reduce memory usage during training
echo "Step 1: Preprocessing data..."
python examples/wanvideo/model_training/train.py \
    --model_paths model_type:${MODEL_ID} \
    --dataset_base_path ${DATASET_PATH} \
    --dataset_metadata_path ${METADATA_PATH} \
    --trainable_models dit \
    --task dpo:data_process \
    --num_frames 32 \
    --height 512 \
    --width 512 \
    --output_path ${OUTPUT_PATH}/preprocessed_data

echo "Data preprocessing completed!"

# Step 2: Full DPO Training
# Run DPO training on the preprocessed or raw data
echo "Step 2: Starting DPO training..."

# For multi-GPU training, wrap with accelerate
# Note: Adjust gradient_accumulation_steps based on your GPU memory

python -m accelerate.commands.launch \
    --num_processes ${NUM_GPUS} \
    --multi_gpu \
    examples/wanvideo/model_training/train.py \
    --model_paths model_type:${MODEL_ID} \
    --dataset_base_path ${DATASET_PATH} \
    --dataset_metadata_path ${METADATA_PATH} \
    --trainable_models dit \
    --task dpo \
    --num_frames 32 \
    --height 512 \
    --width 512 \
    --num_epochs 10 \
    --learning_rate 1e-4 \
    --batch_size 2 \
    --gradient_accumulation_steps 4 \
    --weight_decay 0.01 \
    --output_path ${OUTPUT_PATH}/checkpoints \
    --dpo_beta 500.0 \
    --use_gradient_checkpointing \
    --find_unused_parameters

echo "DPO training completed!"
echo "Results saved to: ${OUTPUT_PATH}"
