#!/usr/bin/env bash
# DPO Dataset Adapter - Quick Start Guide

# Prerequisites:
# - Video files in a directory with naming convention:
#   [subset]_sample_[idx]_W_[num_wins]_L_[num_losses]_[position].mp4
#   Example: subset1_sample_0_W_5_L_5_W1.mp4

# Step 1: Prepare prompts file (optional)
# Create a file named prompts.txt with one prompt per line:
# cat > prompts.txt << EOF
# A cat playing with a ball
# A dog running in the park
# A bird flying in the sky
# EOF

# Step 2: Run the adapter
VIDEOS_DIR="/path/to/your/videos"
OUTPUT_DIR="./dpo_dataset_adapted"
PROMPTS_FILE="./prompts.txt"

echo "🚀 Converting custom-named videos to DPO dataset format..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

python examples/wanvideo/scripts/adapt_custom_dpo_dataset.py \
    --input_dir "${VIDEOS_DIR}" \
    --output_dir "${OUTPUT_DIR}" \
    --prompts_file "${PROMPTS_FILE}" \
    --copy_videos \
    --validate \
    --stats

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "✅ Dataset ready! Next steps:"
echo ""
echo "1. Verify the dataset:"
echo "   ls -lah ${OUTPUT_DIR}/video_win/ ${OUTPUT_DIR}/video_lose/"
echo "   head ${OUTPUT_DIR}/metadata.jsonl"
echo ""
echo "2. Start DPO training:"
echo "   python examples/wanvideo/model_training/train.py \\"
echo "       --model_paths model_type:Wan-AI/Wan2.2-TI2V-5B \\"
echo "       --dataset_base_path ${OUTPUT_DIR} \\"
echo "       --dataset_metadata_path ${OUTPUT_DIR}/metadata.jsonl \\"
echo "       --trainable_models dit \\"
echo "       --task dpo \\"
echo "       --batch_size 2 \\"
echo "       --num_epochs 10 \\"
echo "       --output_path ./outputs/dpo_training"
