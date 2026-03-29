# Custom DPO Video Dataset Adapter - Complete Solution

## 📋 Overview

This toolkit provides a complete solution for converting custom-named DPO video datasets to DiffSynth-Studio format for training WAN2.2-TI2V-5B models.

### Naming Convention

Your videos should follow this naming pattern:

```
[subset]_sample_[idx]_W_[num_wins]_L_[num_losses]_[position].mp4
```

**Example:**
```
imagenet_sample_0_W_5_L_5_W1.mp4
├─ subset: imagenet
├─ sample_idx: 0
├─ win count: 5
├─ loss count: 5
└─ position: W1 (first of 5 wins)
```

## 🚀 Quick Start (2 Commands)

### Option 1: One-Line Complete Workflow

```bash
python examples/wanvideo/scripts/dpo_workflow.py \
    --videos_dir ./your_videos \
    --output_dir ./dpo_output \
    --prompts_file ./prompts.txt \
    --train
```

This does everything: verify → convert → train

### Option 2: Step-by-Step

```bash
# Step 1: Verify your videos
python examples/wanvideo/scripts/verify_custom_dpo_videos.py ./your_videos

# Step 2: Convert to DPO format
python examples/wanvideo/scripts/adapt_custom_dpo_dataset.py \
    --input_dir ./your_videos \
    --output_dir ./dpo_dataset \
    --prompts_file ./prompts.txt \
    --copy_videos \
    --validate

# Step 3: Train
python examples/wanvideo/model_training/train.py \
    --model_paths model_type:Wan-AI/Wan2.2-TI2V-5B \
    --dataset_base_path ./dpo_dataset \
    --dataset_metadata_path ./dpo_dataset/metadata.jsonl \
    --task dpo \
    --batch_size 2 \
    --num_epochs 10 \
    --output_path ./training_output
```

## 📁 Tools Included

| Tool | Purpose | Location |
|------|---------|----------|
| **verify_custom_dpo_videos.py** | Check if files match naming pattern | `scripts/` |
| **adapt_custom_dpo_dataset.py** | Convert videos to DPO format | `scripts/` |
| **dpo_workflow.py** | End-to-end automated workflow | `scripts/` |
| **adapt_dpo_quickstart.sh** | Bash template for quick start | `scripts/` |

## 🔍 Understanding Your Videos

### Naming Pattern Breakdown

```
[subset]_sample_[idx]_W_[num_wins]_L_[num_losses]_[position].mp4
```

| Field | Example | Meaning |
|-------|---------|---------|
| `subset` | `imagenet` | Data source identifier |
| `idx` | `0` | Sample index (0, 1, 2, ...) |
| `num_wins` | `5` | Total winning videos for this sample |
| `num_losses` | `5` | Total losing videos for this sample |
| `position` | `W1`, `L2` | Position in group (W=win, L=loss) |

### Example Set

```
imagenet_sample_0_W_5_L_5_W1.mp4  ← 1st of 5 wins for sample 0
imagenet_sample_0_W_5_L_5_W2.mp4  ← 2nd of 5 wins
imagenet_sample_0_W_5_L_5_L1.mp4  ← 1st of 5 losses
imagenet_sample_0_W_5_L_5_L2.mp4  ← 2nd of 5 losses
```

### Pairing Result

After conversion, these are paired as:
```
Pair 1: W1 + L1  (best win + best loss)
Pair 2: W2 + L2  (2nd best win + 2nd best loss)
Pair 3: W3 + L3
...
```

## 🛠️ Detailed Usage

### 1. Verify Videos

Check if your naming convention is correct:

```bash
python examples/wanvideo/scripts/verify_custom_dpo_videos.py /path/to/videos
```

**Output includes:**
- ✅/❌ Status for each file
- 📊 Distribution by subset
- 👥 Win/Loss pairs per sample
- 📄 JSON analysis export

### 2. Convert Dataset

Transform videos into DPO training format:

```bash
python examples/wanvideo/scripts/adapt_custom_dpo_dataset.py \
    --input_dir /path/to/videos \
    --output_dir ./dpo_dataset \
    --prompts_file ./prompts.txt \
    --copy_videos          # Optional: copy files (or use symlinks)
    --validate            # Optional: validate after
    --stats               # Optional: show statistics
```

**Creates:**
```
dpo_dataset/
├── metadata.jsonl          # DPO training metadata
├── video_win/              # Preferred videos
│   ├── sample_0_W_0.mp4
│   ├── sample_0_W_1.mp4
│   └── ...
└── video_lose/             # Dispreferred videos
    ├── sample_0_L_0.mp4
    ├── sample_0_L_1.mp4
    └── ...
```

### 3. Prepare Prompts (Optional)

Create a prompts file with text descriptions:

```bash
cat > prompts.txt << 'EOF'
A cat playing with a ball
A dog running in the park
A bird flying in the sky
EOF
```

One prompt per line, indexed by sample_idx.

### 4. Train

Use the converted dataset for DPO training:

```bash
# Without preprocessing (faster to start)
python examples/wanvideo/model_training/train.py \
    --model_paths model_type:Wan-AI/Wan2.2-TI2V-5B \
    --dataset_base_path ./dpo_dataset \
    --dataset_metadata_path ./dpo_dataset/metadata.jsonl \
    --task dpo \
    --batch_size 2 \
    --num_epochs 10 \
    --output_path ./training_output

# Or with preprocessing for memory efficiency
python examples/wanvideo/model_training/train.py \
    --dataset_base_path ./dpo_dataset \
    --task dpo:data_process \
    --output_path ./preprocessed

python examples/wanvideo/model_training/train.py \
    --dataset_base_path ./preprocessed \
    --task dpo:train \
    --output_path ./training_output
```

## 🔧 Advanced Usage

### End-to-End Workflow

Single command that does everything:

```bash
python examples/wanvideo/scripts/dpo_workflow.py \
    --videos_dir ./your_videos \
    --output_dir ./dpo_workflow_output \
    --prompts_file ./prompts.txt \
    --preprocess \
    --train \
    --num_epochs 20 \
    --batch_size 4 \
    --lora_base_model dit \
    --lora_rank 64 \
    --dpo_beta 500.0 \
    --find_unused_parameters
```

### Multi-GPU Training

```bash
python examples/wanvideo/scripts/dpo_workflow.py \
    --videos_dir ./videos \
    --output_dir ./dpo_output \
    --train \
    --batch_size 4 \
    --gradient_accumulation_steps 1 \
    --find_unused_parameters
```

Then run with accelerate:
```bash
python -m accelerate.commands.launch --num_processes 4 --multi_gpu \
    examples/wanvideo/scripts/dpo_workflow.py ...
```

### Memory-Efficient Setup

```bash
python examples/wanvideo/scripts/dpo_workflow.py \
    --videos_dir ./videos \
    --preprocess \
    --train \
    --batch_size 1 \
    --gradient_accumulation_steps 4 \
    --use_gradient_checkpointing
```

## 📊 Troubleshooting

### Files Don't Match Pattern

**Problem:** Some files show ❌ when verifying

**Solution:** Rename to match:
```
[subset]_sample_[idx]_W_[num_wins]_L_[num_losses]_[position].mp4
```

### Unbalanced Win/Loss Pairs

**Problem:** Warning about different counts
```
Sample 0: 5 win, 3 loss
```

**Solution:** This is handled automatically by cycling. Last wins pair with first losses.

### Out of Memory During Training

**Solution:** Use preprocessing:
```bash
# First time: convert data to latents
--task dpo:data_process

# Training: load pre-encoded latents
--task dpo:train
```

Saves 30-50% memory.

### Very Large Dataset

**Use symlinks (no copying):**
```bash
python adapt_custom_dpo_dataset.py \
    --input_dir /path/to/videos \
    --output_dir ./dpo_dataset
    # No --copy_videos flag
```

**Check file sizes:**
```bash
du -sh dpo_dataset/
ls -lh dpo_dataset/video_win/ | head
```

## 📖 Documentation

- [CUSTOM_DPO_ADAPTER_GUIDE.md](CUSTOM_DPO_ADAPTER_GUIDE.md) - Detailed adapter guide
- [DPO_Training_Guide.md](DPO_Training_Guide.md) - Complete training guide  
- [QUICK_REFERENCE.md](QUICK_REFERENCE.md) - Parameter cheat sheet
- [VAE_PREPROCESSING_GUIDE.md](VAE_PREPROCESSING_GUIDE.md) - Memory optimization

## 🎯 Common Workflows

### Workflow 1: Small Test Dataset (1-10 videos)

```bash
# Verify
python verify_custom_dpo_videos.py ./test_videos

# Convert (no copy needed for small dataset)
python adapt_custom_dpo_dataset.py \
    --input_dir ./test_videos \
    --output_dir ./test_dataset

# Train with minimal settings
python train.py \
    --dataset_base_path ./test_dataset \
    --task dpo \
    --num_epochs 1 \
    --batch_size 1
```

### Workflow 2: Production Dataset (100-1000s videos)

```bash
# Full workflow with preprocessing
python dpo_workflow.py \
    --videos_dir ./production_videos \
    --output_dir ./dpo_output \
    --prompts_file ./prompts.txt \
    --preprocess \
    --train \
    --num_epochs 10 \
    --batch_size 2
```

### Workflow 3: Multi-GPU Large Scale

```bash
# With distributed training
python -m accelerate.commands.launch --num_processes 4 --multi_gpu \
    dpo_workflow.py \
    --videos_dir ./large_dataset \
    --preprocess \
    --train \
    --batch_size 4
```

## 📈 Performance Tips

| Scenario | Recommendation |
|----------|----------------|
| Small dataset | No preprocessing, batch_size=1 |
| Medium dataset | Use preprocessing, batch_size=2-4 |
| Large dataset | Preprocessing + multi-GPU |
| Memory limited | Enable gradient checkpointing + preprocessing |
| Quick iteration | No preprocessing (faster startup) |

## ✅ Verification Checklist

Before training:

- [ ] Videos have correct naming pattern
- [ ] Prompts file created (or accept defaults)
- [ ] Conversion output validated
- [ ] metadata.jsonl contains correct entries
- [ ] video_win/ and video_lose/ dirs have same count
- [ ] Training parameters reasonable for your GPU

## 🔗 Integration

After conversion, use standard DPO training:

```python
# Or integrate in your Python code
from diffsynth.pipelines.wan_video import WanVideoPipeline

# Load converted dataset
dataset = load_dataset("./dpo_dataset/metadata.jsonl")

# Train with DPO
# See DPO_Training_Guide.md for full example
```

## 📞 Support

For issues:

1. **Naming pattern**: Check `CUSTOM_DPO_ADAPTER_GUIDE.md`
2. **Verification errors**: Run verify script to see details
3. **Conversion issues**: Check output metadata.jsonl
4. **Training issues**: See `DPO_Training_Guide.md`

## 🎓 Examples

### Example: Convert Local Videos

```bash
# Assume you have:
# ./videos/subset1_sample_0_W_5_L_5_W1.mp4
# ./videos/subset1_sample_0_W_5_L_5_W2.mp4
# ./videos/subset1_sample_0_W_5_L_5_L1.mp4
# ./videos/subset1_sample_0_W_5_L_5_L2.mp4
# ...

# Create prompts
echo "A cat playing" > prompts.txt
echo "A dog jumping" >> prompts.txt

# Convert and train
python dpo_workflow.py \
    --videos_dir ./videos \
    --prompts_file ./prompts.txt \
    --train
```

### Example: Verify Before Any Changes

```bash
python verify_custom_dpo_videos.py ./my_videos
# Review output and generated JSON report
```

### Example: Memory-Constrained Setup

```bash
python dpo_workflow.py \
    --videos_dir ./videos \
    --preprocess \
    --train \
    --batch_size 1 \
    --gradient_accumulation_steps 8 \
    --use_gradient_checkpointing
```

## Summary Table

| File | Purpose | When to Use |
|------|---------|-----------|
| `verify_custom_dpo_videos.py` | Check naming | Always first |
| `adapt_custom_dpo_dataset.py` | Convert format | After verification |
| `dpo_workflow.py` | Automate all | When confident |
| `adapt_dpo_quickstart.sh` | Bash template | Reference only |

## Next Steps

1. **Read**: [CUSTOM_DPO_ADAPTER_GUIDE.md](CUSTOM_DPO_ADAPTER_GUIDE.md)
2. **Verify**: Run verification script on your videos
3. **Convert**: Use adapter to create dataset
4. **Train**: Start DPO training with converted data
5. **Monitor**: Check training logs in output directory

Good luck with your DPO training! 🎉
