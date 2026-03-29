# Custom DPO Dataset Adapter Guide

## Overview

This guide explains how to convert your custom-named DPO video files to the DiffSynth format for training.

### Naming Convention Supported

```
[subset]_sample_[idx]_W_[num_wins]_L_[num_losses]_[position].mp4
```

**Example:**
```
imagenet_subset_sample_0_W_5_L_5_W1.mp4
├─ subset: imagenet_subset
├─ sample_idx: 0
├─ num_wins: 5 (total winning samples in this group)
├─ num_losses: 5 (total losing samples in this group)
└─ position: W1 (this is the 1st winning sample, 'L1' would be 1st losing)
```

## Quick Start (3 Steps)

### Step 1: Verify Your Video Files

```bash
python examples/wanvideo/scripts/verify_custom_dpo_videos.py /path/to/videos
```

This will:
- ✅ Check all files match the naming pattern
- 📊 Show distribution analysis
- 👥 Preview how files will be paired
- 📄 Export analysis to JSON

**Example output:**
```
📂 Found 250 video files

✅ imagenet_subset_sample_0_W_5_L_5_W1.mp4
   Subset: imagenet_subset
   Sample: 0
   Size: 45.3 MB
   Type: WIN (preferred)
   Position: W1 (win=5, loss=5)

...

DISTRIBUTION ANALYSIS
📊 Files by subset:
   imagenet_subset: 250 files

👥 Win/Loss distribution by sample:
   ✅ Sample 0: 5 win, 5 loss
   ✅ Sample 1: 5 win, 5 loss
   ...
```

### Step 2: Prepare Prompts (Optional)

Create a `prompts.txt` file with one prompt per line, indexed by sample_idx:

```bash
cat > prompts.txt << 'EOF'
A cat playing with a ball
A dog running in the park
A bird flying in the sky
A person dancing
A car driving on the road
EOF
```

If you don't provide prompts, default "Sample {idx}" will be used.

### Step 3: Convert Dataset

```bash
python examples/wanvideo/scripts/adapt_custom_dpo_dataset.py \
    --input_dir /path/to/videos \
    --output_dir ./dpo_dataset_adapted \
    --prompts_file ./prompts.txt \
    --copy_videos \
    --validate \
    --stats
```

**What this does:**
1. Parses all video filenames
2. Groups them into win/lose pairs by sample_idx
3. Copies videos to organized directories
4. Generates metadata.jsonl
5. Validates dataset structure
6. Shows statistics

**Output structure:**
```
dpo_dataset_adapted/
├── metadata.jsonl              # DPO training metadata
├── video_win/                  # Preferred videos
│   ├── sample_0_W_0.mp4
│   ├── sample_0_W_1.mp4
│   ├── sample_1_W_0.mp4
│   └── ...
└── video_lose/                 # Dispreferred videos
    ├── sample_0_L_0.mp4
    ├── sample_0_L_1.mp4
    ├── sample_1_L_0.mp4
    └── ...
```

## Detailed Usage

### Command-Line Options

```bash
python examples/wanvideo/scripts/adapt_custom_dpo_dataset.py \
    --input_dir <path>          # Required: Input directory with videos
    --output_dir <path>         # Required: Output directory for DPO dataset
    --prompts_file <path>       # Optional: File with prompts
    --copy_videos               # Optional: Copy videos (default: symlink)
    --validate                  # Optional: Validate after creation
    --stats                     # Optional: Show statistics
```

### Without Copying Videos

If your videos are very large, you can create symlinks instead:

```bash
python examples/wanvideo/scripts/adapt_custom_dpo_dataset.py \
    --input_dir /path/to/videos \
    --output_dir ./dpo_dataset_adapted \
    --prompts_file ./prompts.txt
    # --copy_videos is NOT used, so symlinks are created
```

This saves disk space but requires the original videos to stay in place.

### With Validation Only

To only verify files without conversion:

```bash
python examples/wanvideo/scripts/verify_custom_dpo_videos.py /path/to/videos
```

### Get Output Summary

```bash
python examples/wanvideo/scripts/adapt_custom_dpo_dataset.py \
    --input_dir /path/to/videos \
    --output_dir ./dpo_dataset_adapted \
    --stats
```

## Understanding the Pairing

### Example Scenario

Videos:
```
subset_sample_0_W_5_L_5_W1.mp4  (1st of 5 wins)
subset_sample_0_W_5_L_5_W2.mp4  (2nd of 5 wins)
subset_sample_0_W_5_L_5_L1.mp4  (1st of 5 losses)
subset_sample_0_W_5_L_5_L2.mp4  (2nd of 5 losses)
```

### Pairing Strategy

Each winning video is paired with a corresponding losing video:
```
Pair 1: W1 + L1
Pair 2: W2 + L2
Pair 3: W3 + L3 (cycles if unequal)
Pair 4: W4 + L4
Pair 5: W5 + L5
```

**Output:**
```
sample_0_W_0.mp4 (original: W1) + sample_0_L_0.mp4 (original: L1)
sample_0_W_1.mp4 (original: W2) + sample_0_L_1.mp4 (original: L2)
sample_0_W_2.mp4 (original: W3) + sample_0_L_2.mp4 (original: L3)
sample_0_W_3.mp4 (original: W4) + sample_0_L_3.mp4 (original: L4)
sample_0_W_4.mp4 (original: W5) + sample_0_L_4.mp4 (original: L5)
```

### Metadata Entry

For each pair, one entry is created in metadata.jsonl:

```json
{
    "prompt": "A cat playing with a ball",
    "video": "video_win/sample_0_W_0.mp4",
    "video_win": "video_win/sample_0_W_0.mp4",
    "video_lose": "video_lose/sample_0_L_0.mp4",
    "sample_idx": 0,
    "subset": "imagenet_subset",
    "num_wins_total": 5,
    "num_losses_total": 5
}
```

## Training with Converted Dataset

After conversion, train with:

```bash
# Optional: Preprocess for memory efficiency
python examples/wanvideo/model_training/train.py \
    --model_paths model_type:Wan-AI/Wan2.2-TI2V-5B \
    --dataset_base_path ./dpo_dataset_adapted \
    --dataset_metadata_path ./dpo_dataset_adapted/metadata.jsonl \
    --trainable_models dit \
    --task dpo:data_process \
    --num_epochs 1 \
    --output_path ./preprocessed_data

# Train
python examples/wanvideo/model_training/train.py \
    --model_paths model_type:Wan-AI/Wan2.2-TI2V-5B \
    --dataset_base_path ./dpo_dataset_adapted \
    --dataset_metadata_path ./dpo_dataset_adapted/metadata.jsonl \
    --trainable_models dit \
    --task dpo \
    --batch_size 2 \
    --num_epochs 10 \
    --learning_rate 1e-4 \
    --dpo_beta 500.0 \
    --output_path ./outputs/dpo_training
```

See [DPO_Training_Guide.md](DPO_Training_Guide.md) for more training options.

## Troubleshooting

### Issue: Some files don't match the pattern

**Symptom:**
```
❌ some_video.mp4
   Does NOT match naming convention
```

**Solution:**
Rename files to match the pattern. The expected format is:
```
[subset]_sample_[idx]_W_[num_wins]_L_[num_losses]_[position].mp4
```

Valid examples:
- `subset1_sample_0_W_5_L_5_W1.mp4` ✅
- `data_sample_42_W_10_L_10_L5.mp4` ✅
- `test_sample_1_W_3_L_3_W2.mp4` ✅

Invalid examples:
- `sample_W_L.mp4` ❌ (missing required fields)
- `subset_sample_0.mp4` ❌ (missing W, L counts)
- `subset_0_W_5_L_5_W1.mp4` ❌ (missing "sample_")

### Issue: Unbalanced win/loss pairs

**Symptom:**
```
⚠️  Sample 5: 5 win, 3 loss
```

**Solution:**
The adapter automatically handles this by cycling:
```
Win:  W1, W2, W3, W4, W5
Loss: L1, L2, L3

Pairs:
Pair 1: W1 + L1
Pair 2: W2 + L2
Pair 3: W3 + L3
Pair 4: W4 + L1 (cycles back)
Pair 5: W5 + L2
```

This is usually acceptable, but warning is shown in verification output.

### Issue: Prompts file not found

**Symptom:**
```
⚠️  Prompts file not found, using default "Sample {idx}"
```

**Solution:**
Either:
1. Create `prompts.txt` with your prompts
2. Accept the default prompts
3. Manually edit `metadata.jsonl` after creation

### Issue: Out of disk space during copying

**Solution:**
Use symlinks instead of copying:

```bash
python examples/wanvideo/scripts/adapt_custom_dpo_dataset.py \
    --input_dir /path/to/videos \
    --output_dir ./dpo_dataset_adapted \
    # Don't use --copy_videos
```

### Issue: Position field has unexpected format

The adapter tries to detect 'W' or 'L' prefix:
- `W1`, `W2`, ... → Detected as win
- `L1`, `L2`, ... → Detected as loss
- `w1`, `l1` → Also supported (case-insensitive)
- Other formats → May not parse correctly

If your position format is different, please edit the pattern in the script.

## Advanced: Custom Prompt Mapping

If you have a more complex prompt file format, you can modify the adapter:

```python
from examples.wanvideo.scripts.adapt_custom_dpo_dataset import DPODatasetAdapter

adapter = DPODatasetAdapter(
    input_dir="/path/to/videos",
    output_dir="./dataset",
)

# Manually set prompts
adapter.prompts = {
    0: "Your custom prompt for sample 0",
    1: "Your custom prompt for sample 1",
    # ...
}

# Create dataset
entries = adapter.organize_videos(copy_videos=True)
adapter.save_metadata(entries)
```

## Multi-GPU Conversion

For very large datasets, you can parallelize verification:

```bash
# Split verification tasks
python examples/wanvideo/scripts/verify_custom_dpo_videos.py /path/to/videos/part1
python examples/wanvideo/scripts/verify_custom_dpo_videos.py /path/to/videos/part2

# Then merge datasets manually or convert separately
```

## Performance Tips

### For Large Datasets (>10GB)

1. **Use symlinks**: Don't copy videos
   ```bash
   # Add --copy_videos=False (or omit it)
   ```

2. **Verify first**: Check all files are valid before conversion
   ```bash
   python verify_custom_dpo_videos.py /path/to/videos
   ```

3. **Run on fast storage**: Use NVMe SSD if available

### For Quick Iteration

1. **Convert to symlinks first**
2. **Train a small sample**
3. **Full dataset training when happy**

## File Size Analysis

After conversion, check dataset size:

```bash
du -sh dpo_dataset_adapted/
du -sh dpo_dataset_adapted/video_win/
du -sh dpo_dataset_adapted/video_lose/

# Or use the adapter's stats
python examples/wanvideo/scripts/adapt_custom_dpo_dataset.py \
    --input_dir /converted/dataset \
    --stats
```

## Summary

| Step | Command | Purpose |
|------|---------|---------|
| 1 | `verify_custom_dpo_videos.py` | Check if files match pattern |
| 2 | Create `prompts.txt` | Provide text descriptions |
| 3 | `adapt_custom_dpo_dataset.py` | Convert to DiffSynth format |
| 4 | Train with converted data | Start DPO training |

See [QUICK_REFERENCE.md](QUICK_REFERENCE.md) and [DPO_Training_Guide.md](DPO_Training_Guide.md) for training parameters.
