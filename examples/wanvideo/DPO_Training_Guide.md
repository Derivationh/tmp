# WAN Video DPO Training Guide

## Overview

This guide explains how to perform Direct Preference Optimization (DPO) training on WAN video models using DiffSynth-Studio.

DPO is a preference learning technique that fine-tunes models based on paired preference data (preferred vs. dispreferred samples) without requiring explicit rewards or reference models.

## Key Features

- **Direct Preference Optimization**: Implements DPO loss for video generation models
- **Memory Efficient**: Decouples VAE encoding to preprocessing stage
- **Flexible Configuration**: Adjustable beta parameter for preference strength
- **Paired Training**: Handles win (preferred) and lose (dispreferred) sample pairs

## Dataset Preparation

### Data Format

For DPO training, your dataset should include paired samples with preferences:

```
dataset/
├── metadata.jsonl
├── video_win/
│   ├── sample_1.mp4
│   ├── sample_2.mp4
│   └── ...
├── video_lose/
│   ├── sample_1.mp4
│   ├── sample_2.mp4
│   └── ...
```

### Metadata Format

Each line in `metadata.jsonl` should contain:

```json
{
    "prompt": "A cat playing with a ball",
    "video": "video_win/sample_1.mp4",
    "video_win": "video_win/sample_1.mp4",
    "video_lose": "video_lose/sample_1.mp4"
}
```

**Fields:**
- `prompt`: Text description of the video
- `video`: Reference video (used for compatibility)
- `video_win`: Path to preferred video sample
- `video_lose`: Path to dispreferred video sample

## Training Configuration

### Basic DPO Training Command

```bash
python examples/wanvideo/model_training/train.py \
    --model_paths model_type:Wan-AI/Wan2.2-TI2V-5B \
    --dataset_base_path /path/to/dataset \
    --dataset_metadata_path /path/to/metadata.jsonl \
    --trainable_models dit \
    --task dpo \
    --num_frames 32 \
    --height 512 \
    --width 512 \
    --num_epochs 10 \
    --learning_rate 1e-4 \
    --batch_size 2 \
    --gradient_accumulation_steps 4 \
    --output_path ./outputs/dpo_training \
    --dpo_beta 500.0
```

### DPO Data Preprocessing

To preprocess videos and extract latents in advance (reduces memory usage):

```bash
python examples/wanvideo/model_training/train.py \
    --model_paths model_type:Wan-AI/Wan2.2-TI2V-5B \
    --dataset_base_path /path/to/dataset \
    --dataset_metadata_path /path/to/metadata.jsonl \
    --trainable_models dit \
    --task dpo:data_process \
    --num_frames 32 \
    --height 512 \
    --width 512 \
    --output_path ./outputs/dpo_processed_data
```

This creates preprocessed latent files for faster training.

## Key Parameters

### DPO Specific

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--task` | `sft` | Set to `dpo` or `dpo:train` for DPO training |
| `--dpo_beta` | `500.0` | Temperature parameter controlling preference strength. Higher values enforce preferences more strictly |
| `--max_timestep_boundary` | `1.0` | Max timestep for noising schedule (0-1) |
| `--min_timestep_boundary` | `0.0` | Min timestep for noising schedule (0-1) |

### Model Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--model_paths` | - | Model identifier (e.g., `Wan-AI/Wan2.2-TI2V-5B`) |
| `--trainable_models` | - | Comma-separated list of trainable modules (e.g., `dit,text_encoder`) |
| `--lora_base_model` | - | Base model for LoRA (e.g., `dit`) |
| `--lora_rank` | `32` | LoRA rank |

### Training Hyperparameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--learning_rate` | `1e-4` | Learning rate |
| `--num_epochs` | `1` | Number of training epochs |
| `--batch_size` | `1` | Batch size |
| `--gradient_accumulation_steps` | `1` | Gradient accumulation steps |
| `--weight_decay` | `0.01` | Weight decay |

## Advanced Usage

### LoRA Fine-tuning with DPO

Combine LoRA with DPO for efficient adaptation:

```bash
python examples/wanvideo/model_training/train.py \
    --model_paths model_type:Wan-AI/Wan2.2-TI2V-5B \
    --dataset_base_path /path/to/dataset \
    --dataset_metadata_path /path/to/metadata.jsonl \
    --trainable_models dit \
    --lora_base_model dit \
    --lora_target_modules qkv,proj,fc1,fc2 \
    --lora_rank 64 \
    --task dpo \
    --batch_size 2 \
    --num_epochs 10 \
    --learning_rate 5e-4 \
    --output_path ./outputs/dpo_lora_training
```

### Mixed Precision Training

Use FP8 quantization for memory-efficient training:

```bash
python examples/wanvideo/model_training/train.py \
    --model_paths model_type:Wan-AI/Wan2.2-TI2V-5B \
    --dataset_base_path /path/to/dataset \
    --dataset_metadata_path /path/to/metadata.jsonl \
    --trainable_models dit \
    --task dpo \
    --fp8_models vae,text_encoder \
    --batch_size 2 \
    --output_path ./outputs/dpo_fp8_training
```

### Custom Beta Schedule

For dynamic beta adjustment, modify the training script:

```python
class DPOTrainingModule(WanTrainingModule):
    def __init__(self, ..., dpo_beta_schedule="constant", dpo_beta_max=500.0):
        super().__init__(..., dpo_beta=dpo_beta_max)
        self.dpo_beta_schedule = dpo_beta_schedule
        self.dpo_beta_max = dpo_beta_max
        self.current_step = 0
    
    def get_current_beta(self):
        if self.dpo_beta_schedule == "linear":
            return self.dpo_beta_max * (self.current_step / self.total_steps)
        elif self.dpo_beta_schedule == "constant":
            return self.dpo_beta
```

## DPO Loss Details

The DPO loss is implemented based on preference optimization principles:

### Mathematical Formulation

```
L_DPO = -log(σ(-β/2 * (r_win - r_ref_win - r_lose + r_ref_lose)))
```

Where:
- `r_win`: Model prediction error on preferred sample
- `r_lose`: Model prediction error on dispreferred sample
- `r_ref_*`: Reference model prediction error (detached)
- `β`: Temperature parameter (controls preference strength)
- `σ`: Sigmoid function

### Implementation Details

1. **Paired Samples**: Process win and lose samples through the same pipeline
2. **Separate Latents**: Maintain separate latent representations for each sample
3. **Reference Predictions**: Use detached model weights as reference
4. **Timestep Weighting**: Apply scheduler's timestep weights to loss

## Memory Optimization Tips

### 1. Enable Gradient Checkpointing
```bash
--use_gradient_checkpointing
```

### 2. Use Smaller Batch Sizes
```bash
--batch_size 1 --gradient_accumulation_steps 8
```

### 3. Offload Heavy Models
```bash
--offload_models vae,text_encoder
```

### 4. Preprocess Data
Use `dpo:data_process` to extract latents in advance

### 5. FP8 Quantization
```bash
--fp8_models vae,text_encoder
```

## Troubleshooting

### Out of Memory (OOM) Errors

1. Reduce batch size
2. Enable gradient checkpointing
3. Use FP8 quantization for VAE and text encoders
4. Preprocess videos to latents
5. Reduce video resolution or frame count

### Unstable Training

1. Reduce learning rate (try 1e-5)
2. Decrease DPO beta value (try 100.0)
3. Enable gradient clipping
4. Use smaller gradient accumulation steps

### Poor Quality Results

1. Increase DPO beta for stronger preference enforcement
2. Ensure high-quality preference annotations
3. Use balanced training with SFT warm-up
4. Adjust max/min timestep boundaries

## Example DPO Dataset Creation

```python
import json
from pathlib import Path

def create_dpo_metadata(video_dir, output_file):
    prompts = [
        "A cat playing with a ball",
        "A dog running in the park",
        "A bird flying in the sky",
    ]
    
    metadata = []
    for i, prompt in enumerate(prompts):
        metadata.append({
            "prompt": prompt,
            "video": f"video_win/sample_{i}.mp4",
            "video_win": f"video_win/sample_{i}.mp4",
            "video_lose": f"video_lose/sample_{i}.mp4"
        })
    
    with open(output_file, 'w') as f:
        for item in metadata:
            f.write(json.dumps(item) + '\n')

# Usage
create_dpo_metadata('./dataset', './metadata.jsonl')
```

## References

- Original DPO Paper: "Direct Preference Optimization: Your Language Model is Secretly a Reward Model" (Rafailov et al., 2023)
- WAN Video Model: [Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B)
- DiffSynth-Studio: [Github](https://github.com/Doubiiu/DiffSynth-Studio)

## Citation

If you use DPO training with DiffSynth-Studio, please cite:

```bibtex
@software{diffsynthstudio2024,
  title={DiffSynth-Studio},
  author={...},
  year={2024}
}

@article{rafailov2023direct,
  title={Direct Preference Optimization: Your Language Model is Secretly a Reward Model},
  author={Rafailov, Rafael and Sharma, Archit and Mitchell, Eric and Manning, Christopher D},
  journal={arXiv preprint arXiv:2305.18290},
  year={2023}
}
```
