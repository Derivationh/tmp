#!/usr/bin/env python3
"""
Complete DPO Dataset Workflow
Handles: verify → convert → prepare → train (end-to-end)
"""

import os
import sys
import json
import subprocess
import argparse
from pathlib import Path
from typing import Optional


class DPOWorkflow:
    """End-to-end DPO dataset workflow"""
    
    def __init__(self, videos_dir: str, output_base: str, prompts_file: Optional[str] = None):
        self.videos_dir = Path(videos_dir)
        self.output_base = Path(output_base)
        self.output_base.mkdir(parents=True, exist_ok=True)
        
        self.prompts_file = prompts_file
        self.converted_dir = self.output_base / "converted_dataset"
        self.preprocessed_dir = self.output_base / "preprocessed_data"
        self.training_output = self.output_base / "training_output"
    
    def verify_videos(self):
        """Step 1: Verify video files"""
        print("\n" + "="*70)
        print("STEP 1: VERIFY VIDEO FILES")
        print("="*70)
        
        if not self.videos_dir.exists():
            print(f"❌ Videos directory not found: {self.videos_dir}")
            return False
        
        cmd = [
            "python",
            "examples/wanvideo/scripts/verify_custom_dpo_videos.py",
            str(self.videos_dir),
            str(self.output_base / "verification_report.json")
        ]
        
        print(f"Running: {' '.join(cmd)}\n")
        result = subprocess.run(cmd, capture_output=False)
        
        if result.returncode != 0:
            print("❌ Verification failed")
            return False
        
        # Load and check report
        report_file = self.output_base / "verification_report.json"
        if report_file.exists():
            with open(report_file) as f:
                report = json.load(f)
            
            if report['invalid_files'] > 0:
                print(f"\n⚠️  Found {report['invalid_files']} invalid files")
                print("Please fix these files before proceeding.")
                return report['invalid_files'] == 0
        
        return True
    
    def convert_dataset(self):
        """Step 2: Convert dataset to DPO format"""
        print("\n" + "="*70)
        print("STEP 2: CONVERT DATASET TO DPO FORMAT")
        print("="*70)
        
        self.converted_dir.mkdir(parents=True, exist_ok=True)
        
        cmd = [
            "python",
            "examples/wanvideo/scripts/adapt_custom_dpo_dataset.py",
            "--input_dir", str(self.videos_dir),
            "--output_dir", str(self.converted_dir),
            "--copy_videos",
            "--validate",
            "--stats"
        ]
        
        if self.prompts_file and Path(self.prompts_file).exists():
            cmd.extend(["--prompts_file", str(self.prompts_file)])
        
        print(f"Running: {' '.join(cmd)}\n")
        result = subprocess.run(cmd, capture_output=False)
        
        if result.returncode != 0:
            print("❌ Conversion failed")
            return False
        
        print("\n✅ Dataset conversion completed")
        print(f"   Output: {self.converted_dir}")
        return True
    
    def preprocess_data(self, **kwargs):
        """Step 3 (Optional): Preprocess data for memory efficiency"""
        print("\n" + "="*70)
        print("STEP 3: PREPROCESS DATA (Optional)")
        print("="*70)
        
        self.preprocessed_dir.mkdir(parents=True, exist_ok=True)
        
        # Build command
        cmd = [
            "python",
            "examples/wanvideo/model_training/train.py",
            "--model_paths", kwargs.get("model_paths", "model_type:Wan-AI/Wan2.2-TI2V-5B"),
            "--dataset_base_path", str(self.converted_dir),
            "--dataset_metadata_path", str(self.converted_dir / "metadata.jsonl"),
            "--trainable_models", kwargs.get("trainable_models", "dit"),
            "--task", "dpo:data_process",
            "--num_epochs", kwargs.get("num_epochs", "1"),
            "--num_frames", kwargs.get("num_frames", "32"),
            "--height", kwargs.get("height", "512"),
            "--width", kwargs.get("width", "512"),
            "--output_path", str(self.preprocessed_dir),
        ]
        
        # Add optional kwargs
        if "batch_size" in kwargs:
            cmd.extend(["--batch_size", str(kwargs["batch_size"])])
        if "use_gradient_checkpointing" in kwargs:
            cmd.append("--use_gradient_checkpointing")
        
        print(f"Command: {' '.join(cmd)}\n")
        print(f"Preprocessing videos to latents...")
        print(f"This may take 1-2 hours for large datasets.\n")
        
        result = subprocess.run(cmd)
        
        if result.returncode != 0:
            print("❌ Preprocessing failed")
            return False
        
        print("\n✅ Data preprocessing completed")
        print(f"   Output: {self.preprocessed_dir}")
        return True
    
    def train_dpo(self, use_preprocessed: bool = False, **kwargs):
        """Step 4: Start DPO training"""
        print("\n" + "="*70)
        print("STEP 4: START DPO TRAINING")
        print("="*70)
        
        self.training_output.mkdir(parents=True, exist_ok=True)
        
        # Choose dataset source
        if use_preprocessed and self.preprocessed_dir.exists():
            dataset_dir = self.preprocessed_dir
            dataset_meta = self.preprocessed_dir / "metadata.jsonl"
            task = "dpo:train"
            print(f"Using preprocessed data: {dataset_dir}")
        else:
            dataset_dir = self.converted_dir
            dataset_meta = self.converted_dir / "metadata.jsonl"
            task = "dpo"
            print(f"Using original converted data: {dataset_dir}")
        
        # Build command
        cmd = [
            "python",
            "examples/wanvideo/model_training/train.py",
            "--model_paths", kwargs.get("model_paths", "model_type:Wan-AI/Wan2.2-TI2V-5B"),
            "--dataset_base_path", str(dataset_dir),
            "--dataset_metadata_path", str(dataset_meta),
            "--trainable_models", kwargs.get("trainable_models", "dit"),
            "--task", task,
            "--num_frames", kwargs.get("num_frames", "32"),
            "--height", kwargs.get("height", "512"),
            "--width", kwargs.get("width", "512"),
            "--batch_size", str(kwargs.get("batch_size", 2)),
            "--gradient_accumulation_steps", str(kwargs.get("gradient_accumulation_steps", 2)),
            "--num_epochs", str(kwargs.get("num_epochs", 10)),
            "--learning_rate", kwargs.get("learning_rate", "1e-4"),
            "--dpo_beta", str(kwargs.get("dpo_beta", 500.0)),
            "--output_path", str(self.training_output),
        ]
        
        # Add optional arguments
        if kwargs.get("use_gradient_checkpointing", True):
            cmd.append("--use_gradient_checkpointing")
        
        if "lora_base_model" in kwargs:
            cmd.extend(["--lora_base_model", kwargs["lora_base_model"]])
            cmd.extend(["--lora_rank", str(kwargs.get("lora_rank", 32))])
        
        if kwargs.get("find_unused_parameters"):
            cmd.append("--find_unused_parameters")
        
        print(f"\nCommand: {' '.join(cmd)}\n")
        print(f"Starting training...")
        print(f"Output will be saved to: {self.training_output}\n")
        
        result = subprocess.run(cmd)
        
        if result.returncode != 0:
            print("❌ Training failed")
            return False
        
        print("\n✅ DPO training completed")
        print(f"   Checkpoints: {self.training_output}")
        return True
    
    def run_full_workflow(self, 
                        verify: bool = True,
                        convert: bool = True,
                        preprocess: bool = False,
                        train: bool = False,
                        **kwargs):
        """Run full workflow"""
        print("\n" + "🚀 "*20)
        print("DPO DATASET WORKFLOW - END-TO-END PIPELINE")
        print("🚀 "*20 + "\n")
        
        # Step 1: Verify
        if verify:
            if not self.verify_videos():
                print("\n❌ Verification failed, stopping workflow")
                return False
        
        # Step 2: Convert
        if convert:
            if not self.convert_dataset():
                print("\n❌ Conversion failed, stopping workflow")
                return False
        
        # Step 3: Preprocess (optional)
        if preprocess:
            kwargs_preprocess = {k: v for k, v in kwargs.items() 
                               if k in ['model_paths', 'trainable_models', 
                                       'num_epochs', 'num_frames', 'height', 'width',
                                       'batch_size', 'use_gradient_checkpointing']}
            if not self.preprocess_data(**kwargs_preprocess):
                print("\n❌ Preprocessing failed")
                if not train:
                    return False
                print("Continuing with non-preprocessed data...")
        
        # Step 4: Train
        if train:
            if not self.train_dpo(use_preprocessed=preprocess, **kwargs):
                print("\n❌ Training failed")
                return False
        
        # Summary
        print("\n" + "✨ "*20)
        print("✨ WORKFLOW COMPLETED SUCCESSFULLY ✨")
        print("✨ "*20)
        
        print(f"\nOutputs saved to: {self.output_base}")
        print(f"  - Converted dataset: {self.converted_dir}")
        if preprocess:
            print(f"  - Preprocessed data: {self.preprocessed_dir}")
        if train:
            print(f"  - Training output: {self.training_output}")
        
        return True


def main():
    parser = argparse.ArgumentParser(
        description="Complete DPO dataset workflow"
    )
    
    # Required args
    parser.add_argument("--videos_dir", type=str, required=True,
                       help="Directory with custom-named videos")
    parser.add_argument("--output_dir", type=str, default="./dpo_workflow_output",
                       help="Base output directory")
    
    # Optional args
    parser.add_argument("--prompts_file", type=str, default=None,
                       help="File with prompts (one per line)")
    
    # Workflow steps
    parser.add_argument("--skip_verify", action="store_true",
                       help="Skip verification step")
    parser.add_argument("--skip_convert", action="store_true",
                       help="Skip conversion step (assumes already converted)")
    parser.add_argument("--preprocess", action="store_true",
                       help="Run preprocessing step")
    parser.add_argument("--train", action="store_true",
                       help="Run training step")
    
    # Training parameters
    parser.add_argument("--model_paths", type=str,
                       default="model_type:Wan-AI/Wan2.2-TI2V-5B")
    parser.add_argument("--trainable_models", type=str, default="dit")
    parser.add_argument("--lora_base_model", type=str, default=None)
    parser.add_argument("--lora_rank", type=int, default=32)
    
    parser.add_argument("--num_frames", type=int, default=32)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=2)
    parser.add_argument("--num_epochs", type=int, default=10)
    parser.add_argument("--learning_rate", type=str, default="1e-4")
    parser.add_argument("--dpo_beta", type=float, default=500.0)
    
    parser.add_argument("--use_gradient_checkpointing", action="store_true",
                       default=True)
    parser.add_argument("--find_unused_parameters", action="store_true",
                       help="For multi-GPU training")
    
    args = parser.parse_args()
    
    # Create workflow
    workflow = DPOWorkflow(
        videos_dir=args.videos_dir,
        output_base=args.output_dir,
        prompts_file=args.prompts_file
    )
    
    # Prepare kwargs
    kwargs = {
        'model_paths': args.model_paths,
        'trainable_models': args.trainable_models,
        'num_frames': args.num_frames,
        'height': args.height,
        'width': args.width,
        'batch_size': args.batch_size,
        'gradient_accumulation_steps': args.gradient_accumulation_steps,
        'num_epochs': args.num_epochs,
        'learning_rate': args.learning_rate,
        'dpo_beta': args.dpo_beta,
        'use_gradient_checkpointing': args.use_gradient_checkpointing,
        'find_unused_parameters': args.find_unused_parameters,
    }
    
    if args.lora_base_model:
        kwargs['lora_base_model'] = args.lora_base_model
        kwargs['lora_rank'] = args.lora_rank
    
    # Run workflow
    success = workflow.run_full_workflow(
        verify=not args.skip_verify,
        convert=not args.skip_convert,
        preprocess=args.preprocess,
        train=args.train,
        **kwargs
    )
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
