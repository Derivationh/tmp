#!/usr/bin/env python3
"""
Create dummy test videos for custom DPO dataset adapter

Useful for:
- Testing the adapter without real video files
- Understanding the naming convention
- Verifying the workflow
"""

import os
import sys
from pathlib import Path
from typing import Optional
import argparse


def create_dummy_video(output_path: Path, duration_seconds: float = 1.0):
    """
    Create a dummy video file using ffmpeg
    
    Args:
        output_path: Path to save the video
        duration_seconds: Duration of the video
    """
    import subprocess
    
    # Create a simple test video using ffmpeg
    cmd = [
        "ffmpeg",
        "-f", "lavfi",
        "-i", "testsrc=duration={}:size=512x512:rate=30".format(duration_seconds),
        "-f", "lavfi",
        "-i", "sine=frequency=1000:duration={}".format(duration_seconds),
        "-pix_fmt", "yuv420p",
        "-c:v", "libx264",
        "-crf", "28",
        "-y",  # Overwrite output file
        str(output_path)
    ]
    
    try:
        subprocess.run(cmd, capture_output=True, check=True)
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error creating video: {e}")
        print(f"Make sure ffmpeg is installed: apt-get install ffmpeg")
        return False
    except FileNotFoundError:
        print("ffmpeg not found. Install it with: apt-get install ffmpeg")
        return False


def create_placeholder_file(output_path: Path):
    """
    Create a placeholder file (for testing without ffmpeg)
    
    Args:
        output_path: Path to save the placeholder
    """
    # Create a minimal MP4-like file for testing
    # Note: This won't be a valid video, just for testing the workflow
    with open(output_path, 'wb') as f:
        # Minimal MP4 header
        f.write(b'ftypisom\x00\x00\x00\x00isomiso2avc1mp41')
        # Add some dummy data
        f.write(b'\x00' * 1000)


class TestDatasetCreator:
    """Create test dataset with custom naming convention"""
    
    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def create_test_dataset(self, 
                          num_samples: int = 3,
                          wins_per_sample: int = 3,
                          losses_per_sample: int = 3,
                          use_ffmpeg: bool = True):
        """
        Create test dataset with custom naming convention
        
        Args:
            num_samples: Number of sample groups (sample_0, sample_1, etc.)
            wins_per_sample: Number of winning videos per sample
            losses_per_sample: Number of losing videos per sample
            use_ffmpeg: If True, create real videos; else create placeholder files
        """
        print(f"Creating test dataset in: {self.output_dir}")
        print(f"  Samples: {num_samples}")
        print(f"  Wins per sample: {wins_per_sample}")
        print(f"  Losses per sample: {losses_per_sample}")
        print()
        
        created_files = []
        
        for sample_idx in range(num_samples):
            # Create winning videos
            for win_idx in range(1, wins_per_sample + 1):
                filename = (f"subset_{sample_idx}_sample_{sample_idx}_W_{wins_per_sample}_"
                           f"L_{losses_per_sample}_W{win_idx}.mp4")
                filepath = self.output_dir / filename
                
                print(f"Creating: {filename}...", end=" ")
                
                if use_ffmpeg:
                    if create_dummy_video(filepath, duration_seconds=0.5):
                        print(f"✅ ({filepath.stat().st_size / 1024:.1f} KB)")
                        created_files.append(filepath)
                    else:
                        print("❌")
                else:
                    create_placeholder_file(filepath)
                    print(f"✅ (placeholder)")
                    created_files.append(filepath)
            
            # Create losing videos
            for loss_idx in range(1, losses_per_sample + 1):
                filename = (f"subset_{sample_idx}_sample_{sample_idx}_W_{wins_per_sample}_"
                           f"L_{losses_per_sample}_L{loss_idx}.mp4")
                filepath = self.output_dir / filename
                
                print(f"Creating: {filename}...", end=" ")
                
                if use_ffmpeg:
                    if create_dummy_video(filepath, duration_seconds=0.5):
                        print(f"✅ ({filepath.stat().st_size / 1024:.1f} KB)")
                        created_files.append(filepath)
                    else:
                        print("❌")
                else:
                    create_placeholder_file(filepath)
                    print(f"✅ (placeholder)")
                    created_files.append(filepath)
        
        print()
        print(f"✅ Created {len(created_files)} test files")
        
        # Calculate total size
        total_size = sum(f.stat().st_size for f in created_files) / (1024**2)
        print(f"Total size: {total_size:.2f} MB")
        
        return created_files
    
    def create_prompts_file(self, num_samples: int = 3):
        """Create sample prompts file"""
        prompts_file = self.output_dir / "prompts.txt"
        
        sample_prompts = [
            "A cat playing with a ball",
            "A dog running in the park",
            "A bird flying in the sky",
            "A person dancing",
            "A car driving on the road",
        ]
        
        with open(prompts_file, 'w') as f:
            for i in range(num_samples):
                prompt = sample_prompts[i % len(sample_prompts)]
                f.write(f"{prompt}\n")
        
        print(f"✅ Created prompts file: {prompts_file}")
        return prompts_file


def main():
    parser = argparse.ArgumentParser(
        description="Create test dataset for custom DPO adapter"
    )
    parser.add_argument("--output_dir", type=str, default="./test_dpo_videos",
                       help="Output directory for test videos")
    parser.add_argument("--num_samples", type=int, default=3,
                       help="Number of sample groups")
    parser.add_argument("--wins", type=int, default=3,
                       help="Winning videos per sample")
    parser.add_argument("--losses", type=int, default=3,
                       help="Losing videos per sample")
    parser.add_argument("--use_ffmpeg", action="store_true", default=False,
                       help="Create real videos with ffmpeg (slow)")
    parser.add_argument("--with_prompts", action="store_true",
                       help="Also create prompts file")
    
    args = parser.parse_args()
    
    print("\n" + "="*70)
    print("TEST DATASET CREATOR")
    print("="*70 + "\n")
    
    creator = TestDatasetCreator(args.output_dir)
    
    # Create videos
    creator.create_test_dataset(
        num_samples=args.num_samples,
        wins_per_sample=args.wins,
        losses_per_sample=args.losses,
        use_ffmpeg=args.use_ffmpeg
    )
    
    # Create prompts if requested
    if args.with_prompts:
        creator.create_prompts_file(args.num_samples)
    
    print("\n" + "="*70)
    print("NEXT STEPS")
    print("="*70 + "\n")
    
    print("1. Verify the dataset:")
    print(f"   python examples/wanvideo/scripts/verify_custom_dpo_videos.py {args.output_dir}\n")
    
    print("2. Convert to DPO format:")
    print(f"   python examples/wanvideo/scripts/adapt_custom_dpo_dataset.py \\")
    print(f"       --input_dir {args.output_dir} \\")
    print(f"       --output_dir ./dpo_dataset_test \\")
    
    if args.with_prompts:
        print(f"       --prompts_file {args.output_dir}/prompts.txt \\")
    
    print(f"       --validate\n")
    
    print("3. Check the results:")
    print("   ls -lah dpo_dataset_test/")
    print("   head dpo_dataset_test/metadata.jsonl\n")


if __name__ == "__main__":
    main()
