#!/usr/bin/env python3
"""
DPO Dataset Adapter for Custom Naming Convention

Handles video files with naming pattern:
[subset]_sample_[idx]_W_[num_wins]_L_[num_losses]_[position].mp4

Example:
subset1_sample_0_W_5_L_5_1.mp4
↓
- Data source subset: subset1
- Sample index: 0
- Number of positive samples: 5
- Number of negative samples: 5
- Position in group: 1 (first positive or negative sample)

This script:
1. Parses video file names
2. Groups paired samples (win/lose)
3. Generates metadata.jsonl for DPO training
"""

import os
import re
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
import shutil


class DPOFileNameParser:
    """Parse custom DPO naming convention"""
    
    # Pattern: [subset]_sample_[idx]_W_[num_wins]_L_[num_losses]_[position].mp4
    PATTERN = re.compile(
        r'^(?P<subset>[^_]+)_sample_(?P<idx>\d+)_W_(?P<num_wins>\d+)_L_(?P<num_losses>\d+)_(?P<position>.+)\.mp4$'
    )
    
    @classmethod
    def parse(cls, filename: str) -> Optional[Dict]:
        """
        Parse filename according to naming convention
        
        Returns:
            Dict with keys: subset, idx, num_wins, num_losses, position, is_win
            Or None if filename doesn't match pattern
        """
        match = cls.PATTERN.match(filename)
        if not match:
            return None
        
        groups = match.groupdict()
        # Determine if this is a win or loss sample based on position
        # Assuming position format is like "W1", "W2" for wins, "L1", "L2" for losses
        position_str = groups['position']
        is_win = position_str.startswith('W') or position_str.startswith('w')
        
        return {
            'filename': filename,
            'subset': groups['subset'],
            'sample_idx': int(groups['idx']),
            'num_wins': int(groups['num_wins']),
            'num_losses': int(groups['num_losses']),
            'position': position_str,
            'is_win': is_win,
            'position_idx': int(position_str[1:]) if position_str[1:].isdigit() else 0,
        }


class DPODatasetAdapter:
    """Convert custom-named video files to DPO dataset format"""
    
    def __init__(self, input_dir: str, output_dir: str, prompts_file: Optional[str] = None):
        """
        Initialize adapter
        
        Args:
            input_dir: Directory containing video files with custom naming
            output_dir: Output directory for DPO dataset
            prompts_file: Optional file with prompts (one per line or per sample_idx)
        """
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.prompts_file = prompts_file
        
        # Create output structure
        self.video_win_dir = self.output_dir / "video_win"
        self.video_lose_dir = self.output_dir / "video_lose"
        self.video_win_dir.mkdir(parents=True, exist_ok=True)
        self.video_lose_dir.mkdir(parents=True, exist_ok=True)
        
        # Load prompts if provided
        self.prompts = self._load_prompts() if prompts_file else {}
    
    def _load_prompts(self) -> Dict[int, str]:
        """Load prompts from file"""
        prompts = {}
        if not self.prompts_file or not Path(self.prompts_file).exists():
            return prompts
        
        with open(self.prompts_file, 'r') as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if line:
                    prompts[idx] = line
        
        return prompts
    
    def organize_videos(self, copy_videos: bool = False) -> List[Dict]:
        """
        Scan input directory, parse filenames, and organize into win/lose pairs
        
        Args:
            copy_videos: If True, copy videos to output directory
        
        Returns:
            List of dataset entries (one per sample pair)
        """
        # Collect all video files
        video_files = list(self.input_dir.glob("*.mp4"))
        
        if not video_files:
            print(f"❌ No .mp4 files found in {self.input_dir}")
            return []
        
        print(f"Found {len(video_files)} video files")
        
        # Parse and group by sample_idx
        parsed_files = {}
        for video_file in video_files:
            parsed = DPOFileNameParser.parse(video_file.name)
            if parsed is None:
                print(f"⚠️  Skipping file (doesn't match pattern): {video_file.name}")
                continue
            
            sample_idx = parsed['sample_idx']
            if sample_idx not in parsed_files:
                parsed_files[sample_idx] = {'win': [], 'lose': []}
            
            key = 'win' if parsed['is_win'] else 'lose'
            parsed_files[sample_idx][key].append((video_file, parsed))
        
        # Create dataset entries
        metadata_entries = []
        
        for sample_idx in sorted(parsed_files.keys()):
            win_files = parsed_files[sample_idx]['win']
            lose_files = parsed_files[sample_idx]['lose']
            
            if not win_files or not lose_files:
                print(f"⚠️  Skipping sample {sample_idx} (missing win or lose samples)")
                continue
            
            # For each win sample, pair with a lose sample
            for win_idx, (win_file, win_parsed) in enumerate(win_files):
                lose_idx = min(win_idx, len(lose_files) - 1)  # Cycle if needed
                lose_file, lose_parsed = lose_files[lose_idx]
                
                # Process files
                new_win_name = f"sample_{sample_idx}_W_{win_idx}.mp4"
                new_lose_name = f"sample_{sample_idx}_L_{lose_idx}.mp4"
                
                if copy_videos:
                    win_output = self.video_win_dir / new_win_name
                    lose_output = self.video_lose_dir / new_lose_name
                    
                    print(f"📋 Copying: {win_file.name} → {win_output.name}")
                    shutil.copy2(win_file, win_output)
                    
                    print(f"📋 Copying: {lose_file.name} → {lose_output.name}")
                    shutil.copy2(lose_file, lose_output)
                    
                    win_rel = f"video_win/{new_win_name}"
                    lose_rel = f"video_lose/{new_lose_name}"
                else:
                    # Use original paths
                    win_rel = str(win_file)
                    lose_rel = str(lose_file)
                
                # Get prompt
                prompt = self.prompts.get(sample_idx, f"Sample {sample_idx}")
                
                # Create metadata entry
                entry = {
                    "prompt": prompt,
                    "video": win_rel,  # For compatibility
                    "video_win": win_rel,
                    "video_lose": lose_rel,
                    "sample_idx": sample_idx,
                    "subset": win_parsed['subset'],
                    "num_wins_total": win_parsed['num_wins'],
                    "num_losses_total": win_parsed['num_losses'],
                }
                
                metadata_entries.append(entry)
        
        return metadata_entries
    
    def save_metadata(self, metadata_entries: List[Dict]) -> Path:
        """Save metadata to JSONL file"""
        metadata_file = self.output_dir / "metadata.jsonl"
        
        with open(metadata_file, 'w') as f:
            for entry in metadata_entries:
                f.write(json.dumps(entry) + '\n')
        
        print(f"\n✅ Metadata saved: {metadata_file}")
        print(f"   Total entries: {len(metadata_entries)}")
        
        return metadata_file
    
    def validate_dataset(self) -> bool:
        """Validate created dataset"""
        print("\n" + "="*60)
        print("Dataset Validation")
        print("="*60)
        
        metadata_file = self.output_dir / "metadata.jsonl"
        if not metadata_file.exists():
            print("❌ Missing metadata.jsonl")
            return False
        
        # Check video directories
        win_videos = list(self.video_win_dir.glob("*.mp4"))
        lose_videos = list(self.video_lose_dir.glob("*.mp4"))
        
        with open(metadata_file, 'r') as f:
            entries = [json.loads(line) for line in f if line.strip()]
        
        print(f"✅ Metadata entries: {len(entries)}")
        print(f"✅ Win videos: {len(win_videos)}")
        print(f"✅ Loss videos: {len(lose_videos)}")
        
        # Verify counts
        expected_count = len(entries)
        if len(win_videos) != expected_count or len(lose_videos) != expected_count:
            print(f"❌ Video counts mismatch (expected {expected_count} each)")
            return False
        
        # Show sample entry
        if entries:
            print(f"\n📖 Sample metadata entry:")
            print(f"   {json.dumps(entries[0], indent=4)}")
        
        # Calculate storage
        total_size = (sum(f.stat().st_size for f in win_videos + lose_videos) 
                     / (1024**3))
        print(f"\n💾 Total dataset size: {total_size:.2f} GB")
        
        print("\n✅ Dataset validation passed!")
        return True
    
    def get_stats(self) -> Dict:
        """Get dataset statistics"""
        metadata_file = self.output_dir / "metadata.jsonl"
        
        with open(metadata_file, 'r') as f:
            entries = [json.loads(line) for line in f if line.strip()]
        
        win_videos = list(self.video_win_dir.glob("*.mp4"))
        lose_videos = list(self.video_lose_dir.glob("*.mp4"))
        
        # Analyze subsets
        subsets = defaultdict(int)
        for entry in entries:
            subsets[entry.get('subset', 'unknown')] += 1
        
        total_size = (sum(f.stat().st_size for f in win_videos + lose_videos) 
                     / (1024**3))
        
        return {
            "num_pairs": len(entries),
            "num_win_videos": len(win_videos),
            "num_loss_videos": len(lose_videos),
            "total_size_gb": round(total_size, 2),
            "subsets": dict(subsets),
            "output_path": str(self.output_dir),
            "metadata_path": str(metadata_file),
        }


def main():
    parser = argparse.ArgumentParser(
        description="Convert custom-named DPO videos to DiffSynth format"
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="Directory containing video files with custom naming convention"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output directory for DPO dataset"
    )
    parser.add_argument(
        "--prompts_file",
        type=str,
        default=None,
        help="Optional file with prompts (one per line, indexed by sample_idx)"
    )
    parser.add_argument(
        "--copy_videos",
        action="store_true",
        help="Copy videos to output directory (default: create symlinks to original)"
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Validate dataset after creation"
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Print dataset statistics"
    )
    
    args = parser.parse_args()
    
    # Create adapter
    adapter = DPODatasetAdapter(
        args.input_dir,
        args.output_dir,
        args.prompts_file
    )
    
    print("="*60)
    print("DPO Dataset Adapter")
    print("="*60)
    print(f"Input directory: {args.input_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Copy videos: {args.copy_videos}")
    print("="*60)
    
    # Organize videos
    print("\n[1/3] Organizing videos...")
    metadata_entries = adapter.organize_videos(copy_videos=args.copy_videos)
    
    if not metadata_entries:
        print("❌ Failed to create dataset entries")
        return
    
    print(f"✅ Created {len(metadata_entries)} dataset entries")
    
    # Save metadata
    print("\n[2/3] Saving metadata...")
    adapter.save_metadata(metadata_entries)
    
    # Validate
    if args.validate:
        print("\n[3/3] Validating dataset...")
        adapter.validate_dataset()
    
    # Show stats
    if args.stats:
        print("\n" + "="*60)
        print("Dataset Statistics")
        print("="*60)
        stats = adapter.get_stats()
        for key, value in stats.items():
            if isinstance(value, dict):
                print(f"{key}:")
                for sub_key, sub_value in value.items():
                    print(f"  {sub_key}: {sub_value}")
            else:
                print(f"{key}: {value}")


if __name__ == "__main__":
    main()
