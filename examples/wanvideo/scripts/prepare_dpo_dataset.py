"""
DPO Dataset Preparation Script

This script helps prepare a dataset for DPO training with WAN video models.
It handles:
1. Creating paired preference data (win/lose samples)
2. Generating proper metadata in JSONL format
3. Validating dataset structure
"""

import json
import argparse
from pathlib import Path
from typing import List, Dict, Tuple
import os
import shutil


class DPODatasetPreparer:
    """Prepare dataset for DPO training"""
    
    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectories
        self.video_win_dir = self.output_dir / "video_win"
        self.video_lose_dir = self.output_dir / "video_lose"
        self.metadata_file = self.output_dir / "metadata.jsonl"
        
        self.video_win_dir.mkdir(exist_ok=True)
        self.video_lose_dir.mkdir(exist_ok=True)
    
    def add_sample(self, prompt: str, video_path_win: str, video_path_lose: str, 
                   sample_id: int, copy_videos: bool = False):
        """
        Add a DPO sample pair to the dataset
        
        Args:
            prompt: Text description of the video
            video_path_win: Path to preferred video
            video_path_lose: Path to dispreferred video
            sample_id: Sample index
            copy_videos: Whether to copy videos to dataset directory
        """
        video_path_win = Path(video_path_win)
        video_path_lose = Path(video_path_lose)
        
        # Validate source files
        if not video_path_win.exists():
            raise FileNotFoundError(f"Win video not found: {video_path_win}")
        if not video_path_lose.exists():
            raise FileNotFoundError(f"Lose video not found: {video_path_lose}")
        
        # Copy or link videos
        if copy_videos:
            dest_win = self.video_win_dir / f"sample_{sample_id}.mp4"
            dest_lose = self.video_lose_dir / f"sample_{sample_id}.mp4"
            
            print(f"Copying {video_path_win} -> {dest_win}")
            shutil.copy2(video_path_win, dest_win)
            
            print(f"Copying {video_path_lose} -> {dest_lose}")
            shutil.copy2(video_path_lose, dest_lose)
            
            video_win_rel = f"video_win/sample_{sample_id}.mp4"
            video_lose_rel = f"video_lose/sample_{sample_id}.mp4"
        else:
            video_win_rel = str(video_path_win)
            video_lose_rel = str(video_path_lose)
        
        # Create metadata entry
        metadata_entry = {
            "prompt": prompt,
            "video": video_win_rel,  # For compatibility with standard training
            "video_win": video_win_rel,
            "video_lose": video_lose_rel,
            "sample_id": sample_id
        }
        
        return metadata_entry
    
    def create_from_list(self, samples: List[Tuple[str, str, str]], copy_videos: bool = False):
        """
        Create dataset from list of (prompt, win_video, lose_video) tuples
        
        Args:
            samples: List of (prompt, video_win_path, video_lose_path) tuples
            copy_videos: Whether to copy videos to dataset directory
        """
        metadata_entries = []
        
        for sample_id, (prompt, video_win, video_lose) in enumerate(samples):
            entry = self.add_sample(prompt, video_win, video_lose, sample_id, copy_videos)
            metadata_entries.append(entry)
        
        # Write metadata file
        self._write_metadata(metadata_entries)
        return metadata_entries
    
    def create_from_folders(self, 
                          prompt_file: str,
                          video_win_folder: str,
                          video_lose_folder: str,
                          copy_videos: bool = False):
        """
        Create dataset from folder structure
        
        Args:
            prompt_file: Text file with prompts (one per line)
            video_win_folder: Folder containing preferred videos
            video_lose_folder: Folder containing dispreferred videos
            copy_videos: Whether to copy videos to dataset directory
        """
        # Read prompts
        with open(prompt_file, 'r') as f:
            prompts = [line.strip() for line in f if line.strip()]
        
        video_win_folder = Path(video_win_folder)
        video_lose_folder = Path(video_lose_folder)
        
        # Get video files
        video_win_files = sorted(list(video_win_folder.glob("*.mp4")))
        video_lose_files = sorted(list(video_lose_folder.glob("*.mp4")))
        
        # Validate counts
        if len(prompts) != len(video_win_files):
            raise ValueError(f"Mismatch: {len(prompts)} prompts but {len(video_win_files)} win videos")
        if len(prompts) != len(video_lose_files):
            raise ValueError(f"Mismatch: {len(prompts)} prompts but {len(video_lose_files)} lose videos")
        
        # Create samples
        samples = list(zip(prompts, video_win_files, video_lose_files))
        return self.create_from_list(samples, copy_videos)
    
    def _write_metadata(self, entries: List[Dict]):
        """Write metadata entries to JSONL file"""
        with open(self.metadata_file, 'w') as f:
            for entry in entries:
                f.write(json.dumps(entry) + '\n')
        
        print(f"Metadata written to: {self.metadata_file}")
        print(f"Total samples: {len(entries)}")
    
    def validate(self) -> bool:
        """Validate dataset structure"""
        print("\nValidating dataset...")
        
        # Check directories
        if not self.video_win_dir.exists() or not self.video_lose_dir.exists():
            print("❌ Missing video directories")
            return False
        
        # Check metadata
        if not self.metadata_file.exists():
            print("❌ Missing metadata file")
            return False
        
        # Read and validate metadata
        with open(self.metadata_file, 'r') as f:
            entries = [json.loads(line) for line in f if line.strip()]
        
        win_videos = list(self.video_win_dir.glob("*.mp4"))
        lose_videos = list(self.video_lose_dir.glob("*.mp4"))
        
        print(f"✓ Found {len(entries)} metadata entries")
        print(f"✓ Found {len(win_videos)} win videos")
        print(f"✓ Found {len(lose_videos)} lose videos")
        
        if len(entries) != len(win_videos) or len(entries) != len(lose_videos):
            print("❌ Mismatch in counts")
            return False
        
        # Validate entries
        for entry in entries:
            required_keys = {'prompt', 'video_win', 'video_lose'}
            if not required_keys.issubset(entry.keys()):
                print(f"❌ Invalid entry: {entry}")
                return False
        
        print("\n✓ Dataset validation passed!")
        return True
    
    def get_stats(self) -> Dict:
        """Get dataset statistics"""
        with open(self.metadata_file, 'r') as f:
            entries = [json.loads(line) for line in f if line.strip()]
        
        win_videos = list(self.video_win_dir.glob("*.mp4"))
        lose_videos = list(self.video_lose_dir.glob("*.mp4"))
        
        # Calculate total size
        total_size = sum(f.stat().st_size for f in win_videos + lose_videos) / (1024**3)  # GB
        
        return {
            "num_samples": len(entries),
            "num_win_videos": len(win_videos),
            "num_lose_videos": len(lose_videos),
            "total_size_gb": round(total_size, 2),
            "dataset_path": str(self.output_dir),
            "metadata_path": str(self.metadata_file),
        }


def main():
    parser = argparse.ArgumentParser(description="Prepare DPO dataset for WAN video training")
    parser.add_argument("--output_dir", type=str, required=True, help="Output dataset directory")
    parser.add_argument("--mode", type=str, choices=["manual", "from_folders", "validate", "stats"],
                       default="manual", help="Dataset creation mode")
    parser.add_argument("--prompt_file", type=str, help="Text file with prompts (for from_folders mode)")
    parser.add_argument("--video_win_folder", type=str, help="Folder with preferred videos")
    parser.add_argument("--video_lose_folder", type=str, help="Folder with dispreferred videos")
    parser.add_argument("--copy_videos", action="store_true", help="Copy videos to dataset directory")
    
    args = parser.parse_args()
    
    preparer = DPODatasetPreparer(args.output_dir)
    
    if args.mode == "from_folders":
        if not all([args.prompt_file, args.video_win_folder, args.video_lose_folder]):
            parser.error("from_folders mode requires --prompt_file, --video_win_folder, --video_lose_folder")
        preparer.create_from_folders(args.prompt_file, args.video_win_folder, 
                                     args.video_lose_folder, args.copy_videos)
    
    elif args.mode == "validate":
        preparer.validate()
    
    elif args.mode == "stats":
        stats = preparer.get_stats()
        print("\n" + "="*50)
        print("Dataset Statistics")
        print("="*50)
        for key, value in stats.items():
            print(f"{key}: {value}")
    
    elif args.mode == "manual":
        print("\nManual mode: Use the API to create your dataset")
        print("Example:")
        print("""
samples = [
    ("A cat playing with a ball", "path/to/cat_good.mp4", "path/to/cat_bad.mp4"),
    ("A dog running in the park", "path/to/dog_good.mp4", "path/to/dog_bad.mp4"),
]
preparer.create_from_list(samples, copy_videos=True)
preparer.validate()
        """)


if __name__ == "__main__":
    main()
