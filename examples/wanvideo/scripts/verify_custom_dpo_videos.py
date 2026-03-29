#!/usr/bin/env python3
"""
Verify and analyze custom-named DPO video files

This tool helps you:
1. Verify your video files match the expected naming convention
2. Show parsing results and any issues
3. Preview how videos will be organized
"""

import os
import re
import sys
import json
from pathlib import Path
from typing import Dict, List, Optional
from collections import defaultdict


class FileAnalyzer:
    """Analyze and verify custom-named DPO video files"""
    
    PATTERN = re.compile(
        r'^(?P<subset>[^_]+)_sample_(?P<idx>\d+)_W_(?P<num_wins>\d+)_L_(?P<num_losses>\d+)_(?P<position>.+)\.mp4$'
    )
    
    def __init__(self, directory: str):
        self.directory = Path(directory)
        self.files = list(self.directory.glob("*.mp4"))
        self.parsed_files = []
        self.errors = []
    
    def analyze(self):
        """Analyze all files in directory"""
        if not self.files:
            print(f"❌ No .mp4 files found in {self.directory}")
            return
        
        print(f"📂 Found {len(self.files)} video files\n")
        
        for file_path in sorted(self.files):
            filename = file_path.name
            match = self.PATTERN.match(filename)
            
            if match:
                parsed = {
                    'filename': filename,
                    'path': file_path,
                    'size_mb': file_path.stat().st_size / (1024**2),
                    **match.groupdict()
                }
                
                # Determine if win or loss
                pos = parsed['position']
                parsed['is_win'] = pos.startswith(('W', 'w'))
                parsed['position_idx'] = int(pos[1:]) if pos[1:].isdigit() else 0
                
                self.parsed_files.append(parsed)
                print(f"✅ {filename}")
                print(f"   Subset: {parsed['subset']}")
                print(f"   Sample: {parsed['idx']}")
                print(f"   Size: {parsed['size_mb']:.1f} MB")
                print(f"   Type: {'WIN (preferred)' if parsed['is_win'] else 'LOSS (dispreferred)'}")
                print(f"   Position: {parsed['position']} (win={parsed['num_wins']}, loss={parsed['num_losses']})")
                print()
            else:
                self.errors.append(filename)
                print(f"❌ {filename}")
                print(f"   Does NOT match naming convention")
                print()
        
        # Summary
        print("="*70)
        print("SUMMARY")
        print("="*70)
        
        valid_count = len(self.parsed_files)
        error_count = len(self.errors)
        total_count = valid_count + error_count
        
        print(f"Valid files:   {valid_count}/{total_count}")
        print(f"Invalid files: {error_count}/{total_count}")
        
        if error_count > 0:
            print(f"\n⚠️  Invalid files (not matching pattern):")
            for err_file in self.errors:
                print(f"   - {err_file}")
        
        if valid_count == 0:
            print("\n❌ No valid files found. Check your naming convention!")
            return
        
        # Analyze distribution
        self._analyze_distribution()
        
        # Preview grouping
        self._preview_grouping()
    
    def _analyze_distribution(self):
        """Analyze file distribution"""
        print(f"\n" + "="*70)
        print("DISTRIBUTION ANALYSIS")
        print("="*70)
        
        subsets = defaultdict(int)
        sample_indices = defaultdict(lambda: {'win': 0, 'loss': 0})
        total_size_mb = 0
        
        for parsed in self.parsed_files:
            subsets[parsed['subset']] += 1
            key = 'win' if parsed['is_win'] else 'loss'
            sample_indices[int(parsed['idx'])][key] += 1
            total_size_mb += parsed['size_mb']
        
        # By subset
        print(f"\n📊 Files by subset:")
        for subset, count in sorted(subsets.items()):
            print(f"   {subset}: {count} files")
        
        # Storage
        print(f"\n💾 Total storage: {total_size_mb:.1f} MB ({total_size_mb/1024:.2f} GB)")
        print(f"   Average per file: {total_size_mb/len(self.parsed_files):.1f} MB")
        
        # Sample pairs
        print(f"\n👥 Win/Loss distribution by sample:")
        unbalanced = []
        for sample_idx in sorted(sample_indices.keys()):
            counts = sample_indices[sample_idx]
            win = counts['win']
            loss = counts['loss']
            status = "✅" if win > 0 and loss > 0 else "⚠️"
            print(f"   {status} Sample {sample_idx:3d}: {win} win, {loss} loss")
            
            if not (win > 0 and loss > 0):
                unbalanced.append((sample_idx, win, loss))
        
        if unbalanced:
            print(f"\n⚠️  Warning: {len(unbalanced)} samples are unbalanced:")
            for idx, w, l in unbalanced:
                print(f"   - Sample {idx}: {w} win, {l} loss")
    
    def _preview_grouping(self):
        """Preview how files will be grouped"""
        print(f"\n" + "="*70)
        print("GROUPING PREVIEW (how files will be paired)")
        print("="*70)
        
        # Group by sample_idx and type
        grouped = defaultdict(lambda: {'win': [], 'loss': []})
        for parsed in self.parsed_files:
            sample_idx = int(parsed['idx'])
            key = 'win' if parsed['is_win'] else 'loss'
            grouped[sample_idx][key].append(parsed)
        
        for sample_idx in sorted(grouped.keys()):
            win_files = grouped[sample_idx]['win']
            loss_files = grouped[sample_idx]['loss']
            
            print(f"\n📦 Sample {sample_idx}:")
            print(f"   WIN files ({len(win_files)}):")
            for i, f in enumerate(win_files):
                print(f"      {i+1}. {f['filename']} ({f['size_mb']:.1f} MB)")
            
            print(f"   LOSS files ({len(loss_files)}):")
            for i, f in enumerate(loss_files):
                print(f"      {i+1}. {f['filename']} ({f['size_mb']:.1f} MB)")
            
            # Show pairing
            num_pairs = max(len(win_files), len(loss_files))
            print(f"   Pairs to create: {num_pairs}")
            for pair_idx in range(num_pairs):
                win_idx = min(pair_idx, len(win_files) - 1)
                loss_idx = min(pair_idx, len(loss_files) - 1)
                win_file = win_files[win_idx]['filename']
                loss_file = loss_files[loss_idx]['filename']
                print(f"      Pair {pair_idx+1}: {win_file} + {loss_file}")
    
    def export_summary(self, output_file: str = "dpo_analysis_summary.json"):
        """Export analysis summary to JSON"""
        summary = {
            'directory': str(self.directory),
            'total_files': len(self.parsed_files) + len(self.errors),
            'valid_files': len(self.parsed_files),
            'invalid_files': len(self.errors),
            'invalid_filenames': self.errors,
            'parsed_files': [
                {
                    'filename': p['filename'],
                    'subset': p['subset'],
                    'sample_idx': int(p['idx']),
                    'is_win': p['is_win'],
                    'position': p['position'],
                    'size_mb': p['size_mb'],
                }
                for p in self.parsed_files
            ]
        }
        
        with open(output_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"\n✅ Summary exported to: {output_file}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python verify_custom_dpo_videos.py <directory> [output_file]")
        print("\nExample:")
        print("  python verify_custom_dpo_videos.py ./videos")
        print("  python verify_custom_dpo_videos.py ./videos analysis.json")
        sys.exit(1)
    
    directory = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else "dpo_analysis_summary.json"
    
    if not Path(directory).exists():
        print(f"❌ Directory not found: {directory}")
        sys.exit(1)
    
    analyzer = FileAnalyzer(directory)
    analyzer.analyze()
    
    if analyzer.parsed_files:
        analyzer.export_summary(output_file)


if __name__ == "__main__":
    main()
