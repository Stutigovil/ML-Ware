#!/usr/bin/env python3
"""
Quick launcher for MP4 video dataset training.
"""

import os
import sys
import subprocess
from pathlib import Path

def check_dataset():
    """Check if the MP4 dataset exists."""
    dataset_root = Path("dataset")
    
    train_dir = dataset_root / "train"
    labels_path = dataset_root / "train_labels.json"
    
    if not train_dir.exists():
        print(f"❌ Training directory not found: {train_dir}")
        return False
    
    if not labels_path.exists():
        print(f"❌ Labels file not found: {labels_path}")
        return False
    
    # Count videos
    train_videos = len([f for f in train_dir.iterdir() if f.suffix == '.mp4'])
    print(f"✅ Found {train_videos} training videos")
    
    return train_videos > 0

def run_training(args=""):
    """Run the MP4 training script."""
    training_script = Path("training/train_mp4.py")
    
    if not training_script.exists():
        print(f"❌ Training script not found: {training_script}")
        return False
    
    # Default arguments for the large dataset
    default_args = [
        "--max_videos", "500",      # Limit for faster training
        "--batch_size", "4",        # Smaller batch for memory
        "--epochs", "15",           # Reasonable epoch count
        "--sequence_length", "4",   # Standard sequence length
        "--learning_rate", "1e-4",  # Good starting LR
        "--use_cache",              # Enable caching for speed
        "--num_workers", "2"        # Safe worker count
    ]
    
    # Combine with user args
    if args:
        default_args.extend(args.split())
    
    command = [sys.executable, str(training_script)] + default_args
    
    print("🚀 Starting MP4 video training...")
    print(f"Command: {' '.join(command)}")
    print("-" * 60)
    
    try:
        subprocess.run(command, check=True)
        print("✅ Training completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Training failed with exit code {e.returncode}")
        return False
    except KeyboardInterrupt:
        print("⚠️ Training interrupted by user")
        return False

def main():
    print("🎬 MP4 Video Frame Ordering - Quick Start")
    print("=" * 50)
    
    # Check dataset
    if not check_dataset():
        print("\n💡 Make sure your dataset has this structure:")
        print("dataset/")
        print("  ├── train/")
        print("  │   ├── video_0.mp4")
        print("  │   ├── video_1.mp4")
        print("  │   └── ...")
        print("  ├── test/ (optional)")
        print("  └── train_labels.json")
        return
    
    # Get user input
    print("\n📝 Training Configuration:")
    print("Default: 500 videos, batch_size=4, epochs=15")
    
    user_args = input("Additional arguments (or press Enter for defaults): ").strip()
    
    # Run training
    success = run_training(user_args)
    
    if success:
        print("\n🎉 Next steps:")
        print("1. Check results in: results_mp4/")
        print("2. Run inference: python demo.py --model results_mp4/best_model.pth")
        print("3. View training logs: tensorboard --logdir results_mp4/logs")

if __name__ == "__main__":
    main()