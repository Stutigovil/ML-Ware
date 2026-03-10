#!/usr/bin/env python3
"""
Quick start script for Video Frame Ordering project.
This script sets up everything needed to get started with training.
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path

def run_command(command, description, check=True):
    """Run a command and handle errors."""
    print(f"\n🔄 {description}...")
    print(f"Command: {command}")
    
    try:
        result = subprocess.run(command, shell=True, check=check, 
                              capture_output=True, text=True)
        if result.stdout:
            print(result.stdout)
        if result.stderr and check:
            print(f"stderr: {result.stderr}")
        print(f"✓ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ {description} failed with error code {e.returncode}")
        if e.stdout:
            print(f"stdout: {e.stdout}")
        if e.stderr:
            print(f"stderr: {e.stderr}")
        return False

def install_dependencies():
    """Install required dependencies."""
    print("\n📦 Installing dependencies...")
    
    # Check if pip is available
    try:
        subprocess.run(['pip', '--version'], check=True, capture_output=True)
    except subprocess.CalledProcessError:
        print("✗ pip not found. Please install pip first.")
        return False
    
    # Install requirements
    if os.path.exists('requirements.txt'):
        return run_command('pip install -r requirements.txt', 'Installing requirements')
    else:
        print("✗ requirements.txt not found")
        return False

def test_installation():
    """Test that everything is installed correctly."""
    return run_command('python test_setup.py --test all', 'Testing installation')

def create_sample_data():
    """Create sample dataset for testing."""
    print("\n📊 Creating sample dataset...")
    
    # Create sample dataset using the training script
    script_path = os.path.join('training', 'dataset.py')
    if os.path.exists(script_path):
        return run_command(f'python {script_path}', 'Creating sample dataset')
    else:
        print("✗ Dataset creation script not found")
        return False

def run_training():
    """Start model training."""
    print("\n🚀 Starting training...")
    
    # Run with basic parameters for quick test
    train_script = os.path.join('training', 'train.py')
    if os.path.exists(train_script):
        command = f'python {train_script} --epochs 5 --batch_size 8'
        return run_command(command, 'Running training (5 epochs for testing)')
    else:
        print("✗ Training script not found")
        return False

def run_demo():
    """Run inference demo."""
    print("\n🔍 Running inference demo...")
    
    if os.path.exists('demo.py'):
        return run_command('python demo.py --samples 3', 'Running inference demo')
    else:
        print("✗ Demo script not found")
        return False

def setup_development_environment():
    """Set up development environment."""
    print("🛠️  Setting up development environment...")
    
    # Create additional directories that might be needed
    dirs_to_create = [
        'results',
        'results/checkpoints', 
        'results/logs',
        'dataset'
    ]
    
    for dir_path in dirs_to_create:
        os.makedirs(dir_path, exist_ok=True)
        print(f"  ✓ Created directory: {dir_path}")
    
    return True

def main():
    parser = argparse.ArgumentParser(description='Quick start for Video Frame Ordering')
    parser.add_argument('--step', 
                       choices=['install', 'test', 'data', 'train', 'demo', 'all'],
                       default='all',
                       help='Which step to run')
    parser.add_argument('--skip-install', action='store_true',
                       help='Skip dependency installation')
    
    args = parser.parse_args()
    
    print("🎬 Video Frame Ordering - Quick Start")
    print("=" * 50)
    
    success = True
    
    if args.step in ['all', 'install'] and not args.skip_install:
        success &= setup_development_environment()
        success &= install_dependencies()
    
    if args.step in ['all', 'test'] and success:
        success &= test_installation()
    
    if args.step in ['all', 'data'] and success:
        success &= create_sample_data()
    
    if args.step in ['all', 'train'] and success:
        if args.step == 'all':
            print("\n⚠️  Training can take a long time. Skipping for quick start.")
            print("   To train the model, run: python training/train.py")
        else:
            success &= run_training()
    
    if args.step == 'demo' and success:
        success &= run_demo()
    
    # Final status
    print("\n" + "=" * 50)
    if success:
        print("🎉 Quick start completed successfully!")
        print("\nNext steps:")
        print("1. Train your model: python training/train.py")
        print("2. Test inference: python demo.py")
        print("3. Read the README.md for detailed instructions")
    else:
        print("⚠️  Some steps failed. Please check the error messages above.")
        print("Try running individual steps:")
        print("  python quick_start.py --step install")
        print("  python quick_start.py --step test")
        print("  python quick_start.py --step data")

if __name__ == '__main__':
    main()