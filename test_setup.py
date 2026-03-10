#!/usr/bin/env python3
"""
Test script to verify the video frame ordering implementation works correctly.
Run this script to validate your installation and setup.
"""

import os
import sys
import torch
import tempfile
import shutil
from pathlib import Path

# Add current directory to Python path
current_dir = Path(__file__).parent
sys.path.append(str(current_dir))

def test_imports():
    """Test that all modules can be imported."""
    print("Testing imports...")
    
    try:
        from models.cnn_backbone import CNNBackbone
        from models.transformer import FrameOrderingModel, create_model
        from training.dataset import VideoFrameDataset, create_sample_dataset
        from evaluation.metrics import FrameOrderingMetrics, evaluate_model
        from utils.preprocessing import DataAugmentation, Visualizer
        print("✓ All modules imported successfully")
        return True
    except ImportError as e:
        print(f"✗ Import error: {e}")
        return False

def test_model_creation():
    """Test model creation and forward pass."""
    print("\nTesting model creation...")
    
    try:
        # Create model with pretrained=False for faster testing
        model = create_model(seq_len=4, pretrained_cnn=False)
        
        # Test input
        batch_size = 2
        seq_len = 4
        test_input = torch.randn(batch_size, seq_len, 3, 224, 224)
        
        # Forward pass
        with torch.no_grad():
            output = model(test_input)
            predictions = model.predict_order(test_input)
        
        # Verify output shapes
        assert output.shape == (batch_size, seq_len, seq_len), f"Expected {(batch_size, seq_len, seq_len)}, got {output.shape}"
        assert predictions.shape == (batch_size, seq_len), f"Expected {(batch_size, seq_len)}, got {predictions.shape}"
        
        print(f"✓ Model created and tested successfully")
        print(f"  - Input shape: {test_input.shape}")
        print(f"  - Output shape: {output.shape}")
        print(f"  - Predictions shape: {predictions.shape}")
        return True
        
    except Exception as e:
        print(f"✗ Model test failed: {e}")
        return False

def test_dataset():
    """Test dataset creation and loading."""
    print("\nTesting dataset...")
    
    # Create temporary directory for test dataset
    with tempfile.TemporaryDirectory() as temp_dir:
        try:
            # Create sample dataset
            create_sample_dataset(temp_dir, num_videos=3, frames_per_video=6)
            
            # Test dataset loading
            dataset = VideoFrameDataset(temp_dir, sequence_length=4)
            
            if len(dataset) == 0:
                print("✗ Dataset is empty")
                return False
            
            # Test getting an item
            frames, labels = dataset[0]
            
            # Verify shapes
            assert frames.shape == (4, 3, 224, 224), f"Expected (4, 3, 224, 224), got {frames.shape}"
            assert labels.shape == (4,), f"Expected (4,), got {labels.shape}"
            assert len(torch.unique(labels)) == 4, "Labels should contain 4 unique values"
            
            print(f"✓ Dataset created and tested successfully")
            print(f"  - Dataset size: {len(dataset)}")
            print(f"  - Frames shape: {frames.shape}")
            print(f"  - Labels shape: {labels.shape}")
            print(f"  - Sample labels: {labels.tolist()}")
            return True
            
        except Exception as e:
            print(f"✗ Dataset test failed: {e}")
            return False

def test_metrics():
    """Test evaluation metrics."""
    print("\nTesting evaluation metrics...")
    
    try:
        metrics = FrameOrderingMetrics()
        
        # Test data
        predictions = torch.tensor([
            [0, 1, 2, 3],  # Perfect
            [1, 0, 2, 3],  # Swapped first two
            [3, 2, 1, 0],  # Reversed
        ])
        
        targets = torch.tensor([
            [0, 1, 2, 3],
            [0, 1, 2, 3], 
            [0, 1, 2, 3],
        ])
        
        # Test metrics
        exact_match = metrics.exact_match_accuracy(predictions, targets)
        position_acc = metrics.position_accuracy(predictions, targets)
        kendall_tau = metrics.kendall_tau_correlation(predictions, targets)
        
        # Verify expected results
        assert exact_match == 1/3, f"Expected 1/3, got {exact_match}"
        assert position_acc == 0.5, f"Expected 0.5, got {position_acc}"
        
        print("✓ Metrics tested successfully")
        print(f"  - Exact match accuracy: {exact_match:.3f}")
        print(f"  - Position accuracy: {position_acc:.3f}")
        print(f"  - Kendall Tau: {kendall_tau:.3f}")
        return True
        
    except Exception as e:
        print(f"✗ Metrics test failed: {e}")
        return False

def test_training_setup():
    """Test that training can be set up without errors."""
    print("\nTesting training setup...")
    
    with tempfile.TemporaryDirectory() as temp_dir:
        try:
            # Create sample dataset
            create_sample_dataset(temp_dir, num_videos=2, frames_per_video=4)
            
            # Create model
            model = create_model(seq_len=4, pretrained_cnn=False)
            
            # Create dataset and dataloader
            dataset = VideoFrameDataset(temp_dir, sequence_length=4)
            dataloader = torch.utils.data.DataLoader(dataset, batch_size=2, shuffle=True)
            
            # Test one training step
            criterion = torch.nn.CrossEntropyLoss()
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
            
            model.train()
            for frames, targets in dataloader:
                optimizer.zero_grad()
                
                logits = model(frames)
                batch_size, seq_len = targets.shape
                logits_flat = logits.view(-1, seq_len)
                targets_flat = targets.view(-1)
                
                loss = criterion(logits_flat, targets_flat)
                loss.backward()
                optimizer.step()
                
                print(f"✓ Training step successful, loss: {loss.item():.4f}")
                break  # Only test one step
                
            return True
            
        except Exception as e:
            print(f"✗ Training setup test failed: {e}")
            return False

def test_device_compatibility():
    """Test CUDA availability and device compatibility."""
    print("\nTesting device compatibility...")
    
    try:
        # Test CPU
        device_cpu = torch.device('cpu')
        model_cpu = create_model(seq_len=4, pretrained_cnn=False)
        model_cpu.to(device_cpu)
        
        test_input = torch.randn(1, 4, 3, 224, 224).to(device_cpu)
        with torch.no_grad():
            output_cpu = model_cpu(test_input)
        
        print("✓ CPU compatibility confirmed")
        
        # Test CUDA if available
        if torch.cuda.is_available():
            device_cuda = torch.device('cuda')
            model_cuda = create_model(seq_len=4, pretrained_cnn=False)
            model_cuda.to(device_cuda)
            
            test_input_cuda = torch.randn(1, 4, 3, 224, 224).to(device_cuda)
            with torch.no_grad():
                output_cuda = model_cuda(test_input_cuda)
            
            print("✓ CUDA compatibility confirmed")
        else:
            print("ℹ CUDA not available, CPU only")
            
        return True
        
    except Exception as e:
        print(f"✗ Device compatibility test failed: {e}")
        return False

def run_all_tests():
    """Run all tests and report results."""
    print("=" * 60)
    print("Video Frame Ordering - System Test")
    print("=" * 60)
    
    tests = [
        ("Import Test", test_imports),
        ("Model Creation Test", test_model_creation),
        ("Dataset Test", test_dataset),
        ("Metrics Test", test_metrics),
        ("Training Setup Test", test_training_setup),
        ("Device Compatibility Test", test_device_compatibility),
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n{test_name}")
        print("-" * len(test_name))
        
        if test_func():
            passed += 1
        else:
            print(f"Test failed: {test_name}")
    
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    print(f"Tests passed: {passed}/{total}")
    
    if passed == total:
        print("🎉 All tests passed! Your setup is ready for training.")
        print("\nNext steps:")
        print("1. Prepare your video dataset (see README.md)")
        print("2. Run 'python training/train.py' to start training")
        print("3. Use 'python demo.py' for inference")
    else:
        print(f"⚠️  {total - passed} test(s) failed. Please check your installation.")
        return False
    
    return passed == total

def main():
    """Main function."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Test Video Frame Ordering implementation')
    parser.add_argument('--test', choices=['all', 'imports', 'model', 'dataset', 'metrics', 'training', 'device'],
                       default='all', help='Which test to run')
    
    args = parser.parse_args()
    
    if args.test == 'all':
        run_all_tests()
    elif args.test == 'imports':
        test_imports()
    elif args.test == 'model':
        test_model_creation()
    elif args.test == 'dataset':
        test_dataset()
    elif args.test == 'metrics':
        test_metrics()
    elif args.test == 'training':
        test_training_setup()
    elif args.test == 'device':
        test_device_compatibility()

if __name__ == "__main__":
    main()