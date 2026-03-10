import os
import sys
import torch
import numpy as np
from PIL import Image
import argparse
import json

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.transformer import create_model
from training.dataset import VideoFrameDataset
from utils.preprocessing import Visualizer
from evaluation.metrics import FrameOrderingMetrics


def load_model(checkpoint_path, seq_len=4, feature_dim=512, device='cpu'):
    """
    Load a trained model from checkpoint.
    
    Args:
        checkpoint_path (str): Path to model checkpoint
        seq_len (int): Sequence length the model was trained on
        feature_dim (int): CNN feature dimension
        device (str): Device to load model on
        
    Returns:
        model: Loaded model ready for inference
    """
    # Create model architecture
    model = create_model(seq_len=seq_len, feature_dim=feature_dim, pretrained_cnn=False)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    model.to(device)
    model.eval()
    
    print(f"Model loaded from {checkpoint_path}")
    print(f"Model was trained for {checkpoint.get('epoch', '?')} epochs")
    
    return model


def predict_frame_order(model, frames, device='cpu'):
    """
    Predict the correct order of shuffled frames.
    
    Args:
        model: Trained model
        frames (torch.Tensor): Frames tensor [seq_len, 3, H, W]
        device (str): Device for computation
        
    Returns:
        predicted_order (list): Predicted frame positions
        confidence_scores (torch.Tensor): Softmax probabilities
    """
    model.eval()
    
    with torch.no_grad():
        # Add batch dimension
        if frames.dim() == 4:
            frames = frames.unsqueeze(0)  # [1, seq_len, 3, H, W]
        
        frames = frames.to(device)
        
        # Forward pass
        logits = model(frames)  # [1, seq_len, seq_len]
        
        # Get probabilities and predictions
        probabilities = torch.softmax(logits, dim=-1)
        predicted_positions = torch.argmax(logits, dim=-1)[0]  # Remove batch dim
        
        # Get confidence scores (max probability for each frame)
        confidence_scores = torch.max(probabilities, dim=-1)[0][0]  # Remove batch dim
        
    return predicted_positions.cpu().tolist(), confidence_scores.cpu()


def demo_inference(model_path, dataset_path, num_samples=5, device='auto'):
    """
    Run demonstration inference on sample data.
    
    Args:
        model_path (str): Path to trained model
        dataset_path (str): Path to dataset
        num_samples (int): Number of samples to test
        device (str): Device for computation
    """
    # Auto-detect device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load model
    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}")
        return
    
    model = load_model(model_path, device=device)
    
    # Load dataset
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset path not found at {dataset_path}")
        return
    
    dataset = VideoFrameDataset(dataset_path, sequence_length=4, mode='eval')
    
    if len(dataset) == 0:
        print("Error: No valid sequences found in dataset")
        return
    
    print(f"Dataset loaded: {len(dataset)} sequences")
    print(f"Testing on {min(num_samples, len(dataset))} samples")
    print("-" * 60)
    
    # Evaluation metrics
    metrics = FrameOrderingMetrics()
    all_predictions = []
    all_targets = []
    
    # Test on multiple samples
    for i in range(min(num_samples, len(dataset))):
        frames, target = dataset[i]
        
        # Predict order
        predicted_order, confidence = predict_frame_order(model, frames, device)
        
        # Store for metrics
        all_predictions.append(predicted_order)
        all_targets.append(target.tolist())
        
        # Check if prediction is correct
        is_correct = predicted_order == target.tolist()
        
        print(f"Sample {i+1}:")
        print(f"  Shuffled frames: {list(range(len(frames)))}")
        print(f"  True order:     {target.tolist()}")
        print(f"  Predicted:      {predicted_order}")
        print(f"  Confidence:     {[f'{c:.3f}' for c in confidence]}")
        print(f"  Correct:        {'✓' if is_correct else '✗'}")
        
        # Calculate individual accuracy
        position_acc = sum(p == t for p, t in zip(predicted_order, target.tolist())) / len(target)
        print(f"  Position Acc:   {position_acc:.3f}")
        print()
    
    # Calculate overall metrics
    print("Overall Results:")
    print("-" * 30)
    
    exact_match = metrics.exact_match_accuracy(
        torch.tensor(all_predictions), torch.tensor(all_targets)
    )
    position_acc = metrics.position_accuracy(
        torch.tensor(all_predictions), torch.tensor(all_targets)
    )
    kendall_tau = metrics.kendall_tau_correlation(
        torch.tensor(all_predictions), torch.tensor(all_targets)
    )
    
    print(f"Exact Match Accuracy: {exact_match:.3f}")
    print(f"Position Accuracy:    {position_acc:.3f}")
    print(f"Kendall Tau:          {kendall_tau:.3f}")


def interactive_demo():
    """Interactive demo for testing individual sequences."""
    print("Interactive Frame Ordering Demo")
    print("=" * 40)
    
    # Get user inputs
    model_path = input("Enter path to trained model (e.g., results/best_model.pth): ").strip()
    if not model_path:
        model_path = "results/best_model.pth"
    
    dataset_path = input("Enter path to dataset (e.g., dataset/): ").strip() 
    if not dataset_path:
        dataset_path = "dataset/"
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    try:
        # Load model
        model = load_model(model_path, device=device)
        
        # Load dataset
        dataset = VideoFrameDataset(dataset_path, sequence_length=4, mode='eval')
        
        print(f"\nDataset loaded with {len(dataset)} sequences")
        print("Enter sequence index to test (or 'q' to quit)")
        
        while True:
            user_input = input(f"\nTest sequence (0-{len(dataset)-1}): ").strip()
            
            if user_input.lower() == 'q':
                break
                
            try:
                idx = int(user_input)
                if 0 <= idx < len(dataset):
                    frames, target = dataset[idx]
                    predicted_order, confidence = predict_frame_order(model, frames, device)
                    
                    print(f"\nSequence {idx}:")
                    print(f"True order:     {target.tolist()}")
                    print(f"Predicted:      {predicted_order}")
                    print(f"Confidence:     {[f'{c:.3f}' for c in confidence]}")
                    
                    is_correct = predicted_order == target.tolist()
                    print(f"Result:         {'✓ CORRECT' if is_correct else '✗ INCORRECT'}")
                else:
                    print(f"Index out of range. Choose 0-{len(dataset)-1}")
                    
            except ValueError:
                print("Invalid input. Enter a number or 'q'")
                
    except Exception as e:
        print(f"Error: {e}")


def main():
    parser = argparse.ArgumentParser(description='Video Frame Ordering - Inference Demo')
    parser.add_argument('--model', type=str, default='results/best_model.pth',
                       help='Path to trained model checkpoint')
    parser.add_argument('--dataset', type=str, default='dataset/',
                       help='Path to dataset directory') 
    parser.add_argument('--samples', type=int, default=5,
                       help='Number of samples to test')
    parser.add_argument('--device', type=str, default='auto',
                       choices=['auto', 'cpu', 'cuda'],
                       help='Device for inference')
    parser.add_argument('--interactive', action='store_true',
                       help='Run interactive demo')
    
    args = parser.parse_args()
    
    if args.interactive:
        interactive_demo()
    else:
        demo_inference(args.model, args.dataset, args.samples, args.device)


if __name__ == '__main__':
    main()