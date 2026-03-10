import os
import sys
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import json

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from video_dataset import MP4FrameDataset
from models.cnn_backbone import CNNBackbone
from models.transformer import FrameOrderingModel
from evaluation.metrics import FrameOrderingMetrics


def set_random_seeds(seed=42):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def save_checkpoint(model, optimizer, epoch, loss, filepath):
    """Save model checkpoint."""
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': epoch,
        'loss': loss
    }
    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved: {filepath}")


def train_epoch(model, train_loader, criterion, optimizer, device, epoch):
    """Train model for one epoch."""
    model.train()
    
    total_loss = 0
    total_correct = 0
    total_samples = 0
    
    progress_bar = tqdm(train_loader, desc=f'Epoch {epoch}')
    
    for batch_idx, (frames, targets) in enumerate(progress_bar):
        frames = frames.to(device)
        targets = targets.to(device)
        
        optimizer.zero_grad()
        
        # Forward pass
        logits = model(frames)  # [batch_size, seq_len, seq_len]
        
        # Reshape for loss calculation
        batch_size, seq_len = targets.shape
        logits_flat = logits.view(-1, seq_len)
        targets_flat = targets.view(-1)
        
        # Calculate loss
        loss = criterion(logits_flat, targets_flat)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        # Statistics
        total_loss += loss.item()
        predictions = torch.argmax(logits, dim=-1)
        correct = (predictions == targets).sum().item()
        total_correct += correct
        total_samples += targets.numel()
        
        # Update progress bar
        avg_loss = total_loss / (batch_idx + 1)
        avg_acc = total_correct / total_samples
        progress_bar.set_postfix({
            'Loss': f'{avg_loss:.4f}',
            'Acc': f'{avg_acc:.4f}'
        })
        
        # Break early for testing
        if batch_idx > 50:  # Limit batches for faster epochs
            break
    
    avg_loss = total_loss / min(len(train_loader), 51)
    avg_acc = total_correct / total_samples
    
    return avg_loss, avg_acc


def validate_epoch(model, val_loader, criterion, device):
    """Validate model for one epoch."""
    model.eval()
    
    total_loss = 0
    all_predictions = []
    all_targets = []
    batch_count = 0
    
    with torch.no_grad():
        for frames, targets in tqdm(val_loader, desc='Validation'):
            frames = frames.to(device)
            targets = targets.to(device)
            
            # Forward pass
            logits = model(frames)
            
            # Calculate loss
            batch_size, seq_len = targets.shape
            logits_flat = logits.view(-1, seq_len)
            targets_flat = targets.view(-1)
            loss = criterion(logits_flat, targets_flat)
            total_loss += loss.item()
            
            # Get predictions
            predictions = torch.argmax(logits, dim=-1)
            all_predictions.append(predictions.cpu())
            all_targets.append(targets.cpu())
            
            batch_count += 1
            if batch_count > 20:  # Limit validation for speed
                break
    
    # Concatenate predictions and targets
    all_predictions = torch.cat(all_predictions, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    
    # Calculate metrics
    metrics = FrameOrderingMetrics()
    avg_loss = total_loss / batch_count
    position_acc = metrics.position_accuracy(all_predictions, all_targets)
    exact_match_acc = metrics.exact_match_accuracy(all_predictions, all_targets)
    
    return avg_loss, position_acc, exact_match_acc


def train_model(args):
    """Main training function for MP4 dataset."""
    print("🎬 Video Frame Ordering Training - MP4 Dataset")
    print(f"Arguments: {vars(args)}")
    
    # Set random seeds
    set_random_seeds(args.seed)
    
    # Device setup
    device = torch.device('cuda' if torch.cuda.is_available() and not args.no_cuda else 'cpu')
    print(f"Using device: {device}")
    
    # Create output directories
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'checkpoints'), exist_ok=True)
    
    # Dataset paths
    train_dir = os.path.join(args.dataset_root, "train")
    test_dir = os.path.join(args.dataset_root, "test")
    train_labels_path = os.path.join(args.dataset_root, "train_labels.json")
    
    # Verify paths exist
    if not os.path.exists(train_dir):
        print(f"Error: Training directory not found: {train_dir}")
        return
    
    if not os.path.exists(train_labels_path):
        print(f"Error: Training labels not found: {train_labels_path}")
        return
    
    # Load datasets
    print("📚 Loading training dataset...")
    train_dataset = MP4FrameDataset(
        video_dir=train_dir,
        labels_path=train_labels_path,
        sequence_length=args.sequence_length,
        image_size=args.image_size,
        mode='train',
        use_cache=args.use_cache,
        max_videos=args.max_videos
    )
    
    print("📚 Loading validation dataset...")
    val_dataset = MP4FrameDataset(
        video_dir=train_dir,  # Use part of training data for validation
        labels_path=train_labels_path,
        sequence_length=args.sequence_length,
        image_size=args.image_size,
        mode='eval',
        use_cache=args.use_cache,
        max_videos=50  # Small validation set for speed
    )
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    # Create model
    print("🏗️ Creating model...")
    cnn_backbone = CNNBackbone(
        feature_dim=args.feature_dim,
        pretrained=args.pretrained_cnn,
        freeze_backbone=args.freeze_backbone
    )
    
    model = FrameOrderingModel(
        cnn_backbone=cnn_backbone,
        seq_len=args.sequence_length,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout
    )
    
    model = model.to(device)
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.5)
    
    # TensorBoard writer
    writer = SummaryWriter(os.path.join(args.output_dir, 'logs'))
    
    # Training history
    history = {
        'train_losses': [],
        'train_accs': [],
        'val_losses': [],
        'val_position_accs': [],
        'val_exact_match_accs': []
    }
    
    best_val_acc = 0.0
    patience_counter = 0
    
    # Training loop
    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        print("-" * 50)
        
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )
        
        # Validate
        val_loss, val_pos_acc, val_exact_acc = validate_epoch(
            model, val_loader, criterion, device
        )
        
        # Update learning rate
        scheduler.step(val_loss)
        
        # Save metrics
        history['train_losses'].append(train_loss)
        history['train_accs'].append(train_acc)
        history['val_losses'].append(val_loss)
        history['val_position_accs'].append(val_pos_acc)
        history['val_exact_match_accs'].append(val_exact_acc)
        
        # TensorBoard logging
        writer.add_scalar('Loss/Train', train_loss, epoch)
        writer.add_scalar('Loss/Val', val_loss, epoch)
        writer.add_scalar('Accuracy/Train', train_acc, epoch)
        writer.add_scalar('Accuracy/Val_Position', val_pos_acc, epoch)
        writer.add_scalar('Accuracy/Val_Exact_Match', val_exact_acc, epoch)
        writer.add_scalar('Learning_Rate', optimizer.param_groups[0]['lr'], epoch)
        
        # Print results
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Val Pos Acc: {val_pos_acc:.4f}")
        print(f"Val Exact Acc: {val_exact_acc:.4f}")
        print(f"Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Save best model
        if val_exact_acc > best_val_acc:
            best_val_acc = val_exact_acc
            patience_counter = 0
            
            best_model_path = os.path.join(args.output_dir, 'best_model.pth')
            save_checkpoint(model, optimizer, epoch, val_loss, best_model_path)
            print(f"🏆 New best model! Val Exact Acc: {best_val_acc:.4f}")
        else:
            patience_counter += 1
        
        # Save checkpoint every few epochs
        if epoch % 5 == 0:
            checkpoint_path = os.path.join(args.output_dir, 'checkpoints', f'epoch_{epoch}.pth')
            save_checkpoint(model, optimizer, epoch, val_loss, checkpoint_path)
        
        # Early stopping
        if patience_counter >= args.patience:
            print(f"Early stopping at epoch {epoch}")
            break
    
    # Save final model
    final_model_path = os.path.join(args.output_dir, 'final_model.pth')
    save_checkpoint(model, optimizer, epoch, val_loss, final_model_path)
    
    # Save training history
    history_path = os.path.join(args.output_dir, 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    
    writer.close()
    
    print(f"\n🎉 Training completed!")
    print(f"Best validation accuracy: {best_val_acc:.4f}")
    print(f"Best model saved to: {best_model_path}")


def main():
    parser = argparse.ArgumentParser(description='Train Video Frame Ordering - MP4 Dataset')
    
    # Dataset arguments
    parser.add_argument('--dataset_root', type=str, default='../dataset',
                       help='Root directory with train/, test/ folders and labels')
    parser.add_argument('--sequence_length', type=int, default=4,
                       help='Number of frames per sequence')
    parser.add_argument('--image_size', type=int, default=224,
                       help='Input image size')
    parser.add_argument('--use_cache', action='store_true', default=True,
                       help='Use frame caching for speed')
    parser.add_argument('--max_videos', type=int, default=1000,
                       help='Maximum videos to use (for testing)')
    
    # Model arguments
    parser.add_argument('--feature_dim', type=int, default=512,
                       help='CNN feature dimension')
    parser.add_argument('--d_model', type=int, default=512,
                       help='Transformer model dimension')
    parser.add_argument('--nhead', type=int, default=8,
                       help='Number of transformer attention heads')
    parser.add_argument('--num_layers', type=int, default=6,
                       help='Number of transformer layers')
    parser.add_argument('--dim_feedforward', type=int, default=2048,
                       help='Transformer feedforward dimension')
    parser.add_argument('--dropout', type=float, default=0.1,
                       help='Dropout rate')
    parser.add_argument('--pretrained_cnn', action='store_true', default=True,
                       help='Use pretrained CNN backbone')
    parser.add_argument('--freeze_backbone', action='store_true',
                       help='Freeze CNN backbone during training')
    
    # Training arguments
    parser.add_argument('--epochs', type=int, default=20,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=8,
                       help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                       help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                       help='Weight decay')
    parser.add_argument('--patience', type=int, default=7,
                       help='Early stopping patience')
    
    # System arguments
    parser.add_argument('--num_workers', type=int, default=2,
                       help='Number of data loader workers')
    parser.add_argument('--no_cuda', action='store_true',
                       help='Disable CUDA')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    # Output arguments
    parser.add_argument('--output_dir', type=str, default='../results_mp4',
                       help='Output directory for results')
    
    args = parser.parse_args()
    
    train_model(args)


if __name__ == '__main__':
    main()
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import json
import time

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mp4_dataset import MP4FrameDataset, analyze_mp4_dataset
from models.cnn_backbone import CNNBackbone
from models.transformer import FrameOrderingModel
from evaluation.metrics import evaluate_model, FrameOrderingMetrics
from utils.preprocessing import Visualizer


def set_random_seeds(seed=42):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def save_checkpoint(model, optimizer, epoch, loss, filepath, dataset_stats=None):
    """Save model checkpoint."""
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': epoch,
        'loss': loss,
        'dataset_stats': dataset_stats
    }
    torch.save(checkpoint, filepath)


def load_checkpoint(model, optimizer, filepath, device):
    """Load model checkpoint."""
    checkpoint = torch.load(filepath, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return checkpoint['epoch'], checkpoint['loss']


def train_epoch(model, train_loader, criterion, optimizer, device, epoch):
    """Train model for one epoch."""
    model.train()
    
    total_loss = 0
    total_correct = 0
    total_samples = 0
    
    progress_bar = tqdm(train_loader, desc=f'Epoch {epoch}')
    
    for batch_idx, (frames, targets) in enumerate(progress_bar):
        try:
            frames = frames.to(device)
            targets = targets.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            logits = model(frames)  # [batch_size, seq_len, seq_len]
            
            # Reshape for loss calculation
            batch_size, seq_len = targets.shape
            logits_flat = logits.view(-1, seq_len)  # [batch_size * seq_len, seq_len]
            targets_flat = targets.view(-1)  # [batch_size * seq_len]
            
            # Calculate loss
            loss = criterion(logits_flat, targets_flat)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            # Statistics
            total_loss += loss.item()
            predictions = torch.argmax(logits, dim=-1)
            correct = (predictions == targets).sum().item()
            total_correct += correct
            total_samples += targets.numel()
            
            # Update progress bar
            avg_loss = total_loss / (batch_idx + 1)
            avg_acc = total_correct / total_samples
            progress_bar.set_postfix({
                'Loss': f'{avg_loss:.4f}',
                'Acc': f'{avg_acc:.4f}'
            })
            
        except Exception as e:
            print(f"Error in batch {batch_idx}: {e}")
            continue
    
    avg_loss = total_loss / len(train_loader) if len(train_loader) > 0 else 0
    avg_acc = total_correct / total_samples if total_samples > 0 else 0
    
    return avg_loss, avg_acc


def validate_epoch(model, val_loader, criterion, device):
    """Validate model for one epoch."""
    model.eval()
    
    total_loss = 0
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for frames, targets in tqdm(val_loader, desc='Validation'):
            try:
                frames = frames.to(device)
                targets = targets.to(device)
                
                # Forward pass
                logits = model(frames)
                
                # Calculate loss
                batch_size, seq_len = targets.shape
                logits_flat = logits.view(-1, seq_len)
                targets_flat = targets.view(-1)
                loss = criterion(logits_flat, targets_flat)
                total_loss += loss.item()
                
                # Get predictions
                predictions = torch.argmax(logits, dim=-1)
                all_predictions.append(predictions.cpu())
                all_targets.append(targets.cpu())
                
            except Exception as e:
                print(f"Validation error: {e}")
                continue
    
    if not all_predictions:
        return 0.0, 0.0, 0.0, 0.0
    
    # Concatenate all predictions and targets
    all_predictions = torch.cat(all_predictions, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    
    # Calculate metrics
    metrics = FrameOrderingMetrics()
    avg_loss = total_loss / len(val_loader) if len(val_loader) > 0 else 0
    position_acc = metrics.position_accuracy(all_predictions, all_targets)
    exact_match_acc = metrics.exact_match_accuracy(all_predictions, all_targets)
    kendall_tau = metrics.kendall_tau_correlation(all_predictions, all_targets)
    
    return avg_loss, position_acc, exact_match_acc, kendall_tau


def train_model_mp4(args):
    """Main training function for MP4 dataset."""
    print("Starting MP4 video frame ordering training...")
    print(f"Arguments: {vars(args)}")
    
    # Set random seeds
    set_random_seeds(args.seed)
    
    # Device setup
    device = torch.device('cuda' if torch.cuda.is_available() and not args.no_cuda else 'cpu')
    print(f"Using device: {device}")
    
    # Create output directories
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'checkpoints'), exist_ok=True)
    
    # Analyze dataset first
    print("\n" + "="*50)
    print("ANALYZING DATASET")
    print("="*50)
    
    try:
        dataset_stats = analyze_mp4_dataset(
            args.train_video_dir, 
            args.train_labels, 
            sample_size=10
        )
        
        # Save dataset analysis
        with open(os.path.join(args.output_dir, 'dataset_analysis.json'), 'w') as f:
            json.dump(dataset_stats, f, indent=2)
            
    except Exception as e:
        print(f"Warning: Could not analyze dataset: {e}")
        dataset_stats = None
    
    # Load datasets
    print("\n" + "="*50)
    print("LOADING DATASET")
    print("="*50)
    
    try:
        full_dataset = MP4FrameDataset(
            video_dir=args.train_video_dir,
            labels_file=args.train_labels,
            sequence_length=args.sequence_length,
            image_size=args.image_size,
            mode='train',
            max_cache_videos=args.cache_videos,
            frame_cache_size=args.cache_frames
        )
        
        print(f"✓ Dataset loaded successfully!")
        print(f"Total sequences: {len(full_dataset)}")
        
    except Exception as e:
        print(f"✗ Error loading dataset: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Split dataset (use a smaller validation set for very large datasets)
    val_size = min(int(args.val_split * len(full_dataset)), args.max_val_samples)
    train_size = len(full_dataset) - val_size
    
    train_dataset, val_dataset = random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(args.seed)
    )
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    # Create model
    print("\n" + "="*50)
    print("CREATING MODEL")
    print("="*50)
    
    cnn_backbone = CNNBackbone(
        feature_dim=args.feature_dim,
        pretrained=args.pretrained_cnn,
        freeze_backbone=args.freeze_backbone
    )
    
    model = FrameOrderingModel(
        cnn_backbone=cnn_backbone,
        seq_len=args.sequence_length,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout
    )
    
    model = model.to(device)
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)
    
    # TensorBoard writer
    writer = SummaryWriter(os.path.join(args.output_dir, 'logs'))
    
    # Training history
    history = {
        'train_losses': [],
        'train_accs': [],
        'val_losses': [],
        'val_position_accs': [],
        'val_exact_match_accs': [],
        'val_kendall_taus': []
    }
    
    best_val_acc = 0.0
    best_epoch = 0
    patience_counter = 0
    start_time = time.time()
    
    print("\n" + "="*50)
    print("STARTING TRAINING")
    print("="*50)
    
    # Training loop
    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        print("-" * 50)
        
        epoch_start = time.time()
        
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )
        
        # Validate
        val_loss, val_pos_acc, val_exact_acc, val_tau = validate_epoch(
            model, val_loader, criterion, device
        )
        
        # Update learning rate
        scheduler.step(val_loss)
        
        epoch_time = time.time() - epoch_start
        
        # Save metrics
        history['train_losses'].append(train_loss)
        history['train_accs'].append(train_acc)
        history['val_losses'].append(val_loss)
        history['val_position_accs'].append(val_pos_acc)
        history['val_exact_match_accs'].append(val_exact_acc)
        history['val_kendall_taus'].append(val_tau)
        
        # TensorBoard logging
        writer.add_scalar('Loss/Train', train_loss, epoch)
        writer.add_scalar('Loss/Val', val_loss, epoch)
        writer.add_scalar('Accuracy/Train', train_acc, epoch)
        writer.add_scalar('Accuracy/Val_Position', val_pos_acc, epoch)
        writer.add_scalar('Accuracy/Val_Exact_Match', val_exact_acc, epoch)
        writer.add_scalar('Metrics/Kendall_Tau', val_tau, epoch)
        writer.add_scalar('Learning_Rate', optimizer.param_groups[0]['lr'], epoch)
        
        # Print results
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Val Pos Acc: {val_pos_acc:.4f}")
        print(f"Val Exact Acc: {val_exact_acc:.4f}, Kendall Tau: {val_tau:.4f}")
        print(f"Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")
        print(f"Epoch Time: {epoch_time:.1f}s")
        
        # Save best model
        if val_exact_acc > best_val_acc:
            best_val_acc = val_exact_acc
            best_epoch = epoch
            patience_counter = 0
            
            best_model_path = os.path.join(args.output_dir, 'best_model.pth')
            save_checkpoint(model, optimizer, epoch, val_loss, best_model_path, dataset_stats)
            print(f"✓ New best model saved! Val Exact Acc: {best_val_acc:.4f}")
        else:
            patience_counter += 1
        
        # Save checkpoint every few epochs
        if epoch % args.save_freq == 0:
            checkpoint_path = os.path.join(args.output_dir, 'checkpoints', f'epoch_{epoch}.pth')
            save_checkpoint(model, optimizer, epoch, val_loss, checkpoint_path, dataset_stats)
        
        # Early stopping
        if patience_counter >= args.patience:
            print(f"Early stopping at epoch {epoch}")
            break
    
    # Save final model
    final_model_path = os.path.join(args.output_dir, 'final_model.pth')
    save_checkpoint(model, optimizer, epoch, val_loss, final_model_path, dataset_stats)
    
    # Save training history
    history_path = os.path.join(args.output_dir, 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    
    total_time = time.time() - start_time
    
    writer.close()
    
    print(f"\n" + "="*50)
    print("TRAINING COMPLETED")
    print("="*50)
    print(f"Total training time: {total_time/3600:.1f} hours")
    print(f"Best validation accuracy: {best_val_acc:.4f} at epoch {best_epoch}")
    print(f"Best model saved to: {best_model_path}")
    

def main():
    parser = argparse.ArgumentParser(description='Train Video Frame Ordering Model on MP4 Dataset')
    
    # Dataset arguments
    parser.add_argument('--train_video_dir', type=str, 
                       default=r'c:\Users\Stuti\Desktop\Projects\ML-Ware\dataset\train',
                       help='Path to training video directory')
    parser.add_argument('--train_labels', type=str,
                       default=r'c:\Users\Stuti\Desktop\Projects\ML-Ware\dataset\train_labels.json',
                       help='Path to training labels JSON file')
    parser.add_argument('--sequence_length', type=int, default=4,
                       help='Number of frames per sequence')
    parser.add_argument('--image_size', type=int, default=224,
                       help='Input image size')
    parser.add_argument('--val_split', type=float, default=0.1,
                       help='Validation split ratio (reduced for large datasets)')
    parser.add_argument('--max_val_samples', type=int, default=1000,
                       help='Maximum validation samples')
    
    # Caching arguments
    parser.add_argument('--cache_videos', type=int, default=50,
                       help='Maximum videos to keep in cache')
    parser.add_argument('--cache_frames', type=int, default=1000,
                       help='Maximum frames per video to cache')
    
    # Model arguments (same as before)
    parser.add_argument('--feature_dim', type=int, default=512,
                       help='CNN feature dimension')
    parser.add_argument('--d_model', type=int, default=512,
                       help='Transformer model dimension')
    parser.add_argument('--nhead', type=int, default=8,
                       help='Number of transformer attention heads')
    parser.add_argument('--num_layers', type=int, default=6,
                       help='Number of transformer layers')
    parser.add_argument('--dim_feedforward', type=int, default=2048,
                       help='Transformer feedforward dimension')
    parser.add_argument('--dropout', type=float, default=0.1,
                       help='Dropout rate')
    parser.add_argument('--pretrained_cnn', action='store_true', default=True,
                       help='Use pretrained CNN backbone')
    parser.add_argument('--freeze_backbone', action='store_true',
                       help='Freeze CNN backbone during training')
    
    # Training arguments  
    parser.add_argument('--epochs', type=int, default=30,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=8,
                       help='Batch size (reduced for large dataset)')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                       help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                       help='Weight decay')
    parser.add_argument('--patience', type=int, default=10,
                       help='Early stopping patience')
    
    # System arguments
    parser.add_argument('--num_workers', type=int, default=2,
                       help='Number of data loader workers (reduced for memory)')
    parser.add_argument('--no_cuda', action='store_true',
                       help='Disable CUDA')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    # Output arguments
    parser.add_argument('--output_dir', type=str, default='../results/mp4_training',
                       help='Output directory for results')
    parser.add_argument('--save_freq', type=int, default=10,
                       help='Save checkpoint frequency')
    
    args = parser.parse_args()
    
    train_model_mp4(args)


if __name__ == '__main__':
    main()