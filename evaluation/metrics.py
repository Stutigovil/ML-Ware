import torch
import numpy as np
from scipy.stats import kendalltau
from sklearn.metrics import accuracy_score


class FrameOrderingMetrics:
    """
    Metrics for evaluating frame ordering performance.
    """
    
    @staticmethod
    def exact_match_accuracy(predictions, targets):
        """
        Calculate exact match accuracy.
        Only counts as correct if entire sequence is perfectly ordered.
        
        Args:
            predictions (torch.Tensor): Predicted positions [batch_size, seq_len]
            targets (torch.Tensor): True positions [batch_size, seq_len]
            
        Returns:
            float: Exact match accuracy
        """
        if isinstance(predictions, torch.Tensor):
            predictions = predictions.cpu().numpy()
        if isinstance(targets, torch.Tensor):
            targets = targets.cpu().numpy()
        
        batch_size = predictions.shape[0]
        correct_sequences = 0
        
        for i in range(batch_size):
            if np.array_equal(predictions[i], targets[i]):
                correct_sequences += 1
        
        return correct_sequences / batch_size
    
    @staticmethod
    def position_accuracy(predictions, targets):
        """
        Calculate position-wise accuracy.
        Counts correct individual frame positions.
        
        Args:
            predictions (torch.Tensor): Predicted positions [batch_size, seq_len]
            targets (torch.Tensor): True positions [batch_size, seq_len]
            
        Returns:
            float: Position accuracy
        """
        if isinstance(predictions, torch.Tensor):
            predictions = predictions.cpu().numpy()
        if isinstance(targets, torch.Tensor):
            targets = targets.cpu().numpy()
        
        correct_positions = np.sum(predictions == targets)
        total_positions = predictions.size
        
        return correct_positions / total_positions
    
    @staticmethod
    def kendall_tau_correlation(predictions, targets):
        """
        Calculate Kendall's Tau correlation.
        Measures ranking similarity between predicted and true orders.
        
        Args:
            predictions (torch.Tensor): Predicted positions [batch_size, seq_len]
            targets (torch.Tensor): True positions [batch_size, seq_len]
            
        Returns:
            float: Mean Kendall's Tau correlation
        """
        if isinstance(predictions, torch.Tensor):
            predictions = predictions.cpu().numpy()
        if isinstance(targets, torch.Tensor):
            targets = targets.cpu().numpy()
        
        batch_size = predictions.shape[0]
        tau_values = []
        
        for i in range(batch_size):
            tau, _ = kendalltau(predictions[i], targets[i])
            if not np.isnan(tau):
                tau_values.append(tau)
        
        return np.mean(tau_values) if tau_values else 0.0
    
    @staticmethod
    def spearman_correlation(predictions, targets):
        """
        Calculate Spearman's rank correlation.
        
        Args:
            predictions (torch.Tensor): Predicted positions [batch_size, seq_len]
            targets (torch.Tensor): True positions [batch_size, seq_len]
            
        Returns:
            float: Mean Spearman correlation
        """
        from scipy.stats import spearmanr
        
        if isinstance(predictions, torch.Tensor):
            predictions = predictions.cpu().numpy()
        if isinstance(targets, torch.Tensor):
            targets = targets.cpu().numpy()
        
        batch_size = predictions.shape[0]
        rho_values = []
        
        for i in range(batch_size):
            rho, _ = spearmanr(predictions[i], targets[i])
            if not np.isnan(rho):
                rho_values.append(rho)
        
        return np.mean(rho_values) if rho_values else 0.0
    
    @staticmethod
    def adjacent_pairs_accuracy(predictions, targets):
        """
        Calculate accuracy of adjacent pairs ordering.
        Measures how well the model preserves local temporal order.
        
        Args:
            predictions (torch.Tensor): Predicted positions [batch_size, seq_len]
            targets (torch.Tensor): True positions [batch_size, seq_len]
            
        Returns:
            float: Adjacent pairs accuracy
        """
        if isinstance(predictions, torch.Tensor):
            predictions = predictions.cpu().numpy()
        if isinstance(targets, torch.Tensor):
            targets = targets.cpu().numpy()
        
        batch_size, seq_len = predictions.shape
        if seq_len < 2:
            return 1.0
        
        total_pairs = 0
        correct_pairs = 0
        
        for i in range(batch_size):
            for j in range(seq_len - 1):
                # Check if relative order is preserved
                pred_first, pred_second = predictions[i, j], predictions[i, j + 1]
                true_first, true_second = targets[i, j], targets[i, j + 1]
                
                pred_order_correct = (pred_first < pred_second) == (true_first < true_second)
                
                if pred_order_correct:
                    correct_pairs += 1
                total_pairs += 1
        
        return correct_pairs / total_pairs if total_pairs > 0 else 1.0
    
    @staticmethod
    def inversion_count(predictions, targets):
        """
        Calculate normalized inversion count.
        Lower is better (0 = perfect order, 1 = maximum disorder).
        
        Args:
            predictions (torch.Tensor): Predicted positions [batch_size, seq_len]
            targets (torch.Tensor): True positions [batch_size, seq_len]
            
        Returns:
            float: Mean normalized inversion count
        """
        if isinstance(predictions, torch.Tensor):
            predictions = predictions.cpu().numpy()
        if isinstance(targets, torch.Tensor):
            targets = targets.cpu().numpy()
        
        batch_size, seq_len = predictions.shape
        inversion_counts = []
        
        for i in range(batch_size):
            # Count inversions in predicted order relative to true order
            pred_order = predictions[i]
            true_order = targets[i]
            
            # Create mapping from true order to positions
            true_pos = {val: idx for idx, val in enumerate(true_order)}
            pred_mapped = [true_pos[val] for val in pred_order]
            
            # Count inversions
            inversions = 0
            for j in range(seq_len):
                for k in range(j + 1, seq_len):
                    if pred_mapped[j] > pred_mapped[k]:
                        inversions += 1
            
            # Normalize by maximum possible inversions
            max_inversions = seq_len * (seq_len - 1) // 2
            normalized_inversions = inversions / max_inversions if max_inversions > 0 else 0
            inversion_counts.append(normalized_inversions)
        
        return np.mean(inversion_counts)


def evaluate_model(model, dataloader, device='cpu', verbose=True):
    """
    Comprehensive evaluation of frame ordering model.
    
    Args:
        model (nn.Module): Frame ordering model
        dataloader (DataLoader): Evaluation data loader
        device (str): Device for computation
        verbose (bool): Print detailed results
        
    Returns:
        dict: Evaluation metrics
    """
    model.eval()
    
    all_predictions = []
    all_targets = []
    total_loss = 0.0
    criterion = torch.nn.CrossEntropyLoss()
    
    with torch.no_grad():
        for batch_idx, (frames, targets) in enumerate(dataloader):
            frames = frames.to(device)
            targets = targets.to(device)
            
            # Forward pass
            logits = model(frames)  # [batch_size, seq_len, seq_len]
            
            # Calculate loss
            batch_size, seq_len = targets.shape
            logits_flat = logits.view(-1, seq_len)
            targets_flat = targets.view(-1)
            loss = criterion(logits_flat, targets_flat)
            total_loss += loss.item()
            
            # Get predictions
            predictions = torch.argmax(logits, dim=-1)  # [batch_size, seq_len]
            
            all_predictions.append(predictions.cpu())
            all_targets.append(targets.cpu())
    
    # Concatenate all predictions and targets
    all_predictions = torch.cat(all_predictions, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    
    # Calculate metrics
    metrics = FrameOrderingMetrics()
    
    results = {
        'loss': total_loss / len(dataloader),
        'exact_match_accuracy': metrics.exact_match_accuracy(all_predictions, all_targets),
        'position_accuracy': metrics.position_accuracy(all_predictions, all_targets),
        'kendall_tau': metrics.kendall_tau_correlation(all_predictions, all_targets),
        'spearman_correlation': metrics.spearman_correlation(all_predictions, all_targets),
        'adjacent_pairs_accuracy': metrics.adjacent_pairs_accuracy(all_predictions, all_targets),
        'inversion_count': metrics.inversion_count(all_predictions, all_targets)
    }
    
    if verbose:
        print("=== Evaluation Results ===")
        for metric, value in results.items():
            if metric == 'loss':
                print(f"{metric:<25}: {value:.4f}")
            else:
                print(f"{metric:<25}: {value:.4f}")
        print("=" * 35)
    
    return results, all_predictions, all_targets


def test_metrics():
    """Test metrics functionality."""
    print("Testing evaluation metrics...")
    
    # Create test data
    batch_size = 4
    seq_len = 4
    
    # Perfect predictions
    predictions_perfect = torch.tensor([
        [0, 1, 2, 3],
        [0, 1, 2, 3],
        [0, 1, 2, 3],
        [0, 1, 2, 3]
    ])
    
    targets = torch.tensor([
        [0, 1, 2, 3],
        [0, 1, 2, 3],
        [0, 1, 2, 3],
        [0, 1, 2, 3]
    ])
    
    # Random predictions
    predictions_random = torch.tensor([
        [2, 0, 3, 1],
        [1, 3, 0, 2],
        [3, 1, 2, 0],
        [0, 2, 1, 3]
    ])
    
    metrics = FrameOrderingMetrics()
    
    # Test perfect predictions
    print("Perfect predictions:")
    print(f"Exact match accuracy: {metrics.exact_match_accuracy(predictions_perfect, targets):.3f}")
    print(f"Position accuracy: {metrics.position_accuracy(predictions_perfect, targets):.3f}")
    print(f"Kendall Tau: {metrics.kendall_tau_correlation(predictions_perfect, targets):.3f}")
    print(f"Adjacent pairs accuracy: {metrics.adjacent_pairs_accuracy(predictions_perfect, targets):.3f}")
    print(f"Inversion count: {metrics.inversion_count(predictions_perfect, targets):.3f}")
    
    print("\nRandom predictions:")
    print(f"Exact match accuracy: {metrics.exact_match_accuracy(predictions_random, targets):.3f}")
    print(f"Position accuracy: {metrics.position_accuracy(predictions_random, targets):.3f}")
    print(f"Kendall Tau: {metrics.kendall_tau_correlation(predictions_random, targets):.3f}")
    print(f"Adjacent pairs accuracy: {metrics.adjacent_pairs_accuracy(predictions_random, targets):.3f}")
    print(f"Inversion count: {metrics.inversion_count(predictions_random, targets):.3f}")
    
    print("Metrics test completed!")


if __name__ == "__main__":
    test_metrics()