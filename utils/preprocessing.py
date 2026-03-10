import os
import cv2
import numpy as np
from PIL import Image
import torch
from torchvision import transforms
import matplotlib.pyplot as plt
import json
from tqdm import tqdm
import pickle


class VideoPreprocessor:
    """
    Utilities for video preprocessing and frame extraction.
    """
    
    @staticmethod
    def extract_frames_from_video(video_path, output_dir, frame_rate=None, max_frames=None):
        """
        Extract frames from video file.
        
        Args:
            video_path (str): Path to video file
            output_dir (str): Directory to save frames
            frame_rate (int): Extract every nth frame (None for all)
            max_frames (int): Maximum frames to extract
            
        Returns:
            list: Paths to extracted frames
        """
        os.makedirs(output_dir, exist_ok=True)
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        
        frame_paths = []
        frame_count = 0
        extracted_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Skip frames based on frame_rate
            if frame_rate and frame_count % frame_rate != 0:
                frame_count += 1
                continue
            
            # Stop if max_frames reached
            if max_frames and extracted_count >= max_frames:
                break
            
            # Save frame
            frame_filename = f"frame_{extracted_count+1:03d}.jpg"
            frame_path = os.path.join(output_dir, frame_filename)
            cv2.imwrite(frame_path, frame)
            
            frame_paths.append(frame_path)
            extracted_count += 1
            frame_count += 1
        
        cap.release()
        print(f"Extracted {extracted_count} frames to {output_dir}")
        return frame_paths
    
    @staticmethod
    def create_video_from_frames(frame_paths, output_path, fps=10):
        """
        Create video from sequence of frames.
        
        Args:
            frame_paths (list): List of frame image paths
            output_path (str): Output video path
            fps (int): Frames per second
        """
        if not frame_paths:
            raise ValueError("No frames provided")
        
        # Read first frame to get dimensions
        first_frame = cv2.imread(frame_paths[0])
        height, width, _ = first_frame.shape
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        for frame_path in frame_paths:
            frame = cv2.imread(frame_path)
            out.write(frame)
        
        out.release()
        print(f"Created video: {output_path}")
    
    @staticmethod
    def extract_frames_batch(video_dir, output_dir, labels_path=None, max_videos=None):
        """
        Extract frames from multiple videos in batch.
        
        Args:
            video_dir (str): Directory containing MP4 files
            output_dir (str): Directory to save frames
            labels_path (str): Optional JSON labels for frame ordering
            max_videos (int): Limit number of videos to process
        """
        os.makedirs(output_dir, exist_ok=True)
        
        video_files = [f for f in os.listdir(video_dir) if f.endswith('.mp4')]
        if max_videos:
            video_files = video_files[:max_videos]
        
        labels_data = {}
        if labels_path and os.path.exists(labels_path):
            with open(labels_path, 'r') as f:
                labels_data = json.load(f)
        
        for video_file in tqdm(video_files, desc="Extracting frames"):
            video_name = video_file.replace('.mp4', '')
            video_path = os.path.join(video_dir, video_file)
            video_output_dir = os.path.join(output_dir, video_name)
            
            VideoPreprocessor.extract_frames_from_video(
                video_path, video_output_dir, max_frames=100
            )
    
    @staticmethod
    def get_video_info(video_path):
        """
        Get basic information about a video file.
        
        Args:
            video_path (str): Path to video file
            
        Returns:
            dict: Video information
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return {}
        
        info = {
            'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            'fps': cap.get(cv2.CAP_PROP_FPS),
            'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'duration': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / cap.get(cv2.CAP_PROP_FPS)
        }
        
        cap.release()
        return info
    
    @staticmethod
    def verify_dataset(dataset_root):
        """
        Verify MP4 dataset structure and integrity.
        
        Args:
            dataset_root (str): Root directory of dataset
            
        Returns:
            dict: Dataset statistics
        """
        train_dir = os.path.join(dataset_root, 'train')
        test_dir = os.path.join(dataset_root, 'test')
        labels_path = os.path.join(dataset_root, 'train_labels.json')
        
        stats = {
            'train_videos': 0,
            'test_videos': 0,
            'has_labels': False,
            'label_count': 0,
            'avg_frames_per_video': 0
        }
        
        # Count training videos
        if os.path.exists(train_dir):
            train_videos = [f for f in os.listdir(train_dir) if f.endswith('.mp4')]
            stats['train_videos'] = len(train_videos)
        
        # Count test videos
        if os.path.exists(test_dir):
            test_videos = [f for f in os.listdir(test_dir) if f.endswith('.mp4')]
            stats['test_videos'] = len(test_videos)
        
        # Check labels
        if os.path.exists(labels_path):
            stats['has_labels'] = True
            with open(labels_path, 'r') as f:
                labels = json.load(f)
                stats['label_count'] = len(labels)
                if labels:
                    avg_length = sum(len(v) for v in labels.values()) / len(labels)
                    stats['avg_frames_per_video'] = int(avg_length)
        
        return stats
    
    @staticmethod
    def resize_frames_in_directory(input_dir, output_dir, size=(224, 224)):
        """
        Resize all frames in a directory.
        
        Args:
            input_dir (str): Input directory with frames
            output_dir (str): Output directory for resized frames
            size (tuple): Target size (width, height)
        """
        os.makedirs(output_dir, exist_ok=True)
        
        frame_files = [f for f in os.listdir(input_dir) 
                      if f.endswith(('.jpg', '.jpeg', '.png'))]
        
        for frame_file in sorted(frame_files):
            input_path = os.path.join(input_dir, frame_file)
            output_path = os.path.join(output_dir, frame_file)
            
            # Load and resize frame
            image = Image.open(input_path).convert('RGB')
            resized_image = image.resize(size, Image.LANCZOS)
            resized_image.save(output_path)
        
        print(f"Resized {len(frame_files)} frames to {size}")


class DataAugmentation:
    """
    Data augmentation for video frames.
    """
    
    def __init__(self, image_size=224):
        """
        Initialize data augmentation.
        
        Args:
            image_size (int): Target image size
        """
        self.image_size = image_size
        
        # Training augmentations
        self.train_transform = transforms.Compose([
            transforms.Resize((image_size + 32, image_size + 32)),
            transforms.RandomCrop((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, 
                                  saturation=0.2, hue=0.1),
            transforms.RandomRotation(5),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        # Validation augmentations
        self.val_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    def get_train_transform(self):
        """Get training transform."""
        return self.train_transform
    
    def get_val_transform(self):
        """Get validation transform."""
        return self.val_transform


class Visualizer:
    """
    Visualization utilities for frame sequences.
    """
    
    @staticmethod
    def show_frame_sequence(frames, titles=None, figsize=(15, 3)):
        """
        Display a sequence of frames.
        
        Args:
            frames (list): List of PIL Images or numpy arrays
            titles (list): Titles for each frame
            figsize (tuple): Figure size
        """
        n_frames = len(frames)
        fig, axes = plt.subplots(1, n_frames, figsize=figsize)
        
        if n_frames == 1:
            axes = [axes]
        
        for i, (frame, ax) in enumerate(zip(frames, axes)):
            if isinstance(frame, torch.Tensor):
                # Convert tensor to numpy and denormalize if needed
                if frame.dim() == 3 and frame.shape[0] == 3:
                    frame = frame.permute(1, 2, 0)
                frame = frame.numpy()
                
                # Denormalize if in [-1, 1] or ImageNet normalized
                if frame.min() < 0:
                    frame = (frame - frame.min()) / (frame.max() - frame.min())
            
            ax.imshow(frame)
            ax.axis('off')
            
            if titles:
                ax.set_title(titles[i])
                
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def show_shuffled_vs_ordered(shuffled_frames, ordered_frames, 
                                shuffled_indices, correct_order):
        """
        Show shuffled frames vs correct order.
        
        Args:
            shuffled_frames (list): Shuffled frames
            ordered_frames (list): Correctly ordered frames
            shuffled_indices (list): Indices of shuffled frames
            correct_order (list): Correct order indices
        """
        fig, axes = plt.subplots(2, len(shuffled_frames), figsize=(15, 6))
        
        # Show shuffled frames
        for i, frame in enumerate(shuffled_frames):
            axes[0, i].imshow(frame)
            axes[0, i].set_title(f"Shuffled {i+1}\n(Original {shuffled_indices[i]+1})")
            axes[0, i].axis('off')
        
        # Show correct order
        for i, frame in enumerate(ordered_frames):
            axes[1, i].imshow(frame)
            axes[1, i].set_title(f"Correct {i+1}")
            axes[1, i].axis('off')
        
        plt.suptitle("Shuffled Frames vs Correct Order")
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def plot_training_curves(train_losses, val_losses, train_accs, val_accs):
        """
        Plot training and validation curves.
        
        Args:
            train_losses (list): Training losses
            val_losses (list): Validation losses
            train_accs (list): Training accuracies
            val_accs (list): Validation accuracies
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Plot losses
        ax1.plot(train_losses, label='Train Loss')
        ax1.plot(val_losses, label='Val Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Plot accuracies
        ax2.plot(train_accs, label='Train Acc')
        ax2.plot(val_accs, label='Val Acc')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.set_title('Training and Validation Accuracy')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.show()


def test_preprocessing():
    """Test preprocessing functionality."""
    print("Testing preprocessing utilities...")
    
    # Test data augmentation
    augmenter = DataAugmentation(image_size=224)
    train_transform = augmenter.get_train_transform()
    val_transform = augmenter.get_val_transform()
    
    print(f"Train transform: {train_transform}")
    print(f"Val transform: {val_transform}")
    
    # Test with dummy image
    dummy_image = Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8))
    
    train_tensor = train_transform(dummy_image)
    val_tensor = val_transform(dummy_image)
    
    print(f"Train tensor shape: {train_tensor.shape}")
    print(f"Val tensor shape: {val_tensor.shape}")
    
    print("Preprocessing test completed!")


if __name__ == "__main__":
    test_preprocessing()