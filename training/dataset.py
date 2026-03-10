import os
import random
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms
import cv2


class VideoFrameDataset(Dataset):
    """
    Dataset for video frame reordering task.
    Loads video frames and creates shuffled sequences for training.
    """
    
    def __init__(self, dataset_path, sequence_length=4, image_size=224, mode='train'):
        """
        Initialize the dataset.
        
        Args:
            dataset_path (str): Path to dataset folder containing video folders
            sequence_length (int): Number of frames per sequence
            image_size (int): Size to resize images to  
            mode (str): 'train' or 'eval'
        """
        self.dataset_path = dataset_path
        self.sequence_length = sequence_length
        self.mode = mode
        
        # ImageNet normalization
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        # Load all video paths
        self.video_paths = self._load_video_paths()
        
    def _load_video_paths(self):
        """Load paths to all video folders."""
        video_paths = []
        if not os.path.exists(self.dataset_path):
            print(f"Warning: Dataset path {self.dataset_path} does not exist")
            return video_paths
            
        for video_folder in sorted(os.listdir(self.dataset_path)):
            video_path = os.path.join(self.dataset_path, video_folder)
            if os.path.isdir(video_path):
                # Check if it has enough frames
                frames = [f for f in os.listdir(video_path) 
                         if f.endswith(('.jpg', '.jpeg', '.png'))]
                if len(frames) >= self.sequence_length:
                    video_paths.append(video_path)
        
        print(f"Found {len(video_paths)} videos with at least {self.sequence_length} frames")
        return video_paths
    
    def _load_frames(self, video_path):
        """Load frames from a video folder."""
        frame_files = [f for f in os.listdir(video_path) 
                      if f.endswith(('.jpg', '.jpeg', '.png'))]
        frame_files = sorted(frame_files)  # Ensure correct order
        
        frames = []
        for frame_file in frame_files:
            frame_path = os.path.join(video_path, frame_file)
            frame = Image.open(frame_path).convert('RGB')
            frames.append(frame)
            
        return frames
    
    def _generate_permutation(self):
        """Generate random permutation for shuffling frames."""
        indices = list(range(self.sequence_length))
        if self.mode == 'train':
            random.shuffle(indices)
        return indices
    
    def __len__(self):
        """Return total number of possible sequences."""
        total_sequences = 0
        for video_path in self.video_paths:
            frames = [f for f in os.listdir(video_path) 
                     if f.endswith(('.jpg', '.jpeg', '.png'))]
            num_sequences = max(0, len(frames) - self.sequence_length + 1)
            total_sequences += num_sequences
        
        return total_sequences
    
    def __getitem__(self, idx):
        """
        Get a shuffled sequence of frames with labels.
        
        Returns:
            frames (torch.Tensor): Shuffled frames [seq_len, 3, H, W]
            labels (torch.Tensor): Correct positions [seq_len]
        """
        # Find which video and which starting frame index
        cumulative = 0
        video_idx = 0
        frame_start = 0
        
        for video_idx, video_path in enumerate(self.video_paths):
            frames = [f for f in os.listdir(video_path) 
                     if f.endswith(('.jpg', '.jpeg', '.png'))]
            num_sequences = max(0, len(frames) - self.sequence_length + 1)
            
            if idx < cumulative + num_sequences:
                frame_start = idx - cumulative
                break
            cumulative += num_sequences
        
        # Load the sequence
        video_path = self.video_paths[video_idx]
        all_frames = self._load_frames(video_path)
        
        # Extract sequence of frames
        sequence_frames = all_frames[frame_start:frame_start + self.sequence_length]
        
        # Generate permutation
        permutation = self._generate_permutation()
        
        # Shuffle frames according to permutation
        shuffled_frames = [sequence_frames[i] for i in permutation]
        
        # Apply transforms
        frame_tensors = []
        for frame in shuffled_frames:
            frame_tensor = self.transform(frame)
            frame_tensors.append(frame_tensor)
        
        frames = torch.stack(frame_tensors)  # [seq_len, 3, H, W]
        
        # Create labels (inverse permutation)
        labels = torch.zeros(self.sequence_length, dtype=torch.long)
        for new_pos, original_pos in enumerate(permutation):
            labels[new_pos] = original_pos
        
        return frames, labels


def create_sample_dataset(dataset_path, num_videos=5, frames_per_video=6):
    """
    Create a sample dataset for testing.
    
    Args:
        dataset_path (str): Path to create dataset
        num_videos (int): Number of videos to create
        frames_per_video (int): Frames per video
    """
    os.makedirs(dataset_path, exist_ok=True)
    
    print(f"Creating sample dataset at {dataset_path}")
    
    for video_idx in range(num_videos):
        video_folder = f"video_{video_idx+1:03d}"
        video_path = os.path.join(dataset_path, video_folder)
        os.makedirs(video_path, exist_ok=True)
        
        for frame_idx in range(frames_per_video):
            # Create dummy frames with different colors
            frame = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
            
            # Add frame number text for identification
            cv2.putText(frame, f"Frame {frame_idx+1}", (50, 100), 
                       cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
            
            frame_filename = f"frame_{frame_idx+1:03d}.jpg"
            frame_path = os.path.join(video_path, frame_filename)
            cv2.imwrite(frame_path, frame)
    
    print(f"Created {num_videos} videos with {frames_per_video} frames each")


if __name__ == "__main__":
    # Test the dataset
    dataset_path = "../dataset"
    
    # Create sample dataset if it doesn't exist
    if not os.path.exists(dataset_path) or len(os.listdir(dataset_path)) == 0:
        create_sample_dataset(dataset_path)
    
    # Test dataset loading
    dataset = VideoFrameDataset(dataset_path, sequence_length=4)
    
    print(f"Dataset size: {len(dataset)}")
    
    if len(dataset) > 0:
        frames, labels = dataset[0]
        print(f"Frames shape: {frames.shape}")
        print(f"Labels: {labels}")
        print(f"Labels shape: {labels.shape}")