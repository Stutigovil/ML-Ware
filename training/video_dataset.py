import os
import json
import random
import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from tqdm import tqdm
import pickle


class MP4FrameDataset(Dataset):
    """
    Dataset for MP4 videos with JSON labels for frame ordering.
    Efficiently handles large video datasets with caching.
    """
    
    def __init__(self, video_dir, labels_path, sequence_length=4, image_size=224, 
                 mode='train', use_cache=True, max_videos=None):
        """
        Initialize MP4 video dataset.
        
        Args:
            video_dir (str): Directory containing MP4 files
            labels_path (str): Path to JSON labels file
            sequence_length (int): Number of frames per sequence
            image_size (int): Target image size
            mode (str): 'train' or 'eval'
            use_cache (bool): Use frame caching for speed
            max_videos (int): Limit number of videos (for testing)
        """
        self.video_dir = video_dir
        self.labels_path = labels_path
        self.sequence_length = sequence_length
        self.mode = mode
        self.use_cache = use_cache
        
        # ImageNet normalization
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        # Load labels
        with open(labels_path, 'r') as f:
            self.labels = json.load(f)
        
        # Filter videos that exist and have enough frames
        self.valid_videos = []
        video_files = sorted([f for f in os.listdir(video_dir) if f.endswith('.mp4')])
        
        if max_videos:
            video_files = video_files[:max_videos]
        
        print(f"Checking {len(video_files)} videos...")
        for video_file in tqdm(video_files, desc="Validating videos"):
            video_name = video_file.replace('.mp4', '')
            if video_name in self.labels:
                video_path = os.path.join(video_dir, video_file)
                frame_count = self._get_video_frame_count(video_path)
                label_length = len(self.labels[video_name])
                
                if frame_count >= self.sequence_length and label_length >= self.sequence_length:
                    self.valid_videos.append(video_name)
        
        print(f"Found {len(self.valid_videos)} valid videos")
        
        # Create cache directory
        if self.use_cache:
            self.cache_dir = os.path.join(os.path.dirname(video_dir), 'frame_cache')
            os.makedirs(self.cache_dir, exist_ok=True)
        
        # Build sequence indices
        self._build_sequence_indices()
    
    def _get_video_frame_count(self, video_path):
        """Get frame count from video file."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return 0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return frame_count
    
    def _build_sequence_indices(self):
        """Build list of all possible sequences."""
        self.sequence_indices = []
        
        for video_name in self.valid_videos:
            label_length = len(self.labels[video_name])
            # Create multiple sequences per video
            max_sequences = min(10, label_length - self.sequence_length + 1)
            
            for start_idx in range(max_sequences):
                self.sequence_indices.append((video_name, start_idx))
        
        print(f"Total sequences: {len(self.sequence_indices)}")
    
    def _load_video_frames(self, video_path):
        """Load all frames from video file."""
        cache_path = None
        if self.use_cache:
            video_name = os.path.basename(video_path).replace('.mp4', '')
            cache_path = os.path.join(self.cache_dir, f"{video_name}_frames.pkl")
            
            # Check cache
            if os.path.exists(cache_path):
                with open(cache_path, 'rb') as f:
                    return pickle.load(f)
        
        # Load frames from video
        cap = cv2.VideoCapture(video_path)
        frames = []
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(frame_rgb)
            frames.append(pil_image)
        
        cap.release()
        
        # Cache frames
        if self.use_cache and cache_path and len(frames) > 0:
            try:
                with open(cache_path, 'wb') as f:
                    pickle.dump(frames, f)
            except:
                pass  # Ignore cache errors
        
        return frames
    
    def _generate_permutation(self):
        """Generate random permutation for shuffling frames."""
        indices = list(range(self.sequence_length))
        if self.mode == 'train':
            random.shuffle(indices)
        return indices
    
    def __len__(self):
        return len(self.sequence_indices)
    
    def __getitem__(self, idx):
        """
        Get shuffled sequence of frames with position labels.
        
        Returns:
            frames (torch.Tensor): Shuffled frames [seq_len, 3, H, W]  
            labels (torch.Tensor): Correct positions [seq_len]
        """
        video_name, start_idx = self.sequence_indices[idx]
        
        # Load video frames
        video_path = os.path.join(self.video_dir, f"{video_name}.mp4")
        all_frames = self._load_video_frames(video_path)
        
        if len(all_frames) == 0:
            # Fallback to random data if video loading fails
            frames = torch.randn(self.sequence_length, 3, 224, 224)
            labels = torch.arange(self.sequence_length)
            return frames, labels
        
        # Get ground truth ordering from labels
        true_order = self.labels[video_name]
        
        # Extract sequence using true ordering
        end_idx = start_idx + self.sequence_length
        if end_idx > len(true_order):
            start_idx = len(true_order) - self.sequence_length
            end_idx = len(true_order)
        
        frame_indices = true_order[start_idx:end_idx]
        
        # Load actual frames in correct order  
        sequence_frames = []
        for frame_idx in frame_indices:
            if frame_idx < len(all_frames):
                sequence_frames.append(all_frames[frame_idx])
            else:
                # Fallback for out-of-range indices
                sequence_frames.append(all_frames[-1])
        
        # Generate permutation for shuffling
        permutation = self._generate_permutation()
        
        # Shuffle frames according to permutation
        shuffled_frames = [sequence_frames[i] for i in permutation]
        
        # Apply transforms
        frame_tensors = []
        for frame in shuffled_frames:
            frame_tensor = self.transform(frame)
            frame_tensors.append(frame_tensor)
        
        frames = torch.stack(frame_tensors)  # [seq_len, 3, H, W]
        
        # Create position labels (inverse permutation)
        labels = torch.zeros(self.sequence_length, dtype=torch.long)
        for new_pos, original_pos in enumerate(permutation):
            labels[new_pos] = original_pos
        
        return frames, labels


def test_mp4_dataset():
    """Test MP4 dataset loading."""
    dataset_root = "../dataset"
    train_dir = os.path.join(dataset_root, "train") 
    labels_path = os.path.join(dataset_root, "train_labels.json")
    
    # For test script, use absolute paths
    if not os.path.exists(dataset_root):
        dataset_root = "dataset"
        train_dir = os.path.join(dataset_root, "train") 
        labels_path = os.path.join(dataset_root, "train_labels.json")
    
    if not os.path.exists(train_dir) or not os.path.exists(labels_path):
        print("Dataset not found. Please check paths.")
        return
    
    # Test with limited videos for speed
    dataset = MP4FrameDataset(
        video_dir=train_dir,
        labels_path=labels_path,
        sequence_length=4,
        max_videos=10,  # Test with just 10 videos
        use_cache=True
    )
    
    print(f"Dataset loaded: {len(dataset)} sequences")
    
    if len(dataset) > 0:
        print("Testing sample...")
        frames, labels = dataset[0]
        print(f"Frames shape: {frames.shape}")
        print(f"Labels: {labels.tolist()}")
        
        # Test a few more samples
        for i in range(min(3, len(dataset))):
            frames, labels = dataset[i]
            print(f"Sample {i}: labels = {labels.tolist()}")


if __name__ == "__main__":
    test_mp4_dataset()