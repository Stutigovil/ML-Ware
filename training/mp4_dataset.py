import os
import json
import random
import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from typing import Dict, List, Tuple, Optional
import time
from collections import OrderedDict


class MP4FrameDataset(Dataset):
    """
    Dataset adapter for MP4 video files with JSON frame ordering labels.
    Handles hybrid caching strategy for optimal performance.
    """
    
    def __init__(self, 
                 video_dir: str,
                 labels_file: str, 
                 sequence_length: int = 4,
                 image_size: int = 224,
                 mode: str = 'train',
                 max_cache_videos: int = 50,
                 frame_cache_size: int = 1000):
        """
        Initialize MP4 frame dataset.
        
        Args:
            video_dir (str): Directory containing MP4 video files
            labels_file (str): Path to JSON file with frame orderings
            sequence_length (int): Number of frames per sequence
            image_size (int): Size to resize images to
            mode (str): 'train' or 'eval'
            max_cache_videos (int): Maximum number of videos to keep frames cached
            frame_cache_size (int): Maximum number of frames to cache per video
        """
        self.video_dir = video_dir
        self.sequence_length = sequence_length
        self.mode = mode
        self.max_cache_videos = max_cache_videos
        self.frame_cache_size = frame_cache_size
        
        # Load labels
        with open(labels_file, 'r') as f:
            self.labels = json.load(f)
        
        # Get valid videos that exist and have enough frames
        self.video_names = []
        for video_name in self.labels.keys():
            video_path = os.path.join(video_dir, f"{video_name}.mp4")
            if os.path.exists(video_path):
                # Check if video has enough frames for our sequence length
                if len(self.labels[video_name]) >= sequence_length:
                    self.video_names.append(video_name)
        
        print(f"Found {len(self.video_names)} valid videos with minimum {sequence_length} frames")
        
        # Frame cache for frequently used videos
        self.frame_cache = OrderedDict()  # LRU cache
        self.cache_access_count = {}
        
        # Image transforms
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    def _get_video_info(self, video_name: str) -> Dict:
        """Get basic info about a video."""
        video_path = os.path.join(self.video_dir, f"{video_name}.mp4")
        cap = cv2.VideoCapture(video_path)
        
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        cap.release()
        
        return {
            'frame_count': frame_count,
            'fps': fps,
            'width': width, 
            'height': height,
            'labels_count': len(self.labels[video_name])
        }
    
    def _load_video_frames(self, video_name: str, frame_indices: List[int]) -> List[np.ndarray]:
        """Load specific frames from a video."""
        video_path = os.path.join(self.video_dir, f"{video_name}.mp4")
        cap = cv2.VideoCapture(video_path)
        
        frames = []
        for frame_idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if ret:
                # Convert BGR to RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame_rgb)
            else:
                # If frame loading fails, create a black frame
                frames.append(np.zeros((224, 224, 3), dtype=np.uint8))
        
        cap.release()
        return frames
    
    def _cache_video_frames(self, video_name: str) -> None:
        """Cache frames from a video using smart sampling."""
        if video_name in self.frame_cache:
            # Move to end (most recently used)
            self.frame_cache.move_to_end(video_name)
            return
        
        # Remove oldest cached video if cache is full
        if len(self.frame_cache) >= self.max_cache_videos:
            oldest_video = next(iter(self.frame_cache))
            del self.frame_cache[oldest_video]
            if oldest_video in self.cache_access_count:
                del self.cache_access_count[oldest_video]
        
        # Load frames (sample intelligently to stay within cache size)
        all_frame_indices = self.labels[video_name]
        if len(all_frame_indices) <= self.frame_cache_size:
            # Cache all frames if video is small
            cached_indices = all_frame_indices[:]
        else:
            # Sample frames uniformly across the video
            step = len(all_frame_indices) // self.frame_cache_size
            cached_indices = all_frame_indices[::max(1, step)][:self.frame_cache_size]
        
        frames = self._load_video_frames(video_name, cached_indices)
        
        # Store in cache
        self.frame_cache[video_name] = {
            'frames': {idx: frame for idx, frame in zip(cached_indices, frames)},
            'all_indices': all_frame_indices[:]
        }
        self.cache_access_count[video_name] = 1
        
        print(f"Cached {len(frames)} frames for video {video_name}")
    
    def _get_frames(self, video_name: str, frame_indices: List[int]) -> List[np.ndarray]: 
        """Get frames either from cache or by loading from video."""
        # Update cache access
        self.cache_access_count[video_name] = self.cache_access_count.get(video_name, 0) + 1
        
        # Try to get from cache first
        if video_name in self.frame_cache:
            cached_frames = self.frame_cache[video_name]['frames']
            frames = []
            missing_indices = []
            
            for idx in frame_indices:
                if idx in cached_frames:
                    frames.append(cached_frames[idx])
                else:
                    missing_indices.append(idx)
                    frames.append(None)  # Placeholder
            
            # Load missing frames if needed
            if missing_indices:
                missing_frames = self._load_video_frames(video_name, missing_indices)
                missing_iter = iter(missing_frames)
                
                for i, frame in enumerate(frames):
                    if frame is None:
                        frames[i] = next(missing_iter)
            
            return frames
        else:
            # Load directly from video
            return self._load_video_frames(video_name, frame_indices)
    
    def _generate_sequence(self, video_name: str) -> Tuple[List[np.ndarray], torch.Tensor]:
        """Generate a shuffled sequence from a video."""
        all_frame_indices = self.labels[video_name]
        
        # Choose random starting position for sequence
        max_start = len(all_frame_indices) - self.sequence_length
        start_idx = random.randint(0, max_start) if max_start > 0 else 0
        
        # Get consecutive frame indices
        sequence_indices = all_frame_indices[start_idx:start_idx + self.sequence_length]
        
        # Create ground truth positions (0, 1, 2, 3)
        ground_truth = list(range(self.sequence_length))
        
        # Generate permutation for shuffling
        if self.mode == 'train':
            permutation = ground_truth[:]
            random.shuffle(permutation)
        else:
            # For evaluation, still shuffle for testing
            permutation = ground_truth[:]
            random.shuffle(permutation)
        
        # Get frames according to permutation  
        shuffled_indices = [sequence_indices[i] for i in permutation]
        frames = self._get_frames(video_name, shuffled_indices)
        
        # Create labels (inverse permutation)
        labels = torch.zeros(self.sequence_length, dtype=torch.long)
        for new_pos, original_pos in enumerate(permutation):
            labels[new_pos] = original_pos
            
        return frames, labels
    
    def __len__(self):
        """Return number of possible sequences across all videos."""
        total_sequences = 0
        for video_name in self.video_names:
            frame_count = len(self.labels[video_name])
            num_sequences = max(1, frame_count - self.sequence_length + 1)
            total_sequences += num_sequences
        return total_sequences
    
    def __getitem__(self, idx):
        """Get a shuffled sequence."""
        # Find which video this index corresponds to
        cumulative = 0
        video_name = None
        
        for v_name in self.video_names:
            frame_count = len(self.labels[v_name])
            num_sequences = max(1, frame_count - self.sequence_length + 1)
            
            if idx < cumulative + num_sequences:
                video_name = v_name
                break
            cumulative += num_sequences
        
        if video_name is None:
            video_name = self.video_names[0]  # Fallback
        
        # Check if we should cache this video
        if (video_name not in self.frame_cache and 
            self.cache_access_count.get(video_name, 0) > 3):  # Cache after 3 accesses
            self._cache_video_frames(video_name)
        
        # Generate sequence
        frames, labels = self._generate_sequence(video_name)
        
        # Apply transforms
        frame_tensors = []
        for frame in frames:
            if frame is not None:
                pil_frame = Image.fromarray(frame)
                frame_tensor = self.transform(pil_frame)
                frame_tensors.append(frame_tensor)
        
        if len(frame_tensors) == 0:
            # Fallback: create dummy frames
            frame_tensors = [torch.zeros((3, 224, 224)) for _ in range(self.sequence_length)]
        elif len(frame_tensors) < self.sequence_length:
            # Pad with last frame if needed
            while len(frame_tensors) < self.sequence_length:
                frame_tensors.append(frame_tensors[-1])
        
        frames_tensor = torch.stack(frame_tensors[:self.sequence_length])
        
        return frames_tensor, labels
    
    def get_dataset_stats(self) -> Dict:
        """Get comprehensive statistics about the dataset."""
        print("Analyzing dataset... This may take a moment.")
        
        stats = {
            'total_videos': len(self.video_names),
            'videos_info': {},
            'frame_counts': [],
            'total_frames': 0
        }
        
        for i, video_name in enumerate(self.video_names[:10]):  # Sample first 10
            print(f"Analyzing video {i+1}/10: {video_name}")
            info = self._get_video_info(video_name)
            stats['videos_info'][video_name] = info
            stats['frame_counts'].append(info['labels_count'])
            stats['total_frames'] += info['labels_count']
        
        if stats['frame_counts']:
            stats['avg_frames'] = np.mean(stats['frame_counts'])
            stats['min_frames'] = np.min(stats['frame_counts'])
            stats['max_frames'] = np.max(stats['frame_counts'])
            stats['median_frames'] = np.median(stats['frame_counts'])
        
        return stats


def analyze_mp4_dataset(video_dir: str, labels_file: str, sample_size: int = 10):
    """Analyze MP4 dataset to understand its characteristics."""
    print(f"Analyzing MP4 dataset at {video_dir}")
    print(f"Labels file: {labels_file}")
    
    # Load labels
    with open(labels_file, 'r') as f:
        labels = json.load(f)
    
    print(f"\nDataset Overview:")
    print(f"Total videos in labels: {len(labels)}")
    
    # Check which videos actually exist
    existing_videos = []
    for video_name in list(labels.keys())[:sample_size]:
        video_path = os.path.join(video_dir, f"{video_name}.mp4")
        if os.path.exists(video_path):
            existing_videos.append(video_name)
    
    print(f"Sample existing videos: {len(existing_videos)}/{sample_size}")
    
    # Analyze frame counts from labels
    frame_counts = [len(labels[video_name]) for video_name in existing_videos]
    
    if frame_counts:
        print(f"\nFrame Analysis (from labels):")
        print(f"Average frames per video: {np.mean(frame_counts):.1f}")
        print(f"Min frames: {np.min(frame_counts)}")
        print(f"Max frames: {np.max(frame_counts)}")
        print(f"Median frames: {np.median(frame_counts):.1f}")
    
    # Sample a video to get actual video properties
    if existing_videos:
        sample_video = existing_videos[0]
        video_path = os.path.join(video_dir, f"{sample_video}.mp4")
        
        cap = cv2.VideoCapture(video_path)
        actual_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        
        print(f"\nSample Video Analysis ({sample_video}):")
        print(f"Actual video frames: {actual_frames}")
        print(f"Labeled frames: {len(labels[sample_video])}")
        print(f"Resolution: {width}x{height}")
        print(f"FPS: {fps:.1f}")
        print(f"Duration: {actual_frames/fps:.1f} seconds")
    
    return {
        'total_videos': len(labels),
        'existing_videos': len(existing_videos),
        'frame_counts': frame_counts
    }


if __name__ == "__main__":
    # Test the dataset
    train_dir = r"c:\Users\Stuti\Desktop\Projects\ML-Ware\dataset\train"
    labels_file = r"c:\Users\Stuti\Desktop\Projects\ML-Ware\dataset\train_labels.json"
    
    # Analyze dataset first
    print("=" * 50)
    print("DATASET ANALYSIS")
    print("=" * 50)
    stats = analyze_mp4_dataset(train_dir, labels_file, sample_size=5)
    
    # Test dataset loading
    print("\n" + "=" * 50)
    print("DATASET LOADING TEST")
    print("=" * 50)
    
    try:
        dataset = MP4FrameDataset(
            video_dir=train_dir,
            labels_file=labels_file,
            sequence_length=4,
            max_cache_videos=3  # Small cache for testing
        )
        
        print(f"Dataset created successfully!")
        print(f"Total sequences: {len(dataset)}")
        
        # Test loading a sample
        frames, labels = dataset[0]
        print(f"Sample loaded: frames shape {frames.shape}, labels {labels}")
        
    except Exception as e:
        print(f"Error creating dataset: {e}")
        import traceback
        traceback.print_exc()