# Video Frame Ordering with Deep Learning

A PyTorch implementation of a deep learning model that learns to predict the correct temporal order of shuffled video frames using CNN feature extraction and Transformer sequence modeling.

## Overview

This project tackles the problem of temporal reasoning in videos by training a model to:
- Take shuffled video frames as input
- Learn visual and temporal features
- Predict the correct chronological order

## Model Architecture

```
Frame Input
     ↓
ResNet50 CNN Backbone
     ↓
Feature Extraction (2048D → 512D)
     ↓
Positional Encoding
     ↓
Transformer Encoder (6 layers, 8 heads)
     ↓
MLP Classification Head
     ↓
Frame Position Prediction
```

## Project Structure

```
project/
│
├── dataset/                    # Video frame datasets
│   ├── video_001/
│   │   ├── frame_001.jpg
│   │   ├── frame_002.jpg
│   │   └── ...
│   └── video_002/
│       └── ...
│
├── models/                     # Model architectures
│   ├── __init__.py
│   ├── cnn_backbone.py         # ResNet50 feature extractor
│   └── transformer.py         # Transformer encoder + complete model
│
├── training/                   # Training scripts and data loading
│   ├── __init__.py
│   ├── dataset.py             # PyTorch Dataset class
│   └── train.py               # Training loop and CLI
│
├── evaluation/                 # Evaluation metrics
│   ├── __init__.py
│   └── metrics.py             # Accuracy, Kendall Tau, etc.
│
├── utils/                      # Preprocessing and visualization
│   ├── __init__.py
│   └── preprocessing.py       # Data augmentation, video utils
│
├── results/                    # Training outputs
│   ├── checkpoints/
│   ├── logs/
│   └── best_model.pth
│
└── requirements.txt           # Dependencies
```

## Quick Start

### 1. Environment Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Or using conda
conda create -n frame-ordering python=3.8
conda activate frame-ordering
pip install -r requirements.txt
```

### 2. Dataset Preparation

The project can work with your own video dataset or generate a sample dataset:

**Option A: Use Sample Dataset (automatic)**
```bash
cd training
python train.py  # Will automatically create sample data
```

**Option B: Prepare Your Own Dataset**
```
dataset/
├── video_001/
│   ├── frame_001.jpg
│   ├── frame_002.jpg
│   ├── frame_003.jpg
│   └── frame_004.jpg
├── video_002/
│   ├── frame_001.jpg
│   ├── frame_002.jpg
│   └── frame_003.jpg
└── ...
```

**Frame Naming Convention:**
- Use consistent naming: `frame_001.jpg`, `frame_002.jpg`, etc.
- Frames must already be in correct chronological order
- Supported formats: `.jpg`, `.jpeg`, `.png`

### 3. Training

**Basic Training:**
```bash
cd training
python train.py
```

**Custom Configuration:**
```bash
python train.py \
    --dataset_path ../dataset \
    --sequence_length 4 \
    --batch_size 16 \
    --epochs 30 \
    --learning_rate 1e-4 \
    --output_dir ../results
```

**Training Arguments:**
- `--sequence_length`: Number of frames per sequence (default: 4)
- `--image_size`: Input image resolution (default: 224)
- `--batch_size`: Batch size (default: 16)
- `--learning_rate`: Learning rate (default: 1e-4)
- `--epochs`: Number of training epochs (default: 30)
- `--pretrained_cnn`: Use pretrained ResNet50 (default: True)
- `--freeze_backbone`: Freeze CNN during training
- `--patience`: Early stopping patience (default: 10)

### 4. Model Testing

```python
import torch
from models import create_model
from training.dataset import VideoFrameDataset

# Load trained model
model = create_model(seq_len=4, pretrained_cnn=True)
checkpoint = torch.load('results/best_model.pth')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Test on new data
dataset = VideoFrameDataset('path/to/test/data', sequence_length=4)
frames, labels = dataset[0]

with torch.no_grad():
    predictions = model.predict_order(frames.unsqueeze(0))
    print(f"Predicted order: {predictions[0]}")
    print(f"True order: {labels}")
```

## Model Components

### 1. CNN Backbone (`models/cnn_backbone.py`)

**ResNet50 Feature Extractor:**
- Pretrained on ImageNet
- Extracts 2048D features per frame
- Optional feature dimension projection
- Support for freezing backbone weights

**Features:**
- Global average pooling
- Configurable output dimensions
- Optional EfficientNet backbone

### 2. Transformer Encoder (`models/transformer.py`)

**Architecture:**
- Positional encoding for sequence information
- 6 transformer encoder layers
- 8 attention heads
- 2048D feedforward dimension
- Layer normalization and dropout

**Output:**
- Per-frame position predictions
- Softmax over possible positions
- Shape: `[batch_size, seq_len, seq_len]`

### 3. Training Strategy

**Data Loading:**
- Automatic frame shuffling during training
- Conservative data augmentation
- ImageNet normalization

**Loss Function:**
- CrossEntropyLoss for position classification
- Each frame predicts its correct position

**Optimization:**
- Adam optimizer (lr=1e-4)
- ReduceLROnPlateau scheduler
- Gradient clipping (max_norm=1.0)
- Early stopping

## Evaluation Metrics

### 1. Exact Match Accuracy
Perfect sequence ordering (most important metric)

### 2. Position Accuracy  
Individual frame position correctness

### 3. Kendall's Tau Correlation
Ranking similarity measure (good for research papers)

### 4. Adjacent Pairs Accuracy
Local temporal order preservation

### 5. Spearman Correlation
Rank correlation coefficient

## Performance Expectations

**Baseline Results (4-frame sequences):**
- Random baseline: ~4-8% exact match accuracy
- Trained model: 60-85% exact match accuracy
- Position accuracy: 70-90%
- Kendall Tau: 0.6-0.8

**Factors Affecting Performance:**
- Sequence length (longer = harder)
- Visual similarity between frames
- Dataset quality and diversity
- Model capacity

## Advanced Usage

### Custom CNN Backbone

```python
from models.cnn_backbone import EfficientNetBackbone

# Use EfficientNet instead of ResNet
backbone = EfficientNetBackbone(feature_dim=512, model_name='efficientnet_b0')
model = FrameOrderingModel(cnn_backbone=backbone, ...)
```

### Data Augmentation

```python
from utils.preprocessing import DataAugmentation

augmenter = DataAugmentation(image_size=224)
train_transform = augmenter.get_train_transform()
val_transform = augmenter.get_val_transform()
```

### Video Processing

```python
from utils.preprocessing import VideoPreprocessor

# Extract frames from video
processor = VideoPreprocessor()
frame_paths = processor.extract_frames_from_video(
    video_path='video.mp4',
    output_dir='frames/',
    frame_rate=5,  # Every 5th frame
    max_frames=100
)
```

### Comprehensive Evaluation

```python
from evaluation.metrics import evaluate_model

results, predictions, targets = evaluate_model(
    model=model,
    dataloader=test_loader,
    device='cuda'
)

print(f"Exact Match Accuracy: {results['exact_match_accuracy']:.3f}")
print(f"Kendall Tau: {results['kendall_tau']:.3f}")
```

## Research Extensions

### 1. Optical Flow Integration
```python
# Add motion features
import cv2

def extract_optical_flow(frame1, frame2):
    flow = cv2.calcOpticalFlowPyrLK(frame1, frame2, ...)
    return flow_features
```

### 2. Physics-Aware Features
- Velocity estimation
- Acceleration patterns
- Gravity direction detection

### 3. Attention Visualization
```python
# Visualize transformer attention weights
attention_weights = model.transformer.get_attention_weights()
```

## Troubleshooting

**Common Issues:**

1. **CUDA Out of Memory:**
   ```bash
   python train.py --batch_size 8  # Reduce batch size
   ```

2. **Low Accuracy:**
   - Check dataset quality
   - Verify frame ordering in ground truth
   - Increase model capacity
   - Use more training data

3. **Training Instability:**
   - Reduce learning rate
   - Increase gradient clipping
   - Check data augmentation intensity

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{frame-ordering-2024,
  title={Video Frame Ordering with Deep Learning},
  author={Your Name},
  year={2024},
  url={https://github.com/your-repo/frame-ordering}
}
```

## License

MIT License - see LICENSE file for details.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## Acknowledgments

- Pre-trained ResNet50 from torchvision
- Transformer implementation inspired by PyTorch tutorials
- Evaluation metrics based on computer vision literature