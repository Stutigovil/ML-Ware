"""
ML-Ware: Video Frame Ordering with Deep Learning

A PyTorch implementation for learning temporal order in video sequences.
"""

__version__ = "1.0.0"
__author__ = "ML-Ware Team"
__description__ = "Video Frame Ordering with Deep Learning"

from . import models
from . import training 
from . import evaluation
from . import utils

__all__ = [
    'models',
    'training', 
    'evaluation',
    'utils'
]