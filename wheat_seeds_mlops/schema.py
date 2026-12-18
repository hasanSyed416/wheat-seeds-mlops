"""Shared schema: the exact input order used in training and prediction."""
from pathlib import Path
ROOT = Path(__file__).resolve().parent
FEATURES = ['area', 'perimeter', 'compactness', 'kernel_length', 'kernel_width', 'asymmetry_coefficient', 'groove_length']
CLASSES = ['Kama', 'Rosa', 'Canadian']  # Original UCI class IDs 1, 2, 3
DISPLAY_NAMES = ['Area', 'Perimeter', 'Compactness', 'Kernel length', 'Kernel width', 'Asymmetry coefficient', 'Kernel groove length']
