import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Set Zerve design system
plt.rcParams['figure.facecolor'] = '#1D1D20'
plt.rcParams['axes.facecolor'] = '#1D1D20'
plt.rcParams['text.color'] = '#fbfbff'
plt.rcParams['axes.labelcolor'] = '#fbfbff'
plt.rcParams['xtick.color'] = '#fbfbff'
plt.rcParams['ytick.color'] = '#fbfbff'
plt.rcParams['axes.edgecolor'] = '#909094'
plt.rcParams['grid.color'] = '#909094'

# Load train and test CSV files
print("=== LOADING CSV FILES ===")
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')

print(f"Training data shape: {train_df.shape}")
print(f"Test data shape: {test_df.shape}")
print(f"\nTraining samples: {len(train_df)}")
print(f"Test samples: {len(test_df)}")

# Display first few rows of training data
print("\n=== TRAINING DATA SAMPLE ===")
print(train_df.head(10))

# Display column information
print("\n=== TRAINING DATA COLUMNS ===")
print(train_df.info())

# Check for MOS scores
if 'mos' in train_df.columns:
    print(f"\n=== MOS SCORE STATISTICS ===")
    print(train_df['mos'].describe())

# Verify audio directories exist
train_audio_dir = Path('audios/train')
test_audio_dir = Path('audios/test')

print(f"\n=== AUDIO DIRECTORIES ===")
print(f"Train audio directory exists: {train_audio_dir.exists()}")
print(f"Test audio directory exists: {test_audio_dir.exists()}")

# Count audio files
if train_audio_dir.exists():
    train_audio_files = list(train_audio_dir.glob('*.wav'))
    print(f"Training audio files found: {len(train_audio_files)}")
else:
    train_audio_files = []
    print(f"Training audio files found: 0")
    
if test_audio_dir.exists():
    test_audio_files = list(test_audio_dir.glob('*.wav'))
    print(f"Test audio files found: {len(test_audio_files)}")
else:
    test_audio_files = []
    print(f"Test audio files found: 0")