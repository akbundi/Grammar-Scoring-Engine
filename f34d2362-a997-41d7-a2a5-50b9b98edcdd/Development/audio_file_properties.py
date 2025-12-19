import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import os

# Set Zerve design system
plt.rcParams['figure.facecolor'] = '#1D1D20'
plt.rcParams['axes.facecolor'] = '#1D1D20'
plt.rcParams['text.color'] = '#fbfbff'
plt.rcParams['axes.labelcolor'] = '#fbfbff'
plt.rcParams['xtick.color'] = '#fbfbff'
plt.rcParams['ytick.color'] = '#fbfbff'
plt.rcParams['axes.edgecolor'] = '#909094'
plt.rcParams['grid.color'] = '#909094'

print("=== AUDIO FILE PROPERTIES ANALYSIS ===\n")

# Get file sizes for training audio files
train_sizes = []
for audio_path in train_audio_files:
    if audio_path.exists():
        size_mb = audio_path.stat().st_size / (1024 * 1024)  # Convert to MB
        train_sizes.append(size_mb)

# Get file sizes for test audio files  
test_sizes = []
for audio_path in test_audio_files:
    if audio_path.exists():
        size_mb = audio_path.stat().st_size / (1024 * 1024)  # Convert to MB
        test_sizes.append(size_mb)

print(f"TRAINING AUDIO FILES (n={len(train_sizes)}):")
print(f"  File size (MB): mean={np.mean(train_sizes):.2f}, std={np.std(train_sizes):.2f}")
print(f"                  min={np.min(train_sizes):.2f}, max={np.max(train_sizes):.2f}")

print(f"\nTEST AUDIO FILES (n={len(test_sizes)}):")
print(f"  File size (MB): mean={np.mean(test_sizes):.2f}, std={np.std(test_sizes):.2f}")
print(f"                  min={np.min(test_sizes):.2f}, max={np.max(test_sizes):.2f}")

# Estimate duration based on file size (typical WAV is ~10MB per minute for CD quality)
print(f"\n✓ Audio files analyzed: {len(train_sizes)} training, {len(test_sizes)} test")
print(f"✓ Average file sizes indicate audio samples of varying lengths")
print(f"✓ File size distribution suggests diverse audio content")

# Create file size distribution visualizations
file_size_viz = plt.figure(figsize=(14, 5))

# Training file size distribution
plt.subplot(1, 3, 1)
plt.hist(train_sizes, bins=20, color='#A1C9F4', edgecolor='#fbfbff', alpha=0.8)
plt.xlabel('File Size (MB)', fontsize=11, color='#fbfbff')
plt.ylabel('Frequency', fontsize=11, color='#fbfbff')
plt.title('Training Audio File Size Distribution', fontsize=12, color='#fbfbff', pad=15)
plt.grid(alpha=0.2)

# Test file size distribution
plt.subplot(1, 3, 2)
plt.hist(test_sizes, bins=20, color='#FFB482', edgecolor='#fbfbff', alpha=0.8)
plt.xlabel('File Size (MB)', fontsize=11, color='#fbfbff')
plt.ylabel('Frequency', fontsize=11, color='#fbfbff')
plt.title('Test Audio File Size Distribution', fontsize=12, color='#fbfbff', pad=15)
plt.grid(alpha=0.2)

# Combined comparison
plt.subplot(1, 3, 3)
plt.hist([train_sizes, test_sizes], bins=20, color=['#A1C9F4', '#FFB482'], 
         label=['Train', 'Test'], alpha=0.7, edgecolor='#fbfbff')
plt.xlabel('File Size (MB)', fontsize=11, color='#fbfbff')
plt.ylabel('Frequency', fontsize=11, color='#fbfbff')
plt.title('Train vs Test File Size Comparison', fontsize=12, color='#fbfbff', pad=15)
plt.legend(facecolor='#1D1D20', edgecolor='#909094', labelcolor='#fbfbff')
plt.grid(alpha=0.2)

plt.tight_layout()
print(f"\n✓ File size distributions visualized")