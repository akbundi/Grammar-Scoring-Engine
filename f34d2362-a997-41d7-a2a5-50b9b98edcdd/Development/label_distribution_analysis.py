import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Set Zerve design system
plt.rcParams['figure.facecolor'] = '#1D1D20'
plt.rcParams['axes.facecolor'] = '#1D1D20'
plt.rcParams['text.color'] = '#fbfbff'
plt.rcParams['axes.labelcolor'] = '#fbfbff'
plt.rcParams['xtick.color'] = '#fbfbff'
plt.rcParams['ytick.color'] = '#fbfbff'
plt.rcParams['axes.edgecolor'] = '#909094'
plt.rcParams['grid.color'] = '#909094'

# Analyze MOS score (label) distribution
print("=== MOS SCORE DISTRIBUTION ===")
print(train_df['label'].describe())
print(f"\nUnique MOS scores: {sorted(train_df['label'].unique())}")
print(f"\nValue counts:")
print(train_df['label'].value_counts().sort_index())

# Create MOS score distribution visualization
mos_dist = plt.figure(figsize=(12, 5))

# Histogram
plt.subplot(1, 2, 1)
plt.hist(train_df['label'], bins=20, color='#A1C9F4', edgecolor='#fbfbff', alpha=0.8)
plt.xlabel('MOS Score', fontsize=11, color='#fbfbff')
plt.ylabel('Frequency', fontsize=11, color='#fbfbff')
plt.title('Distribution of MOS Scores', fontsize=13, color='#fbfbff', pad=15)
plt.grid(alpha=0.2)

# Bar chart of exact values
plt.subplot(1, 2, 2)
value_counts = train_df['label'].value_counts().sort_index()
plt.bar(value_counts.index, value_counts.values, color='#FFB482', edgecolor='#fbfbff', alpha=0.8, width=0.35)
plt.xlabel('MOS Score', fontsize=11, color='#fbfbff')
plt.ylabel('Count', fontsize=11, color='#fbfbff')
plt.title('Count by MOS Score', fontsize=13, color='#fbfbff', pad=15)
plt.xticks(value_counts.index, rotation=45)
plt.grid(alpha=0.2, axis='y')

plt.tight_layout()
print("\n✓ MOS score distribution visualized")