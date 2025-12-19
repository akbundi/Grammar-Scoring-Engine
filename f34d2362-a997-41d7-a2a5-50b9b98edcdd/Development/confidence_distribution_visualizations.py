import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Zerve design system colors
bg_color = '#1D1D20'
primary_text = '#fbfbff'
zerve_colors = ['#A1C9F4', '#FFB482', '#8DE5A1', '#FF9F9B', '#D0BBFF', '#1F77B4', '#9467BD']
success_color = '#17b26a'
warning_color = '#f04438'
highlight_color = '#ffd400'

print("=== CREATING CONFIDENCE DISTRIBUTION VISUALIZATIONS ===\n")

# Create comprehensive visualization showing prediction distribution by confidence level
dist_fig = plt.figure(figsize=(16, 10), facecolor=bg_color)
dist_fig.suptitle('Test Prediction Distribution by Confidence Level', 
                   fontsize=18, color=primary_text, fontweight='bold', y=0.98)

# 1. Histogram of predictions colored by confidence tier
ax1 = plt.subplot(2, 3, 1)
ax1.set_facecolor(bg_color)

# Plot histograms for each tier
if n_high > 0:
    ax1.hist(high_preds, bins=20, alpha=0.7, color=success_color, label=f'HIGH ({n_high})', edgecolor=primary_text, linewidth=0.5)
if n_medium > 0:
    ax1.hist(medium_preds, bins=20, alpha=0.7, color=highlight_color, label=f'MEDIUM ({n_medium})', edgecolor=primary_text, linewidth=0.5)
if n_low > 0:
    ax1.hist(low_preds, bins=20, alpha=0.7, color=warning_color, label=f'LOW ({n_low})', edgecolor=primary_text, linewidth=0.5)

ax1.set_xlabel('Predicted MOS', fontsize=12, color=primary_text)
ax1.set_ylabel('Frequency', fontsize=12, color=primary_text)
ax1.set_title('Prediction Distribution by Tier', fontsize=13, color=primary_text, pad=10)
ax1.tick_params(colors=primary_text)
ax1.legend(facecolor=bg_color, edgecolor=primary_text, labelcolor=primary_text, fontsize=10)
ax1.spines['bottom'].set_color(primary_text)
ax1.spines['left'].set_color(primary_text)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)

# 2. Box plot comparing prediction ranges
ax2 = plt.subplot(2, 3, 2)
ax2.set_facecolor(bg_color)

tier_data = []
tier_labels = []
tier_colors = []

if n_high > 0:
    tier_data.append(high_preds)
    tier_labels.append(f'HIGH\n({n_high})')
    tier_colors.append(success_color)
if n_medium > 0:
    tier_data.append(medium_preds)
    tier_labels.append(f'MEDIUM\n({n_medium})')
    tier_colors.append(highlight_color)
if n_low > 0:
    tier_data.append(low_preds)
    tier_labels.append(f'LOW\n({n_low})')
    tier_colors.append(warning_color)

if tier_data:
    bp = ax2.boxplot(tier_data, labels=tier_labels, patch_artist=True, widths=0.6)
    for patch, color in zip(bp['boxes'], tier_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    for element in ['whiskers', 'fliers', 'means', 'medians', 'caps']:
        plt.setp(bp[element], color=primary_text)

ax2.set_ylabel('Predicted MOS', fontsize=12, color=primary_text)
ax2.set_title('Prediction Range by Confidence', fontsize=13, color=primary_text, pad=10)
ax2.tick_params(colors=primary_text)
ax2.spines['bottom'].set_color(primary_text)
ax2.spines['left'].set_color(primary_text)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)

# 3. Model disagreement (std) distribution
ax3 = plt.subplot(2, 3, 3)
ax3.set_facecolor(bg_color)

if n_high > 0:
    ax3.hist(high_std, bins=15, alpha=0.7, color=success_color, label=f'HIGH', edgecolor=primary_text, linewidth=0.5)
if n_medium > 0:
    ax3.hist(medium_std, bins=15, alpha=0.7, color=highlight_color, label=f'MEDIUM', edgecolor=primary_text, linewidth=0.5)
if n_low > 0:
    ax3.hist(low_std, bins=15, alpha=0.7, color=warning_color, label=f'LOW', edgecolor=primary_text, linewidth=0.5)

ax3.set_xlabel('Model Disagreement (std)', fontsize=12, color=primary_text)
ax3.set_ylabel('Frequency', fontsize=12, color=primary_text)
ax3.set_title('Model Disagreement Distribution', fontsize=13, color=primary_text, pad=10)
ax3.tick_params(colors=primary_text)
ax3.legend(facecolor=bg_color, edgecolor=primary_text, labelcolor=primary_text, fontsize=10)
ax3.spines['bottom'].set_color(primary_text)
ax3.spines['left'].set_color(primary_text)
ax3.spines['top'].set_visible(False)
ax3.spines['right'].set_visible(False)

# 4. Prediction interval width by tier
ax4 = plt.subplot(2, 3, 4)
ax4.set_facecolor(bg_color)

tier_widths = []
tier_labels_w = []
tier_colors_w = []

if n_high > 0:
    tier_widths.append(high_intervals)
    tier_labels_w.append(f'HIGH\n({n_high})')
    tier_colors_w.append(success_color)
if n_medium > 0:
    tier_widths.append(medium_intervals)
    tier_labels_w.append(f'MEDIUM\n({n_medium})')
    tier_colors_w.append(highlight_color)
if n_low > 0:
    tier_widths.append(low_intervals)
    tier_labels_w.append(f'LOW\n({n_low})')
    tier_colors_w.append(warning_color)

if tier_widths:
    bp2 = ax4.boxplot(tier_widths, labels=tier_labels_w, patch_artist=True, widths=0.6)
    for patch, color in zip(bp2['boxes'], tier_colors_w):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    for element in ['whiskers', 'fliers', 'means', 'medians', 'caps']:
        plt.setp(bp2[element], color=primary_text)

ax4.set_ylabel('Prediction Interval Width', fontsize=12, color=primary_text)
ax4.set_title('Uncertainty Range by Confidence', fontsize=13, color=primary_text, pad=10)
ax4.tick_params(colors=primary_text)
ax4.spines['bottom'].set_color(primary_text)
ax4.spines['left'].set_color(primary_text)
ax4.spines['top'].set_visible(False)
ax4.spines['right'].set_visible(False)

# 5. Sample count by tier (bar chart)
ax5 = plt.subplot(2, 3, 5)
ax5.set_facecolor(bg_color)

tier_counts = []
tier_labels_c = []
tier_colors_c = []

if n_high > 0:
    tier_counts.append(n_high)
    tier_labels_c.append('HIGH')
    tier_colors_c.append(success_color)
if n_medium > 0:
    tier_counts.append(n_medium)
    tier_labels_c.append('MEDIUM')
    tier_colors_c.append(highlight_color)
if n_low > 0:
    tier_counts.append(n_low)
    tier_labels_c.append('LOW')
    tier_colors_c.append(warning_color)

if tier_counts:
    bars = ax5.bar(tier_labels_c, tier_counts, color=tier_colors_c, alpha=0.8, edgecolor=primary_text, linewidth=1.5)
    for bar, count in zip(bars, tier_counts):
        height = bar.get_height()
        ax5.text(bar.get_x() + bar.get_width()/2., height,
                f'{count}\n({count/197*100:.1f}%)',
                ha='center', va='bottom', color=primary_text, fontsize=11, fontweight='bold')

ax5.set_ylabel('Number of Samples', fontsize=12, color=primary_text)
ax5.set_title('Sample Distribution Across Tiers', fontsize=13, color=primary_text, pad=10)
ax5.tick_params(colors=primary_text)
ax5.spines['bottom'].set_color(primary_text)
ax5.spines['left'].set_color(primary_text)
ax5.spines['top'].set_visible(False)
ax5.spines['right'].set_visible(False)

# 6. Agreement score distribution (all samples)
ax6 = plt.subplot(2, 3, 6)
ax6.set_facecolor(bg_color)

ax6.hist(all_agreement_scores, bins=30, color=zerve_colors[0], alpha=0.8, edgecolor=primary_text, linewidth=0.5)
ax6.axvline(0.9, color=success_color, linestyle='--', linewidth=2, label='HIGH threshold (0.9)')
ax6.axvline(0.7, color=warning_color, linestyle='--', linewidth=2, label='MEDIUM threshold (0.7)')

ax6.set_xlabel('Model Agreement Score', fontsize=12, color=primary_text)
ax6.set_ylabel('Frequency', fontsize=12, color=primary_text)
ax6.set_title('Overall Agreement Score Distribution', fontsize=13, color=primary_text, pad=10)
ax6.tick_params(colors=primary_text)
ax6.legend(facecolor=bg_color, edgecolor=primary_text, labelcolor=primary_text, fontsize=9)
ax6.spines['bottom'].set_color(primary_text)
ax6.spines['left'].set_color(primary_text)
ax6.spines['top'].set_visible(False)
ax6.spines['right'].set_visible(False)

plt.tight_layout()

print("✓ Confidence distribution visualizations created successfully!")
print(f"\nVisualization includes:")
print(f"  - Prediction histograms by tier")
print(f"  - Prediction range box plots")
print(f"  - Model disagreement distributions")
print(f"  - Uncertainty interval widths")
print(f"  - Sample counts by tier")
print(f"  - Overall agreement score distribution")
