import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import binned_statistic
import warnings
warnings.filterwarnings('ignore')

# Zerve design system colors
bg_color = '#1D1D20'
primary_text = '#fbfbff'
zerve_colors = ['#A1C9F4', '#FFB482', '#8DE5A1', '#FF9F9B', '#D0BBFF', '#1F77B4', '#9467BD']
highlight_color = '#ffd400'
success_color = '#17b26a'
warning_color = '#f04438'

print("=== CREATING CALIBRATION VISUALIZATIONS ===\n")

# Create comprehensive calibration figure
calibration_fig = plt.figure(figsize=(18, 12))
calibration_fig.patch.set_facecolor(bg_color)

# 1. Confidence vs Absolute Error Scatter Plot
ax1 = plt.subplot(2, 3, 1)
ax1.set_facecolor(bg_color)
scatter = ax1.scatter(train_model_agreement, actual_errors_voting, 
                     c=actual_errors_voting, cmap='RdYlGn_r', 
                     alpha=0.6, s=50, edgecolors=primary_text, linewidth=0.5)
ax1.set_xlabel('Model Agreement (Confidence)', fontsize=11, color=primary_text)
ax1.set_ylabel('Absolute Error (MOS)', fontsize=11, color=primary_text)
ax1.set_title('Confidence vs Prediction Error', fontsize=12, color=primary_text, pad=10, fontweight='bold')
ax1.tick_params(colors=primary_text)
ax1.spines['bottom'].set_color(primary_text)
ax1.spines['left'].set_color(primary_text)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
cbar = plt.colorbar(scatter, ax=ax1)
cbar.set_label('Error Magnitude', color=primary_text)
cbar.ax.yaxis.set_tick_params(color=primary_text)
plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color=primary_text)

# Add correlation annotation
ax1.text(0.05, 0.95, f'r = {pearson_corr:.3f}\np = {pearson_p:.3e}', 
         transform=ax1.transAxes, fontsize=9, color=highlight_color,
         verticalalignment='top', bbox=dict(boxstyle='round', facecolor=bg_color, 
         edgecolor=highlight_color, alpha=0.8))

# 2. Calibration Curve - Binned Analysis
ax2 = plt.subplot(2, 3, 2)
ax2.set_facecolor(bg_color)

# Create confidence bins
n_bins = 10
bin_edges = np.linspace(train_model_agreement.min(), train_model_agreement.max(), n_bins + 1)
bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

# Calculate mean error per bin
binned_errors, _, _ = binned_statistic(train_model_agreement, actual_errors_voting, 
                                        statistic='mean', bins=bin_edges)
binned_counts, _, _ = binned_statistic(train_model_agreement, actual_errors_voting, 
                                        statistic='count', bins=bin_edges)

# Plot calibration curve
valid_bins = ~np.isnan(binned_errors)
ax2.plot(bin_centers[valid_bins], binned_errors[valid_bins], 
        marker='o', linewidth=2.5, markersize=8, color=zerve_colors[0], 
        markeredgecolor=primary_text, markeredgewidth=1.5)
ax2.set_xlabel('Model Agreement (Confidence)', fontsize=11, color=primary_text)
ax2.set_ylabel('Mean Absolute Error', fontsize=11, color=primary_text)
ax2.set_title('Calibration Curve: Confidence vs Error', fontsize=12, color=primary_text, pad=10, fontweight='bold')
ax2.tick_params(colors=primary_text)
ax2.spines['bottom'].set_color(primary_text)
ax2.spines['left'].set_color(primary_text)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)

# Add ideal line
ideal_x = np.linspace(train_model_agreement.min(), train_model_agreement.max(), 100)
ideal_y = np.linspace(binned_errors[valid_bins].max(), binned_errors[valid_bins].min(), 100)
ax2.plot(ideal_x, ideal_y, '--', color=success_color, alpha=0.5, linewidth=2, label='Ideal')
ax2.legend(facecolor=bg_color, edgecolor=primary_text, labelcolor=primary_text)

# 3. Error Distribution by Confidence Bucket
ax3 = plt.subplot(2, 3, 3)
ax3.set_facecolor(bg_color)

# Create violin plot data by confidence level
conf_bins = [train_model_agreement > 0.95, 
             (train_model_agreement >= 0.99) & (train_model_agreement <= 0.95),
             train_model_agreement < 0.99]
conf_labels = ['Very High\n(>0.95)', 'High\n(0.99-0.95)', 'Medium\n(<0.99)']
conf_colors = [success_color, zerve_colors[0], warning_color]

positions = [1, 2, 3]
data_to_plot = [actual_errors_voting[mask] for mask in conf_bins if mask.sum() > 0]
valid_labels = [label for mask, label in zip(conf_bins, conf_labels) if mask.sum() > 0]
valid_colors = [color for mask, color in zip(conf_bins, conf_colors) if mask.sum() > 0]
valid_positions = positions[:len(data_to_plot)]

parts = ax3.violinplot(data_to_plot, positions=valid_positions, showmeans=True, showmedians=True)
for pc, color in zip(parts['bodies'], valid_colors):
    pc.set_facecolor(color)
    pc.set_alpha(0.7)
    pc.set_edgecolor(primary_text)

for partname in ('cbars', 'cmins', 'cmaxes', 'cmedians', 'cmeans'):
    if partname in parts:
        parts[partname].set_edgecolor(primary_text)
        parts[partname].set_linewidth(1.5)

ax3.set_xticks(valid_positions)
ax3.set_xticklabels(valid_labels, fontsize=9, color=primary_text)
ax3.set_ylabel('Absolute Error (MOS)', fontsize=11, color=primary_text)
ax3.set_title('Error Distribution by Confidence', fontsize=12, color=primary_text, pad=10, fontweight='bold')
ax3.tick_params(colors=primary_text)
ax3.spines['bottom'].set_color(primary_text)
ax3.spines['left'].set_color(primary_text)
ax3.spines['top'].set_visible(False)
ax3.spines['right'].set_visible(False)

# 4. Prediction Interval Coverage Analysis
ax4 = plt.subplot(2, 3, 4)
ax4.set_facecolor(bg_color)

# Sort by prediction value for better visualization
sort_idx = np.argsort(voting_cv_preds)
sorted_preds = voting_cv_preds[sort_idx]
sorted_actuals = ensemble_y_train[sort_idx]
sorted_lower = train_interval_lower[sort_idx]
sorted_upper = train_interval_upper[sort_idx]
sorted_captured = interval_captures[sort_idx]

# Sample for visualization (every 3rd point)
sample_every = 3
sample_indices = np.arange(0, len(sorted_preds), sample_every)

ax4.fill_between(sample_indices, sorted_lower[::sample_every], sorted_upper[::sample_every],
                 alpha=0.3, color=zerve_colors[4], label='95% Prediction Interval')
ax4.scatter(sample_indices, sorted_actuals[::sample_every], 
           c=[success_color if cap else warning_color for cap in sorted_captured[::sample_every]],
           s=40, alpha=0.8, edgecolors=primary_text, linewidth=0.5, label='Actual MOS')
ax4.plot(sample_indices, sorted_preds[::sample_every], color=zerve_colors[0], 
        linewidth=2, label='Predicted MOS', alpha=0.8)

ax4.set_xlabel('Sample Index (sorted by prediction)', fontsize=11, color=primary_text)
ax4.set_ylabel('MOS Score', fontsize=11, color=primary_text)
ax4.set_title(f'Prediction Interval Coverage: {coverage_rate:.1f}%', 
             fontsize=12, color=primary_text, pad=10, fontweight='bold')
ax4.tick_params(colors=primary_text)
ax4.spines['bottom'].set_color(primary_text)
ax4.spines['left'].set_color(primary_text)
ax4.spines['top'].set_visible(False)
ax4.spines['right'].set_visible(False)
ax4.legend(facecolor=bg_color, edgecolor=primary_text, labelcolor=primary_text, fontsize=8)

# 5. Residual Analysis by Confidence
ax5 = plt.subplot(2, 3, 5)
ax5.set_facecolor(bg_color)

residuals_cv = ensemble_y_train - voting_cv_preds
ax5.scatter(train_model_agreement, residuals_cv, 
           c=np.abs(residuals_cv), cmap='coolwarm', 
           alpha=0.6, s=50, edgecolors=primary_text, linewidth=0.5)
ax5.axhline(y=0, color=success_color, linestyle='--', linewidth=2, alpha=0.7)
ax5.set_xlabel('Model Agreement (Confidence)', fontsize=11, color=primary_text)
ax5.set_ylabel('Residual (Actual - Predicted)', fontsize=11, color=primary_text)
ax5.set_title('Residuals vs Confidence', fontsize=12, color=primary_text, pad=10, fontweight='bold')
ax5.tick_params(colors=primary_text)
ax5.spines['bottom'].set_color(primary_text)
ax5.spines['left'].set_color(primary_text)
ax5.spines['top'].set_visible(False)
ax5.spines['right'].set_visible(False)

# 6. Summary Statistics Table
ax6 = plt.subplot(2, 3, 6)
ax6.axis('off')

summary_text = f"""CALIBRATION SUMMARY

Correlation Analysis:
  • Pearson r: {pearson_corr:.4f} (p={pearson_p:.3e})
  • Spearman ρ: {spearman_corr:.4f}
  • Interpretation: {"✓ Well-calibrated" if pearson_corr < -0.1 else "⚠ Needs improvement"}

Error by Confidence Level:
  • High (>0.9): {high_conf_errors.mean():.3f} ± {high_conf_errors.std():.3f} MOS
  • All samples: {actual_errors_voting.mean():.3f} ± {actual_errors_voting.std():.3f} MOS

Accuracy (within ±0.5 MOS):
  • High confidence: {within_05_high:.1f}%
  • Overall: {(np.sum(actual_errors_voting < 0.5) / len(actual_errors_voting) * 100):.1f}%

Interval Coverage:
  • Actual: {coverage_rate:.1f}%
  • Target: 95.0%
  • Status: {"✓ Well-calibrated" if 90 <= coverage_rate <= 98 else "⚠ Needs adjustment"}

Interval Width:
  • Mean: {train_interval_width.mean():.3f} MOS
  • High conf: {train_interval_width[confidence_high_mask].mean():.3f} MOS
  • Correlation with confidence: {pearson_width_corr:.3f}
"""

ax6.text(0.1, 0.95, summary_text, transform=ax6.transAxes, 
        fontsize=9.5, color=primary_text, verticalalignment='top',
        fontfamily='monospace',
        bbox=dict(boxstyle='round', facecolor=bg_color, 
                 edgecolor=primary_text, alpha=0.8, linewidth=1.5))

plt.tight_layout()
print("✓ Created comprehensive calibration visualizations")
print(f"  - 6 diagnostic plots showing confidence-error relationships")
print(f"  - Correlation: {pearson_corr:.4f} (negative = good calibration)")
print(f"  - Interval coverage: {coverage_rate:.1f}% (target: 95%)")
