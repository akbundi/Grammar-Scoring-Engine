import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

print("=== CONFIDENCE ANALYSIS VISUALIZATIONS ===\n")

# Create comprehensive visualizations of confidence and uncertainty
confidence_vis_fig = plt.figure(figsize=(18, 12))

# Set style
plt.rcParams['figure.facecolor'] = '#1D1D20'
plt.rcParams['axes.facecolor'] = '#1D1D20'
plt.rcParams['axes.edgecolor'] = '#909094'
plt.rcParams['xtick.color'] = '#fbfbff'
plt.rcParams['ytick.color'] = '#fbfbff'
plt.rcParams['text.color'] = '#fbfbff'

# Plot 1: Confidence Distribution (Model Agreement)
plt.subplot(3, 3, 1)
plt.hist(all_agreement_scores, bins=30, color='#A1C9F4', alpha=0.8, edgecolor='#fbfbff', linewidth=1)
plt.axvline(all_agreement_scores.mean(), color='#ffd400', linestyle='--', linewidth=2, 
            label=f'Mean: {all_agreement_scores.mean():.3f}')
plt.xlabel('Model Agreement Score', fontsize=10, color='#fbfbff')
plt.ylabel('Frequency', fontsize=10, color='#fbfbff')
plt.title('Distribution of Model Agreement', fontsize=11, color='#fbfbff', pad=10)
plt.legend(facecolor='#1D1D20', edgecolor='#909094', labelcolor='#fbfbff', fontsize=9)
plt.grid(alpha=0.2, axis='y')

# Plot 2: Prediction Interval Width Distribution
plt.subplot(3, 3, 2)
plt.hist(all_interval_width, bins=30, color='#8DE5A1', alpha=0.8, edgecolor='#fbfbff', linewidth=1)
plt.axvline(all_interval_width.mean(), color='#ffd400', linestyle='--', linewidth=2,
            label=f'Mean: {all_interval_width.mean():.3f}')
plt.xlabel('Prediction Interval Width', fontsize=10, color='#fbfbff')
plt.ylabel('Frequency', fontsize=10, color='#fbfbff')
plt.title('Distribution of Prediction Uncertainty', fontsize=11, color='#fbfbff', pad=10)
plt.legend(facecolor='#1D1D20', edgecolor='#909094', labelcolor='#fbfbff', fontsize=9)
plt.grid(alpha=0.2, axis='y')

# Plot 3: Prediction Std Distribution
plt.subplot(3, 3, 3)
plt.hist(all_confidence_std, bins=30, color='#FF9F9B', alpha=0.8, edgecolor='#fbfbff', linewidth=1)
plt.axvline(all_confidence_std.mean(), color='#ffd400', linestyle='--', linewidth=2,
            label=f'Mean: {all_confidence_std.mean():.3f}')
plt.xlabel('Prediction Std Dev', fontsize=10, color='#fbfbff')
plt.ylabel('Frequency', fontsize=10, color='#fbfbff')
plt.title('Distribution of Model Disagreement', fontsize=11, color='#fbfbff', pad=10)
plt.legend(facecolor='#1D1D20', edgecolor='#909094', labelcolor='#fbfbff', fontsize=9)
plt.grid(alpha=0.2, axis='y')

# Plot 4: Predictions vs Agreement Score
plt.subplot(3, 3, 4)
scatter1 = plt.scatter(all_predictions_voting, all_agreement_scores, 
                      c=all_interval_width, cmap='plasma', alpha=0.6, s=40, edgecolor='none')
cbar1 = plt.colorbar(scatter1, label='Interval Width')
cbar1.set_label('Interval Width', color='#fbfbff')
cbar1.ax.yaxis.set_tick_params(color='#fbfbff')
plt.setp(plt.getp(cbar1.ax.axes, 'yticklabels'), color='#fbfbff')
plt.xlabel('Predicted MOS', fontsize=10, color='#fbfbff')
plt.ylabel('Model Agreement', fontsize=10, color='#fbfbff')
plt.title('Predictions vs Confidence', fontsize=11, color='#fbfbff', pad=10)
plt.grid(alpha=0.2)

# Plot 5: Prediction with Error Bars (sample of high/low confidence)
plt.subplot(3, 3, 5)
# Select 30 samples across confidence spectrum
conf_sorted_idx = np.argsort(all_agreement_scores)
sample_idx = np.concatenate([conf_sorted_idx[:10], conf_sorted_idx[-10:], 
                             conf_sorted_idx[len(conf_sorted_idx)//2-5:len(conf_sorted_idx)//2+5]])
sample_preds = all_predictions_voting[sample_idx]
sample_lower = all_interval_lower[sample_idx]
sample_upper = all_interval_upper[sample_idx]
sample_agreement = all_agreement_scores[sample_idx]

# Color by agreement
colors_sample = ['#17b26a' if a > 0.9 else '#ffd400' if a > 0.7 else '#f04438' for a in sample_agreement]

x_pos_sample = np.arange(len(sample_preds))
plt.errorbar(x_pos_sample, sample_preds, 
             yerr=[sample_preds - sample_lower, sample_upper - sample_preds],
             fmt='o', markersize=5, capsize=3, capthick=1.5, alpha=0.7, 
             ecolor='#909094', markerfacecolor='#A1C9F4', markeredgecolor='#fbfbff')
plt.axhline(y=3.0, color='#909094', linestyle=':', alpha=0.5)
plt.xlabel('Sample Index (sorted by confidence)', fontsize=10, color='#fbfbff')
plt.ylabel('Predicted MOS', fontsize=10, color='#fbfbff')
plt.title('Prediction Intervals by Confidence Level', fontsize=11, color='#fbfbff', pad=10)
plt.ylim(1.0, 5.0)
plt.grid(alpha=0.2)

# Plot 6: Agreement vs Interval Width
plt.subplot(3, 3, 6)
plt.scatter(all_agreement_scores, all_interval_width, alpha=0.5, color='#D0BBFF', s=30, edgecolor='none')
plt.xlabel('Model Agreement', fontsize=10, color='#fbfbff')
plt.ylabel('Prediction Interval Width', fontsize=10, color='#fbfbff')
plt.title('Confidence vs Uncertainty', fontsize=11, color='#fbfbff', pad=10)
plt.grid(alpha=0.2)

# Plot 7: Model Predictions Comparison
plt.subplot(3, 3, 7)
plt.scatter(all_ridge_preds, all_rf_preds, alpha=0.4, s=20, color='#A1C9F4', label='Ridge vs RF', edgecolor='none')
plt.scatter(all_ridge_preds, all_gb_preds, alpha=0.4, s=20, color='#FFB482', label='Ridge vs GB', edgecolor='none')
plt.plot([1, 5], [1, 5], 'r--', lw=2, color='#ffd400', alpha=0.5)
plt.xlabel('Ridge Predictions', fontsize=10, color='#fbfbff')
plt.ylabel('RF/GB Predictions', fontsize=10, color='#fbfbff')
plt.title('Model Prediction Agreement', fontsize=11, color='#fbfbff', pad=10)
plt.legend(facecolor='#1D1D20', edgecolor='#909094', labelcolor='#fbfbff', fontsize=8)
plt.grid(alpha=0.2)

# Plot 8: Confidence Categories
plt.subplot(3, 3, 8)
high_conf = np.sum(all_agreement_scores > 0.9)
medium_conf = np.sum((all_agreement_scores >= 0.7) & (all_agreement_scores <= 0.9))
low_conf = np.sum(all_agreement_scores < 0.7)

categories = ['High\n(>0.9)', 'Medium\n(0.7-0.9)', 'Low\n(<0.7)']
counts = [high_conf, medium_conf, low_conf]
colors_cat = ['#17b26a', '#ffd400', '#f04438']

bars_cat = plt.bar(categories, counts, color=colors_cat, alpha=0.8, edgecolor='#fbfbff', linewidth=1.5)
plt.ylabel('Number of Samples', fontsize=10, color='#fbfbff')
plt.title('Confidence Level Distribution', fontsize=11, color='#fbfbff', pad=10)
for bar_cat, count in zip(bars_cat, counts):
    plt.text(bar_cat.get_x() + bar_cat.get_width()/2, count + 2, str(count),
             ha='center', va='bottom', color='#fbfbff', fontsize=10, fontweight='bold')
plt.grid(alpha=0.2, axis='y')

# Plot 9: Prediction Distribution with Confidence Bands
plt.subplot(3, 3, 9)
sorted_pred_idx = np.argsort(all_predictions_voting)
sorted_preds = all_predictions_voting[sorted_pred_idx]
sorted_lower = all_interval_lower[sorted_pred_idx]
sorted_upper = all_interval_upper[sorted_pred_idx]

x_axis = np.arange(len(sorted_preds))
plt.plot(x_axis, sorted_preds, color='#A1C9F4', linewidth=2, label='Prediction')
plt.fill_between(x_axis, sorted_lower, sorted_upper, color='#8DE5A1', alpha=0.3, label='95% Interval')
plt.axhline(y=ensemble_y_train.mean(), color='#ffd400', linestyle='--', linewidth=2, 
            label=f'Train Mean: {ensemble_y_train.mean():.2f}')
plt.xlabel('Sample Index (sorted by prediction)', fontsize=10, color='#fbfbff')
plt.ylabel('MOS Score', fontsize=10, color='#fbfbff')
plt.title('Sorted Predictions with Intervals', fontsize=11, color='#fbfbff', pad=10)
plt.legend(facecolor='#1D1D20', edgecolor='#909094', labelcolor='#fbfbff', fontsize=8)
plt.ylim(1.0, 5.0)
plt.grid(alpha=0.2)

plt.tight_layout()

print("✓ Confidence visualizations created")
print("\n=== KEY INSIGHTS ===")
print(f"• {high_conf} samples have high confidence (agreement > 0.9)")
print(f"• {medium_conf} samples have medium confidence (0.7-0.9)")
print(f"• {low_conf} samples have low confidence (< 0.7)")
print(f"• Mean prediction interval width: {all_interval_width.mean():.3f} MOS points")
print(f"• Most confident prediction: Agreement = {all_agreement_scores.max():.3f}")
print(f"• Least confident prediction: Agreement = {all_agreement_scores.min():.3f}")
