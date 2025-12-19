import matplotlib.pyplot as plt
import numpy as np

print("=== CREATING EVALUATION VISUALIZATIONS ===\n")

# Set Zerve styling
plt.rcParams['figure.facecolor'] = '#1D1D20'
plt.rcParams['axes.facecolor'] = '#1D1D20'
plt.rcParams['axes.edgecolor'] = '#909094'
plt.rcParams['text.color'] = '#fbfbff'
plt.rcParams['axes.labelcolor'] = '#fbfbff'
plt.rcParams['xtick.color'] = '#fbfbff'
plt.rcParams['ytick.color'] = '#fbfbff'
plt.rcParams['grid.color'] = '#909094'

# 1. PREDICTED VS ACTUAL SCATTER PLOT
predicted_vs_actual_fig = plt.figure(figsize=(10, 8))

plt.scatter(y_val_eval, val_predictions, alpha=0.6, color='#A1C9F4', 
           s=80, edgecolor='#fbfbff', linewidth=0.5, label='Predictions')

# Perfect prediction line
min_val = min(y_val_eval.min(), val_predictions.min())
max_val = max(y_val_eval.max(), val_predictions.max())
plt.plot([min_val, max_val], [min_val, max_val], '--', 
         color='#ffd400', linewidth=2.5, label='Perfect Prediction')

plt.xlabel('Actual MOS Score', fontsize=13, color='#fbfbff', fontweight='bold')
plt.ylabel('Predicted MOS Score', fontsize=13, color='#fbfbff', fontweight='bold')
plt.title(f'Predicted vs Actual MOS Scores\nRidge Regression (α=100)', 
         fontsize=14, color='#fbfbff', fontweight='bold', pad=20)

# Add metrics text
metrics_text = f'RMSE: {val_rmse:.3f}\nMAE: {val_mae:.3f}\nR²: {val_r2:.3f}\nPearson r: {val_pearson_r:.3f}'
plt.text(0.05, 0.95, metrics_text, transform=plt.gca().transAxes,
        fontsize=11, verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='#1D1D20', 
                 edgecolor='#909094', alpha=0.9),
        color='#fbfbff')

plt.legend(loc='lower right', facecolor='#1D1D20', 
          edgecolor='#909094', labelcolor='#fbfbff', fontsize=11)
plt.grid(alpha=0.3)
plt.tight_layout()

print("✓ Created: Predicted vs Actual scatter plot")

# 2. RESIDUAL PLOT
residual_plot_fig = plt.figure(figsize=(10, 6))

plt.scatter(val_predictions, val_residuals, alpha=0.6, color='#FFB482',
           s=80, edgecolor='#fbfbff', linewidth=0.5)
plt.axhline(y=0, color='#ffd400', linestyle='--', linewidth=2.5, label='Zero Residual')

plt.xlabel('Predicted MOS Score', fontsize=13, color='#fbfbff', fontweight='bold')
plt.ylabel('Residual (Actual - Predicted)', fontsize=13, color='#fbfbff', fontweight='bold')
plt.title('Residual Plot: Model Error Distribution', 
         fontsize=14, color='#fbfbff', fontweight='bold', pad=20)

# Add statistics
residual_stats = f'Mean: {np.mean(val_residuals):.3f}\nStd: {np.std(val_residuals):.3f}'
plt.text(0.05, 0.95, residual_stats, transform=plt.gca().transAxes,
        fontsize=11, verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='#1D1D20',
                 edgecolor='#909094', alpha=0.9),
        color='#fbfbff')

plt.legend(facecolor='#1D1D20', edgecolor='#909094', 
          labelcolor='#fbfbff', fontsize=11)
plt.grid(alpha=0.3)
plt.tight_layout()

print("✓ Created: Residual plot")

# 3. SCORE DISTRIBUTIONS
score_distributions_fig = plt.figure(figsize=(14, 6))

# Actual scores distribution
plt.subplot(1, 2, 1)
plt.hist(y_val_eval, bins=20, color='#8DE5A1', alpha=0.8, 
        edgecolor='#fbfbff', linewidth=1.5)
plt.xlabel('MOS Score', fontsize=12, color='#fbfbff', fontweight='bold')
plt.ylabel('Frequency', fontsize=12, color='#fbfbff', fontweight='bold')
plt.title('Distribution of Actual Scores\n(Validation Set)', 
         fontsize=13, color='#fbfbff', fontweight='bold', pad=15)
plt.grid(alpha=0.3, axis='y')

stats_text = f'Mean: {np.mean(y_val_eval):.2f}\nStd: {np.std(y_val_eval):.2f}\nMin: {np.min(y_val_eval):.2f}\nMax: {np.max(y_val_eval):.2f}'
plt.text(0.98, 0.98, stats_text, transform=plt.gca().transAxes,
        fontsize=10, verticalalignment='top', horizontalalignment='right',
        bbox=dict(boxstyle='round', facecolor='#1D1D20',
                 edgecolor='#909094', alpha=0.9),
        color='#fbfbff')

# Predicted scores distribution  
plt.subplot(1, 2, 2)
plt.hist(all_test_predictions, bins=20, color='#D0BBFF', alpha=0.8,
        edgecolor='#fbfbff', linewidth=1.5)
plt.xlabel('MOS Score', fontsize=12, color='#fbfbff', fontweight='bold')
plt.ylabel('Frequency', fontsize=12, color='#fbfbff', fontweight='bold')
plt.title('Distribution of Predicted Scores\n(Test Set - 197 samples)', 
         fontsize=13, color='#fbfbff', fontweight='bold', pad=15)
plt.grid(alpha=0.3, axis='y')

test_stats_text = f'Mean: {np.mean(all_test_predictions):.2f}\nStd: {np.std(all_test_predictions):.2f}\nMin: {np.min(all_test_predictions):.2f}\nMax: {np.max(all_test_predictions):.2f}'
plt.text(0.98, 0.98, test_stats_text, transform=plt.gca().transAxes,
        fontsize=10, verticalalignment='top', horizontalalignment='right',
        bbox=dict(boxstyle='round', facecolor='#1D1D20',
                 edgecolor='#909094', alpha=0.9),
        color='#fbfbff')

plt.tight_layout()

print("✓ Created: Score distribution histograms")

print("\n=== VISUALIZATION SUMMARY ===")
print("✓ 3 comprehensive visualizations created:")
print("  1. Predicted vs Actual scatter plot with metrics")
print("  2. Residual plot showing error distribution")
print("  3. Score distributions (validation actual vs test predicted)")
