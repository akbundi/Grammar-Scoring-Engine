import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

print("=== FINAL MODEL COMPARISON & SUMMARY ===\n")

# Compile all model results
model_results = {
    'Model': ['Linear Regression', 'Ridge (α=100)', 'Random Forest', 'Gradient Boosting'],
    'CV RMSE': [
        cv_rmse_lr.mean(),
        best_cv_rmse,
        cv_rmse_rf.mean(),
        cv_rmse_gb.mean()
    ],
    'CV Std': [
        cv_rmse_lr.std(),
        ridge_cv_results[best_alpha]['std'],
        cv_rmse_rf.std(),
        cv_rmse_gb.std()
    ],
    'Train RMSE': [
        train_rmse_lr,
        train_rmse_ridge,
        train_rmse_rf,
        train_rmse_gb
    ],
    'Correlation': [
        correlation_lr,
        correlation_ridge,
        correlation_rf,
        correlation_gb
    ],
    'Train R²': [
        train_r2_lr,
        train_r2_ridge,
        train_r2_rf,
        train_r2_gb
    ]
}

results_df = pd.DataFrame(model_results)

print("=" * 85)
print(results_df.to_string(index=False))
print("=" * 85)

# Identify best model
best_model_idx = results_df['CV RMSE'].idxmin()
best_model_name = results_df.loc[best_model_idx, 'Model']
best_model_cv_rmse = results_df.loc[best_model_idx, 'CV RMSE']
best_model_correlation = results_df.loc[best_model_idx, 'Correlation']

print(f"\n{'='*85}")
print(f"BEST MODEL: {best_model_name}")
print(f"  • CV RMSE: {best_model_cv_rmse:.4f}")
print(f"  • Correlation: {best_model_correlation:.4f}")
print(f"{'='*85}")

# Success criteria check
print("\n=== SUCCESS CRITERIA EVALUATION ===")
print(f"✓ RMSE < 0.8: {'PASSED' if best_model_cv_rmse < 0.8 else 'FAILED'} (achieved: {best_model_cv_rmse:.4f})")
print(f"✓ Correlation > 0.7: {'PASSED' if best_model_correlation > 0.7 else 'FAILED'} (achieved: {best_model_correlation:.4f})")

if best_model_cv_rmse < 0.8 and best_model_correlation > 0.7:
    print("\n🎉 SUCCESS: Both criteria met!")
else:
    print("\n⚠ PARTIAL SUCCESS: Some criteria not met")

# Comprehensive visualization
final_summary_viz = plt.figure(figsize=(16, 5))

# Plot 1: CV RMSE Comparison
plt.subplot(1, 3, 1)
model_names = results_df['Model']
cv_rmses_all = results_df['CV RMSE']
colors_all = ['#A1C9F4', '#FFB482', '#8DE5A1', '#FF9F9B']

bars_final = plt.bar(range(len(model_names)), cv_rmses_all, color=colors_all, 
                     alpha=0.8, edgecolor='#fbfbff', linewidth=1.5)
plt.axhline(y=0.8, color='#f04438', linestyle='--', linewidth=2, label='Target (0.8)')
plt.xticks(range(len(model_names)), ['Linear', 'Ridge', 'RF', 'GradBoost'], 
           rotation=0, fontsize=10, color='#fbfbff')
plt.ylabel('Cross-Validation RMSE', fontsize=11, color='#fbfbff')
plt.title('Model Performance: CV RMSE', fontsize=12, color='#fbfbff', pad=15)
plt.legend(facecolor='#1D1D20', edgecolor='#909094', labelcolor='#fbfbff')
plt.grid(alpha=0.2, axis='y')

for i, (bar, val) in enumerate(zip(bars_final, cv_rmses_all)):
    plt.text(i, val + 0.02, f'{val:.3f}', ha='center', va='bottom', 
             color='#fbfbff', fontsize=9)

# Plot 2: Correlation Comparison
plt.subplot(1, 3, 2)
correlations_all = results_df['Correlation']
bars_corr = plt.bar(range(len(model_names)), correlations_all, color=colors_all,
                    alpha=0.8, edgecolor='#fbfbff', linewidth=1.5)
plt.axhline(y=0.7, color='#17b26a', linestyle='--', linewidth=2, label='Target (0.7)')
plt.xticks(range(len(model_names)), ['Linear', 'Ridge', 'RF', 'GradBoost'],
           rotation=0, fontsize=10, color='#fbfbff')
plt.ylabel('Correlation (Pred vs Actual)', fontsize=11, color='#fbfbff')
plt.title('Model Performance: Correlation', fontsize=12, color='#fbfbff', pad=15)
plt.legend(facecolor='#1D1D20', edgecolor='#909094', labelcolor='#fbfbff')
plt.grid(alpha=0.2, axis='y')
plt.ylim([0, 1.0])

for i, (bar, val) in enumerate(zip(bars_corr, correlations_all)):
    plt.text(i, val + 0.02, f'{val:.3f}', ha='center', va='bottom',
             color='#fbfbff', fontsize=9)

# Plot 3: Training vs Validation Performance
plt.subplot(1, 3, 3)
train_rmses = results_df['Train RMSE']
x_pos = np.arange(len(model_names))
width = 0.35

bars1 = plt.bar(x_pos - width/2, cv_rmses_all, width, label='CV RMSE',
                color='#A1C9F4', alpha=0.8, edgecolor='#fbfbff')
bars2 = plt.bar(x_pos + width/2, train_rmses, width, label='Train RMSE',
                color='#FFB482', alpha=0.8, edgecolor='#fbfbff')

plt.xticks(x_pos, ['Linear', 'Ridge', 'RF', 'GradBoost'],
           rotation=0, fontsize=10, color='#fbfbff')
plt.ylabel('RMSE', fontsize=11, color='#fbfbff')
plt.title('Train vs Validation RMSE', fontsize=12, color='#fbfbff', pad=15)
plt.legend(facecolor='#1D1D20', edgecolor='#909094', labelcolor='#fbfbff')
plt.grid(alpha=0.2, axis='y')

plt.tight_layout()

print("\n=== FEATURE EXTRACTION SUMMARY ===")
print(f"✓ Total audio features extracted: {len(feature_cols)}")
print(f"✓ Training samples successfully processed: {len(train_features_df)} / {len(train_df)}")
print(f"✓ Test samples successfully processed: {len(test_features_df)} / {len(test_df)}")
print(f"✓ Feature types: Temporal, Spectral, Energy, Amplitude, Silence Detection")

print("\n=== MODELS TRAINED ===")
print("✓ Baseline: Linear Regression, Ridge Regression")
print("✓ Advanced: Random Forest, Gradient Boosting")
print("✓ Cross-validation: 5-fold CV on all models")
print("✓ Hyperparameter tuning: GridSearchCV for advanced models")

print("\n✓ All models successfully trained and evaluated!")
