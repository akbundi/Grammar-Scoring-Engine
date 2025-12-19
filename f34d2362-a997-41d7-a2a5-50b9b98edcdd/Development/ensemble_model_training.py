import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score, KFold
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import StackingRegressor
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

print("=== ENSEMBLE MODEL CREATION ===\n")
print("Creating ensemble combining Ridge, Random Forest, and Gradient Boosting...\n")

# Prepare data (same as individual models)
ensemble_X_train = X_train_scaled
ensemble_y_train = y_train

print(f"✓ Training data: {ensemble_X_train.shape[0]} samples, {ensemble_X_train.shape[1]} features")
print(f"✓ Target range: [{ensemble_y_train.min():.2f}, {ensemble_y_train.max():.2f}]")

# 5-fold cross-validation
ensemble_kfold = KFold(n_splits=5, shuffle=True, random_state=42)

# ====================
# APPROACH 1: WEIGHTED AVERAGING
# ====================
print("\n=== APPROACH 1: WEIGHTED AVERAGING ===")
print("Testing different weight combinations for Ridge, RF, and GB...")

# Get predictions from each model using cross-validation
best_ridge.fit(ensemble_X_train, ensemble_y_train)
best_rf.fit(ensemble_X_train, ensemble_y_train)
best_gb.fit(ensemble_X_train, ensemble_y_train)

ridge_preds = best_ridge.predict(ensemble_X_train)
rf_preds = best_rf.predict(ensemble_X_train)
gb_preds = best_gb.predict(ensemble_X_train)

# Test different weight combinations
weight_combinations = [
    (0.33, 0.33, 0.34),  # Equal weights
    (0.4, 0.4, 0.2),     # More weight on Ridge & RF
    (0.3, 0.5, 0.2),     # Most weight on RF (best individual model)
    (0.25, 0.5, 0.25),   # Strong RF focus
    (0.2, 0.6, 0.2),     # Very strong RF focus
    (0.5, 0.3, 0.2),     # More weight on Ridge
]

best_weights = None
best_weighted_cv_rmse = float('inf')
weighted_results = []

for w1, w2, w3 in weight_combinations:
    # Create weighted ensemble predictions
    weighted_preds = w1 * ridge_preds + w2 * rf_preds + w3 * gb_preds
    
    # Calculate cross-validation score
    # For proper CV, we need to evaluate on each fold
    fold_rmses = []
    for train_idx, val_idx in ensemble_kfold.split(ensemble_X_train):
        X_fold_train, X_fold_val = ensemble_X_train[train_idx], ensemble_X_train[val_idx]
        y_fold_train, y_fold_val = ensemble_y_train[train_idx], ensemble_y_train[val_idx]
        
        # Train models on fold
        best_ridge.fit(X_fold_train, y_fold_train)
        best_rf.fit(X_fold_train, y_fold_train)
        best_gb.fit(X_fold_train, y_fold_train)
        
        # Get predictions on validation fold
        ridge_val = best_ridge.predict(X_fold_val)
        rf_val = best_rf.predict(X_fold_val)
        gb_val = best_gb.predict(X_fold_val)
        
        # Weighted ensemble
        ensemble_val = w1 * ridge_val + w2 * rf_val + w3 * gb_val
        
        # Calculate RMSE
        fold_rmse = np.sqrt(mean_squared_error(y_fold_val, ensemble_val))
        fold_rmses.append(fold_rmse)
    
    avg_cv_rmse = np.mean(fold_rmses)
    weighted_results.append({
        'weights': f"({w1:.2f}, {w2:.2f}, {w3:.2f})",
        'cv_rmse': avg_cv_rmse
    })
    
    print(f"Weights (Ridge, RF, GB): ({w1:.2f}, {w2:.2f}, {w3:.2f}) → CV RMSE: {avg_cv_rmse:.4f}")
    
    if avg_cv_rmse < best_weighted_cv_rmse:
        best_weighted_cv_rmse = avg_cv_rmse
        best_weights = (w1, w2, w3)

print(f"\n✓ Best weights: Ridge={best_weights[0]:.2f}, RF={best_weights[1]:.2f}, GB={best_weights[2]:.2f}")
print(f"✓ Best weighted CV RMSE: {best_weighted_cv_rmse:.4f}")

# Train final weighted ensemble with best weights
best_ridge.fit(ensemble_X_train, ensemble_y_train)
best_rf.fit(ensemble_X_train, ensemble_y_train)
best_gb.fit(ensemble_X_train, ensemble_y_train)

weighted_ensemble_preds = (best_weights[0] * best_ridge.predict(ensemble_X_train) + 
                           best_weights[1] * best_rf.predict(ensemble_X_train) + 
                           best_weights[2] * best_gb.predict(ensemble_X_train))

weighted_train_rmse = np.sqrt(mean_squared_error(ensemble_y_train, weighted_ensemble_preds))
weighted_train_r2 = r2_score(ensemble_y_train, weighted_ensemble_preds)
weighted_correlation = np.corrcoef(ensemble_y_train, weighted_ensemble_preds)[0, 1]

print(f"Training RMSE: {weighted_train_rmse:.4f}")
print(f"Training R²: {weighted_train_r2:.4f}")
print(f"Correlation: {weighted_correlation:.4f}")

# ====================
# APPROACH 2: STACKING ENSEMBLE
# ====================
print("\n=== APPROACH 2: STACKING ENSEMBLE ===")
print("Using Ridge as meta-learner to combine base model predictions...")

# Define stacking ensemble with Ridge as meta-learner
estimators = [
    ('ridge', best_ridge),
    ('rf', best_rf),
    ('gb', best_gb)
]

stacking_ensemble = StackingRegressor(
    estimators=estimators,
    final_estimator=Ridge(alpha=10.0),
    cv=5
)

# Train stacking ensemble
print("Training stacking ensemble with 5-fold internal CV...")
stacking_ensemble.fit(ensemble_X_train, ensemble_y_train)

# Evaluate with cross-validation
stacking_cv_scores = cross_val_score(stacking_ensemble, ensemble_X_train, ensemble_y_train,
                                     cv=ensemble_kfold, scoring='neg_mean_squared_error')
stacking_cv_rmse_array = np.sqrt(-stacking_cv_scores)
stacking_cv_rmse = stacking_cv_rmse_array.mean()

print(f"5-Fold CV RMSE: {stacking_cv_rmse_array}")
print(f"Mean CV RMSE: {stacking_cv_rmse:.4f} (+/- {stacking_cv_rmse_array.std():.4f})")

# Train and evaluate on full training set
stacking_ensemble.fit(ensemble_X_train, ensemble_y_train)
stacking_preds = stacking_ensemble.predict(ensemble_X_train)

stacking_train_rmse = np.sqrt(mean_squared_error(ensemble_y_train, stacking_preds))
stacking_train_r2 = r2_score(ensemble_y_train, stacking_preds)
stacking_correlation = np.corrcoef(ensemble_y_train, stacking_preds)[0, 1]

print(f"Training RMSE: {stacking_train_rmse:.4f}")
print(f"Training R²: {stacking_train_r2:.4f}")
print(f"Correlation: {stacking_correlation:.4f}")

# ====================
# COMPARISON: ENSEMBLE VS INDIVIDUAL MODELS
# ====================
print("\n=== ENSEMBLE MODEL COMPARISON ===")
print(f"{'Model':<30} {'CV RMSE':<12} {'Train RMSE':<12} {'Correlation':<12}")
print("-" * 66)
print(f"{'Ridge (α=100)':<30} {best_cv_rmse:<12.4f} {train_rmse_ridge:<12.4f} {correlation_ridge:<12.4f}")
print(f"{'Random Forest':<30} {cv_rmse_rf.mean():<12.4f} {train_rmse_rf:<12.4f} {correlation_rf:<12.4f}")
print(f"{'Gradient Boosting':<30} {cv_rmse_gb.mean():<12.4f} {train_rmse_gb:<12.4f} {correlation_gb:<12.4f}")
print(f"{'Weighted Ensemble':<30} {best_weighted_cv_rmse:<12.4f} {weighted_train_rmse:<12.4f} {weighted_correlation:<12.4f}")
print(f"{'Stacking Ensemble':<30} {stacking_cv_rmse:<12.4f} {stacking_train_rmse:<12.4f} {stacking_correlation:<12.4f}")

# Determine best ensemble
if best_weighted_cv_rmse < stacking_cv_rmse:
    best_ensemble_name = "Weighted Ensemble"
    best_ensemble_cv_rmse = best_weighted_cv_rmse
    best_ensemble_correlation = weighted_correlation
    best_ensemble_preds = weighted_ensemble_preds
    use_stacking = False
else:
    best_ensemble_name = "Stacking Ensemble"
    best_ensemble_cv_rmse = stacking_cv_rmse
    best_ensemble_correlation = stacking_correlation
    best_ensemble_preds = stacking_preds
    use_stacking = True

print(f"\n{'='*66}")
print(f"BEST ENSEMBLE: {best_ensemble_name}")
print(f"  • CV RMSE: {best_ensemble_cv_rmse:.4f}")
print(f"  • Correlation: {best_ensemble_correlation:.4f}")
print(f"{'='*66}")

# Success criteria check
print("\n=== ENSEMBLE SUCCESS CRITERIA ===")
print(f"Target: CV RMSE < 0.688 (best individual model)")
print(f"Achieved: {best_ensemble_cv_rmse:.4f}")
print(f"Improvement: {'YES ✓' if best_ensemble_cv_rmse < 0.688 else 'NO ✗'} ({(0.688 - best_ensemble_cv_rmse)*1000:.1f} points)")

# Visualizations
ensemble_viz = plt.figure(figsize=(16, 5))

# Plot 1: All models CV RMSE comparison
plt.subplot(1, 3, 1)
all_models = ['Ridge', 'RF', 'GB', 'Weighted\nEnsemble', 'Stacking\nEnsemble']
all_cv_rmses = [best_cv_rmse, cv_rmse_rf.mean(), cv_rmse_gb.mean(), 
                best_weighted_cv_rmse, stacking_cv_rmse]
all_colors = ['#FFB482', '#8DE5A1', '#FF9F9B', '#D0BBFF', '#A1C9F4']

ensemble_bars = plt.bar(range(len(all_models)), all_cv_rmses, color=all_colors,
                        alpha=0.8, edgecolor='#fbfbff', linewidth=1.5)
plt.axhline(y=0.688, color='#ffd400', linestyle='--', linewidth=2, label='Best Individual (0.688)')
plt.xticks(range(len(all_models)), all_models, fontsize=9, color='#fbfbff')
plt.ylabel('Cross-Validation RMSE', fontsize=11, color='#fbfbff')
plt.title('Ensemble vs Individual Models', fontsize=12, color='#fbfbff', pad=15)
plt.legend(facecolor='#1D1D20', edgecolor='#909094', labelcolor='#fbfbff', fontsize=9)
plt.grid(alpha=0.2, axis='y')

for bar_idx, (bar, val) in enumerate(zip(ensemble_bars, all_cv_rmses)):
    plt.text(bar_idx, val + 0.01, f'{val:.3f}', ha='center', va='bottom',
             color='#fbfbff', fontsize=9)

# Plot 2: Predictions vs Actual - Best Ensemble
plt.subplot(1, 3, 2)
plt.scatter(ensemble_y_train, best_ensemble_preds, alpha=0.5, color='#A1C9F4', s=30, edgecolor='none')
plt.plot([ensemble_y_train.min(), ensemble_y_train.max()], 
         [ensemble_y_train.min(), ensemble_y_train.max()],
         'r--', lw=2, color='#ffd400')
plt.xlabel('Actual MOS', fontsize=11, color='#fbfbff')
plt.ylabel('Predicted MOS', fontsize=11, color='#fbfbff')
plt.title(f'{best_ensemble_name}\nCV RMSE={best_ensemble_cv_rmse:.3f}, r={best_ensemble_correlation:.3f}',
          fontsize=12, color='#fbfbff', pad=15)
plt.grid(alpha=0.2)

# Plot 3: Residuals
plt.subplot(1, 3, 3)
residuals = ensemble_y_train - best_ensemble_preds
plt.scatter(best_ensemble_preds, residuals, alpha=0.5, color='#8DE5A1', s=30, edgecolor='none')
plt.axhline(y=0, color='#ffd400', linestyle='--', linewidth=2)
plt.xlabel('Predicted MOS', fontsize=11, color='#fbfbff')
plt.ylabel('Residuals', fontsize=11, color='#fbfbff')
plt.title('Residual Analysis', fontsize=12, color='#fbfbff', pad=15)
plt.grid(alpha=0.2)

plt.tight_layout()

print(f"\n✓ Ensemble models created and evaluated successfully!")
print(f"\nNext step: Generate predictions for 197 test samples using best ensemble")
