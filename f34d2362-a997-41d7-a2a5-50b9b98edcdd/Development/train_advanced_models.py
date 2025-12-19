import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score, KFold, GridSearchCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

print("=== ADVANCED MODEL TRAINING ===\n")
print("Training Random Forest and Gradient Boosting models with hyperparameter tuning...")

# Use the same scaled data
X_train_scaled_adv = X_train_scaled
y_train_adv = y_train

print(f"\n✓ Training data: {X_train_scaled_adv.shape[0]} samples, {X_train_scaled_adv.shape[1]} features")

# 5-fold cross-validation
kfold_adv = KFold(n_splits=5, shuffle=True, random_state=42)

# 1. RANDOM FOREST
print("\n=== RANDOM FOREST ===")
print("Hyperparameter tuning with GridSearchCV...")

rf_param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [5, 10, 15, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

rf_base = RandomForestRegressor(random_state=42)
rf_grid = GridSearchCV(rf_base, rf_param_grid, cv=3, scoring='neg_mean_squared_error', 
                       n_jobs=-1, verbose=0)
rf_grid.fit(X_train_scaled_adv, y_train_adv)

print(f"Best parameters: {rf_grid.best_params_}")

# Evaluate best RF model with 5-fold CV
best_rf = rf_grid.best_estimator_
cv_scores_rf = cross_val_score(best_rf, X_train_scaled_adv, y_train_adv,
                                cv=kfold_adv, scoring='neg_mean_squared_error')
cv_rmse_rf = np.sqrt(-cv_scores_rf)

print(f"5-Fold CV RMSE: {cv_rmse_rf}")
print(f"Mean CV RMSE: {cv_rmse_rf.mean():.4f} (+/- {cv_rmse_rf.std():.4f})")

# Train and evaluate on full training set
best_rf.fit(X_train_scaled_adv, y_train_adv)
y_pred_rf = best_rf.predict(X_train_scaled_adv)
train_rmse_rf = np.sqrt(mean_squared_error(y_train_adv, y_pred_rf))
train_r2_rf = r2_score(y_train_adv, y_pred_rf)
correlation_rf = np.corrcoef(y_train_adv, y_pred_rf)[0, 1]

print(f"Training RMSE: {train_rmse_rf:.4f}")
print(f"Training R²: {train_r2_rf:.4f}")
print(f"Correlation (predictions vs actual): {correlation_rf:.4f}")

# 2. GRADIENT BOOSTING
print("\n=== GRADIENT BOOSTING ===")
print("Hyperparameter tuning with GridSearchCV...")

gb_param_grid = {
    'n_estimators': [50, 100, 200],
    'learning_rate': [0.01, 0.05, 0.1],
    'max_depth': [3, 5, 7],
    'min_samples_split': [2, 5, 10]
}

gb_base = GradientBoostingRegressor(random_state=42)
gb_grid = GridSearchCV(gb_base, gb_param_grid, cv=3, scoring='neg_mean_squared_error',
                       n_jobs=-1, verbose=0)
gb_grid.fit(X_train_scaled_adv, y_train_adv)

print(f"Best parameters: {gb_grid.best_params_}")

# Evaluate best GB model with 5-fold CV
best_gb = gb_grid.best_estimator_
cv_scores_gb = cross_val_score(best_gb, X_train_scaled_adv, y_train_adv,
                                cv=kfold_adv, scoring='neg_mean_squared_error')
cv_rmse_gb = np.sqrt(-cv_scores_gb)

print(f"5-Fold CV RMSE: {cv_rmse_gb}")
print(f"Mean CV RMSE: {cv_rmse_gb.mean():.4f} (+/- {cv_rmse_gb.std():.4f})")

# Train and evaluate on full training set
best_gb.fit(X_train_scaled_adv, y_train_adv)
y_pred_gb = best_gb.predict(X_train_scaled_adv)
train_rmse_gb = np.sqrt(mean_squared_error(y_train_adv, y_pred_gb))
train_r2_gb = r2_score(y_train_adv, y_pred_gb)
correlation_gb = np.corrcoef(y_train_adv, y_pred_gb)[0, 1]

print(f"Training RMSE: {train_rmse_gb:.4f}")
print(f"Training R²: {train_r2_gb:.4f}")
print(f"Correlation (predictions vs actual): {correlation_gb:.4f}")

# Summary comparison
print("\n=== ADVANCED MODEL COMPARISON ===")
print(f"{'Model':<25} {'CV RMSE':<12} {'Train RMSE':<12} {'Correlation':<12}")
print("-" * 61)
print(f"{'Random Forest':<25} {cv_rmse_rf.mean():<12.4f} {train_rmse_rf:<12.4f} {correlation_rf:<12.4f}")
print(f"{'Gradient Boosting':<25} {cv_rmse_gb.mean():<12.4f} {train_rmse_gb:<12.4f} {correlation_gb:<12.4f}")

# Visualizations
advanced_viz = plt.figure(figsize=(14, 5))

# Plot 1: Predictions vs Actual - Random Forest
plt.subplot(1, 3, 1)
plt.scatter(y_train_adv, y_pred_rf, alpha=0.5, color='#8DE5A1', s=30, edgecolor='none')
plt.plot([y_train_adv.min(), y_train_adv.max()], [y_train_adv.min(), y_train_adv.max()],
         'r--', lw=2, color='#ffd400')
plt.xlabel('Actual MOS', fontsize=11, color='#fbfbff')
plt.ylabel('Predicted MOS', fontsize=11, color='#fbfbff')
plt.title(f'Random Forest\nRMSE={train_rmse_rf:.3f}, r={correlation_rf:.3f}',
          fontsize=12, color='#fbfbff', pad=15)
plt.grid(alpha=0.2)

# Plot 2: Predictions vs Actual - Gradient Boosting
plt.subplot(1, 3, 2)
plt.scatter(y_train_adv, y_pred_gb, alpha=0.5, color='#FF9F9B', s=30, edgecolor='none')
plt.plot([y_train_adv.min(), y_train_adv.max()], [y_train_adv.min(), y_train_adv.max()],
         'r--', lw=2, color='#ffd400')
plt.xlabel('Actual MOS', fontsize=11, color='#fbfbff')
plt.ylabel('Predicted MOS', fontsize=11, color='#fbfbff')
plt.title(f'Gradient Boosting\nRMSE={train_rmse_gb:.3f}, r={correlation_gb:.3f}',
          fontsize=12, color='#fbfbff', pad=15)
plt.grid(alpha=0.2)

# Plot 3: CV RMSE comparison
plt.subplot(1, 3, 3)
models_adv = ['Random\nForest', 'Gradient\nBoosting']
cv_rmses_adv = [cv_rmse_rf.mean(), cv_rmse_gb.mean()]
colors_adv = ['#8DE5A1', '#FF9F9B']
bars_adv = plt.bar(models_adv, cv_rmses_adv, color=colors_adv, alpha=0.8, edgecolor='#fbfbff', linewidth=1.5)
plt.axhline(y=0.8, color='#f04438', linestyle='--', linewidth=2, label='Target (0.8)')
plt.ylabel('Cross-Validation RMSE', fontsize=11, color='#fbfbff')
plt.title('Advanced Model Performance', fontsize=12, color='#fbfbff', pad=15)
plt.legend(facecolor='#1D1D20', edgecolor='#909094', labelcolor='#fbfbff')
plt.grid(alpha=0.2, axis='y')

# Add value labels on bars
for bar, val in zip(bars_adv, cv_rmses_adv):
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{val:.3f}', ha='center', va='bottom', color='#fbfbff', fontsize=10)

plt.tight_layout()

print(f"\n✓ Advanced models trained and evaluated")
print(f"\n{'='*60}")
print(f"STATUS CHECK:")
print(f"  Best CV RMSE: {min(cv_rmse_rf.mean(), cv_rmse_gb.mean()):.4f}")
print(f"  Target RMSE: < 0.8")
print(f"  Best Correlation: {max(correlation_rf, correlation_gb):.4f}")
print(f"  Target Correlation: > 0.7")
print(f"{'='*60}")
