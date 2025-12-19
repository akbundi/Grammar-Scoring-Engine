import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score, KFold
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

print("=== BASELINE MODEL TRAINING ===\n")
print("Training Linear Regression and Ridge models with 5-fold cross-validation...")

# Prepare data
feature_cols = [col for col in train_features_df.columns if col not in ['filename', 'mos']]
X_train = train_features_df[feature_cols].values
y_train = train_features_df['mos'].values

print(f"\n✓ Training data: {X_train.shape[0]} samples, {X_train.shape[1]} features")
print(f"✓ Target range: [{y_train.min():.2f}, {y_train.max():.2f}]")

# Standardize features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# 5-fold cross-validation setup
kfold = KFold(n_splits=5, shuffle=True, random_state=42)

# 1. Linear Regression
print("\n=== LINEAR REGRESSION ===")
lr_model = LinearRegression()

# Cross-validation
cv_scores_lr = cross_val_score(lr_model, X_train_scaled, y_train, 
                                cv=kfold, scoring='neg_mean_squared_error')
cv_rmse_lr = np.sqrt(-cv_scores_lr)

print(f"5-Fold CV RMSE: {cv_rmse_lr}")
print(f"Mean CV RMSE: {cv_rmse_lr.mean():.4f} (+/- {cv_rmse_lr.std():.4f})")

# Train on full training set
lr_model.fit(X_train_scaled, y_train)
y_pred_lr = lr_model.predict(X_train_scaled)
train_rmse_lr = np.sqrt(mean_squared_error(y_train, y_pred_lr))
train_r2_lr = r2_score(y_train, y_pred_lr)
correlation_lr = np.corrcoef(y_train, y_pred_lr)[0, 1]

print(f"Training RMSE: {train_rmse_lr:.4f}")
print(f"Training R²: {train_r2_lr:.4f}")
print(f"Correlation (predictions vs actual): {correlation_lr:.4f}")

# 2. Ridge Regression
print("\n=== RIDGE REGRESSION ===")

# Try multiple alpha values
alphas = [0.1, 1.0, 10.0, 100.0, 1000.0]
best_alpha = None
best_cv_rmse = float('inf')
ridge_cv_results = {}

for alpha in alphas:
    ridge_model = Ridge(alpha=alpha, random_state=42)
    cv_scores = cross_val_score(ridge_model, X_train_scaled, y_train,
                                cv=kfold, scoring='neg_mean_squared_error')
    cv_rmse = np.sqrt(-cv_scores)
    mean_rmse = cv_rmse.mean()
    ridge_cv_results[alpha] = {'scores': cv_rmse, 'mean': mean_rmse, 'std': cv_rmse.std()}
    
    print(f"Alpha={alpha:7.1f}: CV RMSE = {mean_rmse:.4f} (+/- {cv_rmse.std():.4f})")
    
    if mean_rmse < best_cv_rmse:
        best_cv_rmse = mean_rmse
        best_alpha = alpha

print(f"\n✓ Best alpha: {best_alpha} with CV RMSE: {best_cv_rmse:.4f}")

# Train best Ridge model
best_ridge = Ridge(alpha=best_alpha, random_state=42)
best_ridge.fit(X_train_scaled, y_train)
y_pred_ridge = best_ridge.predict(X_train_scaled)
train_rmse_ridge = np.sqrt(mean_squared_error(y_train, y_pred_ridge))
train_r2_ridge = r2_score(y_train, y_pred_ridge)
correlation_ridge = np.corrcoef(y_train, y_pred_ridge)[0, 1]

print(f"Training RMSE: {train_rmse_ridge:.4f}")
print(f"Training R²: {train_r2_ridge:.4f}")
print(f"Correlation (predictions vs actual): {correlation_ridge:.4f}")

# Summary comparison
print("\n=== BASELINE MODEL COMPARISON ===")
print(f"{'Model':<20} {'CV RMSE':<12} {'Train RMSE':<12} {'Correlation':<12}")
print("-" * 56)
print(f"{'Linear Regression':<20} {cv_rmse_lr.mean():<12.4f} {train_rmse_lr:<12.4f} {correlation_lr:<12.4f}")
print(f"{'Ridge (α={})'.format(best_alpha):<20} {best_cv_rmse:<12.4f} {train_rmse_ridge:<12.4f} {correlation_ridge:<12.4f}")

# Visualization
baseline_viz = plt.figure(figsize=(14, 5))

# Plot 1: Predictions vs Actual - Linear Regression
plt.subplot(1, 3, 1)
plt.scatter(y_train, y_pred_lr, alpha=0.5, color='#A1C9F4', s=30, edgecolor='none')
plt.plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 
         'r--', lw=2, color='#ffd400')
plt.xlabel('Actual MOS', fontsize=11, color='#fbfbff')
plt.ylabel('Predicted MOS', fontsize=11, color='#fbfbff')
plt.title(f'Linear Regression\nRMSE={train_rmse_lr:.3f}, r={correlation_lr:.3f}', 
          fontsize=12, color='#fbfbff', pad=15)
plt.grid(alpha=0.2)

# Plot 2: Predictions vs Actual - Ridge
plt.subplot(1, 3, 2)
plt.scatter(y_train, y_pred_ridge, alpha=0.5, color='#FFB482', s=30, edgecolor='none')
plt.plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 
         'r--', lw=2, color='#ffd400')
plt.xlabel('Actual MOS', fontsize=11, color='#fbfbff')
plt.ylabel('Predicted MOS', fontsize=11, color='#fbfbff')
plt.title(f'Ridge Regression (α={best_alpha})\nRMSE={train_rmse_ridge:.3f}, r={correlation_ridge:.3f}', 
          fontsize=12, color='#fbfbff', pad=15)
plt.grid(alpha=0.2)

# Plot 3: CV RMSE comparison
plt.subplot(1, 3, 3)
models = ['Linear\nRegression', f'Ridge\n(α={best_alpha})']
cv_rmses = [cv_rmse_lr.mean(), best_cv_rmse]
colors = ['#A1C9F4', '#FFB482']
bars = plt.bar(models, cv_rmses, color=colors, alpha=0.8, edgecolor='#fbfbff', linewidth=1.5)
plt.axhline(y=0.8, color='#f04438', linestyle='--', linewidth=2, label='Target (0.8)')
plt.ylabel('Cross-Validation RMSE', fontsize=11, color='#fbfbff')
plt.title('Model Performance Comparison', fontsize=12, color='#fbfbff', pad=15)
plt.legend(facecolor='#1D1D20', edgecolor='#909094', labelcolor='#fbfbff')
plt.grid(alpha=0.2, axis='y')

# Add value labels on bars
for bar, val in zip(bars, cv_rmses):
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{val:.3f}', ha='center', va='bottom', color='#fbfbff', fontsize=10)

plt.tight_layout()

print(f"\n✓ Baseline models trained and evaluated")
print(f"\n{'='*60}")
print(f"STATUS CHECK:")
print(f"  Best CV RMSE: {min(cv_rmse_lr.mean(), best_cv_rmse):.4f}")
print(f"  Target RMSE: < 0.8")
print(f"  Best Correlation: {max(correlation_lr, correlation_ridge):.4f}")
print(f"  Target Correlation: > 0.7")
print(f"{'='*60}")
