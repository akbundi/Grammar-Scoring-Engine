import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_predict, KFold
from sklearn.metrics import mean_squared_error
import warnings
warnings.filterwarnings('ignore')

print("=== VOTING CLASSIFIER WITH CONFIDENCE SCORES ===\n")
print("Creating voting ensemble that analyzes prediction variance across models...\n")

# Train all three base models and collect their predictions
print("Training base models and collecting predictions...")

# Use 5-fold CV to get predictions for training data
voting_kfold = KFold(n_splits=5, shuffle=True, random_state=42)

# Collect predictions from each model via cross-validation
ridge_cv_predictions = cross_val_predict(best_ridge, ensemble_X_train, ensemble_y_train, cv=voting_kfold)
rf_cv_predictions = cross_val_predict(best_rf, ensemble_X_train, ensemble_y_train, cv=voting_kfold)
gb_cv_predictions = cross_val_predict(best_gb, ensemble_X_train, ensemble_y_train, cv=voting_kfold)

print(f"✓ Ridge CV predictions shape: {ridge_cv_predictions.shape}")
print(f"✓ RF CV predictions shape: {rf_cv_predictions.shape}")
print(f"✓ GB CV predictions shape: {gb_cv_predictions.shape}")

# Calculate residuals for each model
ridge_residuals = ensemble_y_train - ridge_cv_predictions
rf_residuals = ensemble_y_train - rf_cv_predictions
gb_residuals = ensemble_y_train - gb_cv_predictions

# Stack predictions to analyze variance
cv_predictions_stacked = np.column_stack([ridge_cv_predictions, rf_cv_predictions, gb_cv_predictions])

# Calculate prediction variance across models (measure of disagreement)
prediction_variance_train = np.var(cv_predictions_stacked, axis=1)
prediction_std_train = np.std(cv_predictions_stacked, axis=1)

print(f"\n=== Training Set Prediction Variance ===" )
print(f"Mean prediction std: {prediction_std_train.mean():.4f}")
print(f"Max prediction std: {prediction_std_train.max():.4f}")
print(f"Min prediction std: {prediction_std_train.min():.4f}")

# Train final models on full training data
print("\n=== Training Final Models on Full Data ===")
best_ridge.fit(ensemble_X_train, ensemble_y_train)
best_rf.fit(ensemble_X_train, ensemble_y_train)
best_gb.fit(ensemble_X_train, ensemble_y_train)
print("✓ All models trained on full training set")

# Generate test predictions from all three models
print("\n=== Generating Test Predictions with Confidence ===")
ridge_test_preds = best_ridge.predict(ensemble_X_test_scaled)
rf_test_preds = best_rf.predict(ensemble_X_test_scaled)
gb_test_preds = best_gb.predict(ensemble_X_test_scaled)

# Calculate voting ensemble (simple average)
voting_test_preds = (ridge_test_preds + rf_test_preds + gb_test_preds) / 3

# Stack test predictions
test_predictions_stacked = np.column_stack([ridge_test_preds, rf_test_preds, gb_test_preds])

# Calculate prediction variance for test set (model disagreement)
test_prediction_variance = np.var(test_predictions_stacked, axis=1)
test_prediction_std = np.std(test_predictions_stacked, axis=1)

print(f"✓ Generated predictions for {len(voting_test_preds)} test samples with features")
print(f"Mean prediction std (disagreement): {test_prediction_std.mean():.4f}")

# Calculate model agreement scores (inverse of variance, normalized)
# Higher agreement = lower variance = more confidence
max_possible_variance = ((5.0 - 1.0) / 2) ** 2  # Maximum possible variance in MOS scale
model_agreement_scores = 1 - (test_prediction_variance / max_possible_variance)
model_agreement_scores = np.clip(model_agreement_scores, 0, 1)  # Ensure [0,1] range

# Estimate prediction intervals using CV residuals
# Use standard deviation of residuals to estimate uncertainty
residual_std_ridge = np.std(ridge_residuals)
residual_std_rf = np.std(rf_residuals)
residual_std_gb = np.std(gb_residuals)

# Average residual std across models
avg_residual_std = (residual_std_ridge + residual_std_rf + residual_std_gb) / 3

print(f"\n=== Cross-Validation Residual Analysis ===")
print(f"Ridge residual std: {residual_std_ridge:.4f}")
print(f"RF residual std: {residual_std_rf:.4f}")
print(f"GB residual std: {residual_std_gb:.4f}")
print(f"Average residual std: {avg_residual_std:.4f}")

# Calculate 95% prediction intervals (±1.96 * combined uncertainty)
# Combined uncertainty: model disagreement + CV residual uncertainty
combined_uncertainty = test_prediction_std + avg_residual_std
prediction_interval_lower = voting_test_preds - 1.96 * combined_uncertainty
prediction_interval_upper = voting_test_preds + 1.96 * combined_uncertainty

# Clip to valid MOS range
prediction_interval_lower = np.clip(prediction_interval_lower, 1.0, 5.0)
prediction_interval_upper = np.clip(prediction_interval_upper, 1.0, 5.0)
voting_test_preds_clipped = np.clip(voting_test_preds, 1.0, 5.0)

print(f"\n=== Confidence Metrics for Test Samples with Features ===")
print(f"Mean prediction: {voting_test_preds_clipped.mean():.4f}")
print(f"Mean model agreement: {model_agreement_scores.mean():.4f}")
print(f"Mean prediction interval width: {(prediction_interval_upper - prediction_interval_lower).mean():.4f}")
print(f"Samples with high confidence (agreement > 0.9): {np.sum(model_agreement_scores > 0.9)}")
print(f"Samples with low confidence (agreement < 0.7): {np.sum(model_agreement_scores < 0.7)}")

# Map to all 197 test samples
print("\n=== Mapping to All 197 Test Samples ===")

# Create confidence data for samples with features
confidence_map = {}
for idx in range(len(test_features_df)):
    feat_filename = test_features_df.iloc[idx]['filename']
    confidence_map[feat_filename] = {
        'prediction': voting_test_preds_clipped[idx],
        'std': test_prediction_std[idx],
        'agreement': model_agreement_scores[idx],
        'interval_lower': prediction_interval_lower[idx],
        'interval_upper': prediction_interval_upper[idx],
        'interval_width': prediction_interval_upper[idx] - prediction_interval_lower[idx],
        'ridge_pred': ridge_test_preds[idx],
        'rf_pred': rf_test_preds[idx],
        'gb_pred': gb_test_preds[idx]
    }

# For missing samples, use median with low confidence
median_pred = np.median(voting_test_preds_clipped)
median_std = np.median(test_prediction_std)
median_agreement = 0.5  # Low confidence for imputed values

# Create final arrays for all 197 samples
all_predictions_voting = []
all_confidence_std = []
all_agreement_scores = []
all_interval_lower = []
all_interval_upper = []
all_interval_width = []
all_ridge_preds = []
all_rf_preds = []
all_gb_preds = []

for idx, row_test in test_df.iterrows():
    test_filename = row_test['filename']
    
    if test_filename in confidence_map:
        conf_data = confidence_map[test_filename]
        all_predictions_voting.append(conf_data['prediction'])
        all_confidence_std.append(conf_data['std'])
        all_agreement_scores.append(conf_data['agreement'])
        all_interval_lower.append(conf_data['interval_lower'])
        all_interval_upper.append(conf_data['interval_upper'])
        all_interval_width.append(conf_data['interval_width'])
        all_ridge_preds.append(conf_data['ridge_pred'])
        all_rf_preds.append(conf_data['rf_pred'])
        all_gb_preds.append(conf_data['gb_pred'])
    else:
        # Missing sample - use median with low confidence
        all_predictions_voting.append(median_pred)
        all_confidence_std.append(median_std * 2)  # Higher uncertainty
        all_agreement_scores.append(median_agreement)
        all_interval_lower.append(max(1.0, median_pred - 0.5))
        all_interval_upper.append(min(5.0, median_pred + 0.5))
        all_interval_width.append(1.0)
        all_ridge_preds.append(median_pred)
        all_rf_preds.append(median_pred)
        all_gb_preds.append(median_pred)

# Convert to arrays
all_predictions_voting = np.array(all_predictions_voting)
all_confidence_std = np.array(all_confidence_std)
all_agreement_scores = np.array(all_agreement_scores)
all_interval_lower = np.array(all_interval_lower)
all_interval_upper = np.array(all_interval_upper)
all_interval_width = np.array(all_interval_width)
all_ridge_preds = np.array(all_ridge_preds)
all_rf_preds = np.array(all_rf_preds)
all_gb_preds = np.array(all_gb_preds)

print(f"✓ Complete predictions with confidence for all {len(all_predictions_voting)} test samples")
print(f"\n=== Final Confidence Statistics (All 197 Samples) ===")
print(f"Mean prediction: {all_predictions_voting.mean():.4f} ± {all_predictions_voting.std():.4f}")
print(f"Mean model agreement: {all_agreement_scores.mean():.4f}")
print(f"Mean prediction interval width: {all_interval_width.mean():.4f}")
print(f"Prediction range: [{all_predictions_voting.min():.3f}, {all_predictions_voting.max():.3f}]")
print(f"Samples with high confidence (>0.9): {np.sum(all_agreement_scores > 0.9)}")
print(f"Samples with medium confidence (0.7-0.9): {np.sum((all_agreement_scores >= 0.7) & (all_agreement_scores <= 0.9))}")
print(f"Samples with low confidence (<0.7): {np.sum(all_agreement_scores < 0.7)}")

print("\n✓ Voting classifier with confidence scores complete!")
