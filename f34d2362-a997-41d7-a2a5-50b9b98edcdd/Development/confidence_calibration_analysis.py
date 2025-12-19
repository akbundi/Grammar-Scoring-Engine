import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr
import warnings
warnings.filterwarnings('ignore')

print("=== CONFIDENCE CALIBRATION ANALYSIS ===\n")
print("Analyzing relationship between prediction confidence and actual errors...\n")

# We have CV predictions from the training data where we know the actual MOS values
# These are from the voting_classifier_confidence block
print(f"Training samples with CV predictions: {len(ridge_cv_predictions)}")
print(f"Training samples with actual labels: {len(ensemble_y_train)}")

# Calculate actual errors for each model's CV predictions
actual_errors_ridge = np.abs(ensemble_y_train - ridge_cv_predictions)
actual_errors_rf = np.abs(ensemble_y_train - rf_cv_predictions)
actual_errors_gb = np.abs(ensemble_y_train - gb_cv_predictions)

# Calculate voting ensemble predictions on training data (CV)
voting_cv_preds = (ridge_cv_predictions + rf_cv_predictions + gb_cv_predictions) / 3
actual_errors_voting = np.abs(ensemble_y_train - voting_cv_preds)

print(f"\n=== Actual Prediction Errors (CV on Training Data) ===")
print(f"Ridge MAE: {actual_errors_ridge.mean():.4f} ± {actual_errors_ridge.std():.4f}")
print(f"RF MAE: {actual_errors_rf.mean():.4f} ± {actual_errors_rf.std():.4f}")
print(f"GB MAE: {actual_errors_gb.mean():.4f} ± {actual_errors_gb.std():.4f}")
print(f"Voting Ensemble MAE: {actual_errors_voting.mean():.4f} ± {actual_errors_voting.std():.4f}")

# Calculate model agreement (confidence) scores for training data
train_model_agreement = 1 - (prediction_variance_train / max_possible_variance)
train_model_agreement = np.clip(train_model_agreement, 0, 1)

print(f"\n=== Model Agreement Scores (Confidence Proxy) ===")
print(f"Mean agreement: {train_model_agreement.mean():.4f}")
print(f"Std agreement: {train_model_agreement.std():.4f}")
print(f"Range: [{train_model_agreement.min():.4f}, {train_model_agreement.max():.4f}]")

# Compute correlations between confidence and error
pearson_corr, pearson_p = pearsonr(train_model_agreement, actual_errors_voting)
spearman_corr, spearman_p = spearmanr(train_model_agreement, actual_errors_voting)

print(f"\n=== Correlation: Model Agreement vs Absolute Error ===")
print(f"Pearson correlation: {pearson_corr:.4f} (p={pearson_p:.4e})")
print(f"Spearman correlation: {spearman_corr:.4f} (p={spearman_p:.4e})")

if pearson_corr < 0:
    print("✓ NEGATIVE correlation: Higher confidence → Lower error (GOOD calibration!)")
else:
    print("✗ POSITIVE correlation: Higher confidence → Higher error (POOR calibration)")

# Categorize predictions by confidence level
confidence_high_mask = train_model_agreement > 0.9
confidence_medium_mask = (train_model_agreement >= 0.7) & (train_model_agreement <= 0.9)
confidence_low_mask = train_model_agreement < 0.7

high_conf_errors = actual_errors_voting[confidence_high_mask]
medium_conf_errors = actual_errors_voting[confidence_medium_mask]
low_conf_errors = actual_errors_voting[confidence_low_mask]

print(f"\n=== Error Analysis by Confidence Level ===")
print(f"HIGH confidence (>0.9): {np.sum(confidence_high_mask)} samples")
print(f"  Mean error: {high_conf_errors.mean():.4f} ± {high_conf_errors.std():.4f}")
print(f"  Median error: {np.median(high_conf_errors):.4f}")

print(f"\nMEDIUM confidence (0.7-0.9): {np.sum(confidence_medium_mask)} samples")
print(f"  Mean error: {medium_conf_errors.mean():.4f} ± {medium_conf_errors.std():.4f}")
print(f"  Median error: {np.median(medium_conf_errors):.4f}")

print(f"\nLOW confidence (<0.7): {np.sum(confidence_low_mask)} samples")
print(f"  Mean error: {low_conf_errors.mean():.4f} ± {low_conf_errors.std():.4f}")
print(f"  Median error: {np.median(low_conf_errors):.4f}")

# Calculate accuracy metrics by confidence level
within_05_high = np.sum(high_conf_errors < 0.5) / len(high_conf_errors) * 100 if len(high_conf_errors) > 0 else 0
within_05_medium = np.sum(medium_conf_errors < 0.5) / len(medium_conf_errors) * 100 if len(medium_conf_errors) > 0 else 0
within_05_low = np.sum(low_conf_errors < 0.5) / len(low_conf_errors) * 100 if len(low_conf_errors) > 0 else 0

print(f"\n=== Accuracy: Predictions Within ±0.5 MOS ===")
print(f"HIGH confidence: {within_05_high:.1f}%")
print(f"MEDIUM confidence: {within_05_medium:.1f}%")
print(f"LOW confidence: {within_05_low:.1f}%")

# Check if prediction intervals capture true values
# Prediction intervals were calculated with 95% confidence (±1.96 * uncertainty)
# For training data, calculate intervals using same methodology
train_combined_uncertainty = prediction_std_train + avg_residual_std
train_interval_lower = voting_cv_preds - 1.96 * train_combined_uncertainty
train_interval_upper = voting_cv_preds + 1.96 * train_combined_uncertainty

# Check coverage
interval_captures = (ensemble_y_train >= train_interval_lower) & (ensemble_y_train <= train_interval_upper)
coverage_rate = np.sum(interval_captures) / len(interval_captures) * 100

print(f"\n=== Prediction Interval Coverage (95% Target) ===")
print(f"Actual coverage: {coverage_rate:.1f}%")
print(f"Target coverage: 95.0%")
if coverage_rate >= 90 and coverage_rate <= 98:
    print("✓ Well-calibrated intervals!")
elif coverage_rate < 90:
    print("✗ Under-coverage: Intervals too narrow")
else:
    print("✗ Over-coverage: Intervals too wide")

# Analyze interval width by confidence
train_interval_width = train_interval_upper - train_interval_lower
pearson_width_corr, _ = pearsonr(train_model_agreement, train_interval_width)

print(f"\n=== Interval Width vs Confidence ===")
print(f"Correlation (agreement vs width): {pearson_width_corr:.4f}")
print(f"Mean interval width: {train_interval_width.mean():.4f}")
print(f"High conf mean width: {train_interval_width[confidence_high_mask].mean():.4f}")
print(f"Low conf mean width: {train_interval_width[confidence_low_mask].mean():.4f}")

print("\n✓ Confidence calibration analysis complete!")
